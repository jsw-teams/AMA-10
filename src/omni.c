#include "ama10_omni.h"
#include "ama10_spectral.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef AMA10_USE_OPENMP
#include <omp.h>
#endif

static float *find_grad(AMA10ParamList *params, const float *data_ptr) {
    for (size_t i = 0; i < params->count; ++i) {
        if (params->items[i].data == data_ptr) return params->items[i].grad;
    }
    return NULL;
}

/* Sinusoidal time embedding phi(tau) in R^D for Rectified Flow Matching */
static void flow_time_embedding(float tau, float *out, int D) {
    int half = D / 2;
    for (int i = 0; i < half; ++i) {
        float freq = powf(10000.0f, -(float)i / (float)(half > 1 ? half : 1));
        float arg = tau * 100.0f * freq;
        out[2 * i]     = sinf(arg);
        out[2 * i + 1] = cosf(arg);
    }
    if (D & 1) out[D - 1] = tau;
}

static void flow_head_init(AMA10FlowHead *fh, int in_dim, int cond_dim, int hidden_dim,
                           int use_qat, int use_hadamard,
                           const char *prefix, AMA10ParamList *params, AMA10Rng *rng) {
    fh->in_dim = in_dim;
    fh->cond_dim = cond_dim;
    fh->hidden_dim = hidden_dim;
    fh->use_qat = use_qat;
    fh->use_hadamard = use_hadamard;

    int cat_dim = in_dim + cond_dim;
    float std_mu   = 1.0f / sqrtf((float)cond_dim);
    float std_skip = 0.25f / sqrtf((float)in_dim);
    float std1     = 1.0f / sqrtf((float)cat_dim);
    float std2     = 0.25f / sqrtf((float)hidden_dim);

    /* Register 2nd-Order MN-PSC-SRRF spectral predictor matrices with AdamW (is_matrix_2d=0) so
       W_skip & W_skip2 converge freely to causal 2D intra / AR(2) LPC / 3D curvature filters! */
    fh->w_mu    = ama10_param_register(params, in_dim, cond_dim,  0, prefix, rng, std_mu,   0);
    fh->w_skip  = ama10_param_register(params, in_dim, in_dim,    0, prefix, rng, std_skip, 0);
    fh->w_skip2 = ama10_param_register(params, in_dim, in_dim,    0, prefix, rng, std_skip * 0.5f, 0);
    fh->b_mu    = ama10_param_register(params, in_dim, 1,         0, prefix, rng, 0.0f,     0);
    fh->w1      = ama10_param_register(params, hidden_dim, cat_dim, 0, prefix, rng, std1, 0);
    fh->b1      = ama10_param_register(params, hidden_dim, 1,       0, prefix, rng, 0.0f, 0);
    fh->w2      = ama10_param_register(params, in_dim, hidden_dim,  0, prefix, rng, std2, 0);
    fh->b2      = ama10_param_register(params, in_dim, 1,           0, prefix, rng, 0.0f, 0);

    fh->dw_mu    = find_grad(params, fh->w_mu);
    fh->dw_skip  = find_grad(params, fh->w_skip);
    fh->dw_skip2 = find_grad(params, fh->w_skip2);
    fh->db_mu    = find_grad(params, fh->b_mu);
    fh->dw1      = find_grad(params, fh->w1);
    fh->db1      = find_grad(params, fh->b1);
    fh->dw2      = find_grad(params, fh->w2);
    fh->db2      = find_grad(params, fh->b2);
}

#define AMA10_SRRF_SIGMA     0.05f
#define AMA10_SRRF_SIGMA_AUD 0.015f /* Low ODE noise floor for quiet speech frames (RMS ~0.07) */
#define AMA10_SRRF_MAX_RES   0.45f
#define AMA10_DF_SIGMA_VIS   0.012f /* Amplitude-matched Diffusion Forcing for 50%-overlap 2D Vision */
#define AMA10_DF_SIGMA_AUD   0.004f /* Quiet-speech-safe Diffusion Forcing for 75%-overlap 1D Audio  */
#define AMA10_DF_SIGMA_3D    0.045f /* Strongly contractive Diffusion Forcing for centered 3D rollout*/

/* Consistent 2D Raster-Scan Causal Neighbors (grid_w = 4):
   prev1 = ALWAYS exact LEFT neighbor (gx > 0 ? p - 1 : -1)
   prev2 = ALWAYS exact TOP  neighbor (gy > 0 ? p - grid_w : -1)
   Eliminates Boustrophedon left/right/top directional aliasing in W_skip & W_skip2! */
static inline int vis_raster_left_idx(int p, int grid_w) {
    return (p % grid_w) > 0 ? (p - 1) : -1;
}
static inline int vis_raster_top_idx(int p, int grid_w) {
    return (p >= grid_w) ? (p - grid_w) : -1;
}

static inline uint32_t fnv1a_ng2(int b0, int b1, int buckets) {
    uint32_t h = 2166136261U;
    h = (h ^ (uint32_t)(b0 & 0x1FF)) * 16777619U;
    h = (h ^ (uint32_t)(b1 & 0x1FF)) * 16777619U;
    return h % (uint32_t)buckets;
}

static inline uint32_t fnv1a_ng3(int b0, int b1, int b2, int buckets) {
    uint32_t h = 2166136261U;
    h = (h ^ (uint32_t)(b0 & 0x1FF)) * 16777619U;
    h = (h ^ (uint32_t)(b1 & 0x1FF)) * 16777619U;
    h = (h ^ (uint32_t)(b2 & 0x1FF)) * 16777619U;
    return h % (uint32_t)buckets;
}

/* Forward + exact analytical backward for AMA-10 Original Bounded SR-RF (Spectral Residual Rectified Flow):
   Stage A: mu_hat = W_mu @ cond + b_mu  (direct Parseval-MMSE orthonormal DCT mean predictor)
   Stage B: r_1 = y_1 - mu_hat, r_tau = (1 - tau) * (sigma * eps) + tau * r_1,
            r_hat = MAX_RES * tanh(MLP([r_tau; cond + phi(tau)])) (strictly bounded detail residual!)
   Loss   = mean((mu_hat - y_1)^2) + 0.5 * mean((r_hat - r_1)^2) */
static float flow_head_step(const AMA10FlowHead *fh,
                            const float *y_target, const float *cond,
                            const float *prev_spec, const float *prev2_spec,
                            float df_sigma, float tau, const float *noise,
                            float loss_scale, int run_backward,
                            float *dcond_accum) {
    int P = fh->in_dim;
    int D = fh->cond_dim;
    int H = fh->hidden_dim;
    int cat_dim = P + D;

    float *mu_hat   = ama10_alloc_f32((size_t)P);
    float *skip_mu  = (prev_spec || prev2_spec) ? ama10_alloc_f32((size_t)P) : NULL;
    float *prev1_df = prev_spec  ? ama10_alloc_f32((size_t)P) : NULL;
    float *prev2_df = prev2_spec ? ama10_alloc_f32((size_t)P) : NULL;
    float *cat_in   = ama10_alloc_f32((size_t)cat_dim);
    float *t_emb    = ama10_alloc_f32((size_t)D);
    float *h_pre    = ama10_alloc_f32((size_t)H);
    float *h_act    = ama10_alloc_f32((size_t)H);
    float *raw_r    = ama10_alloc_f32((size_t)P);

    /* Stage A: 2nd-Order Multi-Neighbor Predictive Spectral Mean with Diffusion Forcing
       (prev1_df = prev1 + sigma_df * noise -> enforces contractive W_skip + W_skip2, zero 3D/2D drift!) */
    ama10_linear_forward(mu_hat, cond, fh->w_mu, fh->b_mu, 1, D, P, 0, 0);
    if (prev_spec) {
        for (int i = 0; i < P; ++i) prev1_df[i] = prev_spec[i] + df_sigma * noise[i];
        ama10_linear_forward(skip_mu, prev1_df, fh->w_skip, NULL, 1, P, P, 0, 0);
        for (int i = 0; i < P; ++i) mu_hat[i] += skip_mu[i];
    }
    if (prev2_spec) {
        for (int i = 0; i < P; ++i) prev2_df[i] = prev2_spec[i] - df_sigma * noise[P - 1 - i];
        ama10_linear_forward(skip_mu, prev2_df, fh->w_skip2, NULL, 1, P, P, 0, 0);
        for (int i = 0; i < P; ++i) mu_hat[i] += skip_mu[i];
    }

    /* Stage B: Variance-matched bounded residual flow input */
    float srrf_sigma = (P == 32) ? AMA10_SRRF_SIGMA_AUD : ((P == 64) ? 0.03f : AMA10_SRRF_SIGMA);
    flow_time_embedding(tau, t_emb, D);
    for (int i = 0; i < P; ++i) {
        float r1 = y_target[i] - mu_hat[i];
        cat_in[i] = (1.0f - tau) * (srrf_sigma * noise[i]) + tau * r1;
    }
    for (int d = 0; d < D; ++d) {
        cat_in[P + d] = cond[d] + t_emb[d];
    }

    ama10_linear_forward(h_pre, cat_in, fh->w1, fh->b1, 1, cat_dim, H, 0, 0);
    for (int i = 0; i < H; ++i) h_act[i] = ama10_silu(h_pre[i]);
    ama10_linear_forward(raw_r, h_act, fh->w2, fh->b2, 1, H, P, 0, 0);

    float inv_P = 1.0f / (float)P;
    float mse_mu = 0.0f, mse_res = 0.0f;
    float *dmu_hat = ama10_alloc_f32((size_t)P);
    float *draw_r  = ama10_alloc_f32((size_t)P);
    for (int i = 0; i < P; ++i) {
        float th     = tanhf(raw_r[i]);
        float r_hat  = AMA10_SRRF_MAX_RES * th;
        float diff_mu = mu_hat[i] - y_target[i];
        float diff_r  = r_hat + mu_hat[i] - y_target[i]; /* r_hat - (y_target - mu_hat) */
        mse_mu  += diff_mu * diff_mu * inv_P;
        mse_res += diff_r  * diff_r  * inv_P;
        float dr_hat = (diff_r * inv_P) * loss_scale;
        draw_r[i]  = dr_hat * AMA10_SRRF_MAX_RES * (1.0f - th * th);
        dmu_hat[i] = (2.0f * diff_mu * inv_P + diff_r * inv_P) * loss_scale;
    }

    if (run_backward) {
        float *dh_act  = ama10_alloc_f32((size_t)H);
        float *dh_pre  = ama10_alloc_f32((size_t)H);
        float *dcat_in = ama10_alloc_f32((size_t)cat_dim);

        ama10_linear_backward(dh_act, fh->dw2, fh->db2, draw_r, h_act, fh->w2, 1, H, P, 0, 0);
        for (int i = 0; i < H; ++i) dh_pre[i] = dh_act[i] * ama10_silu_grad(h_pre[i]);
        ama10_linear_backward(dcat_in, fh->dw1, fh->db1, dh_pre, cat_in, fh->w1, 1, cat_dim, H, 0, 0);

        /* Exact gradient through r_tau = (1-tau)*sigma*noise + tau*(y_target - mu_hat) */
        for (int i = 0; i < P; ++i) dmu_hat[i] -= tau * dcat_in[i];
        for (int d = 0; d < D; ++d) dcond_accum[d] += dcat_in[P + d];

        ama10_linear_backward(dcond_accum, fh->dw_mu, fh->db_mu, dmu_hat, cond, fh->w_mu, 1, D, P, 0, 0);
        if (prev_spec) {
            ama10_linear_backward(NULL, fh->dw_skip, NULL, dmu_hat, prev1_df, fh->w_skip, 1, P, P, 0, 0);
        }
        if (prev2_spec) {
            ama10_linear_backward(NULL, fh->dw_skip2, NULL, dmu_hat, prev2_df, fh->w_skip2, 1, P, P, 0, 0);
        }

        free(dh_act);
        free(dh_pre);
        free(dcat_in);
    }

    free(mu_hat);
    free(skip_mu);
    free(prev1_df);
    free(prev2_df);
    free(cat_in);
    free(t_emb);
    free(h_pre);
    free(h_act);
    free(raw_r);
    free(dmu_hat);
    free(draw_r);
    return mse_mu + 0.5f * mse_res;
}

/* Predict bounded residual r1_hat in orthonormal DCT space */
static void flow_head_predict_r1(const AMA10FlowHead *fh, const float *r_tau,
                                 float tau, const float *cond, float *r1_out) {
    int P = fh->in_dim, D = fh->cond_dim, H = fh->hidden_dim;
    int cat_dim = P + D;
    float *cat_in = ama10_alloc_f32((size_t)cat_dim);
    float *t_emb  = ama10_alloc_f32((size_t)D);
    float *h_pre  = ama10_alloc_f32((size_t)H);

    flow_time_embedding(tau, t_emb, D);
    memcpy(cat_in, r_tau, (size_t)P * sizeof(float));
    for (int d = 0; d < D; ++d) cat_in[P + d] = cond[d] + t_emb[d];

    ama10_linear_forward(h_pre, cat_in, fh->w1, fh->b1, 1, cat_dim, H, 0, 0);
    for (int i = 0; i < H; ++i) h_pre[i] = ama10_silu(h_pre[i]);
    ama10_linear_forward(r1_out, h_pre, fh->w2, fh->b2, 1, H, P, 0, 0);
    for (int i = 0; i < P; ++i) r1_out[i] = AMA10_SRRF_MAX_RES * tanhf(r1_out[i]);

    free(cat_in);
    free(t_emb);
    free(h_pre);
}

void ama10_flow_sample(const AMA10FlowHead *head, const float *cond,
                       const float *prev_spec, const float *prev2_spec,
                       float *out_sample, int steps, AMA10Rng *rng) {
    if (steps < 1) steps = 4;
    int P = head->in_dim;
    int D = head->cond_dim;
    float *mu   = ama10_alloc_f32((size_t)P);
    float *skip = (prev_spec || prev2_spec) ? ama10_alloc_f32((size_t)P) : NULL;
    float *r    = ama10_alloc_f32((size_t)P);
    float *r1a  = ama10_alloc_f32((size_t)P);
    float *r1b  = ama10_alloc_f32((size_t)P);
    float *rp   = ama10_alloc_f32((size_t)P);

    /* Stage A: 2nd-Order Multi-Neighbor Predictive Spectral Mean */
    ama10_linear_forward(mu, cond, head->w_mu, head->b_mu, 1, D, P, 0, 0);
    if (prev_spec) {
        ama10_linear_forward(skip, prev_spec, head->w_skip, NULL, 1, P, P, 0, 0);
        for (int i = 0; i < P; ++i) mu[i] += skip[i];
    }
    if (prev2_spec) {
        ama10_linear_forward(skip, prev2_spec, head->w_skip2, NULL, 1, P, P, 0, 0);
        for (int i = 0; i < P; ++i) mu[i] += skip[i];
    }

    /* Stage B: Singularity-free bounded Heun residual relaxation (zero 1/(1-t) explosion!) */
    float srrf_sigma = (P == 32) ? AMA10_SRRF_SIGMA_AUD : ((P == 64) ? 0.03f : AMA10_SRRF_SIGMA);
    for (int i = 0; i < P; ++i) r[i] = srrf_sigma * ama10_rng_normal(rng);

    float dt = 1.0f / (float)steps;
    for (int s = 0; s < steps; ++s) {
        float t0 = (float)s * dt;
        float t1 = (float)(s + 1) * dt;
        flow_head_predict_r1(head, r, t0, cond, r1a);
        for (int i = 0; i < P; ++i) rp[i] = r[i] + dt * (r1a[i] - r[i]);
        if (s < steps - 1) {
            flow_head_predict_r1(head, rp, t1, cond, r1b);
            for (int i = 0; i < P; ++i) {
                r[i] += 0.5f * dt * ((r1a[i] - r[i]) + (r1b[i] - rp[i]));
            }
        } else {
            memcpy(r, r1a, (size_t)P * sizeof(float));
        }
    }

    for (int i = 0; i < P; ++i) out_sample[i] = mu[i] + r[i];
    free(mu);
    free(skip);
    free(r);
    free(r1a);
    free(r1b);
    free(rp);
}

/* ---------------- AMA10Model Lifecycle ---------------- */

void ama10_model_init(AMA10Model *m, const AMA10Config *cfg) {
    memset(m, 0, sizeof(*m));
    m->cfg = *cfg;
    ama10_param_list_init(&m->params);
    ama10_rng_seed(&m->rng, cfg->seed);

    int D   = cfg->d_model;
    int V   = cfg->vocab_size;
    int Pv  = cfg->vision_patch_dim;
    int Pa  = cfg->audio_frame_dim;
    int P3d = cfg->geo3d_patch_dim > 0 ? cfg->geo3d_patch_dim : 48;
    m->cfg.geo3d_patch_dim = P3d;
    float std_d = 1.0f / sqrtf((float)D);

    m->embed_byte = ama10_param_register(&m->params, V, D,  0, "omni.embed_byte", &m->rng, 0.05f, 0);
    if (cfg->ngram2_buckets > 0) {
        m->embed_ng2  = ama10_param_register(&m->params, cfg->ngram2_buckets, D, 0, "omni.embed_ng2", &m->rng, 0.02f, 0);
        m->dembed_ng2 = find_grad(&m->params, m->embed_ng2);
    }
    if (cfg->ngram3_buckets > 0) {
        m->embed_ng3  = ama10_param_register(&m->params, cfg->ngram3_buckets, D, 0, "omni.embed_ng3", &m->rng, 0.02f, 0);
        m->dembed_ng3 = find_grad(&m->params, m->embed_ng3);
    }
    m->embed_mod  = ama10_param_register(&m->params, AMA10_NUM_MODS, D, 0, "omni.embed_mod",  &m->rng, 0.02f, 0);
    m->embed_role = ama10_param_register(&m->params, 4, D,  0, "omni.embed_role", &m->rng, 0.02f, 0);
    m->w_vis_in   = ama10_param_register(&m->params, D, Pv, 1, "omni.w_vis_in",   &m->rng, 1.0f / sqrtf((float)Pv), 0);
    m->b_vis_in   = ama10_param_register(&m->params, D, 1,  0, "omni.b_vis_in",   &m->rng, 0.0f, 0);
    m->w_aud_in   = ama10_param_register(&m->params, D, Pa, 1, "omni.w_aud_in",   &m->rng, 1.0f / sqrtf((float)Pa), 0);
    m->b_aud_in   = ama10_param_register(&m->params, D, 1,  0, "omni.b_aud_in",   &m->rng, 0.0f, 0);
    m->w_3d_in    = ama10_param_register(&m->params, D, P3d, 1, "omni.w_3d_in",   &m->rng, 1.0f / sqrtf((float)P3d), 0);
    m->b_3d_in    = ama10_param_register(&m->params, D, 1,   0, "omni.b_3d_in",   &m->rng, 0.0f, 0);

    m->dembed_byte = find_grad(&m->params, m->embed_byte);
    m->dembed_mod  = find_grad(&m->params, m->embed_mod);
    m->dembed_role = find_grad(&m->params, m->embed_role);
    m->dw_vis_in   = find_grad(&m->params, m->w_vis_in);
    m->db_vis_in   = find_grad(&m->params, m->b_vis_in);
    m->dw_aud_in   = find_grad(&m->params, m->w_aud_in);
    m->db_aud_in   = find_grad(&m->params, m->b_aud_in);
    m->dw_3d_in    = find_grad(&m->params, m->w_3d_in);
    m->db_3d_in    = find_grad(&m->params, m->b_3d_in);

    /* Hierarchical Byte-Concept-Byte U-Net:
       K_e-Layer Byte Encoder (1L=GDN, 2L=GDN+FlashAttn-2 Byte-GQA+RoPE!) -> PS-DC+CSC
       -> Deep 1:1 GDN:GQA Core (M) -> K_d-Layer Byte Decoder (1L=GDN, 2L=GDN+FlashGQA+RoPE!) */
    AMA10Config bcfg_enc = *cfg;
    bcfg_enc.n_core_layers   = (cfg->n_byte_enc_layers >= 1) ? cfg->n_byte_enc_layers : 1;
    bcfg_enc.recurrent_steps = 1;
    bcfg_enc.use_psdc        = 0;
    bcfg_enc.n_experts       = 0; /* Keep byte U-Net lean & dense; Concept-MoE lives in Core! */
    bcfg_enc.moe_top_k       = 0;
    bcfg_enc.moe_d_ff        = 0;
    m->cfg.n_byte_enc_layers = bcfg_enc.n_core_layers;

    AMA10Config bcfg_dec = bcfg_enc;
    bcfg_dec.n_core_layers = (cfg->n_byte_dec_layers >= 1) ? cfg->n_byte_dec_layers : 1;
    m->cfg.n_byte_dec_layers = bcfg_dec.n_core_layers;

    ama10_core_init(&m->byte_enc, &bcfg_enc, &m->params, &m->rng);
    ama10_chunker_init(&m->chunker, cfg, &m->params, &m->rng);
    ama10_core_init(&m->core, cfg, &m->params, &m->rng);
    ama10_core_init(&m->byte_dec, &bcfg_dec, &m->params, &m->rng);

    m->w_lm    = ama10_param_register(&m->params, V, D, 1, "omni.w_lm",   &m->rng, std_d, 0);
    m->w_mtp2  = ama10_param_register(&m->params, V, D, 1, "omni.w_mtp2", &m->rng, std_d, 0);
    m->w_mtp3  = ama10_param_register(&m->params, V, D, 1, "omni.w_mtp3", &m->rng, std_d, 0);
    m->w_jepa  = ama10_param_register(&m->params, D, D, 1, "omni.w_jepa", &m->rng, std_d, 0);
    m->dw_lm   = find_grad(&m->params, m->w_lm);
    m->dw_mtp2 = find_grad(&m->params, m->w_mtp2);
    m->dw_mtp3 = find_grad(&m->params, m->w_mtp3);
    m->dw_jepa = find_grad(&m->params, m->w_jepa);
    if (cfg->use_inject_jepa) {
        m->w_jepa_inj  = ama10_param_register(&m->params, D, D, 1, "omni.w_jepa_inj", &m->rng, 0.02f, 0);
        m->alpha_jepa  = ama10_param_register(&m->params, 1, 1, 0, "omni.alpha_jepa", &m->rng, 0.0f,  0);
        m->alpha_jepa[0] = 0.0f; /* Exact 0.00e+00 step-0 function preservation! */
        m->dw_jepa_inj = find_grad(&m->params, m->w_jepa_inj);
        m->dalpha_jepa = find_grad(&m->params, m->alpha_jepa);
    }

    flow_head_init(&m->vis_flow, Pv, D, cfg->flow_hidden_dim,
                   cfg->use_qat_ternary, cfg->use_hadamard_quest,
                   "omni.vis_flow", &m->params, &m->rng);
    flow_head_init(&m->aud_flow, Pa, D, cfg->flow_hidden_dim,
                   cfg->use_qat_ternary, cfg->use_hadamard_quest,
                   "omni.aud_flow", &m->params, &m->rng);
    flow_head_init(&m->geo3d_flow, P3d, D, cfg->flow_hidden_dim,
                   cfg->use_qat_ternary, cfg->use_hadamard_quest,
                   "omni.geo3d_flow", &m->params, &m->rng);

    if (cfg->use_transfusion) {
        int tf_d  = D >= 256 ? 256 : D;
        int tf_h  = tf_d >= 64 ? 4 : 2;
        int tf_ff = tf_d * 2;
        int tf_l  = D >= 256 ? 3 : 2;
        int vgw   = (Pv >= 192) ? 16 : 4;
        ama10_transfusion_init(&m->vis_tf,   Pv,  D, tf_d, tf_h, tf_ff, tf_l, vgw, "tf.vis", &m->params, &m->rng);
        ama10_transfusion_init(&m->aud_tf,   Pa,  D, tf_d, tf_h, tf_ff, tf_l, 0,   "tf.aud", &m->params, &m->rng);
        ama10_transfusion_init(&m->geo3d_tf, P3d, D, tf_d, tf_h, tf_ff, tf_l, 0,   "tf.3d",  &m->params, &m->rng);
    }

    /* Allocate caches sized tightly to active recurrent depth (keeps Medium/Val50M memory lean) */
    int max_R = cfg->recurrent_steps > 4 ? cfg->recurrent_steps : 4;
    ama10_core_cache_alloc(&m->byte_enc_cache, &m->byte_enc, cfg->max_seq_len, 1);
    ama10_chunk_cache_alloc(&m->chunk_cache, cfg->max_seq_len, D);
    ama10_core_cache_alloc(&m->core_cache, &m->core, cfg->max_seq_len, max_R);
    ama10_core_cache_alloc(&m->byte_dec_cache, &m->byte_dec, cfg->max_seq_len, 1);

    m->x_in_buf   = ama10_alloc_f32((size_t)cfg->max_seq_len * (size_t)D);
    m->x_benc_buf = ama10_alloc_f32((size_t)cfg->max_seq_len * (size_t)D);
    m->z_core_out = ama10_alloc_f32((size_t)cfg->max_seq_len * (size_t)D);
    m->u_dec_buf  = ama10_alloc_f32((size_t)cfg->max_seq_len * (size_t)D);
    m->o_out_buf  = ama10_alloc_f32((size_t)cfg->max_seq_len * (size_t)D);
    m->logits_buf = ama10_alloc_f32((size_t)cfg->max_seq_len * (size_t)V);
}

void ama10_model_set_qat_mode(AMA10Model *m, int use_qat, int use_hadamard) {
    m->cfg.use_qat_ternary = use_qat;
    m->cfg.use_hadamard_quest = use_hadamard;
    m->chunker.use_qat = use_qat;
    m->chunker.use_hadamard = use_hadamard;
    m->vis_flow.use_qat = use_qat;
    m->vis_flow.use_hadamard = use_hadamard;
    m->aud_flow.use_qat = use_qat;
    m->aud_flow.use_hadamard = use_hadamard;
    m->geo3d_flow.use_qat = use_qat;
    m->geo3d_flow.use_hadamard = use_hadamard;
    for (int l = 0; l < m->byte_enc.n_layers; ++l) {
        m->byte_enc.layers[l].use_qat = use_qat;
        m->byte_enc.layers[l].use_hadamard = use_hadamard;
    }
    for (int l = 0; l < m->core.n_layers; ++l) {
        m->core.layers[l].use_qat = use_qat;
        m->core.layers[l].use_hadamard = use_hadamard;
    }
    for (int l = 0; l < m->byte_dec.n_layers; ++l) {
        m->byte_dec.layers[l].use_qat = use_qat;
        m->byte_dec.layers[l].use_hadamard = use_hadamard;
    }
}

/* Rebind a worker clone's data pointers to master (read-only shared) while keeping private grads/caches */
static float *rebind_data(const AMA10ParamList *master_p, const AMA10ParamList *worker_p, const float *worker_data) {
    for (size_t i = 0; i < worker_p->count; ++i) {
        if (worker_p->items[i].data == worker_data) return master_p->items[i].data;
    }
    return (float *)worker_data;
}

static void rebind_core_weights(AMA10Core *wc, const AMA10ParamList *mp, const AMA10ParamList *wp) {
    wc->g_prelude = rebind_data(mp, wp, wc->g_prelude);
    wc->g_inj     = rebind_data(mp, wp, wc->g_inj);
    wc->gamma_inj = rebind_data(mp, wp, wc->gamma_inj);
    if (wc->use_psdc && wc->eta_fb) {
        wc->eta_fb = rebind_data(mp, wp, wc->eta_fb);
    }
    wc->g_coda    = rebind_data(mp, wp, wc->g_coda);
    for (int l = 0; l < wc->n_layers; ++l) {
        AMA10Layer *ly = &wc->layers[l];
        ly->g_norm1 = rebind_data(mp, wp, ly->g_norm1);
        ly->wq      = rebind_data(mp, wp, ly->wq);
        ly->wk      = rebind_data(mp, wp, ly->wk);
        ly->wv      = rebind_data(mp, wp, ly->wv);
        ly->wo      = rebind_data(mp, wp, ly->wo);
        if (ly->type == AMA10_LAYER_GDN) {
            ly->wa = rebind_data(mp, wp, ly->wa);
            ly->ba = rebind_data(mp, wp, ly->ba);
            ly->wb = rebind_data(mp, wp, ly->wb);
            ly->bb = rebind_data(mp, wp, ly->bb);
        } else {
            ly->gq_norm = rebind_data(mp, wp, ly->gq_norm);
            ly->gk_norm = rebind_data(mp, wp, ly->gk_norm);
        }
        ly->g_norm2 = rebind_data(mp, wp, ly->g_norm2);
        ly->w_gate  = rebind_data(mp, wp, ly->w_gate);
        ly->w_up    = rebind_data(mp, wp, ly->w_up);
        ly->w_down  = rebind_data(mp, wp, ly->w_down);
        if (ly->n_experts > 0) {
            ly->w_router = rebind_data(mp, wp, ly->w_router);
            for (int e = 0; e < ly->n_experts; ++e) {
                ly->w_egate[e] = rebind_data(mp, wp, ly->w_egate[e]);
                ly->w_eup[e]   = rebind_data(mp, wp, ly->w_eup[e]);
                ly->w_edown[e] = rebind_data(mp, wp, ly->w_edown[e]);
            }
        }
    }
}

static int is_batched_worker_param(const char *name) {
    if (!name) return 1;
    if (strncmp(name, "core.", 5) == 0 || strncmp(name, "layer.", 6) == 0) return 0;
    if (strcmp(name, "omni.w_lm") == 0 || strcmp(name, "omni.w_mtp2") == 0 || strcmp(name, "omni.w_mtp3") == 0) return 0;
    if (strcmp(name, "omni.w_jepa_inj") == 0 || strcmp(name, "omni.alpha_jepa") == 0) return 0;
    if (strncmp(name, "tf.", 3) == 0) return 0;
    return 1;
}

void ama10_worker_init(AMA10Model *worker, const AMA10Model *master) {
    ama10_model_init(worker, &master->cfg);
    /* Rebind every weight pointer to master's live weights (zero weight copy, shared read-only) */
    worker->embed_byte = rebind_data(&master->params, &worker->params, worker->embed_byte);
    if (worker->embed_ng2) worker->embed_ng2 = rebind_data(&master->params, &worker->params, worker->embed_ng2);
    if (worker->embed_ng3) worker->embed_ng3 = rebind_data(&master->params, &worker->params, worker->embed_ng3);
    worker->embed_mod  = rebind_data(&master->params, &worker->params, worker->embed_mod);
    worker->embed_role = rebind_data(&master->params, &worker->params, worker->embed_role);
    worker->w_vis_in   = rebind_data(&master->params, &worker->params, worker->w_vis_in);
    worker->b_vis_in   = rebind_data(&master->params, &worker->params, worker->b_vis_in);
    worker->w_aud_in   = rebind_data(&master->params, &worker->params, worker->w_aud_in);
    worker->b_aud_in   = rebind_data(&master->params, &worker->params, worker->b_aud_in);
    worker->w_3d_in    = rebind_data(&master->params, &worker->params, worker->w_3d_in);
    worker->b_3d_in    = rebind_data(&master->params, &worker->params, worker->b_3d_in);
    worker->w_lm       = rebind_data(&master->params, &worker->params, worker->w_lm);
    worker->w_mtp2     = rebind_data(&master->params, &worker->params, worker->w_mtp2);
    worker->w_mtp3     = rebind_data(&master->params, &worker->params, worker->w_mtp3);
    worker->w_jepa     = rebind_data(&master->params, &worker->params, worker->w_jepa);
    if (worker->w_jepa_inj) worker->w_jepa_inj = rebind_data(&master->params, &worker->params, worker->w_jepa_inj);
    if (worker->alpha_jepa) worker->alpha_jepa = rebind_data(&master->params, &worker->params, worker->alpha_jepa);

    worker->chunker.w_lconv = rebind_data(&master->params, &worker->params, worker->chunker.w_lconv);
    worker->chunker.b_lconv = rebind_data(&master->params, &worker->params, worker->chunker.b_lconv);
    worker->chunker.w_q     = rebind_data(&master->params, &worker->params, worker->chunker.w_q);
    worker->chunker.w_k     = rebind_data(&master->params, &worker->params, worker->chunker.w_k);
    worker->chunker.w_dec   = rebind_data(&master->params, &worker->params, worker->chunker.w_dec);
    worker->chunker.g_fuse  = rebind_data(&master->params, &worker->params, worker->chunker.g_fuse);
    if (worker->chunker.use_psdc) {
        worker->chunker.w_pred   = rebind_data(&master->params, &worker->params, worker->chunker.w_pred);
        worker->chunker.b_pred   = rebind_data(&master->params, &worker->params, worker->chunker.b_pred);
        worker->chunker.gamma_s  = rebind_data(&master->params, &worker->params, worker->chunker.gamma_s);
        worker->chunker.gamma_c  = rebind_data(&master->params, &worker->params, worker->chunker.gamma_c);
        worker->chunker.beta_mod = rebind_data(&master->params, &worker->params, worker->chunker.beta_mod);
        worker->chunker.w_sgate    = rebind_data(&master->params, &worker->params, worker->chunker.w_sgate);
        worker->chunker.b_sgate    = rebind_data(&master->params, &worker->params, worker->chunker.b_sgate);
        worker->chunker.alpha_pool = rebind_data(&master->params, &worker->params, worker->chunker.alpha_pool);
    }

    rebind_core_weights(&worker->byte_enc, &master->params, &worker->params);
    rebind_core_weights(&worker->core,     &master->params, &worker->params);
    rebind_core_weights(&worker->byte_dec, &master->params, &worker->params);

    worker->vis_flow.w_mu   = rebind_data(&master->params, &worker->params, worker->vis_flow.w_mu);
    worker->vis_flow.w_skip  = rebind_data(&master->params, &worker->params, worker->vis_flow.w_skip);
    worker->vis_flow.w_skip2 = rebind_data(&master->params, &worker->params, worker->vis_flow.w_skip2);
    worker->vis_flow.b_mu    = rebind_data(&master->params, &worker->params, worker->vis_flow.b_mu);
    worker->vis_flow.w1      = rebind_data(&master->params, &worker->params, worker->vis_flow.w1);
    worker->vis_flow.b1      = rebind_data(&master->params, &worker->params, worker->vis_flow.b1);
    worker->vis_flow.w2      = rebind_data(&master->params, &worker->params, worker->vis_flow.w2);
    worker->vis_flow.b2      = rebind_data(&master->params, &worker->params, worker->vis_flow.b2);

    worker->aud_flow.w_mu    = rebind_data(&master->params, &worker->params, worker->aud_flow.w_mu);
    worker->aud_flow.w_skip  = rebind_data(&master->params, &worker->params, worker->aud_flow.w_skip);
    worker->aud_flow.w_skip2 = rebind_data(&master->params, &worker->params, worker->aud_flow.w_skip2);
    worker->aud_flow.b_mu    = rebind_data(&master->params, &worker->params, worker->aud_flow.b_mu);
    worker->aud_flow.w1      = rebind_data(&master->params, &worker->params, worker->aud_flow.w1);
    worker->aud_flow.b1      = rebind_data(&master->params, &worker->params, worker->aud_flow.b1);
    worker->aud_flow.w2      = rebind_data(&master->params, &worker->params, worker->aud_flow.w2);
    worker->aud_flow.b2      = rebind_data(&master->params, &worker->params, worker->aud_flow.b2);

    worker->geo3d_flow.w_mu    = rebind_data(&master->params, &worker->params, worker->geo3d_flow.w_mu);
    worker->geo3d_flow.w_skip  = rebind_data(&master->params, &worker->params, worker->geo3d_flow.w_skip);
    worker->geo3d_flow.w_skip2 = rebind_data(&master->params, &worker->params, worker->geo3d_flow.w_skip2);
    worker->geo3d_flow.b_mu   = rebind_data(&master->params, &worker->params, worker->geo3d_flow.b_mu);
    worker->geo3d_flow.w1     = rebind_data(&master->params, &worker->params, worker->geo3d_flow.w1);
    worker->geo3d_flow.b1     = rebind_data(&master->params, &worker->params, worker->geo3d_flow.b1);
    worker->geo3d_flow.w2     = rebind_data(&master->params, &worker->params, worker->geo3d_flow.w2);
    worker->geo3d_flow.b2     = rebind_data(&master->params, &worker->params, worker->geo3d_flow.b2);

    if (master->cfg.use_transfusion) {
        ama10_transfusion_bind_worker(&worker->vis_tf,   &master->vis_tf,   &master->params, &worker->params);
        ama10_transfusion_bind_worker(&worker->aud_tf,   &master->aud_tf,   &master->params, &worker->params);
        ama10_transfusion_bind_worker(&worker->geo3d_tf, &master->geo3d_tf, &master->params, &worker->params);
    }

    /* All weight pointers now alias master read-only: free dead duplicate weight buffers */
    for (size_t i = 0; i < worker->params.count; ++i) {
        free(worker->params.items[i].data);
        worker->params.items[i].data = NULL;
    }
}

void ama10_worker_trim_batched_gpu(AMA10Model *worker) {
    ama10_core_cache_free(&worker->byte_enc_cache);
    ama10_core_cache_free(&worker->core_cache);
    ama10_core_cache_free(&worker->byte_dec_cache);
    ama10_chunk_cache_free(&worker->chunk_cache);
    free(worker->x_in_buf);   worker->x_in_buf   = NULL;
    free(worker->x_benc_buf); worker->x_benc_buf = NULL;
    free(worker->z_core_out); worker->z_core_out = NULL;
    free(worker->u_dec_buf);  worker->u_dec_buf  = NULL;
    free(worker->o_out_buf);  worker->o_out_buf  = NULL;
    free(worker->logits_buf); worker->logits_buf = NULL;
    for (size_t i = 0; i < worker->params.count; ++i) {
        if (!is_batched_worker_param(worker->params.items[i].name)) {
            free(worker->params.items[i].grad);
            worker->params.items[i].grad = NULL;
        }
    }
}

void ama10_worker_free(AMA10Model *worker) {
    ama10_model_free(worker);
}

void ama10_worker_reduce_grads(AMA10Model *master, AMA10Model *workers, int n_workers, float scale) {
    int n_params = (int)master->params.count;
    int i;
#ifdef AMA10_USE_OPENMP
    #pragma omp parallel for schedule(dynamic) if(master->params.total_numel > 65536)
#endif
    for (i = 0; i < n_params; ++i) {
        float *dst = master->params.items[i].grad;
        size_t n = master->params.items[i].numel;
        ama10_zero_f32(dst, n);
        for (int w = 0; w < n_workers; ++w) {
            const float *src = workers[w].params.items[i].grad;
            for (size_t j = 0; j < n; ++j) dst[j] += src[j];
        }
        for (size_t j = 0; j < n; ++j) dst[j] *= scale;
    }
}

void ama10_model_free(AMA10Model *m) {
    ama10_core_cache_free(&m->byte_enc_cache);
    ama10_chunk_cache_free(&m->chunk_cache);
    ama10_core_cache_free(&m->core_cache);
    ama10_core_cache_free(&m->byte_dec_cache);
    ama10_core_free(&m->byte_enc);
    ama10_core_free(&m->core);
    ama10_core_free(&m->byte_dec);
    ama10_param_list_free(&m->params);
    free(m->x_in_buf);
    free(m->x_benc_buf);
    free(m->z_core_out);
    free(m->u_dec_buf);
    free(m->o_out_buf);
    free(m->logits_buf);
    memset(m, 0, sizeof(*m));
}

static void copy_layer_weights(AMA10Layer *dst, const AMA10Layer *src) {
    int D = dst->D, H = dst->n_heads, hd = dst->head_dim;
    int src_ff = src->d_ff, dst_ff = dst->d_ff;
    int kv_dim = (dst->type == AMA10_LAYER_GQA) ? (dst->n_kv_heads * hd) : D;
    memcpy(dst->g_norm1, src->g_norm1, (size_t)D * sizeof(float));
    memcpy(dst->wq,      src->wq,      (size_t)D * (size_t)D * sizeof(float));
    memcpy(dst->wk,      src->wk,      (size_t)kv_dim * (size_t)D * sizeof(float));
    memcpy(dst->wv,      src->wv,      (size_t)kv_dim * (size_t)D * sizeof(float));
    memcpy(dst->wo,      src->wo,      (size_t)D * (size_t)D * sizeof(float));
    if (dst->type == AMA10_LAYER_GDN) {
        memcpy(dst->wa, src->wa, (size_t)H * (size_t)D * sizeof(float));
        memcpy(dst->ba, src->ba, (size_t)H * sizeof(float));
        memcpy(dst->wb, src->wb, (size_t)H * (size_t)D * sizeof(float));
        memcpy(dst->bb, src->bb, (size_t)H * sizeof(float));
    } else {
        memcpy(dst->gq_norm, src->gq_norm, (size_t)hd * sizeof(float));
        memcpy(dst->gk_norm, src->gk_norm, (size_t)hd * sizeof(float));
    }
    memcpy(dst->g_norm2, src->g_norm2, (size_t)D * sizeof(float));
    /* Function-Preserving SwiGLU Width Upcycling (dst_ff >= src_ff):
       Copies [0..src_ff-1] bit-exact, retains fresh random w_gate/w_up rows [src_ff..dst_ff-1],
       and zeros new w_down columns [src_ff..dst_ff-1] -> exact 0.00e+00 step-0 diff & live step-1 grads! */
    int copy_ff = (src_ff < dst_ff) ? src_ff : dst_ff;
    memcpy(dst->w_gate, src->w_gate, (size_t)copy_ff * (size_t)D * sizeof(float));
    memcpy(dst->w_up,   src->w_up,   (size_t)copy_ff * (size_t)D * sizeof(float));
    if (src_ff == dst_ff) {
        memcpy(dst->w_down, src->w_down, (size_t)D * (size_t)dst_ff * sizeof(float));
    } else {
        for (int r = 0; r < D; ++r) {
            float *dr = dst->w_down + (size_t)r * (size_t)dst_ff;
            const float *sr = src->w_down + (size_t)r * (size_t)src_ff;
            memcpy(dr, sr, (size_t)copy_ff * sizeof(float));
            if (dst_ff > copy_ff) {
                memset(dr + copy_ff, 0, (size_t)(dst_ff - copy_ff) * sizeof(float));
            }
        }
    }
    /* Shared + Top-K Concept-MoE copy or bit-exact Sparse Upcycling (zero-init w_edown!) */
    if (dst->n_experts > 0) {
        if (src->n_experts == dst->n_experts && src->moe_d_ff == dst->moe_d_ff) {
            memcpy(dst->w_router, src->w_router, (size_t)dst->n_experts * (size_t)D * sizeof(float));
            for (int e = 0; e < dst->n_experts; ++e) {
                memcpy(dst->w_egate[e], src->w_egate[e], (size_t)dst->moe_d_ff * (size_t)D * sizeof(float));
                memcpy(dst->w_eup[e],   src->w_eup[e],   (size_t)dst->moe_d_ff * (size_t)D * sizeof(float));
                memcpy(dst->w_edown[e], src->w_edown[e], (size_t)D * (size_t)dst->moe_d_ff * sizeof(float));
            }
        } else {
            /* Function-Preserving Sparse Upcycling: zero w_edown -> step-0 output is BIT-EXACT 0.00e+00! */
            for (int e = 0; e < dst->n_experts; ++e) {
                ama10_zero_f32(dst->w_edown[e], (size_t)D * (size_t)dst->moe_d_ff);
            }
        }
    }
}

static void zero_layer_residual_outs(AMA10Layer *ly) {
    /* Exact Identity Initialization: post_mix = x + 0 = x, out = post_mix + 0 = x! */
    ama10_zero_f32(ly->wo,     (size_t)ly->D * (size_t)ly->D);
    ama10_zero_f32(ly->w_down, (size_t)ly->D * (size_t)ly->d_ff);
    for (int e = 0; e < ly->n_experts; ++e) {
        ama10_zero_f32(ly->w_edown[e], (size_t)ly->D * (size_t)ly->moe_d_ff);
    }
}

static void copy_core_norms(AMA10Core *dst, const AMA10Core *src) {
    memcpy(dst->g_prelude, src->g_prelude, (size_t)dst->D * sizeof(float));
    memcpy(dst->g_inj,     src->g_inj,     (size_t)dst->D * sizeof(float));
    dst->gamma_inj[0] = src->gamma_inj[0];
    if (dst->use_psdc && dst->eta_fb && src->use_psdc && src->eta_fb) {
        dst->eta_fb[0] = src->eta_fb[0];
    }
    memcpy(dst->g_coda, src->g_coda, (size_t)dst->D * sizeof(float));
}

static void copy_flow_head(AMA10FlowHead *dst, const AMA10FlowHead *src) {
    int P = dst->in_dim, D = dst->cond_dim, H = dst->hidden_dim;
    memcpy(dst->w_mu,    src->w_mu,    (size_t)P * (size_t)D * sizeof(float));
    memcpy(dst->w_skip,  src->w_skip,  (size_t)P * (size_t)P * sizeof(float));
    memcpy(dst->w_skip2, src->w_skip2, (size_t)P * (size_t)P * sizeof(float));
    memcpy(dst->b_mu,    src->b_mu,    (size_t)P * sizeof(float));
    memcpy(dst->w1,      src->w1,      (size_t)H * (size_t)(P + D) * sizeof(float));
    memcpy(dst->b1,      src->b1,      (size_t)H * sizeof(float));
    memcpy(dst->w2,      src->w2,      (size_t)P * (size_t)H * sizeof(float));
    memcpy(dst->b2,      src->b2,      (size_t)P * sizeof(float));
}

int ama10_model_upcycle_moe(AMA10Model *dst, const AMA10Model *src,
                            int new_core_layers, int new_byte_enc_layers,
                            int new_byte_dec_layers, int new_d_ff,
                            int n_experts, int moe_top_k, int moe_d_ff) {
    if (new_core_layers < src->cfg.n_core_layers) return -1;
    int old_benc = (src->cfg.n_byte_enc_layers >= 1) ? src->cfg.n_byte_enc_layers : 1;
    int old_bdec = (src->cfg.n_byte_dec_layers >= 1) ? src->cfg.n_byte_dec_layers : 1;
    if (new_byte_enc_layers < old_benc) new_byte_enc_layers = old_benc;
    if (new_byte_dec_layers < old_bdec) new_byte_dec_layers = old_bdec;
    if (new_d_ff < src->cfg.d_ff) new_d_ff = src->cfg.d_ff;

    AMA10Config cfg = src->cfg;
    cfg.n_core_layers     = new_core_layers;
    cfg.n_byte_enc_layers = new_byte_enc_layers;
    cfg.n_byte_dec_layers = new_byte_dec_layers;
    cfg.d_ff              = new_d_ff;
    if (n_experts > 0) {
        cfg.n_experts = n_experts;
        cfg.moe_top_k = moe_top_k > 0 ? moe_top_k : 2;
        cfg.moe_d_ff  = moe_d_ff  > 0 ? moe_d_ff  : 512;
    }
    cfg.seed              = src->cfg.seed ^ 0xA1A10ULL;
    ama10_model_init(dst, &cfg);

    int D = cfg.d_model, V = cfg.vocab_size;
    int Pv = cfg.vision_patch_dim, Pa = cfg.audio_frame_dim, P3d = cfg.geo3d_patch_dim;

    /* 1. Copy all embeddings, modality projections, chunker, and output/flow heads bit-exact */
    memcpy(dst->embed_byte, src->embed_byte, (size_t)V * (size_t)D * sizeof(float));
    if (dst->embed_ng2 && src->embed_ng2) {
        memcpy(dst->embed_ng2, src->embed_ng2, (size_t)cfg.ngram2_buckets * (size_t)D * sizeof(float));
    }
    if (dst->embed_ng3 && src->embed_ng3) {
        memcpy(dst->embed_ng3, src->embed_ng3, (size_t)cfg.ngram3_buckets * (size_t)D * sizeof(float));
    }
    memcpy(dst->embed_mod,  src->embed_mod,  (size_t)AMA10_NUM_MODS * (size_t)D * sizeof(float));
    memcpy(dst->embed_role, src->embed_role, (size_t)4 * (size_t)D * sizeof(float));
    memcpy(dst->w_vis_in,   src->w_vis_in,   (size_t)D * (size_t)Pv * sizeof(float));
    memcpy(dst->b_vis_in,   src->b_vis_in,   (size_t)D * sizeof(float));
    memcpy(dst->w_aud_in,   src->w_aud_in,   (size_t)D * (size_t)Pa * sizeof(float));
    memcpy(dst->b_aud_in,   src->b_aud_in,   (size_t)D * sizeof(float));
    memcpy(dst->w_3d_in,    src->w_3d_in,    (size_t)D * (size_t)P3d * sizeof(float));
    memcpy(dst->b_3d_in,    src->b_3d_in,    (size_t)D * sizeof(float));

    memcpy(dst->w_lm,   src->w_lm,   (size_t)V * (size_t)D * sizeof(float));
    memcpy(dst->w_mtp2, src->w_mtp2, (size_t)V * (size_t)D * sizeof(float));
    memcpy(dst->w_mtp3, src->w_mtp3, (size_t)V * (size_t)D * sizeof(float));
    memcpy(dst->w_jepa, src->w_jepa, (size_t)D * (size_t)D * sizeof(float));
    if (dst->w_jepa_inj && src->w_jepa_inj) {
        memcpy(dst->w_jepa_inj, src->w_jepa_inj, (size_t)D * (size_t)D * sizeof(float));
        dst->alpha_jepa[0] = src->alpha_jepa[0];
    }
    copy_flow_head(&dst->vis_flow,   &src->vis_flow);
    copy_flow_head(&dst->aud_flow,   &src->aud_flow);
    copy_flow_head(&dst->geo3d_flow, &src->geo3d_flow);

    /* 2. Copy PS-DC+CSC chunker bit-exact */
    memcpy(dst->chunker.w_lconv, src->chunker.w_lconv, (size_t)D * 6 * sizeof(float));
    memcpy(dst->chunker.b_lconv, src->chunker.b_lconv, (size_t)D * sizeof(float));
    memcpy(dst->chunker.w_q,     src->chunker.w_q,     (size_t)D * (size_t)D * sizeof(float));
    memcpy(dst->chunker.w_k,     src->chunker.w_k,     (size_t)D * (size_t)D * sizeof(float));
    memcpy(dst->chunker.w_dec,   src->chunker.w_dec,   (size_t)D * (size_t)D * sizeof(float));
    memcpy(dst->chunker.g_fuse,  src->chunker.g_fuse,  (size_t)D * sizeof(float));
    if (dst->chunker.use_psdc && src->chunker.use_psdc) {
        memcpy(dst->chunker.w_pred,   src->chunker.w_pred,   (size_t)D * 2 * sizeof(float));
        memcpy(dst->chunker.b_pred,   src->chunker.b_pred,   (size_t)D * sizeof(float));
        dst->chunker.gamma_s[0]    = src->chunker.gamma_s[0];
        dst->chunker.gamma_c[0]    = src->chunker.gamma_c[0];
        memcpy(dst->chunker.beta_mod, src->chunker.beta_mod, (size_t)AMA10_NUM_MODS * sizeof(float));
        memcpy(dst->chunker.w_sgate,  src->chunker.w_sgate,  (size_t)D * sizeof(float));
        memcpy(dst->chunker.b_sgate,  src->chunker.b_sgate,  (size_t)D * sizeof(float));
        dst->chunker.alpha_pool[0] = src->chunker.alpha_pool[0];
    }

    /* 3. Copy & optionally expand byte_enc (e.g. 1L Byte-GDN -> 2L Byte-GDN + FlashGQA+RoPE!) */
    copy_core_norms(&dst->byte_enc, &src->byte_enc);
    for (int l = 0; l < src->byte_enc.n_layers; ++l) {
        copy_layer_weights(&dst->byte_enc.layers[l], &src->byte_enc.layers[l]);
    }
    for (int l = src->byte_enc.n_layers; l < dst->byte_enc.n_layers; ++l) {
        zero_layer_residual_outs(&dst->byte_enc.layers[l]);
    }

    /* 4. Interleaved Pair Identity Upcycling for Concept Core (preserves exact 1:1 GDN:GQA parity!) */
    copy_core_norms(&dst->core, &src->core);
    int old_L = src->core.n_layers;
    if (new_core_layers == 2 * old_L && (old_L % 2) == 0) {
        for (int p = 0; p < old_L / 2; ++p) {
            copy_layer_weights(&dst->core.layers[4 * p + 0], &src->core.layers[2 * p + 0]);
            copy_layer_weights(&dst->core.layers[4 * p + 1], &src->core.layers[2 * p + 1]);
            zero_layer_residual_outs(&dst->core.layers[4 * p + 2]);
            zero_layer_residual_outs(&dst->core.layers[4 * p + 3]);
        }
    } else {
        for (int l = 0; l < old_L; ++l) {
            copy_layer_weights(&dst->core.layers[l], &src->core.layers[l]);
        }
        for (int l = old_L; l < new_core_layers; ++l) {
            zero_layer_residual_outs(&dst->core.layers[l]);
        }
    }

    /* 5. Byte-Decoder Expansion (e.g., 1L Byte-GDN -> 2L Byte-GDN + Byte-FlashGQA+RoPE!) */
    copy_core_norms(&dst->byte_dec, &src->byte_dec);
    for (int l = 0; l < src->byte_dec.n_layers; ++l) {
        copy_layer_weights(&dst->byte_dec.layers[l], &src->byte_dec.layers[l]);
    }
    for (int l = src->byte_dec.n_layers; l < dst->byte_dec.n_layers; ++l) {
        zero_layer_residual_outs(&dst->byte_dec.layers[l]);
    }
    return 0;
}

int ama10_model_upcycle_from_ex(AMA10Model *dst, const AMA10Model *src,
                                int new_core_layers, int new_byte_enc_layers,
                                int new_byte_dec_layers, int new_d_ff) {
    return ama10_model_upcycle_moe(dst, src, new_core_layers, new_byte_enc_layers,
                                   new_byte_dec_layers, new_d_ff,
                                   src->cfg.n_experts, src->cfg.moe_top_k, src->cfg.moe_d_ff);
}

int ama10_model_upcycle_from(AMA10Model *dst, const AMA10Model *src,
                             int new_core_layers, int new_byte_dec_layers) {
    int old_benc = (src->cfg.n_byte_enc_layers >= 1) ? src->cfg.n_byte_enc_layers : 1;
    return ama10_model_upcycle_from_ex(dst, src, new_core_layers, old_benc,
                                       new_byte_dec_layers, src->cfg.d_ff);
}

int ama10_model_upcycle_hq(AMA10Model *dst, const AMA10Model *src,
                           int new_vis_dim, int new_aud_dim, int enable_inject_jepa) {
    AMA10Config cfg = src->cfg;
    if (new_vis_dim > 0) cfg.vision_patch_dim = new_vis_dim;
    if (new_aud_dim > 0) cfg.audio_frame_dim  = new_aud_dim;
    if (enable_inject_jepa) cfg.use_inject_jepa = 1;
    cfg.seed = src->cfg.seed ^ 0x20261229ULL;
    ama10_model_init(dst, &cfg);

    int D = cfg.d_model, V = cfg.vocab_size, P3d = cfg.geo3d_patch_dim;
    memcpy(dst->embed_byte, src->embed_byte, (size_t)V * (size_t)D * sizeof(float));
    if (dst->embed_ng2 && src->embed_ng2) {
        memcpy(dst->embed_ng2, src->embed_ng2, (size_t)cfg.ngram2_buckets * (size_t)D * sizeof(float));
    }
    if (dst->embed_ng3 && src->embed_ng3) {
        memcpy(dst->embed_ng3, src->embed_ng3, (size_t)cfg.ngram3_buckets * (size_t)D * sizeof(float));
    }
    memcpy(dst->embed_mod,  src->embed_mod,  (size_t)AMA10_NUM_MODS * (size_t)D * sizeof(float));
    memcpy(dst->embed_role, src->embed_role, (size_t)4 * (size_t)D * sizeof(float));
    if (cfg.vision_patch_dim == src->cfg.vision_patch_dim) {
        memcpy(dst->w_vis_in, src->w_vis_in, (size_t)D * (size_t)cfg.vision_patch_dim * sizeof(float));
        memcpy(dst->b_vis_in, src->b_vis_in, (size_t)D * sizeof(float));
        copy_flow_head(&dst->vis_flow, &src->vis_flow);
    }
    if (cfg.audio_frame_dim == src->cfg.audio_frame_dim) {
        memcpy(dst->w_aud_in, src->w_aud_in, (size_t)D * (size_t)cfg.audio_frame_dim * sizeof(float));
        memcpy(dst->b_aud_in, src->b_aud_in, (size_t)D * sizeof(float));
        copy_flow_head(&dst->aud_flow, &src->aud_flow);
    }
    memcpy(dst->w_3d_in, src->w_3d_in, (size_t)D * (size_t)P3d * sizeof(float));
    memcpy(dst->b_3d_in, src->b_3d_in, (size_t)D * sizeof(float));
    copy_flow_head(&dst->geo3d_flow, &src->geo3d_flow);

    memcpy(dst->w_lm,   src->w_lm,   (size_t)V * (size_t)D * sizeof(float));
    memcpy(dst->w_mtp2, src->w_mtp2, (size_t)V * (size_t)D * sizeof(float));
    memcpy(dst->w_mtp3, src->w_mtp3, (size_t)V * (size_t)D * sizeof(float));
    memcpy(dst->w_jepa, src->w_jepa, (size_t)D * (size_t)D * sizeof(float));
    if (dst->w_jepa_inj && src->w_jepa_inj) {
        memcpy(dst->w_jepa_inj, src->w_jepa_inj, (size_t)D * (size_t)D * sizeof(float));
        dst->alpha_jepa[0] = src->alpha_jepa[0];
    }

    memcpy(dst->chunker.w_lconv, src->chunker.w_lconv, (size_t)D * 6 * sizeof(float));
    memcpy(dst->chunker.b_lconv, src->chunker.b_lconv, (size_t)D * sizeof(float));
    memcpy(dst->chunker.w_q,     src->chunker.w_q,     (size_t)D * (size_t)D * sizeof(float));
    memcpy(dst->chunker.w_k,     src->chunker.w_k,     (size_t)D * (size_t)D * sizeof(float));
    memcpy(dst->chunker.w_dec,   src->chunker.w_dec,   (size_t)D * (size_t)D * sizeof(float));
    memcpy(dst->chunker.g_fuse,  src->chunker.g_fuse,  (size_t)D * sizeof(float));
    if (dst->chunker.use_psdc && src->chunker.use_psdc) {
        memcpy(dst->chunker.w_pred,   src->chunker.w_pred,   (size_t)D * 2 * sizeof(float));
        memcpy(dst->chunker.b_pred,   src->chunker.b_pred,   (size_t)D * sizeof(float));
        dst->chunker.gamma_s[0]    = src->chunker.gamma_s[0];
        dst->chunker.gamma_c[0]    = src->chunker.gamma_c[0];
        memcpy(dst->chunker.beta_mod, src->chunker.beta_mod, (size_t)AMA10_NUM_MODS * sizeof(float));
        memcpy(dst->chunker.w_sgate,  src->chunker.w_sgate,  (size_t)D * sizeof(float));
        memcpy(dst->chunker.b_sgate,  src->chunker.b_sgate,  (size_t)D * sizeof(float));
        dst->chunker.alpha_pool[0] = src->chunker.alpha_pool[0];
    }

    copy_core_norms(&dst->byte_enc, &src->byte_enc);
    for (int l = 0; l < src->byte_enc.n_layers; ++l) copy_layer_weights(&dst->byte_enc.layers[l], &src->byte_enc.layers[l]);
    copy_core_norms(&dst->core, &src->core);
    for (int l = 0; l < src->core.n_layers; ++l) copy_layer_weights(&dst->core.layers[l], &src->core.layers[l]);
    copy_core_norms(&dst->byte_dec, &src->byte_dec);
    for (int l = 0; l < src->byte_dec.n_layers; ++l) copy_layer_weights(&dst->byte_dec.layers[l], &src->byte_dec.layers[l]);
    return 0;
}

int ama10_model_upcycle_transfusion(AMA10Model *dst, const AMA10Model *src) {
    AMA10Config cfg = src->cfg;
    cfg.use_transfusion = 1;
    cfg.seed = src->cfg.seed ^ 0x20261230ULL;
    ama10_model_init(dst, &cfg);

    /* Copy every parameter that existed in src bit-exact by matching name & numel! */
    for (size_t i = 0; i < src->params.count; ++i) {
        const AMA10Param *sp = &src->params.items[i];
        if (i < dst->params.count && dst->params.items[i].numel == sp->numel &&
            strcmp(dst->params.items[i].name, sp->name) == 0) {
            memcpy(dst->params.items[i].data, sp->data, sp->numel * sizeof(float));
        } else {
            for (size_t j = 0; j < dst->params.count; ++j) {
                if (dst->params.items[j].numel == sp->numel &&
                    strcmp(dst->params.items[j].name, sp->name) == 0) {
                    memcpy(dst->params.items[j].data, sp->data, sp->numel * sizeof(float));
                    break;
                }
            }
        }
    }
    return 0;
}

void ama10_model_print_summary(const AMA10Model *m) {
    size_t mat2d = 0, other = 0;
    for (size_t i = 0; i < m->params.count; ++i) {
        if (m->params.items[i].is_matrix_2d) mat2d += m->params.items[i].numel;
        else other += m->params.items[i].numel;
    }
    double fp32_mb = (double)m->params.total_numel * 4.0 / (1024.0 * 1024.0);
    double b158_mb = ((double)mat2d * 0.25 + (double)other * 2.0) / (1024.0 * 1024.0);

    printf("============================================================\n");
    printf("  AMA-10 Native Any-to-Any Multilingual Edge Model (Pure C11)\n");
    printf("============================================================\n");
    printf("  d_model=%d | heads=%d (kv=%d, hd=%d) | d_ff=%d\n",
           m->cfg.d_model, m->cfg.n_heads, m->cfg.n_kv_heads, m->cfg.head_dim, m->cfg.d_ff);
    printf("  Core stack: %d layers (1:1 Gated DeltaNet : GQA+RoPE) x R=%d loops | Byte-Enc=%dL | Byte-Dec=%dL\n",
           m->cfg.n_core_layers, m->cfg.recurrent_steps,
           m->cfg.n_byte_enc_layers >= 1 ? m->cfg.n_byte_enc_layers : 1,
           m->cfg.n_byte_dec_layers >= 1 ? m->cfg.n_byte_dec_layers : 1);
    if (m->cfg.n_experts > 0) {
        printf("  Concept-MoE: Shared(%d) + Top-%d of %d Routed Experts (d_ff_exp=%d) per Core layer!\n",
               m->cfg.d_ff, m->cfg.moe_top_k, m->cfg.n_experts, m->cfg.moe_d_ff);
    }
    printf("  Omni streams: UTF-8(vocab=%d) | Vision(%d) | Audio(%d) | 3D-XYZRGB(%d)%s\n",
           m->cfg.vocab_size, m->cfg.vision_patch_dim, m->cfg.audio_frame_dim, m->cfg.geo3d_patch_dim,
           m->cfg.use_transfusion ? " [Parallel 2D/1D/3D Transfusion]" : "");
    printf("  Dynamic Chunking (%s) target ratio: %.2f | QAT b1.58=%d | QuEST FWHT=%d\n",
           m->cfg.use_psdc ? "AMA-10 Original PS-DC+CLEF" : "H-Net Baseline",
           m->cfg.target_chunk_ratio, m->cfg.use_qat_ternary, m->cfg.use_hadamard_quest);
    printf("  Total params: %zu (Muon 2D: %zu | AdamW 1D/Emb: %zu)\n",
           m->params.total_numel, mat2d, other);
    printf("  Footprint: FP32 = %.3f MB | Native b1.58 Edge = %.3f MB\n", fp32_mb, b158_mb);
    printf("============================================================\n");
}

/* ---------------- Forward + Backward on Interleaved Omni-Stream ---------------- */

/* Exact Analytical Cross-Entropy + Sparse Top-K T2B-KD + Response-Weighted Label-Free Q\nA:
   When role contains both AMA10_ROLE_EXTERNAL (question) and AMA10_ROLE_MODEL (answer),
   weights MODEL targets at 1.65x and EXTERNAL targets at 0.35x (4.7x focus on comprehension!). */
static float ama10_ce_t2bkd_forward_backward(float *dlogits, const float *logits,
                                             const int *targets, const int *role, int T, int V,
                                             const uint8_t *kd_toks, const uint8_t *kd_probs,
                                             int kd_len, int kd_k, float kd_alpha,
                                             int *out_valid) {
    int has_ext = 0, has_mod = 0;
    if (role) {
        for (int t = 0; t < T; ++t) {
            if (targets[t] >= 0 && targets[t] < V) {
                if (role[t] == AMA10_ROLE_EXTERNAL) has_ext = 1;
                else if (role[t] == AMA10_ROLE_MODEL) has_mod = 1;
            }
        }
    }
    int use_rw = (has_ext && has_mod) ? 1 : 0;
    int use_kd = (kd_toks && kd_probs && kd_len > 0 && kd_k > 0 && kd_alpha > 0.0f) ? 1 : 0;
    if (!use_kd && !use_rw) {
        return ama10_cross_entropy_forward_backward(dlogits, logits, targets, T, V, out_valid);
    }
    if (kd_alpha > 1.0f) kd_alpha = 1.0f;
    if (dlogits) ama10_zero_f32(dlogits, (size_t)T * (size_t)V);

    int valid = 0;
    double sum_w = 0.0;
    for (int t = 0; t < T; ++t) {
        if (targets[t] >= 0 && targets[t] < V) {
            valid++;
            float wt = 1.0f;
            if (use_rw) {
                int r_tgt = (t + 1 < T) ? role[t + 1] : role[t];
                wt = (r_tgt == AMA10_ROLE_MODEL) ? 1.65f : ((r_tgt == AMA10_ROLE_EXTERNAL) ? 0.35f : 1.0f);
            }
            sum_w += (double)wt;
        }
    }
    if (out_valid) *out_valid = valid;
    if (valid == 0 || sum_w <= 0.0) return 0.0f;

    float inv_w = (float)(1.0 / sum_w);
    double total_loss = 0.0;
    float *probs = ama10_alloc_f32((size_t)V);

    for (int t = 0; t < T; ++t) {
        int y = targets[t];
        if (y < 0 || y >= V) continue;
        float wt = 1.0f;
        if (use_rw) {
            int r_tgt = (t + 1 < T) ? role[t + 1] : role[t];
            wt = (r_tgt == AMA10_ROLE_MODEL) ? 1.65f : ((r_tgt == AMA10_ROLE_EXTERNAL) ? 0.35f : 1.0f);
        }
        float w_norm = wt * inv_w;
        const float *lt = logits + (size_t)t * V;
        float max_v = lt[0];
        for (int i = 1; i < V; ++i) if (lt[i] > max_v) max_v = lt[i];
        float sum_e = 0.0f;
        for (int i = 0; i < V; ++i) {
            probs[i] = expf(lt[i] - max_v);
            sum_e += probs[i];
        }
        float inv_s = 1.0f / (sum_e + 1e-12f);
        float log_z = logf(sum_e + 1e-12f) + max_v;

        int use_kd_t = 0;
        float psum = 0.0f;
        const uint8_t *kt = NULL, *kp = NULL;
        if (use_kd && t < kd_len) {
            kt = kd_toks  + (size_t)t * (size_t)kd_k;
            kp = kd_probs + (size_t)t * (size_t)kd_k;
            for (int k = 0; k < kd_k; ++k) psum += (float)kp[k];
            if (psum > 0.5f) use_kd_t = 1;
        }

        if (use_kd_t) {
            float a = kd_alpha;
            float oma = 1.0f - a;
            float inv_p = 1.0f / psum;
            double lt_loss = (double)oma * (double)(log_z - lt[y]);
            for (int k = 0; k < kd_k; ++k) {
                if (kp[k] == 0) continue;
                int tk = (int)kt[k];
                if (tk >= 0 && tk < V) {
                    lt_loss += (double)(a * (float)kp[k] * inv_p) * (double)(log_z - lt[tk]);
                }
            }
            total_loss += (double)wt * lt_loss;
            if (dlogits) {
                float *dl = dlogits + (size_t)t * V;
                for (int i = 0; i < V; ++i) dl[i] = probs[i] * inv_s * w_norm;
                dl[y] -= oma * w_norm;
                for (int k = 0; k < kd_k; ++k) {
                    if (kp[k] == 0) continue;
                    int tk = (int)kt[k];
                    if (tk >= 0 && tk < V) dl[tk] -= (a * (float)kp[k] * inv_p) * w_norm;
                }
            }
        } else {
            total_loss += (double)wt * (double)(log_z - lt[y]);
            if (dlogits) {
                float *dl = dlogits + (size_t)t * V;
                for (int i = 0; i < V; ++i) dl[i] = probs[i] * inv_s * w_norm;
                dl[y] -= w_norm;
            }
        }
    }
    free(probs);
    return (float)(total_loss / sum_w);
}

static int g_ama10_freeze_core = 0;
void ama10_set_freeze_core(int freeze) { g_ama10_freeze_core = freeze ? 1 : 0; }
int  ama10_get_freeze_core(void)       { return g_ama10_freeze_core; }

/* Helper: run Parallel Spectral-Transfusion Flow step for one media item (Vision / Audio / 3D) */
static float run_item_transfusion(const AMA10TransfusionHead *tf,
                                  const AMA10BatchItem *it,
                                  const float *o_out_b, float *do_b,
                                  const float *tgt_seq, const int *has_tgt,
                                  int P, int D, int n_media,
                                  int prefix_ctx_n,
                                  AMA10Rng *frng, int run_backward) {
    if (!tf->enabled || n_media <= 0) return 0.0f;
    int Tb = it->T;
    float *x1    = ama10_alloc_f32((size_t)n_media * (size_t)P);
    float *noise = ama10_alloc_f32((size_t)n_media * (size_t)P);
    int   *mask  = (int *)calloc((size_t)n_media, sizeof(int));
    int    idx   = 0;
    for (int t = 0; t < Tb && idx < n_media; ++t) {
        if (has_tgt && has_tgt[t]) {
            memcpy(x1 + (size_t)idx * P, tgt_seq + (size_t)t * P, (size_t)P * sizeof(float));
            idx++;
        }
    }
    /* Collect text prompt hidden states (at least 1 token, capped to 128 for fast cross-attn) */
    int *t_map = (int *)malloc((size_t)Tb * sizeof(int));
    int T_txt = 0;
    for (int t = 0; t < Tb && T_txt < 128; ++t) {
        if (!it->mod || it->mod[t] == AMA10_MOD_TEXT) {
            int tk = it->tokens ? it->tokens[t] : 0;
            if (tk == AMA10_TOK_IMG_START || tk == AMA10_TOK_IMG_END ||
                tk == AMA10_TOK_AUD_START || tk == AMA10_TOK_AUD_END ||
                tk == AMA10_TOK_3D_START  || tk == AMA10_TOK_3D_END) continue;
            t_map[T_txt++] = t;
        }
    }
    if (T_txt == 0) { t_map[0] = 0; T_txt = 1; }
    float *txt_h  = ama10_alloc_f32((size_t)T_txt * (size_t)D);
    int prop_core = (run_backward && do_b && !g_ama10_freeze_core) ? 1 : 0;
    float *dtxt_h = prop_core ? ama10_alloc_f32((size_t)T_txt * (size_t)D) : NULL;
    for (int i = 0; i < T_txt; ++i) {
        memcpy(txt_h + (size_t)i * D, o_out_b + (size_t)t_map[i] * D, (size_t)D * sizeof(float));
    }

    /* 12% Classifier-Free Guidance (CFG) unconditional dropout: zeroes txt_h so head learns v_uncond! */
    int drop_cond = (ama10_rng_uniform(frng) < 0.12f) ? 1 : 0;
    if (drop_cond) {
        memset(txt_h, 0, (size_t)T_txt * (size_t)D * sizeof(float));
        prop_core = 0;
    }

    /* 50% pure Text-to-Media (mask = all 0), 50% context prefix/outpainting (mask[0..k-1] = 1) */
    if (prefix_ctx_n > 0 && prefix_ctx_n < n_media && ama10_rng_uniform(frng) < 0.50f) {
        for (int i = 0; i < prefix_ctx_n; ++i) mask[i] = 1;
    }
    /* Logit-Normal / Full-Range Rectified Flow time schedule tau in [0.0, 0.99] (SD3 / Flux!) */
    float z_t = ama10_rng_normal(frng);
    float tau = 1.0f / (1.0f + expf(-z_t));
    if (tau < 0.001f) tau = 0.0f;
    if (tau > 0.995f) tau = 0.995f;
    for (int i = 0; i < n_media * P; ++i) noise[i] = ama10_rng_normal(frng);

    float loss = ama10_transfusion_step(tf, x1, mask, n_media, txt_h, T_txt,
                                        tau, noise, 1.0f, run_backward, prop_core ? dtxt_h : NULL);
    if (prop_core && dtxt_h) {
        /* Gentle 0.15x grounding scale prevents flow heads from perturbing pretrained 31-lang Core! */
        for (int i = 0; i < T_txt; ++i) {
            float *dst = do_b + (size_t)t_map[i] * D;
            const float *src = dtxt_h + (size_t)i * D;
            for (int d = 0; d < D; ++d) dst[d] += 0.15f * src[d];
        }
    }
    free(x1); free(noise); free(mask); free(t_map); free(txt_h); free(dtxt_h);
    return loss;
}

AMA10LossReport ama10_model_forward_backward(AMA10Model *m, const AMA10BatchItem *item,
                                             int recurrent_steps, int run_backward,
                                             uint64_t flow_seed) {
    AMA10LossReport rep;
    memset(&rep, 0, sizeof(rep));

    int T   = item->T;
    int D   = m->cfg.d_model;
    int V   = m->cfg.vocab_size;
    int Pv  = m->cfg.vision_patch_dim;
    int Pa  = m->cfg.audio_frame_dim;
    int P3d = m->cfg.geo3d_patch_dim;
    if (T <= 0 || T > m->cfg.max_seq_len) return rep;
    if (recurrent_steps <= 0) recurrent_steps = m->cfg.recurrent_steps;

    /* 1. Unified 4-Modal Omni-Stream Input Encoding (Text + Vision 2D-DCT + Audio 1D-DCT + 3D DCT)
          + Non-Spoofable Out-of-Band Role Channel */
    int vside   = (int)(sqrtf((float)(Pv / 3)) + 0.5f);
    int use_vdct = (vside * vside * 3 == Pv) ? 1 : 0;
    int n3d_pts = P3d / 6;
    int use_3dct = (n3d_pts * 6 == P3d && n3d_pts > 0) ? 1 : 0;
    float *vis_spec_in   = ama10_alloc_f32((size_t)T * (size_t)Pv);
    float *aud_spec_in   = ama10_alloc_f32((size_t)T * (size_t)Pa);
    float *geo3d_spec_in = ama10_alloc_f32((size_t)T * (size_t)P3d);

    int v_pos_idx = 0;
    for (int t = 0; t < T; ++t) {
        int mod  = item->mod  ? (item->mod[t]  % AMA10_NUM_MODS) : AMA10_MOD_TEXT;
        int role = item->role ? (item->role[t] % 4) : AMA10_ROLE_RAW;
        float *xt = m->x_in_buf + (size_t)t * D;
        if (mod == AMA10_MOD_VISION && item->vis_in) {
            float *vs = vis_spec_in + (size_t)t * Pv;
            if (use_vdct) ama10_vision_patch_to_dct(item->vis_in + (size_t)t * Pv, vs, vside);
            else memcpy(vs, item->vis_in + (size_t)t * Pv, (size_t)Pv * sizeof(float));
            ama10_linear_forward(xt, vs, m->w_vis_in, m->b_vis_in, 1, Pv, D, 0, 0);
            if (m->cfg.use_transfusion) {
                ama10_add_spatial_posemb(xt, D, v_pos_idx++, (Pv >= 192) ? 16 : 4, 0.15f);
            }
        } else if (mod == AMA10_MOD_AUDIO && item->aud_in) {
            float *as = aud_spec_in + (size_t)t * Pa;
            ama10_dct1d_ortho(item->aud_in + (size_t)t * Pa, as, Pa);
            ama10_linear_forward(xt, as, m->w_aud_in, m->b_aud_in, 1, Pa, D, 0, 0);
        } else if (mod == AMA10_MOD_3D && item->geo3d_in) {
            float *gs = geo3d_spec_in + (size_t)t * P3d;
            if (use_3dct) ama10_geo3d_patch_to_dct(item->geo3d_in + (size_t)t * P3d, gs, n3d_pts);
            else memcpy(gs, item->geo3d_in + (size_t)t * P3d, (size_t)P3d * sizeof(float));
            ama10_linear_forward(xt, gs, m->w_3d_in, m->b_3d_in, 1, P3d, D, 0, 0);
        } else {
            int tok = item->tokens ? item->tokens[t] : AMA10_TOK_BOS;
            if (tok < 0 || tok >= V) tok = 0;
            memcpy(xt, m->embed_byte + (size_t)tok * D, (size_t)D * sizeof(float));
            /* Zero-Tokenizer Rolling Multi-Byte Hash Embeddings (compact 0.35x scale preserves byte+role clarity) */
            if (m->embed_ng2 && t >= 1 && (!item->mod || item->mod[t - 1] == AMA10_MOD_TEXT)) {
                int p1 = item->tokens ? item->tokens[t - 1] : AMA10_TOK_BOS;
                uint32_t h2 = fnv1a_ng2(p1, tok, m->cfg.ngram2_buckets);
                const float *e2 = m->embed_ng2 + (size_t)h2 * D;
                for (int d = 0; d < D; ++d) xt[d] += 0.35f * e2[d];
                if (m->embed_ng3 && t >= 2 && (!item->mod || item->mod[t - 2] == AMA10_MOD_TEXT)) {
                    int p2 = item->tokens ? item->tokens[t - 2] : AMA10_TOK_BOS;
                    uint32_t h3 = fnv1a_ng3(p2, p1, tok, m->cfg.ngram3_buckets);
                    const float *e3 = m->embed_ng3 + (size_t)h3 * D;
                    for (int d = 0; d < D; ++d) xt[d] += 0.35f * e3[d];
                }
            }
        }
        const float *me = m->embed_mod  + (size_t)mod  * D;
        const float *re = m->embed_role + (size_t)role * D;
        for (int d = 0; d < D; ++d) xt[d] += me[d] + re[d];
    }

    /* 2. Hierarchical Byte-GDN Encoder (T) -> PS-DC+CSC Dynamic Chunking (T -> M) */
    ama10_core_forward(&m->byte_enc, &m->byte_enc_cache, m->x_in_buf, m->x_benc_buf, T, 1);
    int M = ama10_chunker_encode_ex(&m->chunker, &m->chunk_cache, m->x_benc_buf,
                                    item->mod, item->role, item->tokens, T);
    rep.n_chunks = M;
    rep.actual_chunk_ratio = m->chunk_cache.actual_ratio;
    rep.chunk_ratio_loss = m->chunk_cache.ratio_loss;

    /* 3. Recurrent Delta-Latent Concept Backbone on compressed M chunks */
    ama10_core_forward(&m->core, &m->core_cache, m->chunk_cache.z_chunk,
                       m->z_core_out, M, recurrent_steps);

    /* 3B. Optional Zero-Init Closed-Loop Inject-JEPA World Feedback (2026.12.29) */
    int use_ijepa = (m->cfg.use_inject_jepa && m->w_jepa_inj && m->alpha_jepa && M > 0) ? 1 : 0;
    float *ij_raw  = NULL, *ij_n = NULL, *ij_inv = NULL, *ij_proj = NULL, *z_dec_in = m->z_core_out;
    float ij_sa = 0.0f;
    if (use_ijepa) {
        ij_raw   = ama10_alloc_f32((size_t)M * (size_t)D);
        ij_n     = ama10_alloc_f32((size_t)M * (size_t)D);
        ij_inv   = ama10_alloc_f32((size_t)M);
        ij_proj  = ama10_alloc_f32((size_t)M * (size_t)D);
        z_dec_in = ama10_alloc_f32((size_t)M * (size_t)D);
        ama10_linear_forward(ij_raw, m->z_core_out, m->w_jepa, NULL, M, D, D, 0, 0);
        ama10_l2norm_forward(ij_n, ij_inv, ij_raw, M, D, 1e-6f);
        ama10_linear_forward(ij_proj, ij_n, m->w_jepa_inj, NULL, M, D, D, 0, 0);
        ij_sa = tanhf(m->alpha_jepa[0]);
        for (size_t i = 0; i < (size_t)M * (size_t)D; ++i) {
            z_dec_in[i] = m->z_core_out[i] + ij_sa * ij_proj[i];
        }
    }

    /* 4. Causal EMA Dechunking (M -> T) -> Nonlinear Byte-GDN Decoder (T) */
    ama10_chunker_decode(&m->chunker, &m->chunk_cache, z_dec_in, m->u_dec_buf);
    ama10_core_forward(&m->byte_dec, &m->byte_dec_cache, m->u_dec_buf, m->o_out_buf, T, 1);

    /* 5A. Autoregressive UTF-8 Byte Head (t+1) + Multi-Horizon Byte Planning (MTP-3: t+2, t+3) */
    ama10_linear_forward(m->logits_buf, m->o_out_buf, m->w_lm, NULL, T, D, V, 0, 0);

    float *do_out  = run_backward ? ama10_alloc_f32((size_t)T * (size_t)D) : NULL;
    float *dlogits = run_backward ? ama10_alloc_f32((size_t)T * (size_t)V) : NULL;

    int valid_text = 0;
    if (item->target_tokens) {
        rep.text_ce_loss = ama10_ce_t2bkd_forward_backward(
            dlogits, m->logits_buf, item->target_tokens, item->role, T, V,
            item->kd_toks, item->kd_probs, item->kd_len, item->kd_k, item->kd_alpha,
            &valid_text);
        if (run_backward && valid_text > 0) {
            ama10_linear_backward(do_out, m->dw_lm, NULL, dlogits, m->o_out_buf, m->w_lm, T, D, V, 0, 0);
        }

        if (m->cfg.mtp_loss_weight > 0.0f && T > 2 && valid_text > 2) {
            int *tgt2 = (int *)malloc((size_t)T * sizeof(int));
            int *tgt3 = (int *)malloc((size_t)T * sizeof(int));
            for (int t = 0; t < T; ++t) {
                tgt2[t] = (t + 1 < T && item->target_tokens[t] >= 0 && item->target_tokens[t + 1] >= 0)
                        ? item->target_tokens[t + 1] : -1;
                tgt3[t] = (t + 2 < T && item->target_tokens[t] >= 0 && item->target_tokens[t + 1] >= 0 && item->target_tokens[t + 2] >= 0)
                        ? item->target_tokens[t + 2] : -1;
            }
            float *log_m  = ama10_alloc_f32((size_t)T * (size_t)V);
            float *dlog_m = run_backward ? ama10_alloc_f32((size_t)T * (size_t)V) : NULL;
            float mw = 0.5f * m->cfg.mtp_loss_weight;
            int v2 = 0, v3 = 0;

            ama10_linear_forward(log_m, m->o_out_buf, m->w_mtp2, NULL, T, D, V, 0, 0);
            float ce2 = ama10_cross_entropy_forward_backward(dlog_m, log_m, tgt2, T, V, &v2);
            if (run_backward && v2 > 0) {
                for (size_t i = 0; i < (size_t)T * (size_t)V; ++i) dlog_m[i] *= mw;
                ama10_linear_backward(do_out, m->dw_mtp2, NULL, dlog_m, m->o_out_buf, m->w_mtp2, T, D, V, 0, 0);
            }

            ama10_linear_forward(log_m, m->o_out_buf, m->w_mtp3, NULL, T, D, V, 0, 0);
            float ce3 = ama10_cross_entropy_forward_backward(dlog_m, log_m, tgt3, T, V, &v3);
            if (run_backward && v3 > 0) {
                for (size_t i = 0; i < (size_t)T * (size_t)V; ++i) dlog_m[i] *= mw;
                ama10_linear_backward(do_out, m->dw_mtp3, NULL, dlog_m, m->o_out_buf, m->w_mtp3, T, D, V, 0, 0);
            }

            rep.mtp_loss = 0.5f * (ce2 + ce3);
            free(tgt2); free(tgt3); free(log_m); free(dlog_m);
        }
    }

    /* 5B. Conditional PSC-SRRF Flow Matching Heads (Vision, Audio & 3D Geometry) */
    AMA10Rng local_rng;
    AMA10Rng *frng = &m->rng;
    if (flow_seed != 0) {
        ama10_rng_seed(&local_rng, flow_seed);
        frng = &local_rng;
    }

    int n_vis = 0, n_aud = 0, n_3d = 0;
    for (int t = 0; t < T; ++t) {
        if (item->vis_has_target   && item->vis_has_target[t]   && item->vis_target)   n_vis++;
        if (item->aud_has_target   && item->aud_has_target[t]   && item->aud_target)   n_aud++;
        if (item->geo3d_has_target && item->geo3d_has_target[t] && item->geo3d_target) n_3d++;
    }

    if (m->cfg.use_transfusion) {
        if (n_vis > 0) {
            int vctx = (Pv >= 192 && n_vis >= 144) ? 64 : (n_vis / 2);
            rep.vision_flow_loss = run_item_transfusion(
                &m->vis_tf, item, m->o_out_buf, run_backward ? do_out : NULL,
                item->vis_target, item->vis_has_target, Pv, D, n_vis, vctx, frng, run_backward);
        }
        if (n_aud > 0) {
            int actx = (Pa == 64 && n_aud >= 16) ? 8 : (n_aud / 4);
            rep.audio_flow_loss = run_item_transfusion(
                &m->aud_tf, item, m->o_out_buf, run_backward ? do_out : NULL,
                item->aud_target, item->aud_has_target, Pa, D, n_aud, actx, frng, run_backward);
        }
        if (n_3d > 0) {
            int gctx = (n_3d >= 8) ? 4 : (n_3d / 4);
            rep.geo3d_flow_loss = run_item_transfusion(
                &m->geo3d_tf, item, m->o_out_buf, run_backward ? do_out : NULL,
                item->geo3d_target, item->geo3d_has_target, P3d, D, n_3d, gctx, frng, run_backward);
        }
    } else {
    if (n_vis > 0) {
        float *noise = ama10_alloc_f32((size_t)Pv);
        float *vt_spec = ama10_alloc_f32((size_t)Pv);
        float inv_nv = 1.0f / (float)n_vis;
        float sum_v = 0.0f;
        int v_start = -1, v_p = 0;
        for (int t = 0; t < T; ++t) {
            if (!(item->vis_has_target && item->vis_has_target[t])) continue;
            if (v_start < 0 || !(item->mod && item->mod[t] == AMA10_MOD_VISION)) {
                v_start = t;
                v_p = 0;
            } else {
                v_p++;
            }
            float tau = 0.85f * ama10_rng_uniform(frng);
            for (int i = 0; i < Pv; ++i) noise[i] = ama10_rng_normal(frng);
            if (use_vdct) ama10_vision_patch_to_dct(item->vis_target + (size_t)t * Pv, vt_spec, vside);
            else memcpy(vt_spec, item->vis_target + (size_t)t * Pv, (size_t)Pv * sizeof(float));
            int vgw = (Pv >= 192) ? 16 : 4;
            int p1 = vis_raster_left_idx(v_p, vgw);
            int p2 = vis_raster_top_idx(v_p, vgw);
            int t1 = v_start + p1 + 1;
            int t2 = v_start + p2 + 1;
            const float *prev_vs  = (p1 >= 0 && t1 >= 0 && t1 < T && item->mod &&
                                     item->mod[t1] == AMA10_MOD_VISION && item->vis_in)
                                  ? (vis_spec_in + (size_t)t1 * Pv) : NULL;
            const float *prev2_vs = (p2 >= 0 && t2 >= 0 && t2 < T && item->mod &&
                                     item->mod[t2] == AMA10_MOD_VISION && item->vis_in)
                                  ? (vis_spec_in + (size_t)t2 * Pv) : NULL;
            sum_v += flow_head_step(&m->vis_flow, vt_spec,
                                    m->o_out_buf + (size_t)t * D,
                                    prev_vs, prev2_vs, AMA10_DF_SIGMA_VIS,
                                    tau, noise, inv_nv, run_backward,
                                    run_backward ? (do_out + (size_t)t * D) : NULL);
        }
        rep.vision_flow_loss = sum_v * inv_nv;
        free(noise);
        free(vt_spec);
    }

    if (n_aud > 0) {
        float *noise = ama10_alloc_f32((size_t)Pa);
        float *at_spec = ama10_alloc_f32((size_t)Pa);
        float inv_na = 1.0f / (float)n_aud;
        float sum_a = 0.0f;
        for (int t = 0; t < T; ++t) {
            if (!(item->aud_has_target && item->aud_has_target[t])) continue;
            float tau = 0.85f * ama10_rng_uniform(frng);
            for (int i = 0; i < Pa; ++i) noise[i] = ama10_rng_normal(frng);
            ama10_dct1d_ortho(item->aud_target + (size_t)t * Pa, at_spec, Pa);
            const float *prev_as = (item->mod && item->mod[t] == AMA10_MOD_AUDIO && item->aud_in)
                                 ? (aud_spec_in + (size_t)t * Pa) : NULL;
            const float *prev2_as = (t >= 1 && item->mod && item->mod[t] == AMA10_MOD_AUDIO &&
                                     item->mod[t - 1] == AMA10_MOD_AUDIO && item->aud_in)
                                  ? (aud_spec_in + (size_t)(t - 1) * Pa) : NULL;
            float aud_df = (Pa == 64) ? 0.025f : AMA10_DF_SIGMA_AUD;
            sum_a += flow_head_step(&m->aud_flow, at_spec,
                                    m->o_out_buf + (size_t)t * D,
                                    prev_as, prev2_as, aud_df,
                                    tau, noise, inv_na, run_backward,
                                    run_backward ? (do_out + (size_t)t * D) : NULL);
        }
        rep.audio_flow_loss = sum_a * inv_na;
        free(noise);
        free(at_spec);
    }

    if (n_3d > 0) {
        float *noise   = ama10_alloc_f32((size_t)P3d);
        float *gt_spec = ama10_alloc_f32((size_t)P3d);
        float inv_n3 = 1.0f / (float)n_3d;
        float sum_3 = 0.0f;
        for (int t = 0; t < T; ++t) {
            if (!(item->geo3d_has_target && item->geo3d_has_target[t])) continue;
            float tau = 0.85f * ama10_rng_uniform(frng);
            for (int i = 0; i < P3d; ++i) noise[i] = ama10_rng_normal(frng);
            if (use_3dct) ama10_geo3d_patch_to_dct(item->geo3d_target + (size_t)t * P3d, gt_spec, n3d_pts);
            else memcpy(gt_spec, item->geo3d_target + (size_t)t * P3d, (size_t)P3d * sizeof(float));
            const float *prev_3s = (item->mod && item->mod[t] == AMA10_MOD_3D && item->geo3d_in)
                                 ? (geo3d_spec_in + (size_t)t * P3d) : NULL;
            const float *prev2_3s = (t >= 1 && item->mod && item->mod[t] == AMA10_MOD_3D &&
                                     item->mod[t - 1] == AMA10_MOD_3D && item->geo3d_in)
                                  ? (geo3d_spec_in + (size_t)(t - 1) * P3d) : NULL;
            sum_3 += flow_head_step(&m->geo3d_flow, gt_spec,
                                    m->o_out_buf + (size_t)t * D,
                                    prev_3s, prev2_3s, AMA10_DF_SIGMA_3D,
                                    tau, noise, inv_n3, run_backward,
                                    run_backward ? (do_out + (size_t)t * D) : NULL);
        }
        rep.geo3d_flow_loss = sum_3 * inv_n3;
        free(noise);
        free(gt_spec);
    }
    } /* end if (use_transfusion) else */

    /* 5C. Self-Supervised Label-Free Latent Chunk JEPA (predicts next chunk concept in latent space) */
    float *jepa_pred_raw = NULL, *jepa_pred_n = NULL, *jepa_pred_inv = NULL;
    float *jepa_tgt_n = NULL;
    int jepa_pairs = (M > 1 && m->cfg.jepa_loss_weight > 0.0f) ? (M - 1) : 0;
    if (jepa_pairs > 0) {
        jepa_pred_raw = ama10_alloc_f32((size_t)jepa_pairs * (size_t)D);
        jepa_pred_n   = ama10_alloc_f32((size_t)jepa_pairs * (size_t)D);
        jepa_pred_inv = ama10_alloc_f32((size_t)jepa_pairs);
        jepa_tgt_n    = ama10_alloc_f32((size_t)jepa_pairs * (size_t)D);

        ama10_linear_forward(jepa_pred_raw, m->z_core_out, m->w_jepa, NULL, jepa_pairs, D, D, 0, 0);
        ama10_l2norm_forward(jepa_pred_n, jepa_pred_inv, jepa_pred_raw, jepa_pairs, D, 1e-6f);
        /* Stop-gradient normalized target chunk latents z_chunk[1..M-1] */
        ama10_l2norm_forward(jepa_tgt_n, NULL, m->chunk_cache.z_chunk + (size_t)D, jepa_pairs, D, 1e-6f);

        double jsum = 0.0;
        for (int p = 0; p < jepa_pairs; ++p) {
            const float *pr = jepa_pred_n + (size_t)p * D;
            const float *tg = jepa_tgt_n  + (size_t)p * D;
            float cos_v = 0.0f;
            for (int d = 0; d < D; ++d) cos_v += pr[d] * tg[d];
            jsum += (double)(1.0f - cos_v);
        }
        rep.jepa_loss = (float)(jsum / (double)jepa_pairs);
    }

    rep.total_loss = rep.text_ce_loss
                   + m->cfg.mtp_loss_weight * rep.mtp_loss
                   + rep.vision_flow_loss
                   + rep.audio_flow_loss
                   + rep.geo3d_flow_loss
                   + m->cfg.jepa_loss_weight * rep.jepa_loss
                   + m->cfg.ratio_loss_weight * rep.chunk_ratio_loss;

    /* 6. Full Analytical Backward Pass (Byte-Dec -> Dechunk + JEPA -> Core -> Chunker -> Byte-Enc -> Encoders) */
    if (run_backward) {
        float *du_dec      = ama10_alloc_f32((size_t)T * (size_t)D);
        float *dz_core_out = ama10_alloc_f32((size_t)M * (size_t)D);
        float *dz_core_in  = ama10_alloc_f32((size_t)M * (size_t)D);
        float *de_local    = ama10_alloc_f32((size_t)T * (size_t)D);
        float *ddelta      = ama10_alloc_f32((size_t)T * (size_t)D);
        float *dp_accum    = ama10_alloc_f32((size_t)T);
        float *dx_benc     = ama10_alloc_f32((size_t)T * (size_t)D);
        float *dx_in       = ama10_alloc_f32((size_t)T * (size_t)D);

        ama10_core_backward(&m->byte_dec, &m->byte_dec_cache, m->u_dec_buf, do_out, du_dec);
        float *dz_dec_in = use_ijepa ? ama10_alloc_f32((size_t)M * (size_t)D) : dz_core_out;
        ama10_chunker_decode_backward(&m->chunker, &m->chunk_cache, z_dec_in,
                                      du_dec, dz_dec_in, de_local, ddelta, dp_accum);

        if (use_ijepa) {
            size_t MD = (size_t)M * (size_t)D;
            memcpy(dz_core_out, dz_dec_in, MD * sizeof(float));
            double dot_a = 0.0;
            float *d_proj = ama10_alloc_f32(MD);
            float *dj_n_all = ama10_alloc_f32(MD);
            float *dj_raw_all = ama10_alloc_f32(MD);
            for (size_t i = 0; i < MD; ++i) {
                dot_a += (double)dz_dec_in[i] * (double)ij_proj[i];
                d_proj[i] = ij_sa * dz_dec_in[i];
            }
            m->dalpha_jepa[0] += (float)((1.0 - (double)ij_sa * (double)ij_sa) * dot_a);
            ama10_linear_backward(dj_n_all, m->dw_jepa_inj, NULL, d_proj, ij_n, m->w_jepa_inj, M, D, D, 0, 0);
            if (jepa_pairs > 0) {
                float jscale = -m->cfg.jepa_loss_weight / (float)jepa_pairs;
                for (size_t i = 0; i < (size_t)jepa_pairs * (size_t)D; ++i) dj_n_all[i] += jscale * jepa_tgt_n[i];
            }
            ama10_l2norm_backward(dj_raw_all, dj_n_all, ij_n, ij_inv, M, D);
            ama10_linear_backward(dz_core_out, m->dw_jepa, NULL, dj_raw_all, m->z_core_out, m->w_jepa, M, D, D, 0, 0);
            free(d_proj); free(dj_n_all); free(dj_raw_all); free(dz_dec_in);
        } else if (jepa_pairs > 0) {
            float *dj_n   = ama10_alloc_f32((size_t)jepa_pairs * (size_t)D);
            float *dj_raw = ama10_alloc_f32((size_t)jepa_pairs * (size_t)D);
            float jscale  = -m->cfg.jepa_loss_weight / (float)jepa_pairs;
            for (size_t i = 0; i < (size_t)jepa_pairs * (size_t)D; ++i) dj_n[i] = jscale * jepa_tgt_n[i];
            ama10_l2norm_backward(dj_raw, dj_n, jepa_pred_n, jepa_pred_inv, jepa_pairs, D);
            ama10_linear_backward(dz_core_out, m->dw_jepa, NULL, dj_raw, m->z_core_out, m->w_jepa,
                                  jepa_pairs, D, D, 0, 0);
            free(dj_n);
            free(dj_raw);
        }

        ama10_core_backward(&m->core, &m->core_cache, m->chunk_cache.z_chunk,
                            dz_core_out, dz_core_in);

        ama10_chunker_encode_backward(&m->chunker, &m->chunk_cache, m->x_benc_buf,
                                      dz_core_in, de_local, ddelta, dp_accum, dx_benc);
        ama10_core_backward(&m->byte_enc, &m->byte_enc_cache, m->x_in_buf, dx_benc, dx_in);

        /* Input encoder + Role channel backward */
        for (int t = 0; t < T; ++t) {
            int mod  = item->mod  ? (item->mod[t]  % AMA10_NUM_MODS) : AMA10_MOD_TEXT;
            int role = item->role ? (item->role[t] % 4) : AMA10_ROLE_RAW;
            const float *dxt = dx_in + (size_t)t * D;
            float *dme = m->dembed_mod  + (size_t)mod  * D;
            float *dre = m->dembed_role + (size_t)role * D;
            for (int d = 0; d < D; ++d) {
                dme[d] += dxt[d];
                dre[d] += dxt[d];
            }

            if (mod == AMA10_MOD_VISION && item->vis_in) {
                ama10_linear_backward(NULL, m->dw_vis_in, m->db_vis_in, dxt,
                                      vis_spec_in + (size_t)t * Pv, m->w_vis_in, 1, Pv, D, 0, 0);
            } else if (mod == AMA10_MOD_AUDIO && item->aud_in) {
                ama10_linear_backward(NULL, m->dw_aud_in, m->db_aud_in, dxt,
                                      aud_spec_in + (size_t)t * Pa, m->w_aud_in, 1, Pa, D, 0, 0);
            } else if (mod == AMA10_MOD_3D && item->geo3d_in) {
                ama10_linear_backward(NULL, m->dw_3d_in, m->db_3d_in, dxt,
                                      geo3d_spec_in + (size_t)t * P3d, m->w_3d_in, 1, P3d, D, 0, 0);
            } else {
                int tok = item->tokens ? item->tokens[t] : AMA10_TOK_BOS;
                if (tok < 0 || tok >= V) tok = 0;
                float *deb = m->dembed_byte + (size_t)tok * D;
                for (int d = 0; d < D; ++d) deb[d] += dxt[d];
                if (m->dembed_ng2 && t >= 1 && (!item->mod || item->mod[t - 1] == AMA10_MOD_TEXT)) {
                    int p1 = item->tokens ? item->tokens[t - 1] : AMA10_TOK_BOS;
                    uint32_t h2 = fnv1a_ng2(p1, tok, m->cfg.ngram2_buckets);
                    float *de2 = m->dembed_ng2 + (size_t)h2 * D;
                    for (int d = 0; d < D; ++d) de2[d] += 0.35f * dxt[d];
                    if (m->dembed_ng3 && t >= 2 && (!item->mod || item->mod[t - 2] == AMA10_MOD_TEXT)) {
                        int p2 = item->tokens ? item->tokens[t - 2] : AMA10_TOK_BOS;
                        uint32_t h3 = fnv1a_ng3(p2, p1, tok, m->cfg.ngram3_buckets);
                        float *de3 = m->dembed_ng3 + (size_t)h3 * D;
                        for (int d = 0; d < D; ++d) de3[d] += 0.35f * dxt[d];
                    }
                }
            }
        }

        free(du_dec);
        free(dz_core_out);
        free(dz_core_in);
        free(de_local);
        free(ddelta);
        free(dp_accum);
        free(dx_benc);
        free(dx_in);
    }

    free(vis_spec_in);
    free(aud_spec_in);
    free(geo3d_spec_in);
    free(jepa_pred_raw);
    free(jepa_pred_n);
    free(jepa_pred_inv);
    free(jepa_tgt_n);
    if (use_ijepa) { free(ij_raw); free(ij_n); free(ij_inv); free(ij_proj); free(z_dec_in); }
    free(do_out);
    free(dlogits);
    return rep;
}

/* ---------------- Ragged-Batched RTX 4050 GPU Mini-Batch Execution ---------------- */

void ama10_batch_workspace_init(AMA10BatchWorkspace *ws, const AMA10Model *m, int max_B) {
    memset(ws, 0, sizeof(*ws));
    if (max_B < 1) max_B = 1;
    ws->max_B = max_B;
    ws->max_T = m->cfg.max_seq_len;

    int max_R = m->cfg.recurrent_steps > 1 ? m->cfg.recurrent_steps : 2;
    int D   = m->cfg.d_model;
    int V   = m->cfg.vocab_size;
    int Pv  = m->cfg.vision_patch_dim;
    int Pa  = m->cfg.audio_frame_dim;
    int P3d = m->cfg.geo3d_patch_dim;
    size_t BT = (size_t)max_B * (size_t)ws->max_T;

    ama10_core_cache_alloc_batched(&ws->byte_enc_cache, &m->byte_enc, max_B, ws->max_T, 1);
    ama10_core_cache_alloc_batched(&ws->core_cache, &m->core, max_B, ws->max_T, max_R);
    ama10_core_cache_alloc_batched(&ws->byte_dec_cache, &m->byte_dec, max_B, ws->max_T, 1);
    ws->chunk_caches = (AMA10ChunkCache *)calloc((size_t)max_B, sizeof(AMA10ChunkCache));
    for (int b = 0; b < max_B; ++b) {
        ama10_chunk_cache_alloc(&ws->chunk_caches[b], ws->max_T, D);
    }

    ws->x_in_cat       = ama10_alloc_f32(BT * (size_t)D);
    ws->x_benc_cat     = ama10_alloc_f32(BT * (size_t)D);
    ws->vis_spec_cat   = ama10_alloc_f32(BT * (size_t)Pv);
    ws->aud_spec_cat   = ama10_alloc_f32(BT * (size_t)Pa);
    ws->geo3d_spec_cat = ama10_alloc_f32(BT * (size_t)P3d);
    ws->z_chunk_cat    = ama10_alloc_f32(BT * (size_t)D);
    ws->z_core_cat     = ama10_alloc_f32(BT * (size_t)D);
    ws->u_dec_cat      = ama10_alloc_f32(BT * (size_t)D);
    ws->o_out_cat      = ama10_alloc_f32(BT * (size_t)D);
    ws->logits_cat     = ama10_alloc_f32(BT * (size_t)V);
}

void ama10_batch_workspace_free(AMA10BatchWorkspace *ws) {
    ama10_core_cache_free(&ws->byte_enc_cache);
    ama10_core_cache_free(&ws->core_cache);
    ama10_core_cache_free(&ws->byte_dec_cache);
    if (ws->chunk_caches) {
        for (int b = 0; b < ws->max_B; ++b) ama10_chunk_cache_free(&ws->chunk_caches[b]);
        free(ws->chunk_caches);
    }
    free(ws->x_in_cat);
    free(ws->x_benc_cat);
    free(ws->vis_spec_cat);
    free(ws->aud_spec_cat);
    free(ws->geo3d_spec_cat);
    free(ws->z_chunk_cat);
    free(ws->z_core_cat);
    free(ws->u_dec_cat);
    free(ws->o_out_cat);
    free(ws->logits_cat);
    memset(ws, 0, sizeof(*ws));
}

AMA10LossReport ama10_model_batch_forward_backward(AMA10Model *m,
                                                   AMA10BatchWorkspace *ws,
                                                   AMA10Model *workers, int n_workers,
                                                   const AMA10BatchItem *items, int B,
                                                   int recurrent_steps, int run_backward,
                                                   const uint64_t *flow_seeds,
                                                   int *out_vis_cnt, int *out_aud_cnt,
                                                   int *out_sum_T, int *out_sum_M) {
    AMA10LossReport avg;
    memset(&avg, 0, sizeof(avg));
    if (B <= 0 || B > ws->max_B) return avg;
    if (recurrent_steps <= 0) recurrent_steps = m->cfg.recurrent_steps;

    int D   = m->cfg.d_model;
    int V   = m->cfg.vocab_size;
    int Pv  = m->cfg.vision_patch_dim;
    int Pa  = m->cfg.audio_frame_dim;
    int P3d = m->cfg.geo3d_patch_dim;
    int vside   = (int)(sqrtf((float)(Pv / 3)) + 0.5f);
    int use_vdct = (vside * vside * 3 == Pv) ? 1 : 0;
    int n3d_pts = P3d / 6;
    int use_3dct = (n3d_pts * 6 == P3d && n3d_pts > 0) ? 1 : 0;

    int prof = (getenv("AMA10_PROFILE") != NULL);
    double tp0 = 0, tp1 = 0, tp2 = 0, tp3 = 0, tp4 = 0, tp5 = 0, tp6 = 0;
#ifdef AMA10_USE_OPENMP
    if (prof) tp0 = omp_get_wtime();
#endif
    if (run_backward) {
        ama10_param_zero_grad(&m->params);
        int np = (int)m->params.count;
        int w;
#ifdef AMA10_USE_OPENMP
        #pragma omp parallel for schedule(static) if(n_workers > 1)
#endif
        for (w = 0; w < n_workers; ++w) {
            for (int pi = 0; pi < np; ++pi) {
                if (is_batched_worker_param(m->params.items[pi].name)) {
                    ama10_zero_f32(workers[w].params.items[pi].grad, workers[w].params.items[pi].numel);
                }
            }
        }
    }
#ifdef AMA10_USE_OPENMP
    if (prof) tp1 = omp_get_wtime();
#endif

    int *T_list    = (int *)calloc((size_t)B, sizeof(int));
    int *T_offsets = (int *)calloc((size_t)B, sizeof(int));
    int *M_list    = (int *)calloc((size_t)B, sizeof(int));
    int *M_offsets = (int *)calloc((size_t)B, sizeof(int));

    int T_total = 0;
    for (int b = 0; b < B; ++b) {
        T_list[b] = items[b].T;
        T_offsets[b] = T_total;
        T_total += T_list[b];
    }

    /* Stage 1: Parallel Input Encoding + PS-DC+CSC Dynamic Chunking across B items */
    int b;
#ifdef AMA10_USE_OPENMP
    #pragma omp parallel for num_threads(n_workers) schedule(dynamic) if(B > 1)
#endif
    for (b = 0; b < B; ++b) {
        const AMA10BatchItem *it = &items[b];
        int Tb = it->T;
        int toff = T_offsets[b];
        float *x_in_b = ws->x_in_cat       + (size_t)toff * D;
        float *vsp_b  = ws->vis_spec_cat   + (size_t)toff * Pv;
        float *asp_b  = ws->aud_spec_cat   + (size_t)toff * Pa;
        float *g3p_b  = ws->geo3d_spec_cat + (size_t)toff * P3d;

        int v_pos_idx = 0;
        for (int t = 0; t < Tb; ++t) {
            int mod  = it->mod  ? (it->mod[t]  % AMA10_NUM_MODS) : AMA10_MOD_TEXT;
            int role = it->role ? (it->role[t] % 4) : AMA10_ROLE_RAW;
            float *xt = x_in_b + (size_t)t * D;
            if (mod == AMA10_MOD_VISION && it->vis_in) {
                float *vs = vsp_b + (size_t)t * Pv;
                if (use_vdct) ama10_vision_patch_to_dct(it->vis_in + (size_t)t * Pv, vs, vside);
                else memcpy(vs, it->vis_in + (size_t)t * Pv, (size_t)Pv * sizeof(float));
                ama10_linear_forward(xt, vs, m->w_vis_in, m->b_vis_in, 1, Pv, D, 0, 0);
                if (m->cfg.use_transfusion) {
                    ama10_add_spatial_posemb(xt, D, v_pos_idx++, (Pv >= 192) ? 16 : 4, 0.15f);
                }
            } else if (mod == AMA10_MOD_AUDIO && it->aud_in) {
                float *as = asp_b + (size_t)t * Pa;
                ama10_dct1d_ortho(it->aud_in + (size_t)t * Pa, as, Pa);
                ama10_linear_forward(xt, as, m->w_aud_in, m->b_aud_in, 1, Pa, D, 0, 0);
            } else if (mod == AMA10_MOD_3D && it->geo3d_in) {
                float *gs = g3p_b + (size_t)t * P3d;
                if (use_3dct) ama10_geo3d_patch_to_dct(it->geo3d_in + (size_t)t * P3d, gs, n3d_pts);
                else memcpy(gs, it->geo3d_in + (size_t)t * P3d, (size_t)P3d * sizeof(float));
                ama10_linear_forward(xt, gs, m->w_3d_in, m->b_3d_in, 1, P3d, D, 0, 0);
            } else {
                int tok = it->tokens ? it->tokens[t] : AMA10_TOK_BOS;
                if (tok < 0 || tok >= V) tok = 0;
                memcpy(xt, m->embed_byte + (size_t)tok * D, (size_t)D * sizeof(float));
                if (m->embed_ng2 && t >= 1 && (!it->mod || it->mod[t - 1] == AMA10_MOD_TEXT)) {
                    int p1 = it->tokens ? it->tokens[t - 1] : AMA10_TOK_BOS;
                    uint32_t h2 = fnv1a_ng2(p1, tok, m->cfg.ngram2_buckets);
                    const float *e2 = m->embed_ng2 + (size_t)h2 * D;
                    for (int d = 0; d < D; ++d) xt[d] += 0.35f * e2[d];
                    if (m->embed_ng3 && t >= 2 && (!it->mod || it->mod[t - 2] == AMA10_MOD_TEXT)) {
                        int p2 = it->tokens ? it->tokens[t - 2] : AMA10_TOK_BOS;
                        uint32_t h3 = fnv1a_ng3(p2, p1, tok, m->cfg.ngram3_buckets);
                        const float *e3 = m->embed_ng3 + (size_t)h3 * D;
                        for (int d = 0; d < D; ++d) xt[d] += 0.35f * e3[d];
                    }
                }
            }
            const float *me = m->embed_mod  + (size_t)mod  * D;
            const float *re = m->embed_role + (size_t)role * D;
            for (int d = 0; d < D; ++d) xt[d] += me[d] + re[d];
        }
    }

    /* Stage 1B: Ragged-Batched RTX 4050 GPU Nonlinear Byte-GDN Encoder (full resolution T_total) */
    ama10_core_forward_batched(&m->byte_enc, &ws->byte_enc_cache, ws->x_in_cat, ws->x_benc_cat,
                               T_list, T_offsets, B, T_total, 1);

    /* Stage 1C: Parallel PS-DC+CSC Dynamic Chunking on Byte-GDN representations */
#ifdef AMA10_USE_OPENMP
    #pragma omp parallel for num_threads(n_workers) schedule(dynamic) if(B > 1)
#endif
    for (b = 0; b < B; ++b) {
        M_list[b] = ama10_chunker_encode_ex(&m->chunker, &ws->chunk_caches[b],
                                            ws->x_benc_cat + (size_t)T_offsets[b] * D,
                                            items[b].mod, items[b].role, items[b].tokens, items[b].T);
    }

    int M_total = 0;
    for (int i = 0; i < B; ++i) {
        M_offsets[i] = M_total;
        memcpy(ws->z_chunk_cat + (size_t)M_total * D, ws->chunk_caches[i].z_chunk,
               (size_t)M_list[i] * (size_t)D * sizeof(float));
        M_total += M_list[i];
    }

    /* Stage 2: Ragged-Batched RTX 4050 GPU Recurrent Concept Core Forward */
#ifdef AMA10_USE_OPENMP
    if (prof) tp2 = omp_get_wtime();
#endif
    ama10_core_forward_batched(&m->core, &ws->core_cache, ws->z_chunk_cat, ws->z_core_cat,
                               M_list, M_offsets, B, M_total, recurrent_steps);
#ifdef AMA10_USE_OPENMP
    if (prof) tp3 = omp_get_wtime();
#endif

    /* Stage 2B: Optional Zero-Init Closed-Loop Inject-JEPA Batched Feedback (2026.12.29) */
    int use_ijepa = (m->cfg.use_inject_jepa && m->w_jepa_inj && m->alpha_jepa && M_total > 0) ? 1 : 0;
    float *ij_raw_cat = NULL, *ij_n_cat = NULL, *ij_inv_cat = NULL, *ij_proj_cat = NULL;
    float *z_dec_cat = ws->z_core_cat;
    float ij_sa = 0.0f;
    if (use_ijepa) {
        size_t MDt = (size_t)M_total * (size_t)D;
        ij_raw_cat  = ama10_alloc_f32(MDt);
        ij_n_cat    = ama10_alloc_f32(MDt);
        ij_inv_cat  = ama10_alloc_f32((size_t)M_total);
        ij_proj_cat = ama10_alloc_f32(MDt);
        z_dec_cat   = ama10_alloc_f32(MDt);
        ama10_linear_forward(ij_raw_cat, ws->z_core_cat, m->w_jepa, NULL, M_total, D, D, 0, 0);
        ama10_l2norm_forward(ij_n_cat, ij_inv_cat, ij_raw_cat, M_total, D, 1e-6f);
        ama10_linear_forward(ij_proj_cat, ij_n_cat, m->w_jepa_inj, NULL, M_total, D, D, 0, 0);
        ij_sa = tanhf(m->alpha_jepa[0]);
        for (size_t i = 0; i < MDt; ++i) z_dec_cat[i] = ws->z_core_cat[i] + ij_sa * ij_proj_cat[i];
    }

    /* Stage 3A: Parallel EMA Dechunking -> Stage 3B: Batched RTX 4050 GPU Byte-GDN Decoder */
#ifdef AMA10_USE_OPENMP
    #pragma omp parallel for num_threads(n_workers) schedule(dynamic) if(B > 1)
#endif
    for (b = 0; b < B; ++b) {
        ama10_chunker_decode(&m->chunker, &ws->chunk_caches[b],
                             z_dec_cat      + (size_t)M_offsets[b] * D,
                             ws->u_dec_cat  + (size_t)T_offsets[b] * D);
    }
    ama10_core_forward_batched(&m->byte_dec, &ws->byte_dec_cache, ws->u_dec_cat, ws->o_out_cat,
                               T_list, T_offsets, B, T_total, 1);

    ama10_linear_forward(ws->logits_cat, ws->o_out_cat, m->w_lm, NULL, T_total, D, V, 0, 0);

    int use_mtp = (m->cfg.mtp_loss_weight > 0.0f) ? 1 : 0;
    float *logits_m2   = use_mtp ? ama10_alloc_f32((size_t)T_total * (size_t)V) : NULL;
    float *logits_m3   = use_mtp ? ama10_alloc_f32((size_t)T_total * (size_t)V) : NULL;
    float *dlogits_m2  = (use_mtp && run_backward) ? ama10_alloc_f32((size_t)T_total * (size_t)V) : NULL;
    float *dlogits_m3  = (use_mtp && run_backward) ? ama10_alloc_f32((size_t)T_total * (size_t)V) : NULL;
    if (use_mtp) {
        ama10_linear_forward(logits_m2, ws->o_out_cat, m->w_mtp2, NULL, T_total, D, V, 0, 0);
        ama10_linear_forward(logits_m3, ws->o_out_cat, m->w_mtp3, NULL, T_total, D, V, 0, 0);
    }

    float *do_out_cat  = run_backward ? ama10_alloc_f32((size_t)T_total * (size_t)D) : NULL;
    float *dlogits_cat = run_backward ? ama10_alloc_f32((size_t)T_total * (size_t)V) : NULL;
    float *dz_core_cat = run_backward ? ama10_alloc_f32((size_t)M_total * (size_t)D) : NULL;
    float *dz_chunk_cat= run_backward ? ama10_alloc_f32((size_t)M_total * (size_t)D) : NULL;

    double sum_tot = 0.0, sum_txt = 0.0, sum_mtp = 0.0, sum_vis = 0.0, sum_aud = 0.0, sum_3d = 0.0, sum_jepa = 0.0, sum_rat = 0.0;
    int cnt_vis = 0, cnt_aud = 0, cnt_3d = 0;

    /* Stage 4: Parallel Text CE + MTP-3 + PSC-SRRF Vision/Audio/3D Flow across B items */
#ifdef AMA10_USE_OPENMP
    #pragma omp parallel for num_threads(n_workers) schedule(dynamic) \
        reduction(+:sum_tot,sum_txt,sum_mtp,sum_vis,sum_aud,sum_3d,sum_jepa,sum_rat,cnt_vis,cnt_aud,cnt_3d) if(B > 1)
#endif
    for (b = 0; b < B; ++b) {
        int tid = 0;
#ifdef AMA10_USE_OPENMP
        tid = omp_get_thread_num();
#endif
        if (tid >= n_workers) tid = 0;
        AMA10Model *wk = &workers[tid];
        const AMA10BatchItem *it = &items[b];
        int Tb   = it->T;
        int Mb   = M_list[b];
        int toff = T_offsets[b];
        int moff = M_offsets[b];

        const float *logits_b = ws->logits_cat + (size_t)toff * V;
        const float *o_out_b  = ws->o_out_cat  + (size_t)toff * D;
        float       *dlog_b   = run_backward ? (dlogits_cat + (size_t)toff * V) : NULL;
        float       *do_b     = run_backward ? (do_out_cat  + (size_t)toff * D) : NULL;

        float txt_l = 0.0f, mtp_l = 0.0f, vis_l = 0.0f, aud_l = 0.0f, g3_l = 0.0f, jepa_l = 0.0f;
        int valid_text = 0;
        if (it->target_tokens) {
            txt_l = ama10_ce_t2bkd_forward_backward(
                dlog_b, logits_b, it->target_tokens, it->role, Tb, V,
                it->kd_toks, it->kd_probs, it->kd_len, it->kd_k, it->kd_alpha,
                &valid_text);
            if (use_mtp && Tb > 2 && valid_text > 2) {
                int *tgt2 = (int *)malloc((size_t)Tb * sizeof(int));
                int *tgt3 = (int *)malloc((size_t)Tb * sizeof(int));
                for (int t = 0; t < Tb; ++t) {
                    tgt2[t] = (t + 1 < Tb && it->target_tokens[t] >= 0 && it->target_tokens[t + 1] >= 0)
                            ? it->target_tokens[t + 1] : -1;
                    tgt3[t] = (t + 2 < Tb && it->target_tokens[t] >= 0 && it->target_tokens[t + 1] >= 0 && it->target_tokens[t + 2] >= 0)
                            ? it->target_tokens[t + 2] : -1;
                }
                int v2 = 0, v3 = 0;
                float *dm2 = run_backward ? (dlogits_m2 + (size_t)toff * V) : NULL;
                float *dm3 = run_backward ? (dlogits_m3 + (size_t)toff * V) : NULL;
                float ce2 = ama10_cross_entropy_forward_backward(dm2, logits_m2 + (size_t)toff * V, tgt2, Tb, V, &v2);
                float ce3 = ama10_cross_entropy_forward_backward(dm3, logits_m3 + (size_t)toff * V, tgt3, Tb, V, &v3);
                float mw = 0.5f * m->cfg.mtp_loss_weight;
                if (run_backward && v2 > 0) for (size_t i = 0; i < (size_t)Tb * (size_t)V; ++i) dm2[i] *= mw;
                if (run_backward && v3 > 0) for (size_t i = 0; i < (size_t)Tb * (size_t)V; ++i) dm3[i] *= mw;
                mtp_l = 0.5f * (ce2 + ce3);
                free(tgt2); free(tgt3);
            }
        }

        AMA10Rng local_rng;
        uint64_t fseed = flow_seeds ? flow_seeds[b] : (uint64_t)(b + 1) * 131ULL;
        ama10_rng_seed(&local_rng, fseed ? fseed : 17ULL);

        int n_vis = 0, n_aud = 0, n_3d = 0;
        if (!m->cfg.use_transfusion) {
            for (int t = 0; t < Tb; ++t) {
                if (it->vis_has_target   && it->vis_has_target[t]   && it->vis_target)   n_vis++;
                if (it->aud_has_target   && it->aud_has_target[t]   && it->aud_target)   n_aud++;
                if (it->geo3d_has_target && it->geo3d_has_target[t] && it->geo3d_target) n_3d++;
            }
        }
        if (n_vis > 0) {
            float *noise   = ama10_alloc_f32((size_t)Pv);
            float *vt_spec = ama10_alloc_f32((size_t)Pv);
            float inv_nv = 1.0f / (float)n_vis;
            float sv = 0.0f;
            int v_start = -1, v_p = 0;
            for (int t = 0; t < Tb; ++t) {
                if (!(it->vis_has_target && it->vis_has_target[t])) continue;
                if (v_start < 0 || !(it->mod && it->mod[t] == AMA10_MOD_VISION)) {
                    v_start = t;
                    v_p = 0;
                } else {
                    v_p++;
                }
                float tau = 0.85f * ama10_rng_uniform(&local_rng);
                for (int i = 0; i < Pv; ++i) noise[i] = ama10_rng_normal(&local_rng);
                if (use_vdct) ama10_vision_patch_to_dct(it->vis_target + (size_t)t * Pv, vt_spec, vside);
                else memcpy(vt_spec, it->vis_target + (size_t)t * Pv, (size_t)Pv * sizeof(float));
                int vgw = (Pv >= 192) ? 16 : 4;
                int p1 = vis_raster_left_idx(v_p, vgw);
                int p2 = vis_raster_top_idx(v_p, vgw);
                int t1 = v_start + p1 + 1;
                int t2 = v_start + p2 + 1;
                const float *prev_vs  = (p1 >= 0 && t1 >= 0 && t1 < Tb && it->mod &&
                                         it->mod[t1] == AMA10_MOD_VISION && it->vis_in)
                                      ? (ws->vis_spec_cat + (size_t)(toff + t1) * Pv) : NULL;
                const float *prev2_vs = (p2 >= 0 && t2 >= 0 && t2 < Tb && it->mod &&
                                         it->mod[t2] == AMA10_MOD_VISION && it->vis_in)
                                      ? (ws->vis_spec_cat + (size_t)(toff + t2) * Pv) : NULL;
                sv += flow_head_step(&wk->vis_flow, vt_spec, o_out_b + (size_t)t * D,
                                     prev_vs, prev2_vs, AMA10_DF_SIGMA_VIS,
                                     tau, noise, inv_nv, run_backward,
                                     run_backward ? (do_b + (size_t)t * D) : NULL);
            }
            vis_l = sv * inv_nv;
            sum_vis += vis_l;
            cnt_vis++;
            free(noise); free(vt_spec);
        }
        if (n_aud > 0) {
            float *noise   = ama10_alloc_f32((size_t)Pa);
            float *at_spec = ama10_alloc_f32((size_t)Pa);
            float inv_na = 1.0f / (float)n_aud;
            float sa = 0.0f;
            for (int t = 0; t < Tb; ++t) {
                if (!(it->aud_has_target && it->aud_has_target[t])) continue;
                float tau = 0.85f * ama10_rng_uniform(&local_rng);
                for (int i = 0; i < Pa; ++i) noise[i] = ama10_rng_normal(&local_rng);
                ama10_dct1d_ortho(it->aud_target + (size_t)t * Pa, at_spec, Pa);
                const float *prev_as = (it->mod && it->mod[t] == AMA10_MOD_AUDIO && it->aud_in)
                                     ? (ws->aud_spec_cat + (size_t)(toff + t) * Pa) : NULL;
                const float *prev2_as = (t >= 1 && it->mod && it->mod[t] == AMA10_MOD_AUDIO &&
                                         it->mod[t - 1] == AMA10_MOD_AUDIO && it->aud_in)
                                      ? (ws->aud_spec_cat + (size_t)(toff + t - 1) * Pa) : NULL;
                float aud_df = (Pa == 64) ? 0.025f : AMA10_DF_SIGMA_AUD;
                sa += flow_head_step(&wk->aud_flow, at_spec, o_out_b + (size_t)t * D,
                                     prev_as, prev2_as, aud_df,
                                     tau, noise, inv_na, run_backward,
                                     run_backward ? (do_b + (size_t)t * D) : NULL);
            }
            aud_l = sa * inv_na;
            sum_aud += aud_l;
            cnt_aud++;
            free(noise); free(at_spec);
        }
        if (n_3d > 0) {
            float *noise   = ama10_alloc_f32((size_t)P3d);
            float *gt_spec = ama10_alloc_f32((size_t)P3d);
            float inv_n3 = 1.0f / (float)n_3d;
            float s3 = 0.0f;
            for (int t = 0; t < Tb; ++t) {
                if (!(it->geo3d_has_target && it->geo3d_has_target[t])) continue;
                float tau = 0.85f * ama10_rng_uniform(&local_rng);
                for (int i = 0; i < P3d; ++i) noise[i] = ama10_rng_normal(&local_rng);
                if (use_3dct) ama10_geo3d_patch_to_dct(it->geo3d_target + (size_t)t * P3d, gt_spec, n3d_pts);
                else memcpy(gt_spec, it->geo3d_target + (size_t)t * P3d, (size_t)P3d * sizeof(float));
                const float *prev_3s = (it->mod && it->mod[t] == AMA10_MOD_3D && it->geo3d_in)
                                     ? (ws->geo3d_spec_cat + (size_t)(toff + t) * P3d) : NULL;
                const float *prev2_3s = (t >= 1 && it->mod && it->mod[t] == AMA10_MOD_3D &&
                                         it->mod[t - 1] == AMA10_MOD_3D && it->geo3d_in)
                                      ? (ws->geo3d_spec_cat + (size_t)(toff + t - 1) * P3d) : NULL;
                s3 += flow_head_step(&wk->geo3d_flow, gt_spec, o_out_b + (size_t)t * D,
                                     prev_3s, prev2_3s, AMA10_DF_SIGMA_3D,
                                     tau, noise, inv_n3, run_backward,
                                     run_backward ? (do_b + (size_t)t * D) : NULL);
            }
            g3_l = s3 * inv_n3;
            sum_3d += g3_l;
            cnt_3d++;
            free(noise); free(gt_spec);
        }

        /* Latent Chunk JEPA forward loss (backward deferred after decode_backward!) */
        int jepa_pairs = (Mb > 1 && m->cfg.jepa_loss_weight > 0.0f) ? (Mb - 1) : 0;
        if (jepa_pairs > 0) {
            const float *zcore_b = ws->z_core_cat + (size_t)moff * D;
            float *jp_raw = ama10_alloc_f32((size_t)jepa_pairs * (size_t)D);
            float *jp_n   = ama10_alloc_f32((size_t)jepa_pairs * (size_t)D);
            float *jt_n   = ama10_alloc_f32((size_t)jepa_pairs * (size_t)D);
            ama10_linear_forward(jp_raw, zcore_b, m->w_jepa, NULL, jepa_pairs, D, D, 0, 0);
            ama10_l2norm_forward(jp_n, NULL, jp_raw, jepa_pairs, D, 1e-6f);
            ama10_l2norm_forward(jt_n, NULL, ws->chunk_caches[b].z_chunk + (size_t)D, jepa_pairs, D, 1e-6f);
            double js = 0.0;
            for (int p = 0; p < jepa_pairs; ++p) {
                float cv = 0.0f;
                for (int d = 0; d < D; ++d) cv += jp_n[(size_t)p * D + d] * jt_n[(size_t)p * D + d];
                js += (double)(1.0f - cv);
            }
            jepa_l = (float)(js / (double)jepa_pairs);
            free(jp_raw); free(jp_n); free(jt_n);
        }

        float tot_l = txt_l + m->cfg.mtp_loss_weight * mtp_l + vis_l + aud_l + g3_l
                    + m->cfg.jepa_loss_weight * jepa_l
                    + m->cfg.ratio_loss_weight * ws->chunk_caches[b].ratio_loss;
        sum_tot  += tot_l;
        sum_txt  += txt_l;
        sum_mtp  += mtp_l;
        sum_jepa += jepa_l;
        sum_rat  += ws->chunk_caches[b].actual_ratio;
    }

    /* Stage 4B: Thread-Safe GPU-Accelerated Parallel Spectral-Transfusion Flow on master thread */
    if (m->cfg.use_transfusion) {
        for (int bi = 0; bi < B; ++bi) {
            const AMA10BatchItem *it = &items[bi];
            int Tb = it->T;
            int toff = T_offsets[bi];
            int n_vis = 0, n_aud = 0, n_3d = 0;
            for (int t = 0; t < Tb; ++t) {
                if (it->vis_has_target   && it->vis_has_target[t]   && it->vis_target)   n_vis++;
                if (it->aud_has_target   && it->aud_has_target[t]   && it->aud_target)   n_aud++;
                if (it->geo3d_has_target && it->geo3d_has_target[t] && it->geo3d_target) n_3d++;
            }
            if (n_vis == 0 && n_aud == 0 && n_3d == 0) continue;
            AMA10Rng local_rng;
            uint64_t fseed = flow_seeds ? flow_seeds[bi] : (uint64_t)(bi + 1) * 131ULL;
            ama10_rng_seed(&local_rng, fseed ? fseed : 17ULL);
            const float *o_out_b = ws->o_out_cat + (size_t)toff * D;
            float       *do_b    = run_backward ? (do_out_cat + (size_t)toff * D) : NULL;
            if (n_vis > 0) {
                int vctx = (Pv >= 192 && n_vis >= 144) ? 64 : (n_vis / 2);
                float vl = run_item_transfusion(&m->vis_tf, it, o_out_b, do_b,
                                                it->vis_target, it->vis_has_target, Pv, D, n_vis, vctx,
                                                &local_rng, run_backward);
                sum_vis += vl; sum_tot += vl; cnt_vis++;
            }
            if (n_aud > 0) {
                int actx = (Pa == 64 && n_aud >= 16) ? 8 : (n_aud / 4);
                float al = run_item_transfusion(&m->aud_tf, it, o_out_b, do_b,
                                                it->aud_target, it->aud_has_target, Pa, D, n_aud, actx,
                                                &local_rng, run_backward);
                sum_aud += al; sum_tot += al; cnt_aud++;
            }
            if (n_3d > 0) {
                int gctx = (n_3d >= 8) ? 4 : (n_3d / 4);
                float gl = run_item_transfusion(&m->geo3d_tf, it, o_out_b, do_b,
                                                it->geo3d_target, it->geo3d_has_target, P3d, D, n_3d, gctx,
                                                &local_rng, run_backward);
                sum_3d += gl; sum_tot += gl; cnt_3d++;
            }
        }
    }

    /* Stage 5: Full Batched Analytical Backward Pass (skipped entirely when --freeze-core is active!) */
    if (run_backward && !g_ama10_freeze_core) {
        /* 5A. Batched RTX 4050 GPU LM + MTP-3 Heads Backward -> Byte-GDN Decoder Backward */
        ama10_linear_backward(do_out_cat, m->dw_lm, NULL, dlogits_cat, ws->o_out_cat, m->w_lm,
                              T_total, D, V, 0, 0);
        if (use_mtp) {
            ama10_linear_backward(do_out_cat, m->dw_mtp2, NULL, dlogits_m2, ws->o_out_cat, m->w_mtp2,
                                  T_total, D, V, 0, 0);
            ama10_linear_backward(do_out_cat, m->dw_mtp3, NULL, dlogits_m3, ws->o_out_cat, m->w_mtp3,
                                  T_total, D, V, 0, 0);
        }

        float *du_dec_cat   = ama10_alloc_f32((size_t)T_total * (size_t)D);
        float *dx_benc_cat  = ama10_alloc_f32((size_t)T_total * (size_t)D);
        float *dx_in_cat    = ama10_alloc_f32((size_t)T_total * (size_t)D);
        float *de_local_cat = ama10_alloc_f32((size_t)T_total * (size_t)D);
        float *ddelta_cat   = ama10_alloc_f32((size_t)T_total * (size_t)D);
        float *dp_accum_cat = ama10_alloc_f32((size_t)T_total);

        ama10_core_backward_batched(&m->byte_dec, &ws->byte_dec_cache, ws->u_dec_cat,
                                    do_out_cat, du_dec_cat, T_list, T_offsets, B, T_total);

        /* 5B. Parallel Dechunk Backward + JEPA Backward across B items */
        float *dz_dec_cat = use_ijepa ? ama10_alloc_f32((size_t)M_total * (size_t)D) : dz_core_cat;
#ifdef AMA10_USE_OPENMP
        #pragma omp parallel for num_threads(n_workers) schedule(dynamic) if(B > 1)
#endif
        for (b = 0; b < B; ++b) {
            int tid = 0;
#ifdef AMA10_USE_OPENMP
            tid = omp_get_thread_num();
#endif
            if (tid >= n_workers) tid = 0;
            AMA10Model *wk = &workers[tid];
            int Mb   = M_list[b];
            int toff = T_offsets[b];
            int moff = M_offsets[b];
            const float *zdec_b  = z_dec_cat      + (size_t)moff * D;
            const float *zcore_b = ws->z_core_cat + (size_t)moff * D;
            float       *dzd_b   = dz_dec_cat     + (size_t)moff * D;

            ama10_chunker_decode_backward(&wk->chunker, &ws->chunk_caches[b], zdec_b,
                                          du_dec_cat + (size_t)toff * D,
                                          dzd_b,
                                          de_local_cat + (size_t)toff * D,
                                          ddelta_cat   + (size_t)toff * D,
                                          dp_accum_cat + (size_t)toff);

            if (!use_ijepa) {
                int jepa_pairs = (Mb > 1 && m->cfg.jepa_loss_weight > 0.0f) ? (Mb - 1) : 0;
                if (jepa_pairs > 0) {
                    float *jp_raw = ama10_alloc_f32((size_t)jepa_pairs * (size_t)D);
                    float *jp_n   = ama10_alloc_f32((size_t)jepa_pairs * (size_t)D);
                    float *jp_inv = ama10_alloc_f32((size_t)jepa_pairs);
                    float *jt_n   = ama10_alloc_f32((size_t)jepa_pairs * (size_t)D);
                    float *dj_n   = ama10_alloc_f32((size_t)jepa_pairs * (size_t)D);
                    float *dj_raw = ama10_alloc_f32((size_t)jepa_pairs * (size_t)D);

                    ama10_linear_forward(jp_raw, zcore_b, m->w_jepa, NULL, jepa_pairs, D, D, 0, 0);
                    ama10_l2norm_forward(jp_n, jp_inv, jp_raw, jepa_pairs, D, 1e-6f);
                    ama10_l2norm_forward(jt_n, NULL, ws->chunk_caches[b].z_chunk + (size_t)D, jepa_pairs, D, 1e-6f);
                    float jscale = -m->cfg.jepa_loss_weight / (float)jepa_pairs;
                    for (size_t i = 0; i < (size_t)jepa_pairs * (size_t)D; ++i) dj_n[i] = jscale * jt_n[i];
                    ama10_l2norm_backward(dj_raw, dj_n, jp_n, jp_inv, jepa_pairs, D);
                    ama10_linear_backward(dzd_b, wk->dw_jepa, NULL, dj_raw, zcore_b, m->w_jepa,
                                          jepa_pairs, D, D, 0, 0);
                    free(jp_raw); free(jp_n); free(jp_inv); free(jt_n); free(dj_n); free(dj_raw);
                }
            }
        }
        if (use_ijepa) {
            size_t MDt = (size_t)M_total * (size_t)D;
            memcpy(dz_core_cat, dz_dec_cat, MDt * sizeof(float));
            double dot_a = 0.0;
            float *d_proj     = ama10_alloc_f32(MDt);
            float *dj_n_all   = ama10_alloc_f32(MDt);
            float *dj_raw_all = ama10_alloc_f32(MDt);
            for (size_t i = 0; i < MDt; ++i) {
                dot_a += (double)dz_dec_cat[i] * (double)ij_proj_cat[i];
                d_proj[i] = ij_sa * dz_dec_cat[i];
            }
            m->dalpha_jepa[0] += (float)((1.0 - (double)ij_sa * (double)ij_sa) * dot_a);
            ama10_linear_backward(dj_n_all, m->dw_jepa_inj, NULL, d_proj, ij_n_cat, m->w_jepa_inj, M_total, D, D, 0, 0);
            for (int bb = 0; bb < B; ++bb) {
                int Mb = M_list[bb];
                int moff = M_offsets[bb];
                int jepa_pairs = (Mb > 1 && m->cfg.jepa_loss_weight > 0.0f) ? (Mb - 1) : 0;
                if (jepa_pairs > 0) {
                    float *jt_n = ama10_alloc_f32((size_t)jepa_pairs * (size_t)D);
                    ama10_l2norm_forward(jt_n, NULL, ws->chunk_caches[bb].z_chunk + (size_t)D, jepa_pairs, D, 1e-6f);
                    float jscale = -m->cfg.jepa_loss_weight / (float)jepa_pairs;
                    float *dst_j = dj_n_all + (size_t)moff * D;
                    for (size_t i = 0; i < (size_t)jepa_pairs * (size_t)D; ++i) dst_j[i] += jscale * jt_n[i];
                    free(jt_n);
                }
            }
            ama10_l2norm_backward(dj_raw_all, dj_n_all, ij_n_cat, ij_inv_cat, M_total, D);
            ama10_linear_backward(dz_core_cat, m->dw_jepa, NULL, dj_raw_all, ws->z_core_cat, m->w_jepa, M_total, D, D, 0, 0);
            free(d_proj); free(dj_n_all); free(dj_raw_all); free(dz_dec_cat);
        }

        /* 5C. Ragged-Batched RTX 4050 GPU Recurrent Concept Core Backward */
#ifdef AMA10_USE_OPENMP
        if (prof) tp4 = omp_get_wtime();
#endif
        ama10_core_backward_batched(&m->core, &ws->core_cache, ws->z_chunk_cat,
                                    dz_core_cat, dz_chunk_cat, M_list, M_offsets, B, M_total);
#ifdef AMA10_USE_OPENMP
        if (prof) tp5 = omp_get_wtime();
#endif

        /* 5D. Parallel Chunker Encode Backward -> Batched RTX 4050 GPU Byte-GDN Encoder Backward */
#ifdef AMA10_USE_OPENMP
        #pragma omp parallel for num_threads(n_workers) schedule(dynamic) if(B > 1)
#endif
        for (b = 0; b < B; ++b) {
            int tid = 0;
#ifdef AMA10_USE_OPENMP
            tid = omp_get_thread_num();
#endif
            if (tid >= n_workers) tid = 0;
            AMA10Model *wk = &workers[tid];
            int toff = T_offsets[b];
            int moff = M_offsets[b];
            ama10_chunker_encode_backward(&wk->chunker, &ws->chunk_caches[b],
                                          ws->x_benc_cat + (size_t)toff * D,
                                          dz_chunk_cat   + (size_t)moff * D,
                                          de_local_cat   + (size_t)toff * D,
                                          ddelta_cat     + (size_t)toff * D,
                                          dp_accum_cat   + (size_t)toff,
                                          dx_benc_cat    + (size_t)toff * D);
        }

        ama10_core_backward_batched(&m->byte_enc, &ws->byte_enc_cache, ws->x_in_cat,
                                    dx_benc_cat, dx_in_cat, T_list, T_offsets, B, T_total);

        /* 5E. Parallel Input Encoder Backward across B items */
#ifdef AMA10_USE_OPENMP
        #pragma omp parallel for num_threads(n_workers) schedule(dynamic) if(B > 1)
#endif
        for (b = 0; b < B; ++b) {
            int tid = 0;
#ifdef AMA10_USE_OPENMP
            tid = omp_get_thread_num();
#endif
            if (tid >= n_workers) tid = 0;
            AMA10Model *wk = &workers[tid];
            const AMA10BatchItem *it = &items[b];
            int Tb   = it->T;
            int toff = T_offsets[b];
            const float *dx_in = dx_in_cat + (size_t)toff * D;
            const float *vsp_b = ws->vis_spec_cat   + (size_t)toff * Pv;
            const float *asp_b = ws->aud_spec_cat   + (size_t)toff * Pa;
            const float *g3p_b = ws->geo3d_spec_cat + (size_t)toff * P3d;
            for (int t = 0; t < Tb; ++t) {
                int mod  = it->mod  ? (it->mod[t]  % AMA10_NUM_MODS) : AMA10_MOD_TEXT;
                int role = it->role ? (it->role[t] % 4) : AMA10_ROLE_RAW;
                const float *dxt = dx_in + (size_t)t * D;
                float *dme = wk->dembed_mod  + (size_t)mod  * D;
                float *dre = wk->dembed_role + (size_t)role * D;
                for (int d = 0; d < D; ++d) {
                    dme[d] += dxt[d];
                    dre[d] += dxt[d];
                }
                if (mod == AMA10_MOD_VISION && it->vis_in) {
                    ama10_linear_backward(NULL, wk->dw_vis_in, wk->db_vis_in, dxt,
                                          vsp_b + (size_t)t * Pv, m->w_vis_in, 1, Pv, D, 0, 0);
                } else if (mod == AMA10_MOD_AUDIO && it->aud_in) {
                    ama10_linear_backward(NULL, wk->dw_aud_in, wk->db_aud_in, dxt,
                                          asp_b + (size_t)t * Pa, m->w_aud_in, 1, Pa, D, 0, 0);
                } else if (mod == AMA10_MOD_3D && it->geo3d_in) {
                    ama10_linear_backward(NULL, wk->dw_3d_in, wk->db_3d_in, dxt,
                                          g3p_b + (size_t)t * P3d, m->w_3d_in, 1, P3d, D, 0, 0);
                } else {
                    int tok = it->tokens ? it->tokens[t] : AMA10_TOK_BOS;
                    if (tok < 0 || tok >= V) tok = 0;
                    float *deb = wk->dembed_byte + (size_t)tok * D;
                    for (int d = 0; d < D; ++d) deb[d] += dxt[d];
                    if (wk->dembed_ng2 && t >= 1 && (!it->mod || it->mod[t - 1] == AMA10_MOD_TEXT)) {
                        int p1 = it->tokens ? it->tokens[t - 1] : AMA10_TOK_BOS;
                        uint32_t h2 = fnv1a_ng2(p1, tok, m->cfg.ngram2_buckets);
                        float *de2 = wk->dembed_ng2 + (size_t)h2 * D;
                        for (int d = 0; d < D; ++d) de2[d] += 0.35f * dxt[d];
                        if (wk->dembed_ng3 && t >= 2 && (!it->mod || it->mod[t - 2] == AMA10_MOD_TEXT)) {
                            int p2 = it->tokens ? it->tokens[t - 2] : AMA10_TOK_BOS;
                            uint32_t h3 = fnv1a_ng3(p2, p1, tok, m->cfg.ngram3_buckets);
                            float *de3 = wk->dembed_ng3 + (size_t)h3 * D;
                            for (int d = 0; d < D; ++d) de3[d] += 0.35f * dxt[d];
                        }
                    }
                }
            }
        }

        /* 5F. Zero-waste parallel reduce ONLY worker-touched grads into master & scale by 1/B */
        float inv_B = 1.0f / (float)B;
        int n_params = (int)m->params.count;
        int pi;
#ifdef AMA10_USE_OPENMP
        #pragma omp parallel for schedule(dynamic) if(m->params.total_numel > 65536)
#endif
        for (pi = 0; pi < n_params; ++pi) {
            float *dst = m->params.items[pi].grad;
            size_t n = m->params.items[pi].numel;
            if (is_batched_worker_param(m->params.items[pi].name)) {
                for (int w = 0; w < n_workers; ++w) {
                    const float *src = workers[w].params.items[pi].grad;
                    for (size_t j = 0; j < n; ++j) dst[j] += src[j];
                }
            }
            for (size_t j = 0; j < n; ++j) dst[j] *= inv_B;
        }

        free(du_dec_cat);
        free(dx_benc_cat);
        free(dx_in_cat);
        free(de_local_cat);
        free(ddelta_cat);
        free(dp_accum_cat);
#ifdef AMA10_USE_OPENMP
        if (prof) {
            tp6 = omp_get_wtime();
            printf("      [STAGES] zero=%.0fms enc=%.0fms core_f=%.0fms mid=%.0fms core_b=%.0fms tail+red=%.0fms\n",
                   (tp1-tp0)*1000.0, (tp2-tp1)*1000.0, (tp3-tp2)*1000.0,
                   (tp4-tp3)*1000.0, (tp5-tp4)*1000.0, (tp6-tp5)*1000.0);
            fflush(stdout);
        }
#endif
    }

    avg.total_loss         = (float)(sum_tot / (double)B);
    avg.text_ce_loss       = (float)(sum_txt / (double)B);
    avg.mtp_loss           = (float)(sum_mtp / (double)B);
    avg.jepa_loss          = (float)(sum_jepa / (double)B);
    avg.vision_flow_loss   = cnt_vis > 0 ? (float)(sum_vis / (double)cnt_vis) : 0.0f;
    avg.audio_flow_loss    = cnt_aud > 0 ? (float)(sum_aud / (double)cnt_aud) : 0.0f;
    avg.geo3d_flow_loss    = cnt_3d  > 0 ? (float)(sum_3d  / (double)cnt_3d)  : 0.0f;
    avg.actual_chunk_ratio = (float)(sum_rat / (double)B);
    avg.n_chunks           = M_total / B;
    if (run_backward && g_ama10_freeze_core) {
        /* Scale Transfusion head gradients by 1/B cleanly while keeping all Core grads strictly 0 */
        float inv_b = 1.0f / (float)B;
        for (size_t pi = 0; pi < m->params.count; ++pi) {
            if (strncmp(m->params.items[pi].name, "tf.", 3) == 0) {
                float *gp = m->params.items[pi].grad;
                size_t nn = m->params.items[pi].numel;
                for (size_t j = 0; j < nn; ++j) gp[j] *= inv_b;
            }
        }
    }
    if (out_vis_cnt) *out_vis_cnt = cnt_vis;
    if (out_aud_cnt) *out_aud_cnt = cnt_aud;
    if (out_sum_T)   *out_sum_T   = T_total;
    if (out_sum_M)   *out_sum_M   = M_total;

    free(T_list); free(T_offsets); free(M_list); free(M_offsets);
    if (use_ijepa) { free(ij_raw_cat); free(ij_n_cat); free(ij_inv_cat); free(ij_proj_cat); free(z_dec_cat); }
    free(logits_m2); free(logits_m3); free(dlogits_m2); free(dlogits_m3);
    free(do_out_cat); free(dlogits_cat); free(dz_core_cat); free(dz_chunk_cat);
    return avg;
}

/* ---------------- Any-to-Any Generation (Text / Image PPM / Audio WAV) ---------------- */

static int sample_from_logits(const float *logits, int V, float temp, AMA10Rng *rng) {
    if (temp <= 1e-4f) {
        int best = 0;
        for (int i = 1; i < V; ++i) if (logits[i] > logits[best]) best = i;
        return best;
    }
    float max_v = logits[0];
    for (int i = 1; i < V; ++i) if (logits[i] > max_v) max_v = logits[i];

    float *probs = ama10_alloc_f32((size_t)V);
    float sum = 0.0f;
    for (int i = 0; i < V; ++i) {
        probs[i] = expf((logits[i] - max_v) / temp);
        sum += probs[i];
    }
    float r = ama10_rng_uniform(rng) * sum;
    float cdf = 0.0f;
    int chosen = V - 1;
    for (int i = 0; i < V; ++i) {
        cdf += probs[i];
        if (cdf >= r) { chosen = i; break; }
    }
    free(probs);
    return chosen;
}

int ama10_generate_text(AMA10Model *m, const char *prompt_utf8,
                        char *out_utf8, int max_out_bytes,
                        int max_new_bytes, float temperature,
                        int recurrent_steps, uint64_t seed) {
    AMA10Rng rng;
    ama10_rng_seed(&rng, seed ? seed : 42ULL);

    int max_T = m->cfg.max_seq_len;
    int *toks = (int *)calloc((size_t)max_T, sizeof(int));
    int *mods = (int *)calloc((size_t)max_T, sizeof(int));
    int n = ama10_utf8_encode(prompt_utf8, toks, max_T - 1, 1, 0);

    int gen_start = n;
    for (int step = 0; step < max_new_bytes && n < max_T; ++step) {
        AMA10BatchItem item;
        memset(&item, 0, sizeof(item));
        item.T = n;
        item.mod = mods;
        item.tokens = toks;
        ama10_model_forward_backward(m, &item, recurrent_steps, 0, 0);

        const float *last_logits = m->logits_buf + (size_t)(n - 1) * m->cfg.vocab_size;
        int next_tok = sample_from_logits(last_logits, m->cfg.vocab_size, temperature, &rng);
        if (next_tok == AMA10_TOK_EOS) break;
        toks[n++] = next_tok;
    }

    int written = ama10_utf8_decode(toks + gen_start, n - gen_start, out_utf8, max_out_bytes);
    free(toks);
    free(mods);
    return written;
}

int ama10_generate_image_ppm(AMA10Model *m, const char *prompt_utf8,
                             int grid_w, int grid_h, int patch_side,
                             int recurrent_steps, int flow_steps,
                             uint64_t seed, const char *ppm_path) {
    if (patch_side * patch_side * 3 != m->cfg.vision_patch_dim) return -1;
    AMA10Rng rng;
    ama10_rng_seed(&rng, seed ? seed : 101ULL);

    int max_T = m->cfg.max_seq_len;
    int n_patches = grid_w * grid_h;
    int Pv = m->cfg.vision_patch_dim;
    int D  = m->cfg.d_model;

    int   *toks = (int *)calloc((size_t)max_T, sizeof(int));
    int   *mods = (int *)calloc((size_t)max_T, sizeof(int));
    float *vis  = ama10_alloc_f32((size_t)max_T * (size_t)Pv);

    int n = ama10_utf8_encode(prompt_utf8, toks, max_T - n_patches - 2, 1, 0);
    float *patches   = ama10_alloc_f32((size_t)n_patches * (size_t)Pv);
    float *all_specs = ama10_alloc_f32((size_t)n_patches * (size_t)Pv);

    if (m->cfg.use_transfusion && m->vis_tf.enabled) {
        /* 2026.12.30 Parallel 2D-Transfusion 1080P Generation: 1 Core pass + 12 parallel ODE steps! */
        AMA10BatchItem item;
        memset(&item, 0, sizeof(item));
        item.T = n;
        item.mod = mods;
        item.tokens = toks;
        ama10_model_forward_backward(m, &item, recurrent_steps, 0, 0);
        int ode_steps = flow_steps >= 16 ? flow_steps : 16;
        ama10_transfusion_sample(&m->vis_tf, NULL, NULL, n_patches,
                                 m->o_out_buf, n, patches, ode_steps, &rng);
    } else {
        toks[n++] = AMA10_TOK_IMG_START;
        for (int p = 0; p < n_patches && n < max_T; ++p) {
            AMA10BatchItem item;
            memset(&item, 0, sizeof(item));
            item.T = n;
            item.mod = mods;
            item.tokens = toks;
            item.vis_in = vis;
            ama10_model_forward_backward(m, &item, recurrent_steps, 0, 0);

            const float *cond = m->o_out_buf + (size_t)(n - 1) * D;
            float *patch_out = patches + (size_t)p * Pv;
            float *spec_dst  = all_specs + (size_t)p * Pv;
            int p1_idx = vis_raster_left_idx(p, grid_w);
            int p2_idx = vis_raster_top_idx(p, grid_w);
            const float *p1_s = p1_idx >= 0 ? (all_specs + (size_t)p1_idx * Pv) : NULL;
            const float *p2_s = p2_idx >= 0 ? (all_specs + (size_t)p2_idx * Pv) : NULL;
            ama10_flow_sample(&m->vis_flow, cond, p1_s, p2_s, spec_dst, flow_steps, &rng);
            ama10_vision_dct_to_patch(spec_dst, patch_out, patch_side);
            for (int j = 0; j < Pv; ++j) {
                if (patch_out[j] < -1.0f) patch_out[j] = -1.0f;
                if (patch_out[j] >  1.0f) patch_out[j] =  1.0f;
            }
            ama10_vision_patch_to_dct(patch_out, spec_dst, patch_side);

            /* Feed generated continuous patch directly back into omni stream! */
            mods[n] = AMA10_MOD_VISION;
            memcpy(vis + (size_t)n * Pv, patch_out, (size_t)Pv * sizeof(float));
            n++;
        }
    }

    int img_w = 0, img_h = 0;
    unsigned char *rgb = NULL;
    if (Pv == 192 && grid_w == 16 && grid_h == 9) {
        /* True Native 1080P (1920x1080) Continuous Lapped 2D-DCT Synthesis (zero mosaic seams!) */
        img_w = 1920; img_h = 1080;
        rgb = (unsigned char *)calloc((size_t)img_w * (size_t)img_h * 3, 1);
        ama10_vision_decode_1080p(patches, rgb);
    } else {
        int stride = (patch_side == 8) ? 6 : (patch_side > 1 ? (patch_side / 2) : 1);
        img_w = (grid_w - 1) * stride + patch_side;
        img_h = (grid_h - 1) * stride + patch_side;
        float *rgb_acc = ama10_alloc_f32((size_t)img_w * (size_t)img_h * 3);
        float *w_acc   = ama10_alloc_f32((size_t)img_w * (size_t)img_h);
        rgb = (unsigned char *)calloc((size_t)img_w * (size_t)img_h * 3, 1);

        for (int gy = 0; gy < grid_h; ++gy) {
            for (int gx = 0; gx < grid_w; ++gx) {
                const float *patch = patches + (size_t)(gy * grid_w + gx) * Pv;
                for (int py = 0; py < patch_side; ++py) {
                    float wy = 0.5f * (1.0f - cosf(6.283185307f * ((float)py + 0.5f) / (float)patch_side)) + 0.15f;
                    for (int px = 0; px < patch_side; ++px) {
                        float wx = 0.5f * (1.0f - cosf(6.283185307f * ((float)px + 0.5f) / (float)patch_side)) + 0.15f;
                        float w2d = wx * wy;
                        int iy = gy * stride + py;
                        int ix = gx * stride + px;
                        size_t pidx = (size_t)iy * (size_t)img_w + (size_t)ix;
                        w_acc[pidx] += w2d;
                        for (int c = 0; c < 3; ++c) {
                            float val = patch[(py * patch_side + px) * 3 + c];
                            rgb_acc[pidx * 3 + c] += w2d * val;
                        }
                    }
                }
            }
        }
        for (int i = 0; i < img_w * img_h; ++i) {
            float inv_w = w_acc[i] > 1e-6f ? (1.0f / w_acc[i]) : 1.0f;
            for (int c = 0; c < 3; ++c) {
                float v01 = 0.5f * (rgb_acc[i * 3 + c] * inv_w + 1.0f);
                if (v01 < 0.0f) v01 = 0.0f;
                if (v01 > 1.0f) v01 = 1.0f;
                rgb[i * 3 + c] = (unsigned char)(v01 * 255.0f + 0.5f);
            }
        }
        free(rgb_acc);
        free(w_acc);
    }

    FILE *fp = fopen(ppm_path, "wb");
    int rc = -1;
    if (fp) {
        fprintf(fp, "P6\n%d %d\n255\n", img_w, img_h);
        fwrite(rgb, 1, (size_t)img_w * (size_t)img_h * 3, fp);
        fclose(fp);
        rc = 0;
    }

    free(toks);
    free(mods);
    free(vis);
    free(patches);
    free(all_specs);
    free(rgb);
    return rc;
}

static void write_u16_le(FILE *fp, uint16_t v) {
    unsigned char b[2] = { (unsigned char)(v & 0xff), (unsigned char)((v >> 8) & 0xff) };
    fwrite(b, 1, 2, fp);
}
static void write_u32_le(FILE *fp, uint32_t v) {
    unsigned char b[4] = {
        (unsigned char)(v & 0xff), (unsigned char)((v >> 8) & 0xff),
        (unsigned char)((v >> 16) & 0xff), (unsigned char)((v >> 24) & 0xff)
    };
    fwrite(b, 1, 4, fp);
}

int ama10_generate_audio_wav(AMA10Model *m, const char *prompt_utf8,
                             int n_frames, int sample_rate,
                             int recurrent_steps, int flow_steps,
                             uint64_t seed, const char *wav_path) {
    AMA10Rng rng;
    ama10_rng_seed(&rng, seed ? seed : 202ULL);

    int max_T = m->cfg.max_seq_len;
    int Pa = m->cfg.audio_frame_dim;
    int D  = m->cfg.d_model;

    int   *toks = (int *)calloc((size_t)max_T, sizeof(int));
    int   *mods = (int *)calloc((size_t)max_T, sizeof(int));
    float *aud  = ama10_alloc_f32((size_t)max_T * (size_t)Pa);

    int n = ama10_utf8_encode(prompt_utf8, toks, max_T - n_frames - 2, 1, 0);

    int is_logmel = (Pa == 64) ? 1 : 0;
    int hop = is_logmel ? 320 : (Pa / 4);
    if (hop < 1) hop = 1;
    int sr_eff = is_logmel ? 16000 : sample_rate;
    int total_samples = is_logmel ? (512 + (n_frames - 1) * hop) : (Pa + (n_frames - 1) * hop);
    float *wave_acc  = ama10_alloc_f32((size_t)total_samples);
    float *win_acc   = ama10_alloc_f32((size_t)total_samples);
    float *mel_seq   = is_logmel ? ama10_alloc_f32((size_t)n_frames * (size_t)Pa) : NULL;
    int16_t *pcm = (int16_t *)calloc((size_t)total_samples, sizeof(int16_t));
    float *frame = ama10_alloc_f32((size_t)Pa);
    float *prev_spec  = ama10_alloc_f32((size_t)Pa);
    float *prev2_spec = ama10_alloc_f32((size_t)Pa);

    if (m->cfg.use_transfusion && m->aud_tf.enabled) {
        /* 2026.12.30 Parallel 1D-Transfusion Speech TTS: 1 Core pass + 12 parallel ODE steps! */
        AMA10BatchItem item;
        memset(&item, 0, sizeof(item));
        item.T = n;
        item.mod = mods;
        item.tokens = toks;
        ama10_model_forward_backward(m, &item, recurrent_steps, 0, 0);
        int ode_steps = flow_steps >= 16 ? flow_steps : 16;
        float *all_f = is_logmel ? mel_seq : ama10_alloc_f32((size_t)n_frames * (size_t)Pa);
        ama10_transfusion_sample(&m->aud_tf, NULL, NULL, n_frames,
                                 m->o_out_buf, n, all_f, ode_steps, &rng);
        if (!is_logmel) {
            for (int f = 0; f < n_frames; ++f) {
                int base = f * hop;
                for (int s = 0; s < Pa && (base + s) < total_samples; ++s) {
                    float w = 0.5f * (1.0f - cosf(6.283185307f * (float)(s + 0.5f) / (float)Pa));
                    wave_acc[base + s] += all_f[(size_t)f * Pa + s] * w;
                    win_acc[base + s]  += w;
                }
            }
            free(all_f);
        }
    } else {
        toks[n++] = AMA10_TOK_AUD_START;
        for (int f = 0; f < n_frames && n < max_T; ++f) {
            AMA10BatchItem item;
            memset(&item, 0, sizeof(item));
            item.T = n;
            item.mod = mods;
            item.tokens = toks;
            item.aud_in = aud;
            ama10_model_forward_backward(m, &item, recurrent_steps, 0, 0);

            const float *cond = m->o_out_buf + (size_t)(n - 1) * D;
            float *spec_tmp = ama10_alloc_f32((size_t)Pa);
            ama10_flow_sample(&m->aud_flow, cond,
                              f > 0 ? prev_spec : NULL,
                              f > 1 ? prev2_spec : NULL,
                              spec_tmp, flow_steps, &rng);
            ama10_idct1d_ortho(spec_tmp, frame, Pa);
            float a_lim = is_logmel ? 1.0f : 0.98f;
            for (int j = 0; j < Pa; ++j) {
                if (frame[j] < -a_lim) frame[j] = -a_lim;
                if (frame[j] >  a_lim) frame[j] =  a_lim;
            }
            ama10_dct1d_ortho(frame, spec_tmp, Pa);
            if (f > 0) memcpy(prev2_spec, prev_spec, (size_t)Pa * sizeof(float));
            memcpy(prev_spec, spec_tmp, (size_t)Pa * sizeof(float));
            free(spec_tmp);

            mods[n] = AMA10_MOD_AUDIO;
            memcpy(aud + (size_t)n * Pa, frame, (size_t)Pa * sizeof(float));
            n++;

            if (is_logmel) {
                memcpy(mel_seq + (size_t)f * (size_t)Pa, frame, (size_t)Pa * sizeof(float));
            } else {
                int base = f * hop;
                for (int s = 0; s < Pa && (base + s) < total_samples; ++s) {
                    float w = 0.5f * (1.0f - cosf(6.283185307f * (float)(s + 0.5f) / (float)Pa));
                    wave_acc[base + s] += frame[s] * w;
                    win_acc[base + s]  += w;
                }
            }
        }
    }
    if (is_logmel) {
        total_samples = ama10_logmel_to_wav_griffin_lim(mel_seq, n_frames, Pa, sr_eff, 512, hop, 24,
                                                        wave_acc, total_samples);
        for (int i = 0; i < total_samples; ++i) pcm[i] = (int16_t)(wave_acc[i] * 32767.0f);
    } else {
        for (int i = 0; i < total_samples; ++i) {
            float v = win_acc[i] > 1e-6f ? (wave_acc[i] / win_acc[i]) : wave_acc[i];
            if (v < -1.0f) v = -1.0f;
            if (v >  1.0f) v =  1.0f;
            pcm[i] = (int16_t)(v * 32767.0f);
        }
    }
    free(mel_seq);
    free(wave_acc);
    free(win_acc);
    free(prev_spec);
    free(prev2_spec);

    FILE *fp = fopen(wav_path, "wb");
    int rc = -1;
    if (fp) {
        uint32_t data_bytes = (uint32_t)(total_samples * 2);
        fwrite("RIFF", 1, 4, fp);
        write_u32_le(fp, 36U + data_bytes);
        fwrite("WAVE", 1, 4, fp);
        fwrite("fmt ", 1, 4, fp);
        write_u32_le(fp, 16U);
        write_u16_le(fp, 1U);                 /* PCM */
        write_u16_le(fp, 1U);                 /* Mono */
        write_u32_le(fp, (uint32_t)sr_eff);
        write_u32_le(fp, (uint32_t)(sr_eff * 2));
        write_u16_le(fp, 2U);                 /* Block align */
        write_u16_le(fp, 16U);                /* Bits per sample */
        fwrite("data", 1, 4, fp);
        write_u32_le(fp, data_bytes);
        fwrite(pcm, sizeof(int16_t), (size_t)total_samples, fp);
        fclose(fp);
        rc = 0;
    }

    free(toks);
    free(mods);
    free(aud);
    free(pcm);
    free(frame);
    return rc;
}

int ama10_generate_3d_ply(AMA10Model *m, const char *prompt_utf8,
                          int n_patches, int recurrent_steps, int flow_steps,
                          uint64_t seed, const char *ply_path) {
    AMA10Rng rng;
    ama10_rng_seed(&rng, seed ? seed : 303ULL);

    int max_T   = m->cfg.max_seq_len;
    int P3d     = m->cfg.geo3d_patch_dim;
    int n3d_pts = P3d / 6;
    if (n3d_pts <= 0 || n3d_pts * 6 != P3d) return -1;
    int D = m->cfg.d_model;

    int   *toks  = (int *)calloc((size_t)max_T, sizeof(int));
    int   *mods  = (int *)calloc((size_t)max_T, sizeof(int));
    float *geo3d = ama10_alloc_f32((size_t)max_T * (size_t)P3d);

    int n = ama10_utf8_encode(prompt_utf8, toks, max_T - n_patches - 2, 1, 0);

    float *all_pts    = ama10_alloc_f32((size_t)n_patches * (size_t)P3d);
    float *prev_spec  = ama10_alloc_f32((size_t)P3d);
    float *prev2_spec = ama10_alloc_f32((size_t)P3d);
    int actual_p = 0;

    if (m->cfg.use_transfusion && m->geo3d_tf.enabled) {
        AMA10BatchItem item;
        memset(&item, 0, sizeof(item));
        item.T = n;
        item.mod = mods;
        item.tokens = toks;
        ama10_model_forward_backward(m, &item, recurrent_steps, 0, 0);
        int ode_steps = flow_steps >= 16 ? flow_steps : 16;
        ama10_transfusion_sample(&m->geo3d_tf, NULL, NULL, n_patches,
                                 m->o_out_buf, n, all_pts, ode_steps, &rng);
        actual_p = n_patches;
    } else {
        toks[n++] = AMA10_TOK_3D_START;
        for (int p = 0; p < n_patches && n < max_T; ++p) {
            AMA10BatchItem item;
            memset(&item, 0, sizeof(item));
            item.T = n;
            item.mod = mods;
            item.tokens = toks;
            item.geo3d_in = geo3d;
            ama10_model_forward_backward(m, &item, recurrent_steps, 0, 0);

            const float *cond = m->o_out_buf + (size_t)(n - 1) * D;
            float *spec_tmp = ama10_alloc_f32((size_t)P3d);
            float *patch_out = all_pts + (size_t)p * P3d;
            ama10_flow_sample(&m->geo3d_flow, cond,
                              p > 0 ? prev_spec : NULL,
                              p > 1 ? prev2_spec : NULL,
                              spec_tmp, flow_steps, &rng);
            ama10_geo3d_dct_to_patch(spec_tmp, patch_out, n3d_pts);
            for (int j = 0; j < P3d; ++j) {
                if (patch_out[j] < -1.0f) patch_out[j] = -1.0f;
                if (patch_out[j] >  1.0f) patch_out[j] =  1.0f;
            }
            ama10_geo3d_patch_to_dct(patch_out, spec_tmp, n3d_pts);
            if (p > 0) memcpy(prev2_spec, prev_spec, (size_t)P3d * sizeof(float));
            memcpy(prev_spec, spec_tmp, (size_t)P3d * sizeof(float));
            free(spec_tmp);

            mods[n] = AMA10_MOD_3D;
            memcpy(geo3d + (size_t)n * P3d, patch_out, (size_t)P3d * sizeof(float));
            n++;
            actual_p++;
        }
    }

    int total_verts = actual_p * n3d_pts;
    FILE *fp = fopen(ply_path, "wb");
    int rc = -1;
    if (fp) {
        fprintf(fp, "ply\nformat ascii 1.0\n");
        fprintf(fp, "comment Generated by AMA-10 %s Native 3D PSC-SRRF\n", AMA10_VERSION_STR);
        fprintf(fp, "element vertex %d\n", total_verts);
        fprintf(fp, "property float x\nproperty float y\nproperty float z\n");
        fprintf(fp, "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n");
        for (int p = 0; p < actual_p; ++p) {
            const float *patch = all_pts + (size_t)p * P3d;
            for (int k = 0; k < n3d_pts; ++k) {
                float x = patch[k * 6 + 0];
                float y = patch[k * 6 + 1];
                float z = patch[k * 6 + 2];
                if (x < -1.5f) x = -1.5f;
                if (x > 1.5f)  x = 1.5f;
                if (y < -1.5f) y = -1.5f;
                if (y > 1.5f)  y = 1.5f;
                if (z < -1.5f) z = -1.5f;
                if (z > 1.5f)  z = 1.5f;
                int cr = (int)(0.5f * (patch[k * 6 + 3] + 1.0f) * 255.0f + 0.5f);
                int cg = (int)(0.5f * (patch[k * 6 + 4] + 1.0f) * 255.0f + 0.5f);
                int cb = (int)(0.5f * (patch[k * 6 + 5] + 1.0f) * 255.0f + 0.5f);
                if (cr < 0) cr = 0;
                if (cr > 255) cr = 255;
                if (cg < 0) cg = 0;
                if (cg > 255) cg = 255;
                if (cb < 0) cb = 0;
                if (cb > 255) cb = 255;
                fprintf(fp, "%.4f %.4f %.4f %d %d %d\n", x, y, z, cr, cg, cb);
            }
        }
        fclose(fp);
        rc = 0;
    }

    free(toks);
    free(mods);
    free(geo3d);
    free(all_pts);
    free(prev_spec);
    free(prev2_spec);
    return rc;
}

/* ---------------- Binary Checkpointing & 2-Bit Ternary Edge Export ---------------- */

static const char AMA10_MAGIC_V1[8] = { 'A','M','A','1','0','F','P','1' };
static const char AMA10_MAGIC_V2[8] = { 'A','M','A','1','0','F','P','2' };
static const char AMA10_MAGIC_V3[8] = { 'A','M','A','1','0','F','P','3' };
static const char AMA10_MAGIC_V4[8] = { 'A','M','A','1','0','F','P','4' };
static const char AMA10_MAGIC_V5[8] = { 'A','M','A','1','0','F','P','5' };
static const char AMA10_MAGIC_V6[8] = { 'A','M','A','1','0','F','P','6' };
static const char AMA10Q_MAGIC[8]   = { 'A','M','A','1','0','Q','2','B' };

typedef struct {
    int d_model, n_heads, n_kv_heads, head_dim, d_ff;
    int n_core_layers, recurrent_steps, vocab_size;
    int vision_patch_dim, audio_frame_dim, geo3d_patch_dim;
    int flow_hidden_dim, flow_steps, max_seq_len;
    float target_chunk_ratio, ratio_loss_weight, jepa_loss_weight, mtp_loss_weight;
    int use_qat_ternary, use_hadamard_quest, use_psdc;
    int ngram2_buckets, ngram3_buckets;
    uint64_t seed;
} AMA10ConfigV1;

typedef struct {
    int d_model, n_heads, n_kv_heads, head_dim, d_ff;
    int n_core_layers, recurrent_steps, vocab_size;
    int vision_patch_dim, audio_frame_dim, geo3d_patch_dim;
    int flow_hidden_dim, flow_steps, max_seq_len;
    float target_chunk_ratio, ratio_loss_weight, jepa_loss_weight, mtp_loss_weight;
    int use_qat_ternary, use_hadamard_quest, use_psdc;
    int ngram2_buckets, ngram3_buckets;
    uint64_t seed;
    int n_byte_dec_layers;
} AMA10ConfigV2;

typedef struct {
    int d_model, n_heads, n_kv_heads, head_dim, d_ff;
    int n_core_layers, recurrent_steps, vocab_size;
    int vision_patch_dim, audio_frame_dim, geo3d_patch_dim;
    int flow_hidden_dim, flow_steps, max_seq_len;
    float target_chunk_ratio, ratio_loss_weight, jepa_loss_weight, mtp_loss_weight;
    int use_qat_ternary, use_hadamard_quest, use_psdc;
    int ngram2_buckets, ngram3_buckets;
    uint64_t seed;
    int n_byte_dec_layers;
    int n_byte_enc_layers;
} AMA10ConfigV3;

typedef struct {
    int d_model, n_heads, n_kv_heads, head_dim, d_ff;
    int n_core_layers, recurrent_steps, vocab_size;
    int vision_patch_dim, audio_frame_dim, geo3d_patch_dim;
    int flow_hidden_dim, flow_steps, max_seq_len;
    float target_chunk_ratio, ratio_loss_weight, jepa_loss_weight, mtp_loss_weight;
    int use_qat_ternary, use_hadamard_quest, use_psdc;
    int ngram2_buckets, ngram3_buckets;
    uint64_t seed;
    int n_byte_dec_layers;
    int n_byte_enc_layers;
    int n_experts, moe_top_k, moe_d_ff;
} AMA10ConfigV4;

typedef struct {
    int d_model, n_heads, n_kv_heads, head_dim, d_ff;
    int n_core_layers, recurrent_steps, vocab_size;
    int vision_patch_dim, audio_frame_dim, geo3d_patch_dim;
    int flow_hidden_dim, flow_steps, max_seq_len;
    float target_chunk_ratio, ratio_loss_weight, jepa_loss_weight, mtp_loss_weight;
    int use_qat_ternary, use_hadamard_quest, use_psdc;
    int ngram2_buckets, ngram3_buckets;
    uint64_t seed;
    int n_byte_dec_layers;
    int n_byte_enc_layers;
    int n_experts, moe_top_k, moe_d_ff;
    int use_inject_jepa;
} AMA10ConfigV5;

int ama10_save_checkpoint(const AMA10Model *m, const char *path) {
    FILE *fp = fopen(path, "wb");
    if (!fp) return -1;
    fwrite(AMA10_MAGIC_V6, 1, 8, fp);
    fwrite(&m->cfg, sizeof(AMA10Config), 1, fp);
    uint64_t total = (uint64_t)m->params.total_numel;
    fwrite(&total, sizeof(uint64_t), 1, fp);
    for (size_t i = 0; i < m->params.count; ++i) {
        fwrite(m->params.items[i].data, sizeof(float), m->params.items[i].numel, fp);
    }
    fclose(fp);
    return 0;
}

int ama10_load_checkpoint(AMA10Model *m, const char *path) {
    FILE *fp = fopen(path, "rb");
    if (!fp) return -1;
    char magic[8];
    if (fread(magic, 1, 8, fp) != 8) {
        fclose(fp);
        return -2;
    }
    AMA10Config cfg;
    memset(&cfg, 0, sizeof(cfg));
    if (memcmp(magic, AMA10_MAGIC_V6, 8) == 0) {
        if (fread(&cfg, sizeof(AMA10Config), 1, fp) != 1) { fclose(fp); return -3; }
    } else if (memcmp(magic, AMA10_MAGIC_V5, 8) == 0) {
        AMA10ConfigV5 v5;
        if (fread(&v5, sizeof(AMA10ConfigV5), 1, fp) != 1) { fclose(fp); return -3; }
        memcpy(&cfg, &v5, sizeof(AMA10ConfigV5));
    } else if (memcmp(magic, AMA10_MAGIC_V4, 8) == 0) {
        AMA10ConfigV4 v4;
        if (fread(&v4, sizeof(AMA10ConfigV4), 1, fp) != 1) { fclose(fp); return -3; }
        memcpy(&cfg, &v4, sizeof(AMA10ConfigV4));
    } else if (memcmp(magic, AMA10_MAGIC_V3, 8) == 0) {
        AMA10ConfigV3 v3;
        if (fread(&v3, sizeof(AMA10ConfigV3), 1, fp) != 1) { fclose(fp); return -3; }
        memcpy(&cfg, &v3, sizeof(AMA10ConfigV3));
    } else if (memcmp(magic, AMA10_MAGIC_V2, 8) == 0) {
        AMA10ConfigV2 v2;
        if (fread(&v2, sizeof(AMA10ConfigV2), 1, fp) != 1) { fclose(fp); return -3; }
        memcpy(&cfg, &v2, sizeof(AMA10ConfigV2));
        cfg.n_byte_enc_layers = 1;
    } else if (memcmp(magic, AMA10_MAGIC_V1, 8) == 0) {
        AMA10ConfigV1 v1;
        if (fread(&v1, sizeof(AMA10ConfigV1), 1, fp) != 1) { fclose(fp); return -3; }
        memcpy(&cfg, &v1, sizeof(AMA10ConfigV1));
        cfg.n_byte_dec_layers = 1;
        cfg.n_byte_enc_layers = 1;
    } else {
        fclose(fp);
        return -2;
    }
    if (cfg.n_byte_dec_layers < 1) cfg.n_byte_dec_layers = 1;
    if (cfg.n_byte_enc_layers < 1) cfg.n_byte_enc_layers = 1;
    uint64_t total = 0;
    if (fread(&total, sizeof(uint64_t), 1, fp) != 1) {
        fclose(fp);
        return -4;
    }
    ama10_model_init(m, &cfg);
    if (total != (uint64_t)m->params.total_numel) {
        ama10_model_free(m);
        fclose(fp);
        return -5;
    }
    for (size_t i = 0; i < m->params.count; ++i) {
        if (fread(m->params.items[i].data, sizeof(float), m->params.items[i].numel, fp) != m->params.items[i].numel) {
            ama10_model_free(m);
            fclose(fp);
            return -6;
        }
    }
    fclose(fp);
    return 0;
}

int ama10_export_ternary_edge(const AMA10Model *m, const char *path, size_t *out_bytes_written) {
    FILE *fp = fopen(path, "wb");
    if (!fp) return -1;
    size_t written = 0;
    written += fwrite(AMA10Q_MAGIC, 1, 8, fp);
    written += fwrite(&m->cfg, sizeof(AMA10Config), 1, fp) * sizeof(AMA10Config);
    uint32_t count = (uint32_t)m->params.count;
    written += fwrite(&count, sizeof(uint32_t), 1, fp) * sizeof(uint32_t);

    for (size_t i = 0; i < m->params.count; ++i) {
        const AMA10Param *p = &m->params.items[i];
        uint8_t is_q = (uint8_t)(p->is_matrix_2d ? 1 : 0);
        written += fwrite(&is_q, 1, 1, fp);
        uint64_t numel = (uint64_t)p->numel;
        written += fwrite(&numel, sizeof(uint64_t), 1, fp) * sizeof(uint64_t);

        if (is_q) {
            size_t nb = (p->numel + 3) / 4;
            uint8_t *packed = (uint8_t *)malloc(nb);
            float scale = 0.0f;
            ama10_pack_ternary_2bit(p->data, p->numel, packed, &scale);
            written += fwrite(&scale, sizeof(float), 1, fp) * sizeof(float);
            written += fwrite(packed, 1, nb, fp);
            free(packed);
        } else {
            written += fwrite(p->data, sizeof(float), p->numel, fp) * sizeof(float);
        }
    }
    fclose(fp);
    if (out_bytes_written) *out_bytes_written = written;
    return 0;
}
