#include "ama10_omni.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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
    float std1 = 1.0f / sqrtf((float)cat_dim);
    float std2 = 1.0f / sqrtf((float)hidden_dim);

    fh->w1 = ama10_param_register(params, hidden_dim, cat_dim, 1, prefix, rng, std1, 0);
    fh->b1 = ama10_param_register(params, hidden_dim, 1,       0, prefix, rng, 0.0f, 0);
    fh->w2 = ama10_param_register(params, in_dim, hidden_dim,  1, prefix, rng, std2, 0);
    fh->b2 = ama10_param_register(params, in_dim, 1,           0, prefix, rng, 0.0f, 0);

    fh->dw1 = find_grad(params, fh->w1);
    fh->db1 = find_grad(params, fh->b1);
    fh->dw2 = find_grad(params, fh->w2);
    fh->db2 = find_grad(params, fh->b2);
}

/* Forward + optional backward for one JiT/PITA Clean-Manifold (x1) Rectified Flow step:
   x_tau = (1 - tau) * eps + tau * x_1
   x1_hat = tau * x_tau + (1 - tau) * tanh(MLP([x_tau; cond + phi(tau)]))
   Loss = mean((x1_hat - x_1)^2)
   Exact ODE velocity: v(x_tau, tau) = (x1_hat - x_tau)/(1 - tau) = tanh(MLP(...)) - x_tau (singularity-free!) */
static float flow_head_step(const AMA10FlowHead *fh,
                            const float *x_target, const float *cond,
                            float tau, const float *noise,
                            float loss_scale, int run_backward,
                            float *dcond_accum) {
    int P = fh->in_dim;
    int D = fh->cond_dim;
    int H = fh->hidden_dim;
    int cat_dim = P + D;

    float *cat_in  = ama10_alloc_f32((size_t)cat_dim);
    float *t_emb   = ama10_alloc_f32((size_t)D);
    float *h_pre   = ama10_alloc_f32((size_t)H);
    float *h_act   = ama10_alloc_f32((size_t)H);
    float *raw_x1  = ama10_alloc_f32((size_t)P);

    flow_time_embedding(tau, t_emb, D);
    for (int i = 0; i < P; ++i) {
        cat_in[i] = (1.0f - tau) * noise[i] + tau * x_target[i];
    }
    for (int d = 0; d < D; ++d) {
        cat_in[P + d] = cond[d] + t_emb[d];
    }

    ama10_linear_forward(h_pre, cat_in, fh->w1, fh->b1, 1, cat_dim, H, 0, 0);
    for (int i = 0; i < H; ++i) h_act[i] = ama10_silu(h_pre[i]);
    ama10_linear_forward(raw_x1, h_act, fh->w2, fh->b2, 1, H, P, 0, 0);

    float inv_P = 1.0f / (float)P;
    float mse = 0.0f;
    float *draw_x1 = ama10_alloc_f32((size_t)P);
    for (int i = 0; i < P; ++i) {
        /* Direct JiT/PITA clean-manifold prediction x1_hat = tanh(raw_x1)
           (strong gradient across all tau in [0, 1], bounded to [-1, 1]) */
        float x1_hat = tanhf(raw_x1[i]);
        float diff = x1_hat - x_target[i];
        mse += diff * diff * inv_P;
        draw_x1[i] = (2.0f * diff * inv_P * (1.0f - x1_hat * x1_hat)) * loss_scale;
    }

    if (run_backward) {
        float *dh_act  = ama10_alloc_f32((size_t)H);
        float *dh_pre  = ama10_alloc_f32((size_t)H);
        float *dcat_in = ama10_alloc_f32((size_t)cat_dim);

        ama10_linear_backward(dh_act, fh->dw2, fh->db2, draw_x1, h_act, fh->w2, 1, H, P, 0, 0);
        for (int i = 0; i < H; ++i) dh_pre[i] = dh_act[i] * ama10_silu_grad(h_pre[i]);
        ama10_linear_backward(dcat_in, fh->dw1, fh->db1, dh_pre, cat_in, fh->w1, 1, cat_dim, H, 0, 0);

        for (int d = 0; d < D; ++d) dcond_accum[d] += dcat_in[P + d];

        free(dh_act);
        free(dh_pre);
        free(dcat_in);
    }

    free(cat_in);
    free(t_emb);
    free(h_pre);
    free(h_act);
    free(raw_x1);
    free(draw_x1);
    return mse;
}

/* Clean-manifold x1 prediction & singularity-free velocity v = tanh(raw_x1) - x_tau */
static void flow_head_predict_x1(const AMA10FlowHead *fh, const float *x_tau,
                                 float tau, const float *cond, float *x1_out) {
    int P = fh->in_dim, D = fh->cond_dim, H = fh->hidden_dim;
    int cat_dim = P + D;
    float *cat_in = ama10_alloc_f32((size_t)cat_dim);
    float *t_emb  = ama10_alloc_f32((size_t)D);
    float *h_pre  = ama10_alloc_f32((size_t)H);

    flow_time_embedding(tau, t_emb, D);
    memcpy(cat_in, x_tau, (size_t)P * sizeof(float));
    for (int d = 0; d < D; ++d) cat_in[P + d] = cond[d] + t_emb[d];

    ama10_linear_forward(h_pre, cat_in, fh->w1, fh->b1, 1, cat_dim, H, 0, 0);
    for (int i = 0; i < H; ++i) h_pre[i] = ama10_silu(h_pre[i]);
    ama10_linear_forward(x1_out, h_pre, fh->w2, fh->b2, 1, H, P, 0, 0);
    for (int i = 0; i < P; ++i) x1_out[i] = tanhf(x1_out[i]);

    free(cat_in);
    free(t_emb);
    free(h_pre);
}

void ama10_flow_sample(const AMA10FlowHead *head, const float *cond,
                       float *out_sample, int steps, AMA10Rng *rng) {
    if (steps < 1) steps = 4;
    int P = head->in_dim;
    float *x   = ama10_alloc_f32((size_t)P);
    float *x1a = ama10_alloc_f32((size_t)P);
    float *x1b = ama10_alloc_f32((size_t)P);
    float *xp  = ama10_alloc_f32((size_t)P);

    for (int i = 0; i < P; ++i) x[i] = ama10_rng_normal(rng);

    /* Singularity-free Heun 2nd-order JiT/PITA Rectified Flow ODE integration */
    float dt = 1.0f / (float)steps;
    for (int s = 0; s < steps; ++s) {
        float t0 = (float)s * dt;
        float t1 = (float)(s + 1) * dt;
        float denom0 = (1.0f - t0) > 0.15f ? (1.0f - t0) : 0.15f;
        float denom1 = (1.0f - t1) > 0.15f ? (1.0f - t1) : 0.15f;
        flow_head_predict_x1(head, x, t0, cond, x1a);
        for (int i = 0; i < P; ++i) {
            float v1 = (x1a[i] - x[i]) / denom0;
            xp[i] = x[i] + dt * v1;
        }
        if (s < steps - 1) {
            flow_head_predict_x1(head, xp, t1, cond, x1b);
            for (int i = 0; i < P; ++i) {
                float v1 = (x1a[i] - x[i]) / denom0;
                float v2 = (x1b[i] - xp[i]) / denom1;
                x[i] += 0.5f * dt * (v1 + v2);
            }
        } else {
            /* Final step snaps directly onto clean predicted manifold */
            memcpy(x, x1a, (size_t)P * sizeof(float));
        }
    }

    memcpy(out_sample, x, (size_t)P * sizeof(float));
    free(x);
    free(x1a);
    free(x1b);
    free(xp);
}

/* ---------------- AMA10Model Lifecycle ---------------- */

void ama10_model_init(AMA10Model *m, const AMA10Config *cfg) {
    memset(m, 0, sizeof(*m));
    m->cfg = *cfg;
    ama10_param_list_init(&m->params);
    ama10_rng_seed(&m->rng, cfg->seed);

    int D = cfg->d_model;
    int V = cfg->vocab_size;
    int Pv = cfg->vision_patch_dim;
    int Pa = cfg->audio_frame_dim;
    float std_d = 1.0f / sqrtf((float)D);

    m->embed_byte = ama10_param_register(&m->params, V, D,  0, "omni.embed_byte", &m->rng, 0.05f, 0);
    m->embed_mod  = ama10_param_register(&m->params, 3, D,  0, "omni.embed_mod",  &m->rng, 0.02f, 0);
    m->w_vis_in   = ama10_param_register(&m->params, D, Pv, 1, "omni.w_vis_in",   &m->rng, 1.0f / sqrtf((float)Pv), 0);
    m->b_vis_in   = ama10_param_register(&m->params, D, 1,  0, "omni.b_vis_in",   &m->rng, 0.0f, 0);
    m->w_aud_in   = ama10_param_register(&m->params, D, Pa, 1, "omni.w_aud_in",   &m->rng, 1.0f / sqrtf((float)Pa), 0);
    m->b_aud_in   = ama10_param_register(&m->params, D, 1,  0, "omni.b_aud_in",   &m->rng, 0.0f, 0);

    m->dembed_byte = find_grad(&m->params, m->embed_byte);
    m->dembed_mod  = find_grad(&m->params, m->embed_mod);
    m->dw_vis_in   = find_grad(&m->params, m->w_vis_in);
    m->db_vis_in   = find_grad(&m->params, m->b_vis_in);
    m->dw_aud_in   = find_grad(&m->params, m->w_aud_in);
    m->db_aud_in   = find_grad(&m->params, m->b_aud_in);

    ama10_chunker_init(&m->chunker, cfg, &m->params, &m->rng);
    ama10_core_init(&m->core, cfg, &m->params, &m->rng);

    m->w_lm  = ama10_param_register(&m->params, V, D, 1, "omni.w_lm", &m->rng, std_d, 0);
    m->dw_lm = find_grad(&m->params, m->w_lm);

    flow_head_init(&m->vis_flow, Pv, D, cfg->flow_hidden_dim,
                   cfg->use_qat_ternary, cfg->use_hadamard_quest,
                   "omni.vis_flow", &m->params, &m->rng);
    flow_head_init(&m->aud_flow, Pa, D, cfg->flow_hidden_dim,
                   cfg->use_qat_ternary, cfg->use_hadamard_quest,
                   "omni.aud_flow", &m->params, &m->rng);

    /* Allocate caches supporting up to max(recurrent_steps, 8) loops */
    int max_R = cfg->recurrent_steps > 8 ? cfg->recurrent_steps : 8;
    ama10_chunk_cache_alloc(&m->chunk_cache, cfg->max_seq_len, D);
    ama10_core_cache_alloc(&m->core_cache, &m->core, cfg->max_seq_len, max_R);

    m->x_in_buf   = ama10_alloc_f32((size_t)cfg->max_seq_len * (size_t)D);
    m->z_core_out = ama10_alloc_f32((size_t)cfg->max_seq_len * (size_t)D);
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
    for (int l = 0; l < m->core.n_layers; ++l) {
        m->core.layers[l].use_qat = use_qat;
        m->core.layers[l].use_hadamard = use_hadamard;
    }
}

/* Rebind a worker clone's data pointers to master (read-only shared) while keeping private grads/caches */
static float *rebind_data(const AMA10ParamList *master_p, const AMA10ParamList *worker_p, const float *worker_data) {
    for (size_t i = 0; i < worker_p->count; ++i) {
        if (worker_p->items[i].data == worker_data) return master_p->items[i].data;
    }
    return (float *)worker_data;
}

void ama10_worker_init(AMA10Model *worker, const AMA10Model *master) {
    ama10_model_init(worker, &master->cfg);
    /* Rebind every weight pointer to master's live weights (zero weight copy, shared read-only) */
    worker->embed_byte = rebind_data(&master->params, &worker->params, worker->embed_byte);
    worker->embed_mod  = rebind_data(&master->params, &worker->params, worker->embed_mod);
    worker->w_vis_in   = rebind_data(&master->params, &worker->params, worker->w_vis_in);
    worker->b_vis_in   = rebind_data(&master->params, &worker->params, worker->b_vis_in);
    worker->w_aud_in   = rebind_data(&master->params, &worker->params, worker->w_aud_in);
    worker->b_aud_in   = rebind_data(&master->params, &worker->params, worker->b_aud_in);
    worker->w_lm       = rebind_data(&master->params, &worker->params, worker->w_lm);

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
        worker->chunker.w_sgate  = rebind_data(&master->params, &worker->params, worker->chunker.w_sgate);
        worker->chunker.b_sgate  = rebind_data(&master->params, &worker->params, worker->chunker.b_sgate);
    }

    worker->core.g_prelude = rebind_data(&master->params, &worker->params, worker->core.g_prelude);
    worker->core.g_inj     = rebind_data(&master->params, &worker->params, worker->core.g_inj);
    worker->core.gamma_inj = rebind_data(&master->params, &worker->params, worker->core.gamma_inj);
    if (worker->core.use_psdc && worker->core.eta_fb) {
        worker->core.eta_fb = rebind_data(&master->params, &worker->params, worker->core.eta_fb);
    }
    worker->core.g_coda    = rebind_data(&master->params, &worker->params, worker->core.g_coda);

    for (int l = 0; l < worker->core.n_layers; ++l) {
        AMA10Layer *ly = &worker->core.layers[l];
        ly->g_norm1 = rebind_data(&master->params, &worker->params, ly->g_norm1);
        ly->wq      = rebind_data(&master->params, &worker->params, ly->wq);
        ly->wk      = rebind_data(&master->params, &worker->params, ly->wk);
        ly->wv      = rebind_data(&master->params, &worker->params, ly->wv);
        ly->wo      = rebind_data(&master->params, &worker->params, ly->wo);
        if (ly->type == AMA10_LAYER_GDN) {
            ly->wa = rebind_data(&master->params, &worker->params, ly->wa);
            ly->ba = rebind_data(&master->params, &worker->params, ly->ba);
            ly->wb = rebind_data(&master->params, &worker->params, ly->wb);
            ly->bb = rebind_data(&master->params, &worker->params, ly->bb);
        } else {
            ly->gq_norm = rebind_data(&master->params, &worker->params, ly->gq_norm);
            ly->gk_norm = rebind_data(&master->params, &worker->params, ly->gk_norm);
        }
        ly->g_norm2 = rebind_data(&master->params, &worker->params, ly->g_norm2);
        ly->w_gate  = rebind_data(&master->params, &worker->params, ly->w_gate);
        ly->w_up    = rebind_data(&master->params, &worker->params, ly->w_up);
        ly->w_down  = rebind_data(&master->params, &worker->params, ly->w_down);
    }

    worker->vis_flow.w1 = rebind_data(&master->params, &worker->params, worker->vis_flow.w1);
    worker->vis_flow.b1 = rebind_data(&master->params, &worker->params, worker->vis_flow.b1);
    worker->vis_flow.w2 = rebind_data(&master->params, &worker->params, worker->vis_flow.w2);
    worker->vis_flow.b2 = rebind_data(&master->params, &worker->params, worker->vis_flow.b2);

    worker->aud_flow.w1 = rebind_data(&master->params, &worker->params, worker->aud_flow.w1);
    worker->aud_flow.b1 = rebind_data(&master->params, &worker->params, worker->aud_flow.b1);
    worker->aud_flow.w2 = rebind_data(&master->params, &worker->params, worker->aud_flow.w2);
    worker->aud_flow.b2 = rebind_data(&master->params, &worker->params, worker->aud_flow.b2);
}

void ama10_worker_free(AMA10Model *worker) {
    ama10_model_free(worker);
}

void ama10_worker_reduce_grads(AMA10Model *master, AMA10Model *workers, int n_workers, float scale) {
    ama10_param_zero_grad(&master->params);
    for (int w = 0; w < n_workers; ++w) {
        for (size_t i = 0; i < master->params.count; ++i) {
            float *dst = master->params.items[i].grad;
            const float *src = workers[w].params.items[i].grad;
            size_t n = master->params.items[i].numel;
            for (size_t j = 0; j < n; ++j) dst[j] += src[j] * scale;
        }
    }
}

void ama10_model_free(AMA10Model *m) {
    ama10_chunk_cache_free(&m->chunk_cache);
    ama10_core_cache_free(&m->core_cache);
    ama10_core_free(&m->core);
    ama10_param_list_free(&m->params);
    free(m->x_in_buf);
    free(m->z_core_out);
    free(m->o_out_buf);
    free(m->logits_buf);
    memset(m, 0, sizeof(*m));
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
    printf("  Core stack: %d layers (3:1 Gated DeltaNet : GQA+RoPE) x R=%d loops\n",
           m->cfg.n_core_layers, m->cfg.recurrent_steps);
    printf("  Omni streams: UTF-8 Bytes(vocab=%d) | VisionPatch(%d) | AudioFrame(%d)\n",
           m->cfg.vocab_size, m->cfg.vision_patch_dim, m->cfg.audio_frame_dim);
    printf("  Dynamic Chunking (%s) target ratio: %.2f | QAT b1.58=%d | QuEST FWHT=%d\n",
           m->cfg.use_psdc ? "AMA-10 Original PS-DC+CLEF" : "H-Net Baseline",
           m->cfg.target_chunk_ratio, m->cfg.use_qat_ternary, m->cfg.use_hadamard_quest);
    printf("  Total params: %zu (Muon 2D: %zu | AdamW 1D/Emb: %zu)\n",
           m->params.total_numel, mat2d, other);
    printf("  Footprint: FP32 = %.3f MB | Native b1.58 Edge = %.3f MB\n", fp32_mb, b158_mb);
    printf("============================================================\n");
}

/* ---------------- Forward + Backward on Interleaved Omni-Stream ---------------- */

AMA10LossReport ama10_model_forward_backward(AMA10Model *m, const AMA10BatchItem *item,
                                             int recurrent_steps, int run_backward,
                                             uint64_t flow_seed) {
    AMA10LossReport rep;
    memset(&rep, 0, sizeof(rep));

    int T  = item->T;
    int D  = m->cfg.d_model;
    int V  = m->cfg.vocab_size;
    int Pv = m->cfg.vision_patch_dim;
    int Pa = m->cfg.audio_frame_dim;
    if (T <= 0 || T > m->cfg.max_seq_len) return rep;
    if (recurrent_steps <= 0) recurrent_steps = m->cfg.recurrent_steps;

    /* 1. Unified Omni-Stream Input Encoding */
    for (int t = 0; t < T; ++t) {
        int mod = item->mod ? item->mod[t] : AMA10_MOD_TEXT;
        float *xt = m->x_in_buf + (size_t)t * D;
        if (mod == AMA10_MOD_VISION && item->vis_in) {
            ama10_linear_forward(xt, item->vis_in + (size_t)t * Pv,
                                 m->w_vis_in, m->b_vis_in, 1, Pv, D, 0, 0);
        } else if (mod == AMA10_MOD_AUDIO && item->aud_in) {
            ama10_linear_forward(xt, item->aud_in + (size_t)t * Pa,
                                 m->w_aud_in, m->b_aud_in, 1, Pa, D, 0, 0);
        } else {
            int tok = item->tokens ? item->tokens[t] : AMA10_TOK_BOS;
            if (tok < 0 || tok >= V) tok = 0;
            memcpy(xt, m->embed_byte + (size_t)tok * D, (size_t)D * sizeof(float));
        }
        const float *me = m->embed_mod + (size_t)(mod % 3) * D;
        for (int d = 0; d < D; ++d) xt[d] += me[d];
    }

    /* 2. Dynamic Chunking (T -> M) */
    int M = ama10_chunker_encode(&m->chunker, &m->chunk_cache, m->x_in_buf, item->mod, T);
    rep.n_chunks = M;
    rep.actual_chunk_ratio = m->chunk_cache.actual_ratio;
    rep.chunk_ratio_loss = m->chunk_cache.ratio_loss;

    /* 3. Recurrent Delta-Latent Backbone on compressed M chunks */
    ama10_core_forward(&m->core, &m->core_cache, m->chunk_cache.z_chunk,
                       m->z_core_out, M, recurrent_steps);

    /* 4. Causal EMA Dechunking + U-Net Residual Fusion (M -> T) */
    ama10_chunker_decode(&m->chunker, &m->chunk_cache, m->z_core_out, m->o_out_buf);

    /* 5A. Autoregressive UTF-8 Byte Head */
    ama10_linear_forward(m->logits_buf, m->o_out_buf, m->w_lm, NULL, T, D, V, 0, 0);

    float *do_out  = run_backward ? ama10_alloc_f32((size_t)T * (size_t)D) : NULL;
    float *dlogits = run_backward ? ama10_alloc_f32((size_t)T * (size_t)V) : NULL;

    int valid_text = 0;
    if (item->target_tokens) {
        rep.text_ce_loss = ama10_cross_entropy_forward_backward(
            dlogits, m->logits_buf, item->target_tokens, T, V, &valid_text);
        if (run_backward && valid_text > 0) {
            ama10_linear_backward(do_out, m->dw_lm, NULL, dlogits, m->o_out_buf, m->w_lm, T, D, V, 0, 0);
        }
    }

    /* 5B. Conditional Rectified Flow Matching Heads (Vision & Audio) */
    AMA10Rng local_rng;
    AMA10Rng *frng = &m->rng;
    if (flow_seed != 0) {
        ama10_rng_seed(&local_rng, flow_seed);
        frng = &local_rng;
    }

    int n_vis = 0, n_aud = 0;
    for (int t = 0; t < T; ++t) {
        if (item->vis_has_target && item->vis_has_target[t] && item->vis_target) n_vis++;
        if (item->aud_has_target && item->aud_has_target[t] && item->aud_target) n_aud++;
    }

    if (n_vis > 0) {
        float *noise = ama10_alloc_f32((size_t)Pv);
        float inv_nv = 1.0f / (float)n_vis;
        float sum_v = 0.0f;
        for (int t = 0; t < T; ++t) {
            if (!(item->vis_has_target && item->vis_has_target[t])) continue;
            float tau = 0.05f + 0.90f * ama10_rng_uniform(frng);
            for (int i = 0; i < Pv; ++i) noise[i] = ama10_rng_normal(frng);
            sum_v += flow_head_step(&m->vis_flow,
                                    item->vis_target + (size_t)t * Pv,
                                    m->o_out_buf + (size_t)t * D,
                                    tau, noise, inv_nv, run_backward,
                                    run_backward ? (do_out + (size_t)t * D) : NULL);
        }
        rep.vision_flow_loss = sum_v * inv_nv;
        free(noise);
    }

    if (n_aud > 0) {
        float *noise = ama10_alloc_f32((size_t)Pa);
        float inv_na = 1.0f / (float)n_aud;
        float sum_a = 0.0f;
        for (int t = 0; t < T; ++t) {
            if (!(item->aud_has_target && item->aud_has_target[t])) continue;
            float tau = 0.05f + 0.90f * ama10_rng_uniform(frng);
            for (int i = 0; i < Pa; ++i) noise[i] = ama10_rng_normal(frng);
            sum_a += flow_head_step(&m->aud_flow,
                                    item->aud_target + (size_t)t * Pa,
                                    m->o_out_buf + (size_t)t * D,
                                    tau, noise, inv_na, run_backward,
                                    run_backward ? (do_out + (size_t)t * D) : NULL);
        }
        rep.audio_flow_loss = sum_a * inv_na;
        free(noise);
    }

    rep.total_loss = rep.text_ce_loss
                   + rep.vision_flow_loss
                   + rep.audio_flow_loss
                   + m->cfg.ratio_loss_weight * rep.chunk_ratio_loss;

    /* 6. Full Analytical Backward Pass (Dechunk -> Recurrent Core -> Chunker -> Encoders) */
    if (run_backward) {
        float *dz_core_out = ama10_alloc_f32((size_t)M * (size_t)D);
        float *dz_core_in  = ama10_alloc_f32((size_t)M * (size_t)D);
        float *de_local    = ama10_alloc_f32((size_t)T * (size_t)D);
        float *ddelta      = ama10_alloc_f32((size_t)T * (size_t)D);
        float *dp_accum    = ama10_alloc_f32((size_t)T);
        float *dx_in       = ama10_alloc_f32((size_t)T * (size_t)D);

        ama10_chunker_decode_backward(&m->chunker, &m->chunk_cache, m->z_core_out,
                                      do_out, dz_core_out, de_local, ddelta, dp_accum);

        ama10_core_backward(&m->core, &m->core_cache, m->chunk_cache.z_chunk,
                            dz_core_out, dz_core_in);

        ama10_chunker_encode_backward(&m->chunker, &m->chunk_cache, m->x_in_buf,
                                      dz_core_in, de_local, ddelta, dp_accum, dx_in);

        /* Input encoder backward */
        for (int t = 0; t < T; ++t) {
            int mod = item->mod ? item->mod[t] : AMA10_MOD_TEXT;
            const float *dxt = dx_in + (size_t)t * D;
            float *dme = m->dembed_mod + (size_t)(mod % 3) * D;
            for (int d = 0; d < D; ++d) dme[d] += dxt[d];

            if (mod == AMA10_MOD_VISION && item->vis_in) {
                ama10_linear_backward(NULL, m->dw_vis_in, m->db_vis_in, dxt,
                                      item->vis_in + (size_t)t * Pv, m->w_vis_in, 1, Pv, D, 0, 0);
            } else if (mod == AMA10_MOD_AUDIO && item->aud_in) {
                ama10_linear_backward(NULL, m->dw_aud_in, m->db_aud_in, dxt,
                                      item->aud_in + (size_t)t * Pa, m->w_aud_in, 1, Pa, D, 0, 0);
            } else {
                int tok = item->tokens ? item->tokens[t] : AMA10_TOK_BOS;
                if (tok < 0 || tok >= V) tok = 0;
                float *deb = m->dembed_byte + (size_t)tok * D;
                for (int d = 0; d < D; ++d) deb[d] += dxt[d];
            }
        }

        free(dz_core_out);
        free(dz_core_in);
        free(de_local);
        free(ddelta);
        free(dp_accum);
        free(dx_in);
    }

    free(do_out);
    free(dlogits);
    return rep;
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
    toks[n++] = AMA10_TOK_IMG_START;

    float *patches = ama10_alloc_f32((size_t)n_patches * (size_t)Pv);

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
        ama10_flow_sample(&m->vis_flow, cond, patch_out, flow_steps, &rng);

        /* Feed generated continuous patch directly back into omni stream! */
        mods[n] = AMA10_MOD_VISION;
        memcpy(vis + (size_t)n * Pv, patch_out, (size_t)Pv * sizeof(float));
        n++;
    }

    int img_w = grid_w * patch_side;
    int img_h = grid_h * patch_side;
    unsigned char *rgb = (unsigned char *)calloc((size_t)img_w * (size_t)img_h * 3, 1);

    for (int gy = 0; gy < grid_h; ++gy) {
        for (int gx = 0; gx < grid_w; ++gx) {
            const float *patch = patches + (size_t)(gy * grid_w + gx) * Pv;
            for (int py = 0; py < patch_side; ++py) {
                for (int px = 0; px < patch_side; ++px) {
                    int iy = gy * patch_side + py;
                    int ix = gx * patch_side + px;
                    for (int c = 0; c < 3; ++c) {
                        float val = patch[(py * patch_side + px) * 3 + c];
                        /* Map [-1, 1] -> [0, 255] */
                        float v01 = 0.5f * (val + 1.0f);
                        if (v01 < 0.0f) v01 = 0.0f;
                        if (v01 > 1.0f) v01 = 1.0f;
                        rgb[(iy * img_w + ix) * 3 + c] = (unsigned char)(v01 * 255.0f + 0.5f);
                    }
                }
            }
        }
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
    toks[n++] = AMA10_TOK_AUD_START;

    int total_samples = n_frames * Pa;
    int16_t *pcm = (int16_t *)calloc((size_t)total_samples, sizeof(int16_t));
    float *frame = ama10_alloc_f32((size_t)Pa);

    for (int f = 0; f < n_frames && n < max_T; ++f) {
        AMA10BatchItem item;
        memset(&item, 0, sizeof(item));
        item.T = n;
        item.mod = mods;
        item.tokens = toks;
        item.aud_in = aud;
        ama10_model_forward_backward(m, &item, recurrent_steps, 0, 0);

        const float *cond = m->o_out_buf + (size_t)(n - 1) * D;
        ama10_flow_sample(&m->aud_flow, cond, frame, flow_steps, &rng);

        mods[n] = AMA10_MOD_AUDIO;
        memcpy(aud + (size_t)n * Pa, frame, (size_t)Pa * sizeof(float));
        n++;

        for (int s = 0; s < Pa; ++s) {
            float v = frame[s];
            if (v < -1.0f) v = -1.0f;
            if (v >  1.0f) v =  1.0f;
            pcm[f * Pa + s] = (int16_t)(v * 32767.0f);
        }
    }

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
        write_u32_le(fp, (uint32_t)sample_rate);
        write_u32_le(fp, (uint32_t)(sample_rate * 2));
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

/* ---------------- Binary Checkpointing & 2-Bit Ternary Edge Export ---------------- */

static const char AMA10_MAGIC[8]  = { 'A','M','A','1','0','F','P','1' };
static const char AMA10Q_MAGIC[8] = { 'A','M','A','1','0','Q','2','B' };

int ama10_save_checkpoint(const AMA10Model *m, const char *path) {
    FILE *fp = fopen(path, "wb");
    if (!fp) return -1;
    fwrite(AMA10_MAGIC, 1, 8, fp);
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
    if (fread(magic, 1, 8, fp) != 8 || memcmp(magic, AMA10_MAGIC, 8) != 0) {
        fclose(fp);
        return -2;
    }
    AMA10Config cfg;
    if (fread(&cfg, sizeof(AMA10Config), 1, fp) != 1) {
        fclose(fp);
        return -3;
    }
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
