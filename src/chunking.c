#include "ama10_chunking.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

static float *find_grad(AMA10ParamList *params, const float *data_ptr) {
    for (size_t i = 0; i < params->count; ++i) {
        if (params->items[i].data == data_ptr) return params->items[i].grad;
    }
    return NULL;
}

static inline float sigm_f(float x) {
    return 1.0f / (1.0f + expf(-x));
}

void ama10_chunker_init(AMA10Chunker *ch, const AMA10Config *cfg,
                        AMA10ParamList *params, AMA10Rng *rng) {
    memset(ch, 0, sizeof(*ch));
    ch->D = cfg->d_model;
    ch->target_ratio = cfg->target_chunk_ratio;
    ch->ratio_weight = cfg->ratio_loss_weight;
    ch->use_qat = cfg->use_qat_ternary;
    ch->use_hadamard = cfg->use_hadamard_quest;
    ch->use_psdc = cfg->use_psdc;

    float std_d = 1.0f / sqrtf((float)ch->D);

    ch->w_lconv = ama10_param_register(params, ch->D, 6, 0, "chunk.w_lconv", rng, 0.04f, 0);
    ch->b_lconv = ama10_param_register(params, ch->D, 1, 0, "chunk.b_lconv", rng, 0.0f,  0);
    ch->w_q     = ama10_param_register(params, ch->D, ch->D, 1, "chunk.w_q",   rng, std_d, 0);
    ch->w_k     = ama10_param_register(params, ch->D, ch->D, 1, "chunk.w_k",   rng, std_d, 0);
    ch->w_dec   = ama10_param_register(params, ch->D, ch->D, 1, "chunk.w_dec", rng, std_d * 0.5f, 0);
    ch->g_fuse  = ama10_param_register(params, ch->D, 1, 0, "chunk.g_fuse",    rng, 0.0f,  1);

    ch->dw_lconv = find_grad(params, ch->w_lconv);
    ch->db_lconv = find_grad(params, ch->b_lconv);
    ch->dw_q     = find_grad(params, ch->w_q);
    ch->dw_k     = find_grad(params, ch->w_k);
    ch->dw_dec   = find_grad(params, ch->w_dec);
    ch->dg_fuse  = find_grad(params, ch->g_fuse);

    if (ch->use_psdc) {
        ch->w_pred   = ama10_param_register(params, ch->D, 2, 0, "psdc.w_pred",   rng, 0.05f, 0);
        ch->b_pred   = ama10_param_register(params, ch->D, 1, 0, "psdc.b_pred",   rng, 0.0f,  0);
        ch->gamma_s  = ama10_param_register(params, 1,     1, 0, "psdc.gamma_s",  rng, 0.0f,  0);
        ch->gamma_c  = ama10_param_register(params, 1,     1, 0, "psdc.gamma_c",  rng, 0.0f,  0);
        ch->beta_mod = ama10_param_register(params, AMA10_NUM_MODS, 1, 0, "psdc.beta_mod", rng, 0.0f, 0);
        ch->w_sgate    = ama10_param_register(params, ch->D, 1, 0, "psdc.w_sgate",    rng, 0.05f, 0);
        ch->b_sgate    = ama10_param_register(params, ch->D, 1, 0, "psdc.b_sgate",    rng, 0.0f,  0);
        ch->alpha_pool = ama10_param_register(params, 1,     1, 0, "psdc.alpha_pool", rng, 0.0f,  0);

        /* Principled Modality-Aware PS-DC + CSC prior */
        ch->gamma_s[0]    =  0.8f;
        ch->gamma_c[0]    =  1.5f;
        ch->beta_mod[0]   =  0.25f; /* text bytes (high fidelity for exact copying) */
        ch->beta_mod[1]   =  0.75f; /* vision patches */
        ch->beta_mod[2]   =  0.75f; /* audio frames */
        ch->beta_mod[3]   =  0.75f; /* 3D spatial-spectral patches */
        ch->alpha_pool[0] =  0.50f; /* lossless segment-summary pooling */
        for (int d = 0; d < ch->D; ++d) ch->b_sgate[d] = -1.5f;

        ch->dw_pred     = find_grad(params, ch->w_pred);
        ch->db_pred     = find_grad(params, ch->b_pred);
        ch->dgamma_s    = find_grad(params, ch->gamma_s);
        ch->dgamma_c    = find_grad(params, ch->gamma_c);
        ch->dbeta_mod   = find_grad(params, ch->beta_mod);
        ch->dw_sgate    = find_grad(params, ch->w_sgate);
        ch->db_sgate    = find_grad(params, ch->b_sgate);
        ch->dalpha_pool = find_grad(params, ch->alpha_pool);
    }
}

void ama10_chunk_cache_alloc(AMA10ChunkCache *cache, int max_T, int D) {
    memset(cache, 0, sizeof(*cache));
    cache->D = D;
    size_t TD = (size_t)max_T * (size_t)D;
    cache->mod       = (int *)calloc((size_t)max_T, sizeof(int));
    cache->conv_pre  = ama10_alloc_f32(TD);
    cache->e_local   = ama10_alloc_f32(TD);
    cache->delta     = ama10_alloc_f32(TD);
    cache->energy    = ama10_alloc_f32((size_t)max_T);
    cache->psi       = ama10_alloc_f32((size_t)max_T);
    cache->cos_d     = ama10_alloc_f32((size_t)max_T);
    cache->sgate     = ama10_alloc_f32(TD);
    cache->q_raw     = ama10_alloc_f32(TD);
    cache->k_raw     = ama10_alloc_f32(TD);
    cache->q_norm    = ama10_alloc_f32(TD);
    cache->k_norm    = ama10_alloc_f32(TD);
    cache->q_invn    = ama10_alloc_f32((size_t)max_T);
    cache->k_invn    = ama10_alloc_f32((size_t)max_T);
    cache->p         = ama10_alloc_f32((size_t)max_T);
    cache->b         = (int *)calloc((size_t)max_T, sizeof(int));
    cache->chunk_idx = (int *)calloc((size_t)max_T, sizeof(int));
    cache->chunk_of_t= (int *)calloc((size_t)max_T, sizeof(int));
    cache->z_chunk   = ama10_alloc_f32(TD);
    cache->z_ema     = ama10_alloc_f32(TD);
    cache->dec_proj  = ama10_alloc_f32(TD);
    cache->fuse_pre  = ama10_alloc_f32(TD);
    cache->fuse_rstd = ama10_alloc_f32((size_t)max_T);
}

void ama10_chunk_cache_free(AMA10ChunkCache *cache) {
    free(cache->mod);
    free(cache->conv_pre);
    free(cache->e_local);
    free(cache->delta);
    free(cache->energy);
    free(cache->psi);
    free(cache->cos_d);
    free(cache->sgate);
    free(cache->q_raw);
    free(cache->k_raw);
    free(cache->q_norm);
    free(cache->k_norm);
    free(cache->q_invn);
    free(cache->k_invn);
    free(cache->p);
    free(cache->b);
    free(cache->chunk_idx);
    free(cache->chunk_of_t);
    free(cache->z_chunk);
    free(cache->z_ema);
    free(cache->dec_proj);
    free(cache->fuse_pre);
    free(cache->fuse_rstd);
    memset(cache, 0, sizeof(*cache));
}

int ama10_chunker_encode_ex(const AMA10Chunker *ch, AMA10ChunkCache *cache,
                            const float *x_in, const int *mod,
                            const int *role, const int *tokens, int T) {
    int D = ch->D;
    cache->T = T;
    for (int t = 0; t < T; ++t) cache->mod[t] = (mod ? (mod[t] % AMA10_NUM_MODS) : 0);

    /* 1. Multi-Scale Dilated Causal Depthwise Conv1D (t, t-1, t-2, t-3, t-5, t-8) + SiLU + Residual
          Spans 9 raw bytes (3 full CJK codepoints or a complete English word) for crisp byte-level syntax */
    static const int LCONV_OFFS[6] = { 0, 1, 2, 3, 5, 8 };
    for (int t = 0; t < T; ++t) {
        const float *x0 = x_in + (size_t)t * D;
        const float *xs[6];
        for (int k = 0; k < 6; ++k) {
            xs[k] = (t >= LCONV_OFFS[k]) ? (x_in + (size_t)(t - LCONV_OFFS[k]) * D) : NULL;
        }
        float *cp = cache->conv_pre + (size_t)t * D;
        float *el = cache->e_local  + (size_t)t * D;
        for (int d = 0; d < D; ++d) {
            const float *wd = ch->w_lconv + (size_t)d * 6;
            float acc = ch->b_lconv[d] + wd[0] * x0[d];
            if (xs[1]) acc += wd[1] * xs[1][d];
            if (xs[2]) acc += wd[2] * xs[2][d];
            if (xs[3]) acc += wd[3] * xs[3][d];
            if (xs[4]) acc += wd[4] * xs[4][d];
            if (xs[5]) acc += wd[5] * xs[5][d];
            cp[d] = acc;
            el[d] = x0[d] + ama10_silu(acc);
        }
    }

    /* 2. AMA-10 Original PS-DC: Causal 1-Step Local State Predictor & Predictive Innovation */
    if (ch->use_psdc) {
        ama10_zero_f32(cache->delta, (size_t)D);
        cache->energy[0] = 0.0f;
        cache->psi[0]    = 0.0f;
        float inv_D = 1.0f / (float)D;
        for (int t = 1; t < T; ++t) {
            const float *et = cache->e_local + (size_t)t * D;
            const float *e1 = cache->e_local + (size_t)(t - 1) * D;
            const float *e2 = (t >= 2) ? (cache->e_local + (size_t)(t - 2) * D) : NULL;
            float *dt = cache->delta + (size_t)t * D;
            float sq_sum = 0.0f;
            for (int d = 0; d < D; ++d) {
                const float *wp = ch->w_pred + (size_t)d * 2;
                float e_hat = ch->b_pred[d] + wp[0] * e1[d] + (e2 ? wp[1] * e2[d] : 0.0f);
                float diff = et[d] - e_hat;
                dt[d] = diff;
                sq_sum += diff * diff;
            }
            float E = sq_sum * inv_D;
            cache->energy[t] = E;
            cache->psi[t]    = logf(1.0f + E);
        }
    }

    /* 3. Boundary Router projections & smooth L2 normalization */
    ama10_linear_forward(cache->q_raw, cache->e_local, ch->w_q, NULL, T, D, D, 0, 0);
    ama10_linear_forward(cache->k_raw, cache->e_local, ch->w_k, NULL, T, D, D, 0, 0);
    ama10_l2norm_forward(cache->q_norm, cache->q_invn, cache->q_raw, T, D, 1e-6f);
    ama10_l2norm_forward(cache->k_norm, cache->k_invn, cache->k_raw, T, D, 1e-6f);

    /* 4. Dynamic boundary probabilities & chunk selection */
    cache->p[0] = 1.0f;
    cache->cos_d[0] = 1.0f;
    cache->b[0] = 1;
    cache->chunk_idx[0] = 0;
    cache->chunk_of_t[0] = 0;
    memcpy(cache->z_chunk, cache->e_local, (size_t)D * sizeof(float));
    int M = 1;

    float sum_p = 1.0f;
    float gs = ch->use_psdc ? ch->gamma_s[0] : 0.0f;
    float gc = ch->use_psdc ? ch->gamma_c[0] : 1.0f;

    for (int t = 1; t < T; ++t) {
        const float *qt = cache->q_norm + (size_t)t * D;
        const float *kp = cache->k_norm + (size_t)(t - 1) * D;
        float cos_sim = 0.0f;
        for (int d = 0; d < D; ++d) cos_sim += qt[d] * kp[d];
        float ct = 0.5f * (1.0f - cos_sim);
        cache->cos_d[t] = ct;

        float pt;
        if (ch->use_psdc) {
            float zt = gs * cache->psi[t] + gc * (2.0f * ct - 1.0f) + ch->beta_mod[cache->mod[t]];
            pt = sigm_f(zt);
        } else {
            pt = ct; /* Classic H-Net cosine baseline */
        }
        cache->p[t] = pt;
        sum_p += pt;

        int bt;
        if (ch->use_psdc && cache->mod[t] != AMA10_MOD_TEXT) {
            /* Modality-Lossless PS-DC: continuous Vision patches & Audio frames are already
               dense local aggregates; never drop them so spatial/acoustic fidelity stays lossless! */
            bt = 1;
        } else if (ch->use_psdc &&
                   ((tokens && tokens[t] == '\n') ||
                    (role && role[t] != role[t - 1]))) {
            /* Role-and-Boundary-Lossless PS-DC (2026.12.26):
               Guarantees every structural newline (Q\nA boundary) and Out-of-Band Role transition
               (EXTERNAL -> MODEL) enters the deep Concept Core without being skipped inside a chunk! */
            bt = 1;
        } else {
            bt = (pt >= 0.5f) ? 1 : 0;
        }
        cache->b[t] = bt;
        if (bt) {
            cache->chunk_idx[M] = t;
            float *zm = cache->z_chunk + (size_t)M * D;
            const float *et = cache->e_local + (size_t)t * D;
            memcpy(zm, et, (size_t)D * sizeof(float));
            /* AMA-10 CSC: Losslessly pool strictly-past skipped bytes (c_{M-1}..t-1) into z_M */
            if (ch->use_psdc && ch->alpha_pool) {
                int prev_c = cache->chunk_idx[M - 1];
                int seg_len = t - prev_c;
                if (seg_len > 1) {
                    float scale = ch->alpha_pool[0] / (float)(seg_len - 1);
                    for (int j = prev_c + 1; j < t; ++j) {
                        const float *ej = cache->e_local + (size_t)j * D;
                        for (int d = 0; d < D; ++d) zm[d] += scale * ej[d];
                    }
                }
            }
            M++;
        }
        cache->chunk_of_t[t] = M - 1;
    }

    cache->M = M;
    float F = (float)M / (float)T;
    float G = sum_p / (float)T;
    cache->actual_ratio = F;

    float r = ch->target_ratio;
    if (r < 0.05f) r = 0.05f;
    if (r > 0.95f) r = 0.95f;
    float N = 1.0f / r;
    cache->ratio_loss = (N / (N - 1.0f)) * ((N - 1.0f) * F * G + (1.0f - F) * (1.0f - G));
    return M;
}

int ama10_chunker_encode(const AMA10Chunker *ch, AMA10ChunkCache *cache,
                         const float *x_in, const int *mod, int T) {
    return ama10_chunker_encode_ex(ch, cache, x_in, mod, NULL, NULL, T);
}

void ama10_chunker_decode(const AMA10Chunker *ch, AMA10ChunkCache *cache,
                          const float *z_core_out, float *y_out) {
    int T = cache->T;
    int D = ch->D;

    /* 1. Causal EMA upsampling from M chunks -> T steps */
    memcpy(cache->z_ema, z_core_out, (size_t)D * sizeof(float));
    for (int t = 1; t < T; ++t) {
        float pt = cache->p[t];
        float om = 1.0f - pt;
        int m = cache->chunk_of_t[t];
        const float *zbar = z_core_out + (size_t)m * D;
        const float *prev = cache->z_ema + (size_t)(t - 1) * D;
        float *cur = cache->z_ema + (size_t)t * D;
        for (int d = 0; d < D; ++d) {
            cur[d] = pt * zbar[d] + om * prev[d];
        }
    }

    /* 2. Projection + Surprise-Gated Residual U-Net Fusion + RMSNorm */
    ama10_linear_forward(cache->dec_proj, cache->z_ema, ch->w_dec, NULL,
                         T, D, D, ch->use_qat, ch->use_hadamard);
    if (ch->use_psdc) {
        for (int t = 0; t < T; ++t) {
            const float *el = cache->e_local  + (size_t)t * D;
            const float *dp = cache->dec_proj + (size_t)t * D;
            const float *dt = cache->delta    + (size_t)t * D;
            float       *sg = cache->sgate    + (size_t)t * D;
            float       *fp = cache->fuse_pre + (size_t)t * D;
            for (int d = 0; d < D; ++d) {
                float g = sigm_f(ch->w_sgate[d] * dt[d] + ch->b_sgate[d]);
                sg[d] = g;
                fp[d] = el[d] + dp[d] + g * dt[d];
            }
        }
    } else {
        for (size_t i = 0; i < (size_t)T * (size_t)D; ++i) {
            cache->fuse_pre[i] = cache->e_local[i] + cache->dec_proj[i];
        }
    }
    ama10_rmsnorm_forward(y_out, cache->fuse_rstd, cache->fuse_pre, ch->g_fuse, T, D, 1e-5f);
}

void ama10_chunker_decode_backward(const AMA10Chunker *ch, const AMA10ChunkCache *cache,
                                   const float *z_core_out, const float *dy_out,
                                   float *dz_core_out, float *de_local_accum,
                                   float *ddelta_accum, float *dp_accum) {
    int T = cache->T;
    int M = cache->M;
    int D = ch->D;

    float *dfuse_pre = ama10_alloc_f32((size_t)T * (size_t)D);
    float *dz_ema    = ama10_alloc_f32((size_t)T * (size_t)D);
    float *dz_next   = ama10_alloc_f32((size_t)D);

    ama10_rmsnorm_backward(dfuse_pre, ch->dg_fuse, dy_out,
                           cache->fuse_pre, ch->g_fuse, cache->fuse_rstd, T, D);

    for (size_t i = 0; i < (size_t)T * (size_t)D; ++i) {
        de_local_accum[i] += dfuse_pre[i];
    }

    if (ch->use_psdc && ddelta_accum) {
        for (int t = 0; t < T; ++t) {
            const float *df = dfuse_pre    + (size_t)t * D;
            const float *dt = cache->delta + (size_t)t * D;
            const float *sg = cache->sgate + (size_t)t * D;
            float       *dd = ddelta_accum + (size_t)t * D;
            for (int d = 0; d < D; ++d) {
                float g = sg[d];
                float da = df[d] * dt[d] * g * (1.0f - g);
                ch->dw_sgate[d] += da * dt[d];
                ch->db_sgate[d] += da;
                dd[d] += df[d] * g + da * ch->w_sgate[d];
            }
        }
    }

    ama10_linear_backward(dz_ema, ch->dw_dec, NULL, dfuse_pre,
                          cache->z_ema, ch->w_dec, T, D, D,
                          ch->use_qat, ch->use_hadamard);

    /* Reverse-mode BPTT through causal EMA dechunker */
    ama10_zero_f32(dz_core_out, (size_t)M * (size_t)D);
    for (int t = T - 1; t >= 1; --t) {
        float pt = cache->p[t];
        float om = 1.0f - pt;
        int m = cache->chunk_of_t[t];
        const float *zbar = z_core_out + (size_t)m * D;
        const float *prev = cache->z_ema + (size_t)(t - 1) * D;
        const float *dze  = dz_ema + (size_t)t * D;
        float *dzc = dz_core_out + (size_t)m * D;

        float dp_t = 0.0f;
        for (int d = 0; d < D; ++d) {
            float g = dze[d] + dz_next[d];
            dzc[d] += pt * g;
            dp_t   += g * (zbar[d] - prev[d]);
            dz_next[d] = om * g;
        }
        dp_accum[t] += dp_t;
    }
    for (int d = 0; d < D; ++d) {
        dz_core_out[d] += dz_ema[d] + dz_next[d];
    }

    free(dfuse_pre);
    free(dz_ema);
    free(dz_next);
}

void ama10_chunker_encode_backward(const AMA10Chunker *ch, const AMA10ChunkCache *cache,
                                   const float *x_in, const float *dz_chunk,
                                   const float *de_local_from_decode,
                                   const float *ddelta_from_decode,
                                   const float *dp_from_decode,
                                   float *dx_in) {
    int T = cache->T;
    int M = cache->M;
    int D = ch->D;

    float *de_local = ama10_alloc_f32((size_t)T * (size_t)D);
    float *ddelta   = ama10_alloc_f32((size_t)T * (size_t)D);
    memcpy(de_local, de_local_from_decode, (size_t)T * (size_t)D * sizeof(float));
    if (ddelta_from_decode) {
        memcpy(ddelta, ddelta_from_decode, (size_t)T * (size_t)D * sizeof(float));
    }

    /* 1. Scatter gradients from selected chunks (and CSC pooled skipped bytes) back into e_local */
    for (int m = 0; m < M; ++m) {
        int t = cache->chunk_idx[m];
        float *dst = de_local + (size_t)t * D;
        const float *src = dz_chunk + (size_t)m * D;
        for (int d = 0; d < D; ++d) dst[d] += src[d];

        if (ch->use_psdc && ch->alpha_pool && m >= 1) {
            int prev_c = cache->chunk_idx[m - 1];
            int seg_len = t - prev_c;
            if (seg_len > 1) {
                float inv_n = 1.0f / (float)(seg_len - 1);
                float scale = ch->alpha_pool[0] * inv_n;
                float dalpha_acc = 0.0f;
                for (int j = prev_c + 1; j < t; ++j) {
                    const float *ej = cache->e_local + (size_t)j * D;
                    float *dej = de_local + (size_t)j * D;
                    for (int d = 0; d < D; ++d) {
                        dej[d]     += scale * src[d];
                        dalpha_acc += inv_n * src[d] * ej[d];
                    }
                }
                ch->dalpha_pool[0] += dalpha_acc;
            }
        }
    }

    /* 2. Ratio-balancing auxiliary gradient + Router backward */
    float r = ch->target_ratio;
    if (r < 0.05f) r = 0.05f;
    if (r > 0.95f) r = 0.95f;
    float N = 1.0f / r;
    float F = cache->actual_ratio;
    float dL_dp_ratio = ch->ratio_weight * (N / (N - 1.0f)) * (N * F - 1.0f) / (float)T;

    float *dq_norm = ama10_alloc_f32((size_t)T * (size_t)D);
    float *dk_norm = ama10_alloc_f32((size_t)T * (size_t)D);
    float inv_D = 1.0f / (float)D;

    for (int t = 1; t < T; ++t) {
        float dp_t = dp_from_decode[t] + dL_dp_ratio;
        float dc_t;
        if (ch->use_psdc) {
            float pt = cache->p[t];
            float dz_t = dp_t * pt * (1.0f - pt);
            ch->dgamma_s[0] += dz_t * cache->psi[t];
            ch->dgamma_c[0] += dz_t * (2.0f * cache->cos_d[t] - 1.0f);
            ch->dbeta_mod[cache->mod[t]] += dz_t;

            dc_t = dz_t * 2.0f * ch->gamma_c[0];

            float dpsi_t = dz_t * ch->gamma_s[0];
            float dE_t   = dpsi_t / (1.0f + cache->energy[t]);
            float dscale = 2.0f * dE_t * inv_D;
            const float *dt = cache->delta + (size_t)t * D;
            float       *dd = ddelta       + (size_t)t * D;
            for (int d = 0; d < D; ++d) dd[d] += dscale * dt[d];
        } else {
            dc_t = dp_t;
        }

        const float *qt = cache->q_norm + (size_t)t * D;
        const float *kp = cache->k_norm + (size_t)(t - 1) * D;
        float *dq = dq_norm + (size_t)t * D;
        float *dk = dk_norm + (size_t)(t - 1) * D;
        float scale = -0.5f * dc_t;
        for (int d = 0; d < D; ++d) {
            dq[d] += scale * kp[d];
            dk[d] += scale * qt[d];
        }
    }

    float *dq_raw = ama10_alloc_f32((size_t)T * (size_t)D);
    float *dk_raw = ama10_alloc_f32((size_t)T * (size_t)D);
    ama10_l2norm_backward(dq_raw, dq_norm, cache->q_norm, cache->q_invn, T, D);
    ama10_l2norm_backward(dk_raw, dk_norm, cache->k_norm, cache->k_invn, T, D);

    ama10_linear_backward(de_local, ch->dw_q, NULL, dq_raw, cache->e_local, ch->w_q, T, D, D, 0, 0);
    ama10_linear_backward(de_local, ch->dw_k, NULL, dk_raw, cache->e_local, ch->w_k, T, D, D, 0, 0);

    /* 3. Backprop through Causal 1-Step Local State Predictor (Delta_t = e_t - e_hat_t) */
    if (ch->use_psdc) {
        for (int t = T - 1; t >= 1; --t) {
            const float *dd = ddelta + (size_t)t * D;
            const float *e1 = cache->e_local + (size_t)(t - 1) * D;
            const float *e2 = (t >= 2) ? (cache->e_local + (size_t)(t - 2) * D) : NULL;
            float *det = de_local + (size_t)t * D;
            float *de1 = de_local + (size_t)(t - 1) * D;
            float *de2 = (t >= 2) ? (de_local + (size_t)(t - 2) * D) : NULL;
            for (int d = 0; d < D; ++d) {
                float g = dd[d];
                det[d] += g;
                float g_hat = -g;
                ch->db_pred[d] += g_hat;
                const float *wp = ch->w_pred + (size_t)d * 2;
                float *dwp = ch->dw_pred + (size_t)d * 2;
                dwp[0] += g_hat * e1[d];
                de1[d] += g_hat * wp[0];
                if (e2) {
                    dwp[1] += g_hat * e2[d];
                    de2[d] += g_hat * wp[1];
                }
            }
        }
    }

    /* 4. Multi-Scale Dilated Causal Depthwise Conv1D (0,1,2,3,5,8) + SiLU + Residual backward */
    static const int LCONV_OFFS[6] = { 0, 1, 2, 3, 5, 8 };
    ama10_zero_f32(dx_in, (size_t)T * (size_t)D);
    for (int t = 0; t < T; ++t) {
        const float *de = de_local + (size_t)t * D;
        const float *cp = cache->conv_pre + (size_t)t * D;
        const float *xs[6];
        float *dxs[6];
        for (int k = 0; k < 6; ++k) {
            if (t >= LCONV_OFFS[k]) {
                xs[k]  = x_in  + (size_t)(t - LCONV_OFFS[k]) * D;
                dxs[k] = dx_in + (size_t)(t - LCONV_OFFS[k]) * D;
            } else {
                xs[k] = NULL; dxs[k] = NULL;
            }
        }
        for (int d = 0; d < D; ++d) {
            float g_res = de[d];
            dxs[0][d] += g_res;
            float g_pre = g_res * ama10_silu_grad(cp[d]);
            const float *wd = ch->w_lconv + (size_t)d * 6;
            float *dwd = ch->dw_lconv + (size_t)d * 6;

            ch->db_lconv[d] += g_pre;
            for (int k = 0; k < 6; ++k) {
                if (xs[k]) {
                    dwd[k]    += g_pre * xs[k][d];
                    dxs[k][d] += g_pre * wd[k];
                }
            }
        }
    }

    free(de_local);
    free(ddelta);
    free(dq_norm);
    free(dk_norm);
    free(dq_raw);
    free(dk_raw);
}

/* ---------------- Raw UTF-8 Zero-Tokenizer Codec ---------------- */

int ama10_utf8_encode(const char *utf8_str, int *out_tokens, int max_tokens,
                      int add_bos, int add_eos) {
    int n = 0;
    if (add_bos && n < max_tokens) out_tokens[n++] = AMA10_TOK_BOS;
    const unsigned char *p = (const unsigned char *)utf8_str;
    while (*p && n < max_tokens - (add_eos ? 1 : 0)) {
        out_tokens[n++] = (int)(*p++);
    }
    if (add_eos && n < max_tokens) out_tokens[n++] = AMA10_TOK_EOS;
    return n;
}

int ama10_utf8_decode(const int *tokens, int n_tokens, char *out_utf8, int max_bytes) {
    int n = 0;
    for (int i = 0; i < n_tokens && n < max_bytes - 1; ++i) {
        int tok = tokens[i];
        if (tok >= 0 && tok <= 255) {
            out_utf8[n++] = (char)(unsigned char)tok;
        }
    }
    while (n > 0) {
        int start = n - 1;
        while (start > 0 && (((unsigned char)out_utf8[start] & 0xC0U) == 0x80U)) start--;
        unsigned char lead = (unsigned char)out_utf8[start];
        int expected = 1;
        if (lead < 0x80U) expected = 1;
        else if ((lead & 0xE0U) == 0xC0U) expected = 2;
        else if ((lead & 0xF0U) == 0xE0U) expected = 3;
        else if ((lead & 0xF8U) == 0xF0U) expected = 4;
        else { n = start; continue; }
        if (n - start < expected) { n = start; continue; }
        break;
    }
    if (max_bytes > 0) out_utf8[n] = '\0';
    return n;
}
