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

void ama10_chunker_init(AMA10Chunker *ch, const AMA10Config *cfg,
                        AMA10ParamList *params, AMA10Rng *rng) {
    ch->D = cfg->d_model;
    ch->target_ratio = cfg->target_chunk_ratio;
    ch->ratio_weight = cfg->ratio_loss_weight;
    ch->use_qat = cfg->use_qat_ternary;
    ch->use_hadamard = cfg->use_hadamard_quest;

    float std_d = 1.0f / sqrtf((float)ch->D);

    /* Local depthwise causal conv1d (kernel=3) initialized near identity */
    ch->w_lconv = ama10_param_register(params, ch->D, 3, 0, "chunk.w_lconv", rng, 0.05f, 0);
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
}

void ama10_chunk_cache_alloc(AMA10ChunkCache *cache, int max_T, int D) {
    memset(cache, 0, sizeof(*cache));
    cache->D = D;
    size_t TD = (size_t)max_T * (size_t)D;
    cache->conv_pre  = ama10_alloc_f32(TD);
    cache->e_local   = ama10_alloc_f32(TD);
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
    free(cache->conv_pre);
    free(cache->e_local);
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

int ama10_chunker_encode(const AMA10Chunker *ch, AMA10ChunkCache *cache,
                         const float *x_in, int T) {
    int D = ch->D;
    cache->T = T;

    /* 1. Local causal depthwise Conv1D (k=3) + SiLU + Residual */
    for (int t = 0; t < T; ++t) {
        const float *x0 = x_in + (size_t)t * D;
        const float *x1 = (t >= 1) ? (x_in + (size_t)(t - 1) * D) : NULL;
        const float *x2 = (t >= 2) ? (x_in + (size_t)(t - 2) * D) : NULL;
        float *cp = cache->conv_pre + (size_t)t * D;
        float *el = cache->e_local  + (size_t)t * D;
        for (int d = 0; d < D; ++d) {
            const float *wd = ch->w_lconv + (size_t)d * 3;
            float acc = ch->b_lconv[d] + wd[0] * x0[d];
            if (x1) acc += wd[1] * x1[d];
            if (x2) acc += wd[2] * x2[d];
            cp[d] = acc;
            el[d] = x0[d] + ama10_silu(acc);
        }
    }

    /* 2. Boundary Router projections & smooth L2 normalization */
    ama10_linear_forward(cache->q_raw, cache->e_local, ch->w_q, NULL, T, D, D, 0, 0);
    ama10_linear_forward(cache->k_raw, cache->e_local, ch->w_k, NULL, T, D, D, 0, 0);
    ama10_l2norm_forward(cache->q_norm, cache->q_invn, cache->q_raw, T, D, 1e-6f);
    ama10_l2norm_forward(cache->k_norm, cache->k_invn, cache->k_raw, T, D, 1e-6f);

    /* 3. Dynamic boundary probabilities & chunk selection */
    cache->p[0] = 1.0f;
    cache->b[0] = 1;
    cache->chunk_idx[0] = 0;
    cache->chunk_of_t[0] = 0;
    memcpy(cache->z_chunk, cache->e_local, (size_t)D * sizeof(float));
    int M = 1;

    float sum_p = 1.0f;
    for (int t = 1; t < T; ++t) {
        const float *qt = cache->q_norm + (size_t)t * D;
        const float *kp = cache->k_norm + (size_t)(t - 1) * D;
        float cos_sim = 0.0f;
        for (int d = 0; d < D; ++d) cos_sim += qt[d] * kp[d];
        float pt = 0.5f * (1.0f - cos_sim);
        cache->p[t] = pt;
        sum_p += pt;

        int bt = (pt >= 0.5f) ? 1 : 0;
        cache->b[t] = bt;
        if (bt) {
            cache->chunk_idx[M] = t;
            memcpy(cache->z_chunk + (size_t)M * D,
                   cache->e_local + (size_t)t * D,
                   (size_t)D * sizeof(float));
            M++;
        }
        cache->chunk_of_t[t] = M - 1;
    }

    cache->M = M;
    float F = (float)M / (float)T;
    float G = sum_p / (float)T;
    cache->actual_ratio = F;

    /* H-Net Eq.10 ratio-balancing auxiliary loss (target chunk rate r = 1/N) */
    float r = ch->target_ratio;
    if (r < 0.05f) r = 0.05f;
    if (r > 0.95f) r = 0.95f;
    float N = 1.0f / r;
    cache->ratio_loss = (N / (N - 1.0f)) * ((N - 1.0f) * F * G + (1.0f - F) * (1.0f - G));
    return M;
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

    /* 2. Projection + U-Net Residual Skip + RMSNorm */
    ama10_linear_forward(cache->dec_proj, cache->z_ema, ch->w_dec, NULL,
                         T, D, D, ch->use_qat, ch->use_hadamard);
    for (size_t i = 0; i < (size_t)T * (size_t)D; ++i) {
        cache->fuse_pre[i] = cache->e_local[i] + cache->dec_proj[i];
    }
    ama10_rmsnorm_forward(y_out, cache->fuse_rstd, cache->fuse_pre, ch->g_fuse, T, D, 1e-5f);
}

void ama10_chunker_decode_backward(const AMA10Chunker *ch, const AMA10ChunkCache *cache,
                                   const float *z_core_out, const float *dy_out,
                                   float *dz_core_out, float *de_local_accum,
                                   float *dp_accum) {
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
                                   const float *dp_from_decode,
                                   float *dx_in) {
    int T = cache->T;
    int M = cache->M;
    int D = ch->D;

    float *de_local = ama10_alloc_f32((size_t)T * (size_t)D);
    memcpy(de_local, de_local_from_decode, (size_t)T * (size_t)D * sizeof(float));

    /* 1. Scatter gradients from selected chunks back into e_local */
    for (int m = 0; m < M; ++m) {
        int t = cache->chunk_idx[m];
        float *dst = de_local + (size_t)t * D;
        const float *src = dz_chunk + (size_t)m * D;
        for (int d = 0; d < D; ++d) dst[d] += src[d];
    }

    /* 2. Add H-Net ratio-balancing loss gradient d(w * L_ratio)/dp_t (for t >= 1) */
    float r = ch->target_ratio;
    if (r < 0.05f) r = 0.05f;
    if (r > 0.95f) r = 0.95f;
    float N = 1.0f / r;
    float F = cache->actual_ratio;
    /* dL_ratio / dG = (N / (N - 1)) * (N * F - 1), and dG / dp_t = 1 / T */
    float dL_dp_ratio = ch->ratio_weight * (N / (N - 1.0f)) * (N * F - 1.0f) / (float)T;

    float *dq_norm = ama10_alloc_f32((size_t)T * (size_t)D);
    float *dk_norm = ama10_alloc_f32((size_t)T * (size_t)D);

    for (int t = 1; t < T; ++t) {
        float dp_t = dp_from_decode[t] + dL_dp_ratio;
        const float *qt = cache->q_norm + (size_t)t * D;
        const float *kp = cache->k_norm + (size_t)(t - 1) * D;
        float *dq = dq_norm + (size_t)t * D;
        float *dk = dk_norm + (size_t)(t - 1) * D;
        float scale = -0.5f * dp_t;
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

    /* 3. Local causal depthwise Conv1D + SiLU + Residual backward */
    ama10_zero_f32(dx_in, (size_t)T * (size_t)D);
    for (int t = 0; t < T; ++t) {
        const float *de = de_local + (size_t)t * D;
        const float *cp = cache->conv_pre + (size_t)t * D;
        const float *x0 = x_in + (size_t)t * D;
        const float *x1 = (t >= 1) ? (x_in + (size_t)(t - 1) * D) : NULL;
        const float *x2 = (t >= 2) ? (x_in + (size_t)(t - 2) * D) : NULL;
        float *dx0 = dx_in + (size_t)t * D;
        float *dx1 = (t >= 1) ? (dx_in + (size_t)(t - 1) * D) : NULL;
        float *dx2 = (t >= 2) ? (dx_in + (size_t)(t - 2) * D) : NULL;

        for (int d = 0; d < D; ++d) {
            float g_res = de[d];
            dx0[d] += g_res;
            float g_pre = g_res * ama10_silu_grad(cp[d]);
            const float *wd = ch->w_lconv + (size_t)d * 3;
            float *dwd = ch->dw_lconv + (size_t)d * 3;

            ch->db_lconv[d] += g_pre;
            dwd[0] += g_pre * x0[d];
            dx0[d] += g_pre * wd[0];
            if (x1) {
                dwd[1] += g_pre * x1[d];
                dx1[d] += g_pre * wd[1];
            }
            if (x2) {
                dwd[2] += g_pre * x2[d];
                dx2[d] += g_pre * wd[2];
            }
        }
    }

    free(de_local);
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
    /* Trim any incomplete trailing multi-byte UTF-8 sequence caused by byte truncation */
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
