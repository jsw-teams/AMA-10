#include "ama10_hkv.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

void ama10_pshkv_init(AMA10PSHKVCache *c, int n_kv_heads, int head_dim,
                      int max_budget, int n_sink, int n_recent) {
    memset(c, 0, sizeof(*c));
    c->n_kv_heads = n_kv_heads;
    c->head_dim   = head_dim;
    c->max_budget = max_budget > 8 ? max_budget : 8;
    c->n_sink     = n_sink >= 0 ? n_sink : 4;
    c->n_recent   = n_recent >= 1 ? n_recent : 4;
    if (c->n_sink + c->n_recent >= c->max_budget) {
        c->n_sink   = c->max_budget / 4;
        c->n_recent = c->max_budget / 4;
    }
    c->n_fp32_ch = head_dim >= 4 ? (head_dim / 4) : 1;

    size_t bh   = (size_t)c->max_budget * (size_t)n_kv_heads;
    size_t bhd  = bh * (size_t)head_dim;
    size_t bhc  = bh * (size_t)c->n_fp32_ch;

    c->orig_pos   = (int *)calloc((size_t)c->max_budget, sizeof(int));
    c->importance = (float *)calloc((size_t)c->max_budget, sizeof(float));
    c->k_q8       = (int8_t *)calloc(bhd, sizeof(int8_t));
    c->v_q8       = (int8_t *)calloc(bhd, sizeof(int8_t));
    c->k_scale    = (float *)calloc(bh, sizeof(float));
    c->v_scale    = (float *)calloc(bh, sizeof(float));
    c->k_hi_idx   = (uint8_t *)calloc(bhc, sizeof(uint8_t));
    c->k_hi_val   = (float *)calloc(bhc, sizeof(float));
    c->v_hi_idx   = (uint8_t *)calloc(bhc, sizeof(uint8_t));
    c->v_hi_val   = (float *)calloc(bhc, sizeof(float));
}

void ama10_pshkv_free(AMA10PSHKVCache *c) {
    free(c->orig_pos);
    free(c->importance);
    free(c->k_q8);
    free(c->v_q8);
    free(c->k_scale);
    free(c->v_scale);
    free(c->k_hi_idx);
    free(c->k_hi_val);
    free(c->v_hi_idx);
    free(c->v_hi_val);
    memset(c, 0, sizeof(*c));
}

void ama10_pshkv_reset(AMA10PSHKVCache *c) {
    c->count = 0;
    c->total_seen = 0;
}

/* Stage II: Channel-sliced asymmetric INT8 quantization + Top-25% FP32 salient channel retention */
static void pack_vec_stage2(const float *src, int D, int n_hi,
                            int8_t *dst_q8, float *dst_scale,
                            uint8_t *dst_hi_idx, float *dst_hi_val) {
    uint8_t is_hi[256];
    memset(is_hi, 0, sizeof(is_hi));

    /* Select top n_hi channels by magnitude for exact FP32 preservation */
    for (int k = 0; k < n_hi; ++k) {
        int best = 0;
        float bv = -1.0f;
        for (int d = 0; d < D && d < 256; ++d) {
            if (is_hi[d]) continue;
            float av = fabsf(src[d]);
            if (av > bv) { bv = av; best = d; }
        }
        is_hi[best] = 1;
        dst_hi_idx[k] = (uint8_t)best;
        dst_hi_val[k] = src[best];
    }

    /* Quantize remaining channels cleanly into INT8 (tight dynamic range without outliers!) */
    float amax = 1e-6f;
    for (int d = 0; d < D; ++d) {
        if (d < 256 && is_hi[d]) continue;
        float av = fabsf(src[d]);
        if (av > amax) amax = av;
    }
    float sc = amax / 127.0f;
    float inv_sc = 127.0f / amax;
    *dst_scale = sc;
    for (int d = 0; d < D; ++d) {
        if (d < 256 && is_hi[d]) {
            dst_q8[d] = 0;
        } else {
            int q = (int)lrintf(src[d] * inv_sc);
            if (q >  127) q =  127;
            if (q < -127) q = -127;
            dst_q8[d] = (int8_t)q;
        }
    }
}

static void unpack_vec_stage2(const int8_t *src_q8, float scale,
                              const uint8_t *hi_idx, const float *hi_val,
                              int D, int n_hi, float *dst) {
    for (int d = 0; d < D; ++d) dst[d] = (float)src_q8[d] * scale;
    for (int k = 0; k < n_hi; ++k) {
        int idx = (int)hi_idx[k];
        if (idx < D) dst[idx] = hi_val[k];
    }
}

void ama10_pshkv_append(AMA10PSHKVCache *c, const float *k_vec, const float *v_vec,
                        int orig_pos, float psdc_boundary_prob) {
    int slot = 0;
    if (c->count < c->max_budget) {
        slot = c->count++;
    } else {
        /* Stage I Eviction: protect [0..n_sink-1] attention sinks and the n_recent newest tokens;
           evict the lowest combined (attention mass + PS-DC boundary score) middle slot! */
        int best_evict = c->n_sink;
        float min_imp = 1e30f;
        int recent_cutoff = orig_pos - c->n_recent;
        for (int i = c->n_sink; i < c->count; ++i) {
            if (c->orig_pos[i] > recent_cutoff) continue;
            if (c->importance[i] < min_imp) {
                min_imp = c->importance[i];
                best_evict = i;
            }
        }
        slot = best_evict;
    }

    c->orig_pos[slot]   = orig_pos;
    /* Seed importance directly from PS-DC boundary probability (protects semantic anchors & '\n'!) */
    c->importance[slot] = 0.5f * psdc_boundary_prob + 0.1f;
    c->total_seen++;

    int KVH = c->n_kv_heads, hd = c->head_dim, nhi = c->n_fp32_ch;
    for (int kh = 0; kh < KVH; ++kh) {
        size_t s_h   = (size_t)slot * (size_t)KVH + (size_t)kh;
        size_t s_hd  = s_h * (size_t)hd;
        size_t s_hc  = s_h * (size_t)nhi;
        pack_vec_stage2(k_vec + (size_t)kh * hd, hd, nhi,
                        c->k_q8 + s_hd, &c->k_scale[s_h],
                        c->k_hi_idx + s_hc, c->k_hi_val + s_hc);
        pack_vec_stage2(v_vec + (size_t)kh * hd, hd, nhi,
                        c->v_q8 + s_hd, &c->v_scale[s_h],
                        c->v_hi_idx + s_hc, c->v_hi_val + s_hc);
    }
}

void ama10_pshkv_attend(AMA10PSHKVCache *c, const float *q_vec, int n_heads,
                        float scale, float *out_vec) {
    int N = c->count;
    int KVH = c->n_kv_heads, hd = c->head_dim, nhi = c->n_fp32_ch;
    int group = n_heads / KVH;
    memset(out_vec, 0, (size_t)n_heads * (size_t)hd * sizeof(float));
    if (N <= 0) return;

    float *scores = (float *)malloc((size_t)N * sizeof(float));
    float *k_tmp  = (float *)malloc((size_t)hd * sizeof(float));
    float *v_tmp  = (float *)malloc((size_t)hd * sizeof(float));
    float *imp_add = (float *)calloc((size_t)N, sizeof(float));

    for (int h = 0; h < n_heads; ++h) {
        int kh = h / group;
        const float *qh = q_vec + (size_t)h * hd;
        float mx = -1e30f;
        for (int s = 0; s < N; ++s) {
            size_t s_h  = (size_t)s * (size_t)KVH + (size_t)kh;
            unpack_vec_stage2(c->k_q8 + s_h * hd, c->k_scale[s_h],
                              c->k_hi_idx + s_h * nhi, c->k_hi_val + s_h * nhi,
                              hd, nhi, k_tmp);
            float dot = 0.0f;
            for (int d = 0; d < hd; ++d) dot += qh[d] * k_tmp[d];
            scores[s] = dot * scale;
            if (scores[s] > mx) mx = scores[s];
        }
        float sm = 0.0f;
        for (int s = 0; s < N; ++s) { scores[s] = expf(scores[s] - mx); sm += scores[s]; }
        float inv_s = 1.0f / (sm + 1e-12f);
        float *oh = out_vec + (size_t)h * hd;
        for (int s = 0; s < N; ++s) {
            float p = scores[s] * inv_s;
            imp_add[s] += p;
            size_t s_h = (size_t)s * (size_t)KVH + (size_t)kh;
            unpack_vec_stage2(c->v_q8 + s_h * hd, c->v_scale[s_h],
                              c->v_hi_idx + s_h * nhi, c->v_hi_val + s_h * nhi,
                              hd, nhi, v_tmp);
            for (int d = 0; d < hd; ++d) oh[d] += p * v_tmp[d];
        }
    }

    /* EMA update of Stage-I importance scores using observed heavy-hitter attention mass */
    float inv_h = 1.0f / (float)n_heads;
    for (int s = 0; s < N; ++s) {
        c->importance[s] = 0.85f * c->importance[s] + 0.15f * (imp_add[s] * inv_h);
    }

    free(scores); free(k_tmp); free(v_tmp); free(imp_add);
}

size_t ama10_pshkv_memory_bytes(const AMA10PSHKVCache *c) {
    size_t bh  = (size_t)c->max_budget * (size_t)c->n_kv_heads;
    size_t bhd = bh * (size_t)c->head_dim;
    size_t bhc = bh * (size_t)c->n_fp32_ch;
    return (size_t)c->max_budget * (sizeof(int) + sizeof(float))
         + 2 * bhd * sizeof(int8_t)
         + 2 * bh  * sizeof(float)
         + 2 * bhc * (sizeof(uint8_t) + sizeof(float));
}

float ama10_active_inference_free_energy(const float *h_curr, const float *h_prev, int n) {
    if (n <= 0) return 0.0f;
    double diff_sq = 0.0, norm_sq = 0.0;
    for (int i = 0; i < n; ++i) {
        double d = (double)h_curr[i] - (double)h_prev[i];
        diff_sq += d * d;
        norm_sq += (double)h_curr[i] * (double)h_curr[i];
    }
    return (float)(sqrt(diff_sq) / (sqrt(norm_sq) + 1e-6));
}

int ama10_bdh_clef_should_continue(float free_energy, int cur_step, int min_steps,
                                   int max_steps, float fe_threshold) {
    if (cur_step < min_steps) return 1;
    if (cur_step >= max_steps) return 0;
    return (free_energy >= fe_threshold) ? 1 : 0;
}
