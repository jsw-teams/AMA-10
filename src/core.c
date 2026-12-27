#include "ama10_core.h"
#include "ama10_opencl.h"
#include "opencl_internal.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef AMA10_USE_OPENMP
#include <omp.h>
#endif

#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#define AMA10_CORE_AVX2 1
static inline float core_hsum256(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}
static inline float core_dot_f32(const float *a, const float *b, int n) {
    __m256 acc = _mm256_setzero_ps();
    int j = 0;
    for (; j + 7 < n; j += 8) acc = _mm256_fmadd_ps(_mm256_loadu_ps(a + j), _mm256_loadu_ps(b + j), acc);
    float res = core_hsum256(acc);
    for (; j < n; ++j) res += a[j] * b[j];
    return res;
}
static inline float core_gdn_fwd_row(float *row_c, const float *row_p, const float *kt, const float *qt,
                                     float alpha, float be_i, int n) {
    __m256 va = _mm256_set1_ps(alpha);
    __m256 vb = _mm256_set1_ps(be_i);
    __m256 vy = _mm256_setzero_ps();
    int j = 0;
    for (; j + 7 < n; j += 8) {
        __m256 s = _mm256_fmadd_ps(vb, _mm256_loadu_ps(kt + j), _mm256_mul_ps(va, _mm256_loadu_ps(row_p + j)));
        _mm256_storeu_ps(row_c + j, s);
        vy = _mm256_fmadd_ps(s, _mm256_loadu_ps(qt + j), vy);
    }
    float y_acc = core_hsum256(vy);
    for (; j < n; ++j) {
        float s_ij = alpha * row_p[j] + be_i * kt[j];
        row_c[j] = s_ij;
        y_acc += s_ij * qt[j];
    }
    return y_acc;
}
static inline void core_axpy_f32(float *y, const float *x, float a, int n) {
    __m256 va = _mm256_set1_ps(a);
    int j = 0;
    for (; j + 7 < n; j += 8) {
        _mm256_storeu_ps(y + j, _mm256_fmadd_ps(va, _mm256_loadu_ps(x + j), _mm256_loadu_ps(y + j)));
    }
    for (; j < n; ++j) y[j] += a * x[j];
}
static inline void core_scale_axpy_f32(float *y, float s, const float *x, float a, int n) {
    __m256 vs = _mm256_set1_ps(s);
    __m256 va = _mm256_set1_ps(a);
    int j = 0;
    for (; j + 7 < n; j += 8) {
        _mm256_storeu_ps(y + j, _mm256_fmadd_ps(va, _mm256_loadu_ps(x + j), _mm256_mul_ps(vs, _mm256_loadu_ps(y + j))));
    }
    for (; j < n; ++j) y[j] = s * y[j] + a * x[j];
}
#else
#define AMA10_CORE_AVX2 0
static inline float core_dot_f32(const float *a, const float *b, int n) {
    float r = 0.0f; for (int j = 0; j < n; ++j) r += a[j] * b[j]; return r;
}
static inline float core_gdn_fwd_row(float *row_c, const float *row_p, const float *kt, const float *qt,
                                     float alpha, float be_i, int n) {
    float y = 0.0f;
    for (int j = 0; j < n; ++j) { float s = alpha * row_p[j] + be_i * kt[j]; row_c[j] = s; y += s * qt[j]; }
    return y;
}
static inline void core_axpy_f32(float *y, const float *x, float a, int n) {
    for (int j = 0; j < n; ++j) y[j] += a * x[j];
}
static inline void core_scale_axpy_f32(float *y, float s, const float *x, float a, int n) {
    for (int j = 0; j < n; ++j) y[j] = s * y[j] + a * x[j];
}
#endif

static float *find_grad(AMA10ParamList *params, const float *data_ptr) {
    for (size_t i = 0; i < params->count; ++i) {
        if (params->items[i].data == data_ptr) return params->items[i].grad;
    }
    return NULL;
}

static inline float sigmoid_f(float x) {
    return 1.0f / (1.0f + expf(-x));
}

void ama10_core_init(AMA10Core *core, const AMA10Config *cfg,
                     AMA10ParamList *params, AMA10Rng *rng) {
    core->n_layers = cfg->n_core_layers;
    core->D = cfg->d_model;
    core->n_heads = cfg->n_heads;
    core->n_kv_heads = cfg->n_kv_heads;
    core->head_dim = cfg->head_dim;
    core->d_ff = cfg->d_ff;
    core->default_recurrent_steps = cfg->recurrent_steps;
    core->use_psdc = cfg->use_psdc;

    core->g_prelude = ama10_param_register(params, core->D, 1, 0, "core.g_prelude", rng, 0.0f, 1);
    core->g_inj     = ama10_param_register(params, core->D, 1, 0, "core.g_inj",     rng, 0.0f, 1);
    core->gamma_inj = ama10_param_register(params, 1,       1, 0, "core.gamma_inj", rng, 0.0f, 1);
    core->gamma_inj[0] = 0.5f;
    core->eta_fb    = NULL;
    core->deta_fb   = NULL;
    if (core->use_psdc) {
        core->eta_fb  = ama10_param_register(params, 1, 1, 0, "core.eta_fb", rng, 0.0f, 0);
        core->eta_fb[0] = 0.25f;
        core->deta_fb = find_grad(params, core->eta_fb);
    }
    core->g_coda    = ama10_param_register(params, core->D, 1, 0, "core.g_coda",    rng, 0.0f, 1);

    core->dg_prelude = find_grad(params, core->g_prelude);
    core->dg_inj     = find_grad(params, core->g_inj);
    core->dgamma_inj = find_grad(params, core->gamma_inj);
    core->dg_coda    = find_grad(params, core->g_coda);

    core->layers = (AMA10Layer *)calloc((size_t)core->n_layers, sizeof(AMA10Layer));
    float std_d  = 1.0f / sqrtf((float)core->D);
    float std_ff = 1.0f / sqrtf((float)core->d_ff);
    float residual_scale = 1.0f / sqrtf(2.0f * (float)core->n_layers);

    for (int l = 0; l < core->n_layers; ++l) {
        AMA10Layer *ly = &core->layers[l];
        /* 1:1 Interleaved Hybrid Ratio: even -> Gated DeltaNet (O(1) memory), odd -> GQA+RoPE (deep recall) */
        ly->type = ((l & 1) == 1) ? AMA10_LAYER_GQA : AMA10_LAYER_GDN;
        ly->D = core->D;
        ly->n_heads = core->n_heads;
        ly->n_kv_heads = core->n_kv_heads;
        ly->head_dim = core->head_dim;
        ly->d_ff = core->d_ff;
        ly->use_qat = cfg->use_qat_ternary;
        ly->use_hadamard = cfg->use_hadamard_quest;

        int kv_dim = (ly->type == AMA10_LAYER_GQA) ? (ly->n_kv_heads * ly->head_dim) : ly->D;

        ly->g_norm1 = ama10_param_register(params, ly->D, 1, 0, "layer.g_norm1", rng, 0.0f, 1);
        ly->wq      = ama10_param_register(params, ly->D,  ly->D, 1, "layer.wq", rng, std_d, 0);
        ly->wk      = ama10_param_register(params, kv_dim, ly->D, 1, "layer.wk", rng, std_d, 0);
        ly->wv      = ama10_param_register(params, kv_dim, ly->D, 1, "layer.wv", rng, std_d, 0);
        ly->wo      = ama10_param_register(params, ly->D,  ly->D, 1, "layer.wo", rng, std_d * residual_scale, 0);

        ly->dg_norm1 = find_grad(params, ly->g_norm1);
        ly->dwq      = find_grad(params, ly->wq);
        ly->dwk      = find_grad(params, ly->wk);
        ly->dwv      = find_grad(params, ly->wv);
        ly->dwo      = find_grad(params, ly->wo);

        if (ly->type == AMA10_LAYER_GDN) {
            ly->wa = ama10_param_register(params, ly->n_heads, ly->D, 1, "layer.gdn_wa", rng, std_d * 0.5f, 0);
            ly->ba = ama10_param_register(params, ly->n_heads, 1,     0, "layer.gdn_ba", rng, 0.0f, 0);
            ly->wb = ama10_param_register(params, ly->n_heads, ly->D, 1, "layer.gdn_wb", rng, std_d * 0.5f, 0);
            ly->bb = ama10_param_register(params, ly->n_heads, 1,     0, "layer.gdn_bb", rng, 0.0f, 0);
            /* Initialize decay alpha near 0.85 (ba = +1.7), write beta near 0.3 (bb = -0.8) */
            for (int h = 0; h < ly->n_heads; ++h) {
                ly->ba[h] =  1.7f;
                ly->bb[h] = -0.8f;
            }
            ly->dwa = find_grad(params, ly->wa);
            ly->dba = find_grad(params, ly->ba);
            ly->dwb = find_grad(params, ly->wb);
            ly->dbb = find_grad(params, ly->bb);
        } else {
            ly->gq_norm  = ama10_param_register(params, ly->head_dim, 1, 0, "layer.gq_norm", rng, 0.0f, 1);
            ly->gk_norm  = ama10_param_register(params, ly->head_dim, 1, 0, "layer.gk_norm", rng, 0.0f, 1);
            ly->dgq_norm = find_grad(params, ly->gq_norm);
            ly->dgk_norm = find_grad(params, ly->gk_norm);
        }

        ly->g_norm2 = ama10_param_register(params, ly->D,    1,       0, "layer.g_norm2", rng, 0.0f, 1);
        ly->w_gate  = ama10_param_register(params, ly->d_ff, ly->D,   1, "layer.w_gate",  rng, std_d, 0);
        ly->w_up    = ama10_param_register(params, ly->d_ff, ly->D,   1, "layer.w_up",    rng, std_d, 0);
        ly->w_down  = ama10_param_register(params, ly->D,    ly->d_ff,1, "layer.w_down",  rng, std_ff * residual_scale, 0);

        ly->dg_norm2 = find_grad(params, ly->g_norm2);
        ly->dw_gate  = find_grad(params, ly->w_gate);
        ly->dw_up    = find_grad(params, ly->w_up);
        ly->dw_down  = find_grad(params, ly->w_down);

        /* Optional Shared + Top-K Routed Concept-MoE experts (2026.12.28) */
        ly->n_experts = (cfg->n_experts > 0 && cfg->n_experts <= AMA10_MAX_EXPERTS) ? cfg->n_experts : 0;
        ly->moe_top_k = (ly->n_experts > 0) ? (cfg->moe_top_k > 0 ? cfg->moe_top_k : 2) : 0;
        if (ly->moe_top_k > ly->n_experts) ly->moe_top_k = ly->n_experts;
        ly->moe_d_ff  = (ly->n_experts > 0) ? (cfg->moe_d_ff > 0 ? cfg->moe_d_ff : (ly->d_ff / 2)) : 0;
        if (ly->n_experts > 0) {
            float std_eff = 1.0f / sqrtf((float)ly->moe_d_ff);
            /* Router uses AdamW (is_matrix_2d=0) with small init for clean uniform initial routing */
            ly->w_router  = ama10_param_register(params, ly->n_experts, ly->D, 0, "layer.moe_router", rng, 0.02f, 0);
            ly->dw_router = find_grad(params, ly->w_router);
            for (int e = 0; e < ly->n_experts; ++e) {
                ly->w_egate[e]  = ama10_param_register(params, ly->moe_d_ff, ly->D,        1, "layer.moe_w_gate", rng, std_d, 0);
                ly->w_eup[e]    = ama10_param_register(params, ly->moe_d_ff, ly->D,        1, "layer.moe_w_up",   rng, std_d, 0);
                ly->w_edown[e]  = ama10_param_register(params, ly->D,        ly->moe_d_ff, 1, "layer.moe_w_down", rng, std_eff * residual_scale, 0);
                ly->dw_egate[e] = find_grad(params, ly->w_egate[e]);
                ly->dw_eup[e]   = find_grad(params, ly->w_eup[e]);
                ly->dw_edown[e] = find_grad(params, ly->w_edown[e]);
            }
        }
    }
}

void ama10_core_free(AMA10Core *core) {
    free(core->layers);
    core->layers = NULL;
}

static void core_cache_alloc_cpu_bufs(AMA10CoreCache *cache, const AMA10Core *core) {
    if (cache->x_prelude) return;
    int max_M        = cache->max_M;
    int max_single_M = cache->max_single_M;
    int max_B        = cache->max_B;
    int max_R        = cache->max_R;

    size_t MD = (size_t)max_M * (size_t)core->D;
    cache->x_prelude    = ama10_alloc_f32(MD);
    cache->prelude_rstd = ama10_alloc_f32((size_t)max_M);
    cache->h_states     = ama10_alloc_f32((size_t)(max_R + 1) * MD);
    cache->inj_pre      = ama10_alloc_f32((size_t)max_R * MD);
    cache->inj_rstd     = ama10_alloc_f32((size_t)max_R * (size_t)max_M);
    cache->inj_out      = ama10_alloc_f32((size_t)max_R * MD);
    cache->coda_rstd    = ama10_alloc_f32((size_t)max_M);

    for (int r = 0; r < max_R; ++r) {
        for (int l = 0; l < core->n_layers; ++l) {
            const AMA10Layer *ly = &core->layers[l];
            AMA10LayerCache *lc = &cache->layer_caches[r * core->n_layers + l];
            int kv_dim = (ly->type == AMA10_LAYER_GQA) ? (ly->n_kv_heads * ly->head_dim) : ly->D;

            lc->x_in     = ama10_alloc_f32(MD);
            lc->norm1    = ama10_alloc_f32(MD);
            lc->rstd1    = ama10_alloc_f32((size_t)max_M);
            lc->q        = ama10_alloc_f32(MD);
            lc->k        = ama10_alloc_f32((size_t)max_M * (size_t)kv_dim);
            lc->v        = ama10_alloc_f32((size_t)max_M * (size_t)kv_dim);
            lc->q_norm   = ama10_alloc_f32(MD);
            lc->k_norm   = ama10_alloc_f32((size_t)max_M * (size_t)kv_dim);
            lc->q_invn   = ama10_alloc_f32((size_t)max_M * (size_t)ly->n_heads);
            lc->k_invn   = ama10_alloc_f32((size_t)max_M * (size_t)(ly->type == AMA10_LAYER_GQA ? ly->n_kv_heads : ly->n_heads));

            if (ly->type == AMA10_LAYER_GDN) {
                lc->a_sig      = ama10_alloc_f32((size_t)max_M * (size_t)ly->n_heads);
                lc->b_sig      = ama10_alloc_f32((size_t)max_M * (size_t)ly->n_heads);
                /* Each sequence b has (M_b + 1) states -> total <= max_M + max_B states */
                lc->gdn_states = ama10_alloc_f32((size_t)(max_M + max_B) * (size_t)ly->n_heads * (size_t)ly->head_dim * (size_t)ly->head_dim);
                lc->gdn_u      = ama10_alloc_f32((size_t)max_M * (size_t)ly->n_heads * (size_t)ly->head_dim);
            } else {
                lc->attn_probs = ama10_alloc_f32((size_t)max_B * (size_t)ly->n_heads * (size_t)max_single_M * (size_t)max_single_M);
            }

            lc->mix_out  = ama10_alloc_f32(MD);
            lc->post_mix = ama10_alloc_f32(MD);
            lc->norm2    = ama10_alloc_f32(MD);
            lc->rstd2    = ama10_alloc_f32((size_t)max_M);
            lc->ff_gate  = ama10_alloc_f32((size_t)max_M * (size_t)ly->d_ff);
            lc->ff_up    = ama10_alloc_f32((size_t)max_M * (size_t)ly->d_ff);
            lc->ff_act   = ama10_alloc_f32((size_t)max_M * (size_t)ly->d_ff);
            if (ly->n_experts > 0) {
                lc->moe_probs = ama10_alloc_f32((size_t)max_M * (size_t)ly->n_experts);
                lc->moe_top_e = (int *)calloc((size_t)max_M * (size_t)ly->moe_top_k, sizeof(int));
                lc->moe_top_w = ama10_alloc_f32((size_t)max_M * (size_t)ly->moe_top_k);
            }
        }
    }
}

void ama10_core_cache_alloc_batched(AMA10CoreCache *cache, const AMA10Core *core,
                                    int max_B, int max_single_M, int max_R) {
    memset(cache, 0, sizeof(*cache));
    if (max_B < 1) max_B = 1;
    int max_M = max_B * max_single_M;
    cache->max_M = max_M;
    cache->max_single_M = max_single_M;
    cache->max_B = max_B;
    cache->max_R = max_R;
    cache->n_layers = core->n_layers;
    cache->D = core->D;

    int total_lc = max_R * core->n_layers;
    cache->layer_caches = (AMA10LayerCache *)calloc((size_t)total_lc, sizeof(AMA10LayerCache));

    /* When Full VRAM-Resident OpenCL Core is active, skip allocating multi-GB unused CPU caches;
       if execution ever falls back to CPU (e.g., QAT), core_cache_alloc_cpu_bufs allocates lazily. */
    int any_qat = 0;
    for (int l = 0; l < core->n_layers; ++l) {
        if (core->layers[l].use_qat || core->layers[l].use_hadamard) { any_qat = 1; break; }
    }
    int gpu_lean = (ama10_ocl_is_enabled() && max_B > 1 && !any_qat &&
                    core->head_dim > 0 && core->head_dim <= 64 && max_R <= 7);
    if (!gpu_lean) {
        core_cache_alloc_cpu_bufs(cache, core);
    }
}

void ama10_core_cache_alloc(AMA10CoreCache *cache, const AMA10Core *core,
                            int max_M, int max_R) {
    ama10_core_cache_alloc_batched(cache, core, 1, max_M, max_R);
}

void ama10_core_cache_free(AMA10CoreCache *cache) {
    if (cache->layer_caches) {
        int total_lc = cache->max_R * cache->n_layers;
        for (int i = 0; i < total_lc; ++i) {
            AMA10LayerCache *lc = &cache->layer_caches[i];
            free(lc->x_in);
            free(lc->norm1);
            free(lc->rstd1);
            free(lc->q);
            free(lc->k);
            free(lc->v);
            free(lc->q_norm);
            free(lc->k_norm);
            free(lc->q_invn);
            free(lc->k_invn);
            free(lc->a_sig);
            free(lc->b_sig);
            free(lc->gdn_states);
            free(lc->gdn_u);
            free(lc->attn_probs);
            free(lc->mix_out);
            free(lc->post_mix);
            free(lc->norm2);
            free(lc->rstd2);
            free(lc->ff_gate);
            free(lc->ff_up);
            free(lc->ff_act);
            free(lc->moe_probs);
            free(lc->moe_top_e);
            free(lc->moe_top_w);
        }
        free(cache->layer_caches);
    }
    free(cache->x_prelude);
    free(cache->prelude_rstd);
    free(cache->h_states);
    free(cache->inj_pre);
    free(cache->inj_rstd);
    free(cache->inj_out);
    free(cache->coda_rstd);
    memset(cache, 0, sizeof(*cache));
}

/* ---------------- Gated DeltaNet Layer Forward & Backward ---------------- */

static void gdn_mixer_forward(const AMA10Layer *ly, AMA10LayerCache *lc, int M) {
    int D = ly->D, H = ly->n_heads, hd = ly->head_dim;

    ama10_linear_forward(lc->q, lc->norm1, ly->wq, NULL, M, D, D, ly->use_qat, ly->use_hadamard);
    ama10_linear_forward(lc->k, lc->norm1, ly->wk, NULL, M, D, D, ly->use_qat, ly->use_hadamard);
    ama10_linear_forward(lc->v, lc->norm1, ly->wv, NULL, M, D, D, ly->use_qat, ly->use_hadamard);

    /* Per-head L2 normalization on Q and K -> spectral stability guaranteed */
    ama10_l2norm_forward(lc->q_norm, lc->q_invn, lc->q, M * H, hd, 1e-6f);
    ama10_l2norm_forward(lc->k_norm, lc->k_invn, lc->k, M * H, hd, 1e-6f);

    /* Per-head decay alpha_t and write-rate beta_t */
    ama10_linear_forward(lc->a_sig, lc->norm1, ly->wa, ly->ba, M, D, H, 0, 0);
    ama10_linear_forward(lc->b_sig, lc->norm1, ly->wb, ly->bb, M, D, H, 0, 0);
    for (int i = 0; i < M * H; ++i) {
        lc->a_sig[i] = sigmoid_f(lc->a_sig[i]);
        lc->b_sig[i] = sigmoid_f(lc->b_sig[i]);
    }

    size_t state_stride = (size_t)H * (size_t)hd * (size_t)hd;
    ama10_zero_f32(lc->gdn_states, state_stride); /* S_0 = 0 */

    for (int t = 0; t < M; ++t) {
        const float *S_prev_all = lc->gdn_states + (size_t)t * state_stride;
        float       *S_curr_all = lc->gdn_states + (size_t)(t + 1) * state_stride;

        for (int h = 0; h < H; ++h) {
            const float *S_prev = S_prev_all + (size_t)h * hd * hd;
            float       *S_curr = S_curr_all + (size_t)h * hd * hd;

            const float *qt = lc->q_norm + ((size_t)t * H + h) * hd;
            const float *kt = lc->k_norm + ((size_t)t * H + h) * hd;
            const float *vt = lc->v      + ((size_t)t * H + h) * hd;
            float       *ut = lc->gdn_u  + ((size_t)t * H + h) * hd;
            float       *yt = lc->mix_out + ((size_t)t * H + h) * hd;

            float alpha = lc->a_sig[t * H + h];
            float beta  = lc->b_sig[t * H + h];

            /* u_t = S_{t-1} @ k_t */
            for (int i = 0; i < hd; ++i) {
                ut[i] = core_dot_f32(S_prev + (size_t)i * hd, kt, hd);
            }

            /* S_t = alpha * S_{t-1} + beta * (v_t - alpha * u_t) @ k_t^T, and y_t = S_t @ q_t */
            for (int i = 0; i < hd; ++i) {
                float be_i = beta * (vt[i] - alpha * ut[i]);
                yt[i] = core_gdn_fwd_row(S_curr + (size_t)i * hd, S_prev + (size_t)i * hd,
                                         kt, qt, alpha, be_i, hd);
            }
        }
    }
}

static void gdn_mixer_backward(const AMA10Layer *ly, const AMA10LayerCache *lc,
                               const float *dmix_out, float *dnorm1, int M) {
    int D = ly->D, H = ly->n_heads, hd = ly->head_dim;

    float *dq_norm = ama10_alloc_f32((size_t)M * (size_t)D);
    float *dk_norm = ama10_alloc_f32((size_t)M * (size_t)D);
    float *dv      = ama10_alloc_f32((size_t)M * (size_t)D);
    float *da_pre  = ama10_alloc_f32((size_t)M * (size_t)H);
    float *db_pre  = ama10_alloc_f32((size_t)M * (size_t)H);

    size_t state_stride = (size_t)H * (size_t)hd * (size_t)hd;
    float *dS = ama10_alloc_f32(state_stride);
    float *g_vec = ama10_alloc_f32((size_t)hd);
    float *e_vec = ama10_alloc_f32((size_t)hd);
    float *du_vec = ama10_alloc_f32((size_t)hd);

    for (int t = M - 1; t >= 0; --t) {
        const float *S_prev_all = lc->gdn_states + (size_t)t * state_stride;
        const float *S_curr_all = lc->gdn_states + (size_t)(t + 1) * state_stride;

        for (int h = 0; h < H; ++h) {
            const float *S_prev = S_prev_all + (size_t)h * hd * hd;
            const float *S_curr = S_curr_all + (size_t)h * hd * hd;
            float       *dS_h   = dS + (size_t)h * hd * hd;

            const float *qt  = lc->q_norm + ((size_t)t * H + h) * hd;
            const float *kt  = lc->k_norm + ((size_t)t * H + h) * hd;
            const float *vt  = lc->v      + ((size_t)t * H + h) * hd;
            const float *ut  = lc->gdn_u  + ((size_t)t * H + h) * hd;
            const float *dyt = dmix_out   + ((size_t)t * H + h) * hd;

            float *dqt = dq_norm + ((size_t)t * H + h) * hd;
            float *dkt = dk_norm + ((size_t)t * H + h) * hd;
            float *dvt = dv      + ((size_t)t * H + h) * hd;

            float alpha = lc->a_sig[t * H + h];
            float beta  = lc->b_sig[t * H + h];

            /* 1. From y_t = S_t @ q_t */
            for (int j = 0; j < hd; ++j) dqt[j] = 0.0f;
            for (int i = 0; i < hd; ++i) {
                core_axpy_f32(dqt, S_curr + (size_t)i * hd, dyt[i], hd);
                core_axpy_f32(dS_h + (size_t)i * hd, qt, dyt[i], hd);
            }

            /* 2. g_t = dS_t @ k_t, e_t = v_t - alpha * u_t */
            float d_beta = 0.0f;
            float d_alpha = 0.0f;
            for (int i = 0; i < hd; ++i) {
                const float *drow = dS_h   + (size_t)i * hd;
                const float *prow = S_prev + (size_t)i * hd;
                float g_i = core_dot_f32(drow, kt, hd);
                d_alpha  += core_dot_f32(drow, prow, hd);
                g_vec[i] = g_i;
                e_vec[i] = vt[i] - alpha * ut[i];
                d_beta  += g_i * e_vec[i];

                float de_i = beta * g_i;
                dvt[i]    = de_i;
                du_vec[i] = -alpha * de_i;
                d_alpha  -= de_i * ut[i];
            }

            da_pre[t * H + h] = d_alpha * alpha * (1.0f - alpha);
            db_pre[t * H + h] = d_beta  * beta  * (1.0f - beta);

            /* 3. dk_t = beta * dS_t^T @ e_t + S_{t-1}^T @ du_t & 4. Propagate dS_{t-1} */
            for (int j = 0; j < hd; ++j) dkt[j] = 0.0f;
            for (int i = 0; i < hd; ++i) {
                core_axpy_f32(dkt, dS_h   + (size_t)i * hd, beta * e_vec[i], hd);
                core_axpy_f32(dkt, S_prev + (size_t)i * hd, du_vec[i],       hd);
                core_scale_axpy_f32(dS_h + (size_t)i * hd, alpha, kt, du_vec[i], hd);
            }
        }
    }

    float *dq = ama10_alloc_f32((size_t)M * (size_t)D);
    float *dk = ama10_alloc_f32((size_t)M * (size_t)D);
    ama10_l2norm_backward(dq, dq_norm, lc->q_norm, lc->q_invn, M * H, hd);
    ama10_l2norm_backward(dk, dk_norm, lc->k_norm, lc->k_invn, M * H, hd);

    ama10_linear_backward(dnorm1, ly->dwq, NULL, dq, lc->norm1, ly->wq, M, D, D, ly->use_qat, ly->use_hadamard);
    ama10_linear_backward(dnorm1, ly->dwk, NULL, dk, lc->norm1, ly->wk, M, D, D, ly->use_qat, ly->use_hadamard);
    ama10_linear_backward(dnorm1, ly->dwv, NULL, dv, lc->norm1, ly->wv, M, D, D, ly->use_qat, ly->use_hadamard);
    ama10_linear_backward(dnorm1, ly->dwa, ly->dba, da_pre, lc->norm1, ly->wa, M, D, H, 0, 0);
    ama10_linear_backward(dnorm1, ly->dwb, ly->dbb, db_pre, lc->norm1, ly->wb, M, D, H, 0, 0);

    free(dq_norm);
    free(dk_norm);
    free(dv);
    free(da_pre);
    free(db_pre);
    free(dS);
    free(g_vec);
    free(e_vec);
    free(du_vec);
    free(dq);
    free(dk);
}

/* ---------------- GQA Attention (QK-Norm + RoPE) Forward & Backward ---------------- */

static void gqa_mixer_forward(const AMA10Layer *ly, AMA10LayerCache *lc, int M) {
    int D = ly->D, H = ly->n_heads, KVH = ly->n_kv_heads, hd = ly->head_dim;
    int kv_dim = KVH * hd;
    int group = H / KVH;
    float scale = 1.0f / sqrtf((float)hd);

    ama10_linear_forward(lc->q, lc->norm1, ly->wq, NULL, M, D, D,      ly->use_qat, ly->use_hadamard);
    ama10_linear_forward(lc->k, lc->norm1, ly->wk, NULL, M, D, kv_dim, ly->use_qat, ly->use_hadamard);
    ama10_linear_forward(lc->v, lc->norm1, ly->wv, NULL, M, D, kv_dim, ly->use_qat, ly->use_hadamard);

    /* QK-Norm + RoPE */
    ama10_rmsnorm_forward(lc->q_norm, lc->q_invn, lc->q, ly->gq_norm, M * H,   hd, 1e-5f);
    ama10_rmsnorm_forward(lc->k_norm, lc->k_invn, lc->k, ly->gk_norm, M * KVH, hd, 1e-5f);
    ama10_rope_forward(lc->q_norm, M, H,   hd, 10000.0f);
    ama10_rope_forward(lc->k_norm, M, KVH, hd, 10000.0f);

    /* Causal scaled dot-product attention */
    for (int h = 0; h < H; ++h) {
        int kh = h / group;
        for (int t = 0; t < M; ++t) {
            const float *qt = lc->q_norm + ((size_t)t * H + h) * hd;
            float *pt = lc->attn_probs + ((size_t)h * M + t) * M;

            float max_s = -1e30f;
            for (int s = 0; s <= t; ++s) {
                const float *ks = lc->k_norm + ((size_t)s * KVH + kh) * hd;
                float dot = 0.0f;
                for (int d = 0; d < hd; ++d) dot += qt[d] * ks[d];
                dot *= scale;
                pt[s] = dot;
                if (dot > max_s) max_s = dot;
            }
            float sum_e = 0.0f;
            for (int s = 0; s <= t; ++s) {
                float e = expf(pt[s] - max_s);
                pt[s] = e;
                sum_e += e;
            }
            float inv_e = 1.0f / sum_e;
            for (int s = 0; s <= t; ++s) pt[s] *= inv_e;
            for (int s = t + 1; s < M; ++s) pt[s] = 0.0f;

            float *yt = lc->mix_out + ((size_t)t * H + h) * hd;
            for (int d = 0; d < hd; ++d) yt[d] = 0.0f;
            for (int s = 0; s <= t; ++s) {
                float p = pt[s];
                const float *vs = lc->v + ((size_t)s * KVH + kh) * hd;
                for (int d = 0; d < hd; ++d) yt[d] += p * vs[d];
            }
        }
    }
}

static void gqa_mixer_backward(const AMA10Layer *ly, const AMA10LayerCache *lc,
                               const float *dmix_out, float *dnorm1, int M) {
    int D = ly->D, H = ly->n_heads, KVH = ly->n_kv_heads, hd = ly->head_dim;
    int kv_dim = KVH * hd;
    int group = H / KVH;
    float scale = 1.0f / sqrtf((float)hd);

    float *dq_rope = ama10_alloc_f32((size_t)M * (size_t)D);
    float *dk_rope = ama10_alloc_f32((size_t)M * (size_t)kv_dim);
    float *dv      = ama10_alloc_f32((size_t)M * (size_t)kv_dim);
    float *dp_row  = ama10_alloc_f32((size_t)M);

    for (int h = 0; h < H; ++h) {
        int kh = h / group;
        for (int t = 0; t < M; ++t) {
            const float *qt  = lc->q_norm + ((size_t)t * H + h) * hd;
            const float *dyt = dmix_out   + ((size_t)t * H + h) * hd;
            const float *pt  = lc->attn_probs + ((size_t)h * M + t) * M;
            float       *dqt = dq_rope + ((size_t)t * H + h) * hd;

            /* dV and dP */
            float sum_p_dp = 0.0f;
            for (int s = 0; s <= t; ++s) {
                const float *vs = lc->v + ((size_t)s * KVH + kh) * hd;
                float *dvs      = dv    + ((size_t)s * KVH + kh) * hd;
                float p = pt[s];
                float dp = 0.0f;
                for (int d = 0; d < hd; ++d) {
                    dvs[d] += p * dyt[d];
                    dp     += dyt[d] * vs[d];
                }
                dp_row[s] = dp;
                sum_p_dp += p * dp;
            }

            /* Softmax backward -> dscores -> dQ, dK */
            for (int s = 0; s <= t; ++s) {
                float ds = pt[s] * (dp_row[s] - sum_p_dp) * scale;
                const float *ks = lc->k_norm + ((size_t)s * KVH + kh) * hd;
                float *dks      = dk_rope    + ((size_t)s * KVH + kh) * hd;
                for (int d = 0; d < hd; ++d) {
                    dqt[d] += ds * ks[d];
                    dks[d] += ds * qt[d];
                }
            }
        }
    }

    /* Inverse RoPE + QK-Norm backward */
    ama10_rope_backward(dq_rope, M, H,   hd, 10000.0f);
    ama10_rope_backward(dk_rope, M, KVH, hd, 10000.0f);

    float *dq = ama10_alloc_f32((size_t)M * (size_t)D);
    float *dk = ama10_alloc_f32((size_t)M * (size_t)kv_dim);
    ama10_rmsnorm_backward(dq, ly->dgq_norm, dq_rope, lc->q, ly->gq_norm, lc->q_invn, M * H,   hd);
    ama10_rmsnorm_backward(dk, ly->dgk_norm, dk_rope, lc->k, ly->gk_norm, lc->k_invn, M * KVH, hd);

    ama10_linear_backward(dnorm1, ly->dwq, NULL, dq, lc->norm1, ly->wq, M, D, D,      ly->use_qat, ly->use_hadamard);
    ama10_linear_backward(dnorm1, ly->dwk, NULL, dk, lc->norm1, ly->wk, M, D, kv_dim, ly->use_qat, ly->use_hadamard);
    ama10_linear_backward(dnorm1, ly->dwv, NULL, dv, lc->norm1, ly->wv, M, D, kv_dim, ly->use_qat, ly->use_hadamard);

    free(dq_rope);
    free(dk_rope);
    free(dv);
    free(dp_row);
    free(dq);
    free(dk);
}

/* ---------------- Shared + Top-K Routed Concept-MoE CPU Reference ---------------- */

static void moe_ffn_forward_cpu(const AMA10Layer *ly, AMA10LayerCache *lc, float *x_out, int M) {
    int E = ly->n_experts, K = ly->moe_top_k, D = ly->D, Eff = ly->moe_d_ff;
    if (E <= 0 || K <= 0 || M <= 0) return;

    float *rlog = ama10_alloc_f32((size_t)M * (size_t)E);
    ama10_linear_forward(rlog, lc->norm2, ly->w_router, NULL, M, D, E, 0, 0);

    for (int m = 0; m < M; ++m) {
        const float *rl = rlog + (size_t)m * E;
        float *pr = lc->moe_probs + (size_t)m * E;
        float mx = rl[0];
        for (int e = 1; e < E; ++e) if (rl[e] > mx) mx = rl[e];
        float sm = 0.0f;
        for (int e = 0; e < E; ++e) { pr[e] = expf(rl[e] - mx); sm += pr[e]; }
        float inv_s = 1.0f / (sm + 1e-12f);
        for (int e = 0; e < E; ++e) pr[e] *= inv_s;

        int *te = lc->moe_top_e + (size_t)m * K;
        float *tw = lc->moe_top_w + (size_t)m * K;
        for (int k = 0; k < K; ++k) {
            int best = -1;
            float bv = -1e30f;
            for (int e = 0; e < E; ++e) {
                int used = 0;
                for (int j = 0; j < k; ++j) if (te[j] == e) used = 1;
                if (!used && pr[e] > bv) { bv = pr[e]; best = e; }
            }
            te[k] = best;
            tw[k] = bv;
        }
    }
    free(rlog);

    int *ids = (int *)malloc((size_t)M * sizeof(int));
    float *ws = ama10_alloc_f32((size_t)M);
    float *xe = ama10_alloc_f32((size_t)M * (size_t)D);
    float *eg = ama10_alloc_f32((size_t)M * (size_t)Eff);
    float *eu = ama10_alloc_f32((size_t)M * (size_t)Eff);
    float *ea = ama10_alloc_f32((size_t)M * (size_t)Eff);
    float *ey = ama10_alloc_f32((size_t)M * (size_t)D);

    for (int e = 0; e < E; ++e) {
        int Me = 0;
        for (int m = 0; m < M; ++m) {
            for (int k = 0; k < K; ++k) {
                if (lc->moe_top_e[(size_t)m * K + k] == e) {
                    ids[Me] = m;
                    ws[Me]  = lc->moe_top_w[(size_t)m * K + k];
                    memcpy(xe + (size_t)Me * D, lc->norm2 + (size_t)m * D, (size_t)D * sizeof(float));
                    Me++;
                    break;
                }
            }
        }
        if (Me == 0) continue;
        ama10_linear_forward(eg, xe, ly->w_egate[e], NULL, Me, D, Eff, ly->use_qat, ly->use_hadamard);
        ama10_linear_forward(eu, xe, ly->w_eup[e],   NULL, Me, D, Eff, ly->use_qat, ly->use_hadamard);
        size_t meff = (size_t)Me * (size_t)Eff;
        for (size_t i = 0; i < meff; ++i) ea[i] = ama10_silu(eg[i]) * eu[i];
        ama10_linear_forward(ey, ea, ly->w_edown[e], NULL, Me, Eff, D, ly->use_qat, ly->use_hadamard);
        for (int i = 0; i < Me; ++i) {
            float g = ws[i];
            float *dst = x_out + (size_t)ids[i] * D;
            const float *src = ey + (size_t)i * D;
            core_axpy_f32(dst, src, g, D);
        }
    }
    free(ids); free(ws); free(xe); free(eg); free(eu); free(ea); free(ey);
}

static void moe_ffn_backward_cpu(const AMA10Layer *ly, const AMA10LayerCache *lc,
                                 const float *dx_out, float *dnorm2, int M) {
    int E = ly->n_experts, K = ly->moe_top_k, D = ly->D, Eff = ly->moe_d_ff;
    if (E <= 0 || K <= 0 || M <= 0) return;

    float *dp    = ama10_alloc_f32((size_t)M * (size_t)E);
    float *drlog = ama10_alloc_f32((size_t)M * (size_t)E);
    int   *ids   = (int *)malloc((size_t)M * sizeof(int));
    float *ws    = ama10_alloc_f32((size_t)M);
    float *xe    = ama10_alloc_f32((size_t)M * (size_t)D);
    float *eg    = ama10_alloc_f32((size_t)M * (size_t)Eff);
    float *eu    = ama10_alloc_f32((size_t)M * (size_t)Eff);
    float *ea    = ama10_alloc_f32((size_t)M * (size_t)Eff);
    float *ey    = ama10_alloc_f32((size_t)M * (size_t)D);
    float *sdy   = ama10_alloc_f32((size_t)M * (size_t)D);
    float *dea   = ama10_alloc_f32((size_t)M * (size_t)Eff);
    float *deg   = ama10_alloc_f32((size_t)M * (size_t)Eff);
    float *deu   = ama10_alloc_f32((size_t)M * (size_t)Eff);
    float *dxe   = ama10_alloc_f32((size_t)M * (size_t)D);

    for (int e = 0; e < E; ++e) {
        int Me = 0;
        for (int m = 0; m < M; ++m) {
            for (int k = 0; k < K; ++k) {
                if (lc->moe_top_e[(size_t)m * K + k] == e) {
                    ids[Me] = m;
                    ws[Me]  = lc->moe_top_w[(size_t)m * K + k];
                    memcpy(xe + (size_t)Me * D, lc->norm2 + (size_t)m * D, (size_t)D * sizeof(float));
                    Me++;
                    break;
                }
            }
        }
        if (Me == 0) continue;
        ama10_linear_forward(eg, xe, ly->w_egate[e], NULL, Me, D, Eff, ly->use_qat, ly->use_hadamard);
        ama10_linear_forward(eu, xe, ly->w_eup[e],   NULL, Me, D, Eff, ly->use_qat, ly->use_hadamard);
        size_t meff = (size_t)Me * (size_t)Eff;
        for (size_t i = 0; i < meff; ++i) ea[i] = ama10_silu(eg[i]) * eu[i];
        ama10_linear_forward(ey, ea, ly->w_edown[e], NULL, Me, Eff, D, ly->use_qat, ly->use_hadamard);

        for (int i = 0; i < Me; ++i) {
            int m = ids[i];
            const float *dym = dx_out + (size_t)m * D;
            const float *eyi = ey + (size_t)i * D;
            dp[(size_t)m * E + e] += core_dot_f32(dym, eyi, D);
            float g = ws[i];
            float *sd = sdy + (size_t)i * D;
            for (int d = 0; d < D; ++d) sd[d] = g * dym[d];
        }

        ama10_zero_f32(dea, meff);
        ama10_linear_backward(dea, ly->dw_edown[e], NULL, sdy, ea, ly->w_edown[e], Me, Eff, D, ly->use_qat, ly->use_hadamard);
        for (size_t i = 0; i < meff; ++i) {
            float g = eg[i], u = eu[i];
            deg[i] = dea[i] * u * ama10_silu_grad(g);
            deu[i] = dea[i] * ama10_silu(g);
        }
        ama10_zero_f32(dxe, (size_t)Me * (size_t)D);
        ama10_linear_backward(dxe, ly->dw_egate[e], NULL, deg, xe, ly->w_egate[e], Me, D, Eff, ly->use_qat, ly->use_hadamard);
        ama10_linear_backward(dxe, ly->dw_eup[e],   NULL, deu, xe, ly->w_eup[e],   Me, D, Eff, ly->use_qat, ly->use_hadamard);
        for (int i = 0; i < Me; ++i) {
            float *dst = dnorm2 + (size_t)ids[i] * D;
            const float *src = dxe + (size_t)i * D;
            core_axpy_f32(dst, src, 1.0f, D);
        }
    }

    for (int m = 0; m < M; ++m) {
        const float *pr = lc->moe_probs + (size_t)m * E;
        const float *dpm = dp + (size_t)m * E;
        float *dr = drlog + (size_t)m * E;
        float dot = 0.0f;
        for (int e = 0; e < E; ++e) dot += pr[e] * dpm[e];
        for (int e = 0; e < E; ++e) dr[e] = pr[e] * (dpm[e] - dot);
    }
    ama10_linear_backward(dnorm2, ly->dw_router, NULL, drlog, lc->norm2, ly->w_router, M, D, E, 0, 0);

    free(dp); free(drlog); free(ids); free(ws); free(xe);
    free(eg); free(eu); free(ea); free(ey); free(sdy);
    free(dea); free(deg); free(deu); free(dxe);
}

/* ---------------- Single Layer Forward & Backward ---------------- */

static void layer_forward(const AMA10Layer *ly, AMA10LayerCache *lc,
                          const float *x_in, float *x_out, int M) {
    int D = ly->D, d_ff = ly->d_ff;
    size_t MD = (size_t)M * (size_t)D;

    memcpy(lc->x_in, x_in, MD * sizeof(float));
    ama10_rmsnorm_forward(lc->norm1, lc->rstd1, lc->x_in, ly->g_norm1, M, D, 1e-5f);

    if (ly->type == AMA10_LAYER_GDN) {
        gdn_mixer_forward(ly, lc, M);
    } else {
        gqa_mixer_forward(ly, lc, M);
    }

    ama10_linear_forward(lc->post_mix, lc->mix_out, ly->wo, NULL, M, D, D, ly->use_qat, ly->use_hadamard);
    for (size_t i = 0; i < MD; ++i) lc->post_mix[i] += lc->x_in[i];

    /* Shared SwiGLU FFN + Optional Top-K Routed Concept-MoE */
    ama10_rmsnorm_forward(lc->norm2, lc->rstd2, lc->post_mix, ly->g_norm2, M, D, 1e-5f);
    ama10_linear_forward(lc->ff_gate, lc->norm2, ly->w_gate, NULL, M, D, d_ff, ly->use_qat, ly->use_hadamard);
    ama10_linear_forward(lc->ff_up,   lc->norm2, ly->w_up,   NULL, M, D, d_ff, ly->use_qat, ly->use_hadamard);

    for (size_t i = 0; i < (size_t)M * (size_t)d_ff; ++i) {
        lc->ff_act[i] = ama10_silu(lc->ff_gate[i]) * lc->ff_up[i];
    }

    ama10_linear_forward(x_out, lc->ff_act, ly->w_down, NULL, M, d_ff, D, ly->use_qat, ly->use_hadamard);
    for (size_t i = 0; i < MD; ++i) x_out[i] += lc->post_mix[i];
    if (ly->n_experts > 0) moe_ffn_forward_cpu(ly, lc, x_out, M);
}

static void layer_backward(const AMA10Layer *ly, const AMA10LayerCache *lc,
                           const float *dx_out, float *dx_in, int M) {
    int D = ly->D, d_ff = ly->d_ff;
    size_t MD = (size_t)M * (size_t)D;
    size_t MFF = (size_t)M * (size_t)d_ff;

    float *dpost_mix = ama10_alloc_f32(MD);
    float *dff_act   = ama10_alloc_f32(MFF);
    float *dff_gate  = ama10_alloc_f32(MFF);
    float *dff_up    = ama10_alloc_f32(MFF);
    float *dnorm2    = ama10_alloc_f32(MD);
    float *dmix_out  = ama10_alloc_f32(MD);
    float *dnorm1    = ama10_alloc_f32(MD);

    memcpy(dpost_mix, dx_out, MD * sizeof(float));
    ama10_linear_backward(dff_act, ly->dw_down, NULL, dx_out, lc->ff_act, ly->w_down,
                          M, d_ff, D, ly->use_qat, ly->use_hadamard);

    for (size_t i = 0; i < MFF; ++i) {
        float g = lc->ff_gate[i];
        float u = lc->ff_up[i];
        dff_gate[i] = dff_act[i] * u * ama10_silu_grad(g);
        dff_up[i]   = dff_act[i] * ama10_silu(g);
    }

    ama10_linear_backward(dnorm2, ly->dw_gate, NULL, dff_gate, lc->norm2, ly->w_gate,
                          M, D, d_ff, ly->use_qat, ly->use_hadamard);
    ama10_linear_backward(dnorm2, ly->dw_up,   NULL, dff_up,   lc->norm2, ly->w_up,
                          M, D, d_ff, ly->use_qat, ly->use_hadamard);
    if (ly->n_experts > 0) moe_ffn_backward_cpu(ly, lc, dx_out, dnorm2, M);
    ama10_rmsnorm_backward(dpost_mix, ly->dg_norm2, dnorm2, lc->post_mix, ly->g_norm2, lc->rstd2, M, D);

    memcpy(dx_in, dpost_mix, MD * sizeof(float));
    ama10_linear_backward(dmix_out, ly->dwo, NULL, dpost_mix, lc->mix_out, ly->wo,
                          M, D, D, ly->use_qat, ly->use_hadamard);

    if (ly->type == AMA10_LAYER_GDN) {
        gdn_mixer_backward(ly, lc, dmix_out, dnorm1, M);
    } else {
        gqa_mixer_backward(ly, lc, dmix_out, dnorm1, M);
    }

    ama10_rmsnorm_backward(dx_in, ly->dg_norm1, dnorm1, lc->x_in, ly->g_norm1, lc->rstd1, M, D);

    free(dpost_mix);
    free(dff_act);
    free(dff_gate);
    free(dff_up);
    free(dnorm2);
    free(dmix_out);
    free(dnorm1);
}

/* ---------------- Recurrent Depth Core Forward & Exact BPTT Backward ---------------- */

void ama10_core_forward(const AMA10Core *core, AMA10CoreCache *cache,
                        const float *z_in, float *z_out,
                        int M, int recurrent_steps) {
    if (!cache->x_prelude) core_cache_alloc_cpu_bufs(cache, core);
    if (recurrent_steps < 1) recurrent_steps = 1;
    if (recurrent_steps > cache->max_R) recurrent_steps = cache->max_R;
    cache->last_M = M;
    cache->last_R = recurrent_steps;

    int D = core->D;
    size_t MD = (size_t)M * (size_t)D;

    /* Prelude RMSNorm */
    ama10_rmsnorm_forward(cache->x_prelude, cache->prelude_rstd, z_in, core->g_prelude, M, D, 1e-5f);
    memcpy(cache->h_states, cache->x_prelude, MD * sizeof(float)); /* h^(0) = x_prelude */

    float gamma = core->gamma_inj[0];
    float eta   = (core->use_psdc && core->eta_fb) ? core->eta_fb[0] : 0.0f;
    float *buf_a = ama10_alloc_f32(MD);
    float *buf_b = ama10_alloc_f32(MD);

    for (int r = 0; r < recurrent_steps; ++r) {
        const float *h_curr = cache->h_states + (size_t)r * MD;
        float       *h_next = cache->h_states + (size_t)(r + 1) * MD;
        float       *ipre   = cache->inj_pre  + (size_t)r * MD;
        float       *irstd  = cache->inj_rstd + (size_t)r * (size_t)M;
        float       *iout   = cache->inj_out  + (size_t)r * MD;

        /* AMA-10 CLEF Input Injection:
           r == 0: u^(0) = RMSNorm(h^(0) + gamma * x_prelude)
           r >= 1: u^(r) = RMSNorm(h^(r) + gamma * x_prelude + eta_fb * (h^(r) - h^(r-1))) */
        if (core->use_psdc && core->eta_fb && r >= 1) {
            const float *h_prev = cache->h_states + (size_t)(r - 1) * MD;
            for (size_t i = 0; i < MD; ++i) {
                ipre[i] = h_curr[i] + gamma * cache->x_prelude[i] + eta * (h_curr[i] - h_prev[i]);
            }
        } else {
            for (size_t i = 0; i < MD; ++i) {
                ipre[i] = h_curr[i] + gamma * cache->x_prelude[i];
            }
        }
        ama10_rmsnorm_forward(iout, irstd, ipre, core->g_inj, M, D, 1e-5f);

        memcpy(buf_a, iout, MD * sizeof(float));
        for (int l = 0; l < core->n_layers; ++l) {
            AMA10LayerCache *lc = &cache->layer_caches[r * core->n_layers + l];
            layer_forward(&core->layers[l], lc, buf_a, buf_b, M);
            float *tmp = buf_a; buf_a = buf_b; buf_b = tmp;
        }
        memcpy(h_next, buf_a, MD * sizeof(float));
    }

    /* Coda RMSNorm */
    const float *h_final = cache->h_states + (size_t)recurrent_steps * MD;
    ama10_rmsnorm_forward(z_out, cache->coda_rstd, h_final, core->g_coda, M, D, 1e-5f);

    free(buf_a);
    free(buf_b);
}

void ama10_core_backward(const AMA10Core *core, const AMA10CoreCache *cache,
                         const float *z_in, const float *dz_out, float *dz_in) {
    int M = cache->last_M;
    int R = cache->last_R;
    int D = core->D;
    size_t MD = (size_t)M * (size_t)D;
    float gamma = core->gamma_inj[0];
    float eta   = (core->use_psdc && core->eta_fb) ? core->eta_fb[0] : 0.0f;

    float *dh = ama10_alloc_f32(MD);
    float *dh_skip = ama10_alloc_f32(MD);
    float *dx_prelude = ama10_alloc_f32(MD);
    float *buf_a = ama10_alloc_f32(MD);
    float *buf_b = ama10_alloc_f32(MD);
    float *dinj_pre = ama10_alloc_f32(MD);

    /* Coda backward */
    const float *h_final = cache->h_states + (size_t)R * MD;
    ama10_rmsnorm_backward(dh, core->dg_coda, dz_out, h_final, core->g_coda, cache->coda_rstd, M, D);

    /* Exact BPTT across all R recurrent iterations (including CLEF skip-residual) */
    for (int r = R - 1; r >= 0; --r) {
        memcpy(buf_a, dh, MD * sizeof(float));
        for (int l = core->n_layers - 1; l >= 0; --l) {
            const AMA10LayerCache *lc = &cache->layer_caches[r * core->n_layers + l];
            ama10_zero_f32(buf_b, MD);
            layer_backward(&core->layers[l], lc, buf_a, buf_b, M);
            float *tmp = buf_a; buf_a = buf_b; buf_b = tmp;
        }

        const float *ipre  = cache->inj_pre  + (size_t)r * MD;
        const float *irstd = cache->inj_rstd + (size_t)r * (size_t)M;
        ama10_zero_f32(dinj_pre, MD);
        ama10_rmsnorm_backward(dinj_pre, core->dg_inj, buf_a, ipre, core->g_inj, irstd, M, D);

        float dgamma_acc = 0.0f;
        if (core->use_psdc && core->eta_fb && r >= 1) {
            const float *h_curr = cache->h_states + (size_t)r * MD;
            const float *h_prev = cache->h_states + (size_t)(r - 1) * MD;
            float deta_acc = 0.0f;
            for (size_t i = 0; i < MD; ++i) {
                float di = dinj_pre[i];
                dx_prelude[i] += gamma * di;
                dgamma_acc    += di * cache->x_prelude[i];
                deta_acc      += di * (h_curr[i] - h_prev[i]);
                dh[i]          = (1.0f + eta) * di + dh_skip[i];
                dh_skip[i]     = -eta * di;
            }
            core->deta_fb[0] += deta_acc;
        } else {
            for (size_t i = 0; i < MD; ++i) {
                float di = dinj_pre[i];
                dx_prelude[i] += gamma * di;
                dgamma_acc    += di * cache->x_prelude[i];
                dh[i]          = di + dh_skip[i];
                dh_skip[i]     = 0.0f;
            }
        }
        core->dgamma_inj[0] += dgamma_acc;
    }

    /* h^(0) == x_prelude */
    for (size_t i = 0; i < MD; ++i) dx_prelude[i] += dh[i];

    ama10_zero_f32(dz_in, MD);
    ama10_rmsnorm_backward(dz_in, core->dg_prelude, dx_prelude, z_in,
                           core->g_prelude, cache->prelude_rstd, M, D);

    free(dh);
    free(dh_skip);
    free(dx_prelude);
    free(buf_a);
    free(buf_b);
    free(dinj_pre);
}

/* ---------------- Ragged-Batched RTX 4050 GPU-Accelerated Core Forward & Backward ---------------- */

static void gdn_mixer_batched_forward(const AMA10Layer *ly, AMA10LayerCache *lc,
                                      const int *M_list, const int *M_offsets, int B, int M_total) {
    int D = ly->D, H = ly->n_heads, hd = ly->head_dim;

    ama10_linear_forward(lc->q, lc->norm1, ly->wq, NULL, M_total, D, D, ly->use_qat, ly->use_hadamard);
    ama10_linear_forward(lc->k, lc->norm1, ly->wk, NULL, M_total, D, D, ly->use_qat, ly->use_hadamard);
    ama10_linear_forward(lc->v, lc->norm1, ly->wv, NULL, M_total, D, D, ly->use_qat, ly->use_hadamard);

    ama10_l2norm_forward(lc->q_norm, lc->q_invn, lc->q, M_total * H, hd, 1e-6f);
    ama10_l2norm_forward(lc->k_norm, lc->k_invn, lc->k, M_total * H, hd, 1e-6f);

    ama10_linear_forward(lc->a_sig, lc->norm1, ly->wa, ly->ba, M_total, D, H, 0, 0);
    ama10_linear_forward(lc->b_sig, lc->norm1, ly->wb, ly->bb, M_total, D, H, 0, 0);
    for (int i = 0; i < M_total * H; ++i) {
        lc->a_sig[i] = sigmoid_f(lc->a_sig[i]);
        lc->b_sig[i] = sigmoid_f(lc->b_sig[i]);
    }

    if (ama10_ocl_gdn_batched_forward(lc, lc->q_norm, lc->k_norm, lc->v,
                                      lc->a_sig, lc->b_sig, lc->gdn_u, lc->mix_out,
                                      M_list, M_offsets, B, M_total, H, hd) == 0) {
        return;
    }

    size_t state_stride = (size_t)H * (size_t)hd * (size_t)hd;
    int b;
#ifdef AMA10_USE_OPENMP
    #pragma omp parallel for schedule(dynamic) if(B > 1)
#endif
    for (b = 0; b < B; ++b) {
        int off = M_offsets[b];
        int Mb  = M_list[b];
        float *states_b = lc->gdn_states + (size_t)(off + b) * state_stride;
        ama10_zero_f32(states_b, state_stride); /* S_0 = 0 for each sequence independently */

        for (int t = 0; t < Mb; ++t) {
            int gt = off + t;
            const float *S_prev_all = states_b + (size_t)t * state_stride;
            float       *S_curr_all = states_b + (size_t)(t + 1) * state_stride;

            for (int h = 0; h < H; ++h) {
                const float *S_prev = S_prev_all + (size_t)h * hd * hd;
                float       *S_curr = S_curr_all + (size_t)h * hd * hd;

                const float *qt = lc->q_norm + ((size_t)gt * H + h) * hd;
                const float *kt = lc->k_norm + ((size_t)gt * H + h) * hd;
                const float *vt = lc->v      + ((size_t)gt * H + h) * hd;
                float       *ut = lc->gdn_u  + ((size_t)gt * H + h) * hd;
                float       *yt = lc->mix_out + ((size_t)gt * H + h) * hd;

                float alpha = lc->a_sig[gt * H + h];
                float beta  = lc->b_sig[gt * H + h];

                for (int i = 0; i < hd; ++i) {
                    ut[i] = core_dot_f32(S_prev + (size_t)i * hd, kt, hd);
                }
                for (int i = 0; i < hd; ++i) {
                    float be_i = beta * (vt[i] - alpha * ut[i]);
                    yt[i] = core_gdn_fwd_row(S_curr + (size_t)i * hd, S_prev + (size_t)i * hd,
                                             kt, qt, alpha, be_i, hd);
                }
            }
        }
    }
}

static void gdn_mixer_batched_backward(const AMA10Layer *ly, const AMA10LayerCache *lc,
                                       const float *dmix_out, float *dnorm1,
                                       const int *M_list, const int *M_offsets, int B, int M_total) {
    int D = ly->D, H = ly->n_heads, hd = ly->head_dim;

    float *dq_norm = ama10_alloc_f32((size_t)M_total * (size_t)D);
    float *dk_norm = ama10_alloc_f32((size_t)M_total * (size_t)D);
    float *dv      = ama10_alloc_f32((size_t)M_total * (size_t)D);
    float *da_pre  = ama10_alloc_f32((size_t)M_total * (size_t)H);
    float *db_pre  = ama10_alloc_f32((size_t)M_total * (size_t)H);

    int gpu_ok = (ama10_ocl_gdn_batched_backward(lc, lc->q_norm, lc->k_norm, lc->v,
                                                 lc->a_sig, lc->b_sig, lc->gdn_u, dmix_out,
                                                 dq_norm, dk_norm, dv, da_pre, db_pre,
                                                 M_list, M_offsets, B, M_total, H, hd) == 0);
    if (!gpu_ok) {
    size_t state_stride = (size_t)H * (size_t)hd * (size_t)hd;
    int b;
#ifdef AMA10_USE_OPENMP
    #pragma omp parallel for schedule(dynamic) if(B > 1)
#endif
    for (b = 0; b < B; ++b) {
        int off = M_offsets[b];
        int Mb  = M_list[b];
        const float *states_b = lc->gdn_states + (size_t)(off + b) * state_stride;
        float *dS     = ama10_alloc_f32(state_stride);
        float *g_vec  = ama10_alloc_f32((size_t)hd);
        float *e_vec  = ama10_alloc_f32((size_t)hd);
        float *du_vec = ama10_alloc_f32((size_t)hd);

        for (int t = Mb - 1; t >= 0; --t) {
            int gt = off + t;
            const float *S_prev_all = states_b + (size_t)t * state_stride;
            const float *S_curr_all = states_b + (size_t)(t + 1) * state_stride;

            for (int h = 0; h < H; ++h) {
                const float *S_prev = S_prev_all + (size_t)h * hd * hd;
                const float *S_curr = S_curr_all + (size_t)h * hd * hd;
                float       *dS_h   = dS + (size_t)h * hd * hd;

                const float *qt  = lc->q_norm + ((size_t)gt * H + h) * hd;
                const float *kt  = lc->k_norm + ((size_t)gt * H + h) * hd;
                const float *vt  = lc->v      + ((size_t)gt * H + h) * hd;
                const float *ut  = lc->gdn_u  + ((size_t)gt * H + h) * hd;
                const float *dyt = dmix_out   + ((size_t)gt * H + h) * hd;

                float *dqt = dq_norm + ((size_t)gt * H + h) * hd;
                float *dkt = dk_norm + ((size_t)gt * H + h) * hd;
                float *dvt = dv      + ((size_t)gt * H + h) * hd;

                float alpha = lc->a_sig[gt * H + h];
                float beta  = lc->b_sig[gt * H + h];

                for (int j = 0; j < hd; ++j) dqt[j] = 0.0f;
                for (int i = 0; i < hd; ++i) {
                    core_axpy_f32(dqt, S_curr + (size_t)i * hd, dyt[i], hd);
                    core_axpy_f32(dS_h + (size_t)i * hd, qt, dyt[i], hd);
                }

                float d_beta = 0.0f, d_alpha = 0.0f;
                for (int i = 0; i < hd; ++i) {
                    const float *drow = dS_h   + (size_t)i * hd;
                    const float *prow = S_prev + (size_t)i * hd;
                    float g_i = core_dot_f32(drow, kt, hd);
                    d_alpha  += core_dot_f32(drow, prow, hd);
                    g_vec[i] = g_i;
                    e_vec[i] = vt[i] - alpha * ut[i];
                    d_beta  += g_i * e_vec[i];

                    float de_i = beta * g_i;
                    dvt[i]    = de_i;
                    du_vec[i] = -alpha * de_i;
                    d_alpha  -= de_i * ut[i];
                }

                da_pre[gt * H + h] = d_alpha * alpha * (1.0f - alpha);
                db_pre[gt * H + h] = d_beta  * beta  * (1.0f - beta);

                for (int j = 0; j < hd; ++j) dkt[j] = 0.0f;
                for (int i = 0; i < hd; ++i) {
                    core_axpy_f32(dkt, dS_h   + (size_t)i * hd, beta * e_vec[i], hd);
                    core_axpy_f32(dkt, S_prev + (size_t)i * hd, du_vec[i],       hd);
                    core_scale_axpy_f32(dS_h + (size_t)i * hd, alpha, kt, du_vec[i], hd);
                }
            }
        }
        free(dS); free(g_vec); free(e_vec); free(du_vec);
    }
    } /* end CPU GDN fallback */

    float *dq = ama10_alloc_f32((size_t)M_total * (size_t)D);
    float *dk = ama10_alloc_f32((size_t)M_total * (size_t)D);
    ama10_l2norm_backward(dq, dq_norm, lc->q_norm, lc->q_invn, M_total * H, hd);
    ama10_l2norm_backward(dk, dk_norm, lc->k_norm, lc->k_invn, M_total * H, hd);

    ama10_linear_backward(dnorm1, ly->dwq, NULL, dq, lc->norm1, ly->wq, M_total, D, D, ly->use_qat, ly->use_hadamard);
    ama10_linear_backward(dnorm1, ly->dwk, NULL, dk, lc->norm1, ly->wk, M_total, D, D, ly->use_qat, ly->use_hadamard);
    ama10_linear_backward(dnorm1, ly->dwv, NULL, dv, lc->norm1, ly->wv, M_total, D, D, ly->use_qat, ly->use_hadamard);
    ama10_linear_backward(dnorm1, ly->dwa, ly->dba, da_pre, lc->norm1, ly->wa, M_total, D, H, 0, 0);
    ama10_linear_backward(dnorm1, ly->dwb, ly->dbb, db_pre, lc->norm1, ly->wb, M_total, D, H, 0, 0);

    free(dq_norm); free(dk_norm); free(dv); free(da_pre); free(db_pre); free(dq); free(dk);
}

static void gqa_mixer_batched_forward(const AMA10Layer *ly, AMA10LayerCache *lc,
                                      int max_single_M, const int *M_list, const int *M_offsets,
                                      int B, int M_total) {
    int D = ly->D, H = ly->n_heads, KVH = ly->n_kv_heads, hd = ly->head_dim;
    int kv_dim = KVH * hd;
    int group = H / KVH;
    float scale = 1.0f / sqrtf((float)hd);

    ama10_linear_forward(lc->q, lc->norm1, ly->wq, NULL, M_total, D, D,      ly->use_qat, ly->use_hadamard);
    ama10_linear_forward(lc->k, lc->norm1, ly->wk, NULL, M_total, D, kv_dim, ly->use_qat, ly->use_hadamard);
    ama10_linear_forward(lc->v, lc->norm1, ly->wv, NULL, M_total, D, kv_dim, ly->use_qat, ly->use_hadamard);

    ama10_rmsnorm_forward(lc->q_norm, lc->q_invn, lc->q, ly->gq_norm, M_total * H,   hd, 1e-5f);
    ama10_rmsnorm_forward(lc->k_norm, lc->k_invn, lc->k, ly->gk_norm, M_total * KVH, hd, 1e-5f);

    size_t attn_b_stride = (size_t)H * (size_t)max_single_M * (size_t)max_single_M;
    int b;
#ifdef AMA10_USE_OPENMP
    #pragma omp parallel for schedule(dynamic) if(B > 1)
#endif
    for (b = 0; b < B; ++b) {
        int off = M_offsets[b];
        int Mb  = M_list[b];
        float *qb = lc->q_norm + (size_t)off * D;
        float *kb = lc->k_norm + (size_t)off * kv_dim;
        const float *vb = lc->v + (size_t)off * kv_dim;
        float *yb = lc->mix_out + (size_t)off * D;
        float *pb = lc->attn_probs + (size_t)b * attn_b_stride;

        ama10_rope_forward(qb, Mb, H,   hd, 10000.0f);
        ama10_rope_forward(kb, Mb, KVH, hd, 10000.0f);

        for (int h = 0; h < H; ++h) {
            int kh = h / group;
            for (int t = 0; t < Mb; ++t) {
                const float *qt = qb + ((size_t)t * H + h) * hd;
                float *pt = pb + ((size_t)h * Mb + t) * Mb;

                float max_s = -1e30f;
                for (int s = 0; s <= t; ++s) {
                    const float *ks = kb + ((size_t)s * KVH + kh) * hd;
                    float dot = core_dot_f32(qt, ks, hd) * scale;
                    pt[s] = dot;
                    if (dot > max_s) max_s = dot;
                }
                float sum_e = 0.0f;
                for (int s = 0; s <= t; ++s) {
                    float e = expf(pt[s] - max_s);
                    pt[s] = e;
                    sum_e += e;
                }
                float inv_e = 1.0f / sum_e;
                for (int s = 0; s <= t; ++s) pt[s] *= inv_e;
                for (int s = t + 1; s < Mb; ++s) pt[s] = 0.0f;

                float *yt = yb + ((size_t)t * H + h) * hd;
                for (int d = 0; d < hd; ++d) yt[d] = 0.0f;
                for (int s = 0; s <= t; ++s) {
                    const float *vs = vb + ((size_t)s * KVH + kh) * hd;
                    core_axpy_f32(yt, vs, pt[s], hd);
                }
            }
        }
    }
}

static void gqa_mixer_batched_backward(const AMA10Layer *ly, const AMA10LayerCache *lc,
                                       const float *dmix_out, float *dnorm1,
                                       int max_single_M, const int *M_list, const int *M_offsets,
                                       int B, int M_total) {
    int D = ly->D, H = ly->n_heads, KVH = ly->n_kv_heads, hd = ly->head_dim;
    int kv_dim = KVH * hd;
    int group = H / KVH;
    float scale = 1.0f / sqrtf((float)hd);

    float *dq_rope = ama10_alloc_f32((size_t)M_total * (size_t)D);
    float *dk_rope = ama10_alloc_f32((size_t)M_total * (size_t)kv_dim);
    float *dv      = ama10_alloc_f32((size_t)M_total * (size_t)kv_dim);

    size_t attn_b_stride = (size_t)H * (size_t)max_single_M * (size_t)max_single_M;
    int b;
#ifdef AMA10_USE_OPENMP
    #pragma omp parallel for schedule(dynamic) if(B > 1)
#endif
    for (b = 0; b < B; ++b) {
        int off = M_offsets[b];
        int Mb  = M_list[b];
        const float *qb  = lc->q_norm + (size_t)off * D;
        const float *kb  = lc->k_norm + (size_t)off * kv_dim;
        const float *vb  = lc->v      + (size_t)off * kv_dim;
        const float *dyb = dmix_out   + (size_t)off * D;
        const float *pb  = lc->attn_probs + (size_t)b * attn_b_stride;
        float *dqb = dq_rope + (size_t)off * D;
        float *dkb = dk_rope + (size_t)off * kv_dim;
        float *dvb = dv      + (size_t)off * kv_dim;
        float *dp_row = ama10_alloc_f32((size_t)Mb);

        for (int h = 0; h < H; ++h) {
            int kh = h / group;
            for (int t = 0; t < Mb; ++t) {
                const float *qt  = qb  + ((size_t)t * H + h) * hd;
                const float *dyt = dyb + ((size_t)t * H + h) * hd;
                const float *pt  = pb  + ((size_t)h * Mb + t) * Mb;
                float       *dqt = dqb + ((size_t)t * H + h) * hd;

                float sum_p_dp = 0.0f;
                for (int s = 0; s <= t; ++s) {
                    const float *vs = vb  + ((size_t)s * KVH + kh) * hd;
                    float       *dvs = dvb + ((size_t)s * KVH + kh) * hd;
                    float p = pt[s];
                    core_axpy_f32(dvs, dyt, p, hd);
                    float dp = core_dot_f32(dyt, vs, hd);
                    dp_row[s] = dp;
                    sum_p_dp += p * dp;
                }
                for (int s = 0; s <= t; ++s) {
                    float ds = pt[s] * (dp_row[s] - sum_p_dp) * scale;
                    const float *ks = kb  + ((size_t)s * KVH + kh) * hd;
                    float       *dks = dkb + ((size_t)s * KVH + kh) * hd;
                    core_axpy_f32(dqt, ks, ds, hd);
                    core_axpy_f32(dks, qt, ds, hd);
                }
            }
        }
        ama10_rope_backward(dqb, Mb, H,   hd, 10000.0f);
        ama10_rope_backward(dkb, Mb, KVH, hd, 10000.0f);
        free(dp_row);
    }

    float *dq = ama10_alloc_f32((size_t)M_total * (size_t)D);
    float *dk = ama10_alloc_f32((size_t)M_total * (size_t)kv_dim);
    ama10_rmsnorm_backward(dq, ly->dgq_norm, dq_rope, lc->q, ly->gq_norm, lc->q_invn, M_total * H,   hd);
    ama10_rmsnorm_backward(dk, ly->dgk_norm, dk_rope, lc->k, ly->gk_norm, lc->k_invn, M_total * KVH, hd);

    ama10_linear_backward(dnorm1, ly->dwq, NULL, dq, lc->norm1, ly->wq, M_total, D, D,      ly->use_qat, ly->use_hadamard);
    ama10_linear_backward(dnorm1, ly->dwk, NULL, dk, lc->norm1, ly->wk, M_total, D, kv_dim, ly->use_qat, ly->use_hadamard);
    ama10_linear_backward(dnorm1, ly->dwv, NULL, dv, lc->norm1, ly->wv, M_total, D, kv_dim, ly->use_qat, ly->use_hadamard);

    free(dq_rope); free(dk_rope); free(dv); free(dq); free(dk);
}

static void layer_forward_batched(const AMA10Layer *ly, AMA10LayerCache *lc,
                                  const float *x_in, float *x_out,
                                  int max_single_M, const int *M_list, const int *M_offsets,
                                  int B, int M_total) {
    int D = ly->D, d_ff = ly->d_ff;
    size_t MD = (size_t)M_total * (size_t)D;

    memcpy(lc->x_in, x_in, MD * sizeof(float));
    ama10_rmsnorm_forward(lc->norm1, lc->rstd1, lc->x_in, ly->g_norm1, M_total, D, 1e-5f);

    if (ly->type == AMA10_LAYER_GDN) {
        gdn_mixer_batched_forward(ly, lc, M_list, M_offsets, B, M_total);
    } else {
        gqa_mixer_batched_forward(ly, lc, max_single_M, M_list, M_offsets, B, M_total);
    }

    ama10_linear_forward(lc->post_mix, lc->mix_out, ly->wo, NULL, M_total, D, D, ly->use_qat, ly->use_hadamard);
    for (size_t i = 0; i < MD; ++i) lc->post_mix[i] += lc->x_in[i];

    ama10_rmsnorm_forward(lc->norm2, lc->rstd2, lc->post_mix, ly->g_norm2, M_total, D, 1e-5f);
    ama10_linear_forward(lc->ff_gate, lc->norm2, ly->w_gate, NULL, M_total, D, d_ff, ly->use_qat, ly->use_hadamard);
    ama10_linear_forward(lc->ff_up,   lc->norm2, ly->w_up,   NULL, M_total, D, d_ff, ly->use_qat, ly->use_hadamard);

    for (size_t i = 0; i < (size_t)M_total * (size_t)d_ff; ++i) {
        lc->ff_act[i] = ama10_silu(lc->ff_gate[i]) * lc->ff_up[i];
    }

    ama10_linear_forward(x_out, lc->ff_act, ly->w_down, NULL, M_total, d_ff, D, ly->use_qat, ly->use_hadamard);
    for (size_t i = 0; i < MD; ++i) x_out[i] += lc->post_mix[i];
    if (ly->n_experts > 0) moe_ffn_forward_cpu(ly, lc, x_out, M_total);
}

static void layer_backward_batched(const AMA10Layer *ly, const AMA10LayerCache *lc,
                                   const float *dx_out, float *dx_in,
                                   int max_single_M, const int *M_list, const int *M_offsets,
                                   int B, int M_total) {
    int D = ly->D, d_ff = ly->d_ff;
    size_t MD  = (size_t)M_total * (size_t)D;
    size_t MFF = (size_t)M_total * (size_t)d_ff;

    float *dpost_mix = ama10_alloc_f32(MD);
    float *dff_act   = ama10_alloc_f32(MFF);
    float *dff_gate  = ama10_alloc_f32(MFF);
    float *dff_up    = ama10_alloc_f32(MFF);
    float *dnorm2    = ama10_alloc_f32(MD);
    float *dmix_out  = ama10_alloc_f32(MD);
    float *dnorm1    = ama10_alloc_f32(MD);

    memcpy(dpost_mix, dx_out, MD * sizeof(float));
    ama10_linear_backward(dff_act, ly->dw_down, NULL, dx_out, lc->ff_act, ly->w_down,
                          M_total, d_ff, D, ly->use_qat, ly->use_hadamard);

    for (size_t i = 0; i < MFF; ++i) {
        float g = lc->ff_gate[i];
        float u = lc->ff_up[i];
        dff_gate[i] = dff_act[i] * u * ama10_silu_grad(g);
        dff_up[i]   = dff_act[i] * ama10_silu(g);
    }

    ama10_linear_backward(dnorm2, ly->dw_gate, NULL, dff_gate, lc->norm2, ly->w_gate,
                          M_total, D, d_ff, ly->use_qat, ly->use_hadamard);
    ama10_linear_backward(dnorm2, ly->dw_up,   NULL, dff_up,   lc->norm2, ly->w_up,
                          M_total, D, d_ff, ly->use_qat, ly->use_hadamard);
    if (ly->n_experts > 0) moe_ffn_backward_cpu(ly, lc, dx_out, dnorm2, M_total);
    ama10_rmsnorm_backward(dpost_mix, ly->dg_norm2, dnorm2, lc->post_mix, ly->g_norm2, lc->rstd2, M_total, D);

    memcpy(dx_in, dpost_mix, MD * sizeof(float));
    ama10_linear_backward(dmix_out, ly->dwo, NULL, dpost_mix, lc->mix_out, ly->wo,
                          M_total, D, D, ly->use_qat, ly->use_hadamard);

    if (ly->type == AMA10_LAYER_GDN) {
        gdn_mixer_batched_backward(ly, lc, dmix_out, dnorm1, M_list, M_offsets, B, M_total);
    } else {
        gqa_mixer_batched_backward(ly, lc, dmix_out, dnorm1, max_single_M, M_list, M_offsets, B, M_total);
    }

    ama10_rmsnorm_backward(dx_in, ly->dg_norm1, dnorm1, lc->x_in, ly->g_norm1, lc->rstd1, M_total, D);

    free(dpost_mix); free(dff_act); free(dff_gate); free(dff_up);
    free(dnorm2); free(dmix_out); free(dnorm1);
}

void ama10_core_forward_batched(const AMA10Core *core, AMA10CoreCache *cache,
                                const float *z_in, float *z_out,
                                const int *M_list, const int *M_offsets, int B,
                                int M_total, int recurrent_steps) {
    if (ama10_ocl_core_forward_batched(core, cache, z_in, z_out, M_list, M_offsets, B, M_total, recurrent_steps) == 0) {
        return;
    }
    if (!cache->x_prelude) core_cache_alloc_cpu_bufs(cache, core);
    if (recurrent_steps < 1) recurrent_steps = 1;
    if (recurrent_steps > cache->max_R) recurrent_steps = cache->max_R;
    cache->last_M = M_total;
    cache->last_R = recurrent_steps;

    int D = core->D;
    size_t MD = (size_t)M_total * (size_t)D;

    ama10_rmsnorm_forward(cache->x_prelude, cache->prelude_rstd, z_in, core->g_prelude, M_total, D, 1e-5f);
    memcpy(cache->h_states, cache->x_prelude, MD * sizeof(float));

    float gamma = core->gamma_inj[0];
    float eta   = (core->use_psdc && core->eta_fb) ? core->eta_fb[0] : 0.0f;
    float *buf_a = ama10_alloc_f32(MD);
    float *buf_b = ama10_alloc_f32(MD);

    for (int r = 0; r < recurrent_steps; ++r) {
        const float *h_curr = cache->h_states + (size_t)r * MD;
        float       *h_next = cache->h_states + (size_t)(r + 1) * MD;
        float       *ipre   = cache->inj_pre  + (size_t)r * MD;
        float       *irstd  = cache->inj_rstd + (size_t)r * (size_t)M_total;
        float       *iout   = cache->inj_out  + (size_t)r * MD;

        if (core->use_psdc && core->eta_fb && r >= 1) {
            const float *h_prev = cache->h_states + (size_t)(r - 1) * MD;
            for (size_t i = 0; i < MD; ++i) {
                ipre[i] = h_curr[i] + gamma * cache->x_prelude[i] + eta * (h_curr[i] - h_prev[i]);
            }
        } else {
            for (size_t i = 0; i < MD; ++i) ipre[i] = h_curr[i] + gamma * cache->x_prelude[i];
        }
        ama10_rmsnorm_forward(iout, irstd, ipre, core->g_inj, M_total, D, 1e-5f);

        memcpy(buf_a, iout, MD * sizeof(float));
        for (int l = 0; l < core->n_layers; ++l) {
            AMA10LayerCache *lc = &cache->layer_caches[r * core->n_layers + l];
            layer_forward_batched(&core->layers[l], lc, buf_a, buf_b,
                                  cache->max_single_M, M_list, M_offsets, B, M_total);
            float *tmp = buf_a; buf_a = buf_b; buf_b = tmp;
        }
        memcpy(h_next, buf_a, MD * sizeof(float));
    }

    const float *h_final = cache->h_states + (size_t)recurrent_steps * MD;
    ama10_rmsnorm_forward(z_out, cache->coda_rstd, h_final, core->g_coda, M_total, D, 1e-5f);

    free(buf_a);
    free(buf_b);
}

void ama10_core_backward_batched(const AMA10Core *core, const AMA10CoreCache *cache,
                                 const float *z_in, const float *dz_out, float *dz_in,
                                 const int *M_list, const int *M_offsets, int B,
                                 int M_total) {
    if (ama10_ocl_core_backward_batched(core, cache, z_in, dz_out, dz_in, M_list, M_offsets, B, M_total) == 0) {
        return;
    }
    int R = cache->last_R;
    int D = core->D;
    size_t MD = (size_t)M_total * (size_t)D;
    float gamma = core->gamma_inj[0];
    float eta   = (core->use_psdc && core->eta_fb) ? core->eta_fb[0] : 0.0f;

    float *dh         = ama10_alloc_f32(MD);
    float *dh_skip    = ama10_alloc_f32(MD);
    float *dx_prelude = ama10_alloc_f32(MD);
    float *buf_a      = ama10_alloc_f32(MD);
    float *buf_b      = ama10_alloc_f32(MD);
    float *dinj_pre   = ama10_alloc_f32(MD);

    const float *h_final = cache->h_states + (size_t)R * MD;
    ama10_rmsnorm_backward(dh, core->dg_coda, dz_out, h_final, core->g_coda, cache->coda_rstd, M_total, D);

    for (int r = R - 1; r >= 0; --r) {
        memcpy(buf_a, dh, MD * sizeof(float));
        for (int l = core->n_layers - 1; l >= 0; --l) {
            const AMA10LayerCache *lc = &cache->layer_caches[r * core->n_layers + l];
            ama10_zero_f32(buf_b, MD);
            layer_backward_batched(&core->layers[l], lc, buf_a, buf_b,
                                   cache->max_single_M, M_list, M_offsets, B, M_total);
            float *tmp = buf_a; buf_a = buf_b; buf_b = tmp;
        }

        const float *ipre  = cache->inj_pre  + (size_t)r * MD;
        const float *irstd = cache->inj_rstd + (size_t)r * (size_t)M_total;
        ama10_zero_f32(dinj_pre, MD);
        ama10_rmsnorm_backward(dinj_pre, core->dg_inj, buf_a, ipre, core->g_inj, irstd, M_total, D);

        float dgamma_acc = 0.0f;
        if (core->use_psdc && core->eta_fb && r >= 1) {
            const float *h_curr = cache->h_states + (size_t)r * MD;
            const float *h_prev = cache->h_states + (size_t)(r - 1) * MD;
            float deta_acc = 0.0f;
            for (size_t i = 0; i < MD; ++i) {
                float di = dinj_pre[i];
                dx_prelude[i] += gamma * di;
                dgamma_acc    += di * cache->x_prelude[i];
                deta_acc      += di * (h_curr[i] - h_prev[i]);
                dh[i]          = (1.0f + eta) * di + dh_skip[i];
                dh_skip[i]     = -eta * di;
            }
            core->deta_fb[0] += deta_acc;
        } else {
            for (size_t i = 0; i < MD; ++i) {
                float di = dinj_pre[i];
                dx_prelude[i] += gamma * di;
                dgamma_acc    += di * cache->x_prelude[i];
                dh[i]          = di + dh_skip[i];
                dh_skip[i]     = 0.0f;
            }
        }
        core->dgamma_inj[0] += dgamma_acc;
    }

    for (size_t i = 0; i < MD; ++i) dx_prelude[i] += dh[i];

    ama10_zero_f32(dz_in, MD);
    ama10_rmsnorm_backward(dz_in, core->dg_prelude, dx_prelude, z_in,
                           core->g_prelude, cache->prelude_rstd, M_total, D);

    free(dh); free(dh_skip); free(dx_prelude);
    free(buf_a); free(buf_b); free(dinj_pre);
}
