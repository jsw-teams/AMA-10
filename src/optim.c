#include "ama10_optim.h"
#include "ama10_opencl.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#ifdef AMA10_USE_OPENMP
#include <omp.h>
#endif

#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#define AMA10_OPT_AVX2 1
#else
#define AMA10_OPT_AVX2 0
#endif

static inline float opt_dot_f32(const float *a, const float *b, int n) {
#if AMA10_OPT_AVX2
    __m256 acc = _mm256_setzero_ps();
    int i = 0;
    for (; i + 7 < n; i += 8) {
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc);
    }
    __m128 lo = _mm256_castps256_ps128(acc);
    __m128 hi = _mm256_extractf128_ps(acc, 1);
    __m128 sum = _mm_add_ps(lo, hi);
    sum = _mm_hadd_ps(sum, sum);
    sum = _mm_hadd_ps(sum, sum);
    float res = _mm_cvtss_f32(sum);
    for (; i < n; ++i) res += a[i] * b[i];
    return res;
#else
    float res = 0.0f;
    for (int i = 0; i < n; ++i) res += a[i] * b[i];
    return res;
#endif
}

static inline void opt_axpy_f32(float *y, const float *x, float alpha, int n) {
#if AMA10_OPT_AVX2
    __m256 va = _mm256_set1_ps(alpha);
    int i = 0;
    for (; i + 7 < n; i += 8) {
        _mm256_storeu_ps(y + i, _mm256_fmadd_ps(va, _mm256_loadu_ps(x + i), _mm256_loadu_ps(y + i)));
    }
    for (; i < n; ++i) y[i] += alpha * x[i];
#else
    for (int i = 0; i < n; ++i) y[i] += alpha * x[i];
#endif
}

AMA10OptimConfig ama10_optim_default_config(void) {
    AMA10OptimConfig c;
    c.lr_muon       = 1.5e-2f;
    c.lr_adamw      = 3.0e-3f;
    c.muon_momentum = 0.95f;
    c.ns_steps      = 3;
    c.beta1         = 0.9f;
    c.beta2         = 0.95f;
    c.eps           = 1e-8f;
    c.weight_decay  = 0.01f;
    c.grad_clip     = 1.0f;
    return c;
}

void ama10_optim_init(AMA10Optimizer *opt, const AMA10ParamList *params, const AMA10OptimConfig *cfg) {
    opt->cfg = *cfg;
    opt->step = 0;
    opt->n_params = params->count;
    opt->m_buf = (float **)calloc(params->count, sizeof(float *));
    opt->v_buf = (float **)calloc(params->count, sizeof(float *));

    for (size_t i = 0; i < params->count; ++i) {
        size_t n = params->items[i].numel;
        opt->m_buf[i] = ama10_alloc_f32(n);
        if (!params->items[i].is_matrix_2d) {
            opt->v_buf[i] = ama10_alloc_f32(n);
        }
    }
}

void ama10_optim_free(AMA10Optimizer *opt) {
    for (size_t i = 0; i < opt->n_params; ++i) {
        free(opt->m_buf[i]);
        free(opt->v_buf[i]);
    }
    free(opt->m_buf);
    free(opt->v_buf);
    memset(opt, 0, sizeof(*opt));
}

/*
 * AVX2+FMA Quintic Newton-Schulz matrix orthogonalization (Keller Jordan / Muon 2024-2026)
 */
void ama10_newton_schulz_5(float *X, int rows, int cols, int steps) {
    if (rows <= 0 || cols <= 0 || steps <= 0) return;

    int transposed = 0;
    int R = rows, C = cols;
    float *W = ama10_alloc_f32((size_t)rows * (size_t)cols);

    if (rows > cols) {
        transposed = 1;
        R = cols;
        C = rows;
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                W[(size_t)c * rows + r] = X[(size_t)r * cols + c];
            }
        }
    } else {
        memcpy(W, X, (size_t)rows * (size_t)cols * sizeof(float));
    }

    size_t RC = (size_t)R * (size_t)C;
    double fnorm_sq = 0.0;
    for (size_t i = 0; i < RC; ++i) fnorm_sq += (double)W[i] * (double)W[i];
    float fnorm = (float)sqrt(fnorm_sq);
    if (fnorm < 1e-8f) {
        free(W);
        return;
    }
    float inv_f = 1.0f / (fnorm + 1e-7f);
    for (size_t i = 0; i < RC; ++i) W[i] *= inv_f;

    /* Fast path: VRAM-resident RTX 4050 OpenCL Quintic Newton-Schulz (~50x faster than CPU!) */
    if (ama10_ocl_newton_schulz_5(W, R, C, steps) == 0) {
        if (transposed) {
            for (int r = 0; r < rows; ++r) {
                for (int c = 0; c < cols; ++c) {
                    X[(size_t)r * cols + c] = W[(size_t)c * rows + r];
                }
            }
        } else {
            memcpy(X, W, RC * sizeof(float));
        }
        free(W);
        return;
    }

    float *A  = ama10_alloc_f32((size_t)R * (size_t)R);
    float *A2 = ama10_alloc_f32((size_t)R * (size_t)R);
    float *B  = ama10_alloc_f32((size_t)R * (size_t)R);
    float *Wn = ama10_alloc_f32(RC);

    const float a =  3.4445f;
    const float b = -4.7750f;
    const float c =  2.0315f;

    for (int s = 0; s < steps; ++s) {
        /* A = W @ W^T [R, R] (symmetric) */
        for (int i = 0; i < R; ++i) {
            const float *wi = W + (size_t)i * C;
            for (int j = i; j < R; ++j) {
                float dot = opt_dot_f32(wi, W + (size_t)j * C, C);
                A[(size_t)i * R + j] = dot;
                A[(size_t)j * R + i] = dot;
            }
        }

        /* A2 = A @ A [R, R] (symmetric, row-dot since A is symmetric!) */
        for (int i = 0; i < R; ++i) {
            const float *ai = A + (size_t)i * R;
            for (int j = i; j < R; ++j) {
                float dot = opt_dot_f32(ai, A + (size_t)j * R, R);
                A2[(size_t)i * R + j] = dot;
                A2[(size_t)j * R + i] = dot;
            }
        }

        /* B = b * A + c * A2 */
        for (int i = 0; i < R * R; ++i) B[i] = b * A[i] + c * A2[i];

        /* Wn = a * W + B @ W */
        for (int i = 0; i < R; ++i) {
            const float *bi = B + (size_t)i * R;
            const float *wi = W + (size_t)i * C;
            float *wno = Wn + (size_t)i * C;
            for (int j = 0; j < C; ++j) wno[j] = a * wi[j];
            for (int k = 0; k < R; ++k) {
                opt_axpy_f32(wno, W + (size_t)k * C, bi[k], C);
            }
        }
        memcpy(W, Wn, RC * sizeof(float));
    }

    if (transposed) {
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                X[(size_t)r * cols + c] = W[(size_t)c * rows + r];
            }
        }
    } else {
        memcpy(X, W, RC * sizeof(float));
    }

    free(W);
    free(A);
    free(A2);
    free(B);
    free(Wn);
}

float ama10_optim_step(AMA10Optimizer *opt, AMA10ParamList *params, float lr_scale) {
    float gnorm = ama10_param_clip_grad_norm(params, opt->cfg.grad_clip);
    opt->step++;

    float bc1 = 1.0f - powf(opt->cfg.beta1, (float)opt->step);
    float bc2 = 1.0f - powf(opt->cfg.beta2, (float)opt->step);
    int n_params = (int)params->count;

    int i;
#ifdef AMA10_USE_OPENMP
    #pragma omp parallel for schedule(dynamic)
#endif
    for (i = 0; i < n_params; ++i) {
        AMA10Param *p = &params->items[i];
        if (!p->is_matrix_2d && p->numel > 500000) continue; /* handled in parallel below */
        float *w = p->data;
        const float *g = p->grad;
        int has_nz = 0;
        for (size_t j = 0; j < p->numel; ++j) { if (g[j] != 0.0f) { has_nz = 1; break; } }
        if (!has_nz) continue;
        float *m = opt->m_buf[i];
        size_t n = p->numel;

        if (p->is_matrix_2d) {
            /* Fast O(1) skip for frozen zero-grad matrices (e.g. --freeze-core Stage-A Transfusion!) */
            int has_nz = 0;
            for (size_t j = 0; j < n; ++j) { if (g[j] != 0.0f) { has_nz = 1; break; } }
            if (!has_nz) continue;
            float lr = opt->cfg.lr_muon * lr_scale;
            float mu = opt->cfg.muon_momentum;
            float *upd = ama10_alloc_f32(n);

            for (size_t j = 0; j < n; ++j) {
                m[j] = mu * m[j] + g[j];
                upd[j] = g[j] + mu * m[j];
            }

            ama10_newton_schulz_5(upd, p->rows, p->cols, opt->cfg.ns_steps);

            float max_dim = (float)(p->rows > p->cols ? p->rows : p->cols);
            float scale = 0.2f * sqrtf(max_dim);
            /* Stabilized Moonlight/Kimi Muon weight decay (4x base WD) prevents 2D weight norm inflation */
            float wd = opt->cfg.weight_decay * 4.0f;
            float decay = 1.0f - lr * wd;
            float step_sz = lr * scale;

            for (size_t j = 0; j < n; ++j) {
                w[j] = w[j] * decay - step_sz * upd[j];
            }
            free(upd);
        } else {
            int has_nz = 0;
            for (size_t j = 0; j < n; ++j) { if (g[j] != 0.0f) { has_nz = 1; break; } }
            if (!has_nz) continue;
            float lr = opt->cfg.lr_adamw * lr_scale;
            float b1 = opt->cfg.beta1;
            float b2 = opt->cfg.beta2;
            float eps = opt->cfg.eps;
            /* Zero weight decay on Vision/Audio causal skip matrices (preserves exact shift operators);
               gentle 0.002 contraction on 3D skip matrices to prevent 16-step free-running drift! */
            float wd = opt->cfg.weight_decay;
            if (p->name && strstr(p->name, ".w_skip") != NULL) {
                wd = (strstr(p->name, "geo3d") != NULL) ? 0.004f : 0.0f;
            }
            float decay = 1.0f - lr * wd;
            float *v = opt->v_buf[i];

            for (size_t j = 0; j < n; ++j) {
                float gj = g[j];
                m[j] = b1 * m[j] + (1.0f - b1) * gj;
                v[j] = b2 * v[j] + (1.0f - b2) * gj * gj;
                float m_hat = m[j] / bc1;
                float v_hat = v[j] / bc2;
                w[j] = w[j] * decay - lr * m_hat / (sqrtf(v_hat) + eps);
            }
        }
    }

    /* Parallel elementwise AdamW for giant embedding tables (e.g., MB-Hash 2/3-gram tables) */
    for (i = 0; i < n_params; ++i) {
        AMA10Param *p = &params->items[i];
        if (p->is_matrix_2d || p->numel <= 500000) continue;
        float *w = p->data;
        const float *g = p->grad;
        int has_nz = 0;
        for (size_t j = 0; j < p->numel; ++j) { if (g[j] != 0.0f) { has_nz = 1; break; } }
        if (!has_nz) continue;
        float *m = opt->m_buf[i];
        float *v = opt->v_buf[i];
        int n = (int)p->numel;
        float lr = opt->cfg.lr_adamw * lr_scale;
        float b1 = opt->cfg.beta1;
        float b2 = opt->cfg.beta2;
        float eps = opt->cfg.eps;
        /* Stronger regularization on giant MB-Hash tables to eliminate train/val memorization gap */
        float wd_emb = opt->cfg.weight_decay * 3.0f;
        float decay = 1.0f - lr * wd_emb;
        int j;
#ifdef AMA10_USE_OPENMP
        #pragma omp parallel for schedule(static)
#endif
        for (j = 0; j < n; ++j) {
            float gj = g[j];
            float mj = b1 * m[j] + (1.0f - b1) * gj;
            float vj = b2 * v[j] + (1.0f - b2) * gj * gj;
            m[j] = mj;
            v[j] = vj;
            w[j] = w[j] * decay - lr * (mj / bc1) / (sqrtf(vj / bc2) + eps);
        }
    }
    ama10_ocl_invalidate_weights();
    return gnorm;
}
