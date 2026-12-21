#include "ama10_optim.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

AMA10OptimConfig ama10_optim_default_config(void) {
    AMA10OptimConfig c;
    c.lr_muon       = 1.5e-2f;
    c.lr_adamw      = 3.0e-3f;
    c.muon_momentum = 0.95f;
    c.ns_steps      = 5;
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
 * Quintic Newton-Schulz matrix orthogonalization (Keller Jordan / Muon 2024-2026):
 *   X <- a X + (b A + c A^2) X,  where A = X X^T (when rows <= cols)
 *   Optimal coefficients: a = 3.4445, b = -4.7750, c = 2.0315
 */
void ama10_newton_schulz_5(float *X, int rows, int cols, int steps) {
    if (rows <= 0 || cols <= 0 || steps <= 0) return;

    int transposed = 0;
    int R = rows, C = cols;
    float *W = ama10_alloc_f32((size_t)rows * (size_t)cols);

    if (rows > cols) {
        /* Transpose so R <= C -> A is compact R x R */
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

    /* Spectral upper bound normalization via Frobenius norm */
    double fnorm_sq = 0.0;
    size_t RC = (size_t)R * (size_t)C;
    for (size_t i = 0; i < RC; ++i) fnorm_sq += (double)W[i] * (double)W[i];
    float fnorm = (float)sqrt(fnorm_sq);
    if (fnorm < 1e-8f) {
        free(W);
        return;
    }
    float inv_f = 1.0f / (fnorm + 1e-7f);
    for (size_t i = 0; i < RC; ++i) W[i] *= inv_f;

    float *A  = ama10_alloc_f32((size_t)R * (size_t)R);
    float *A2 = ama10_alloc_f32((size_t)R * (size_t)R);
    float *B  = ama10_alloc_f32((size_t)R * (size_t)R);
    float *Wn = ama10_alloc_f32(RC);

    const float a =  3.4445f;
    const float b = -4.7750f;
    const float c =  2.0315f;

    for (int s = 0; s < steps; ++s) {
        /* A = W @ W^T  [R, R] */
        for (int i = 0; i < R; ++i) {
            const float *wi = W + (size_t)i * C;
            for (int j = i; j < R; ++j) {
                const float *wj = W + (size_t)j * C;
                float dot = 0.0f;
                for (int k = 0; k < C; ++k) dot += wi[k] * wj[k];
                A[(size_t)i * R + j] = dot;
                A[(size_t)j * R + i] = dot;
            }
        }

        /* A2 = A @ A  [R, R] */
        for (int i = 0; i < R; ++i) {
            for (int j = 0; j < R; ++j) {
                float dot = 0.0f;
                for (int k = 0; k < R; ++k) dot += A[(size_t)i * R + k] * A[(size_t)k * R + j];
                A2[(size_t)i * R + j] = dot;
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
                float bik = bi[k];
                const float *wk = W + (size_t)k * C;
                for (int j = 0; j < C; ++j) wno[j] += bik * wk[j];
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

    for (size_t i = 0; i < params->count; ++i) {
        AMA10Param *p = &params->items[i];
        float *w = p->data;
        const float *g = p->grad;
        float *m = opt->m_buf[i];
        size_t n = p->numel;

        if (p->is_matrix_2d) {
            /* Muon update with Nesterov lookahead + Newton-Schulz orthogonalization + RMS scale */
            float lr = opt->cfg.lr_muon * lr_scale;
            float mu = opt->cfg.muon_momentum;
            float *upd = ama10_alloc_f32(n);

            for (size_t j = 0; j < n; ++j) {
                m[j] = mu * m[j] + g[j];
                upd[j] = g[j] + mu * m[j]; /* Nesterov momentum */
            }

            ama10_newton_schulz_5(upd, p->rows, p->cols, opt->cfg.ns_steps);

            /* Scalable Muon (2025) aspect-ratio RMS adjustment: 0.2 * sqrt(max(rows, cols)) */
            float max_dim = (float)(p->rows > p->cols ? p->rows : p->cols);
            float scale = 0.2f * sqrtf(max_dim);
            float wd = opt->cfg.weight_decay;

            for (size_t j = 0; j < n; ++j) {
                w[j] = w[j] * (1.0f - lr * wd) - lr * scale * upd[j];
            }
            free(upd);
        } else {
            /* Standard AdamW for 1D norms, embeddings, biases, scalars */
            float lr = opt->cfg.lr_adamw * lr_scale;
            float b1 = opt->cfg.beta1;
            float b2 = opt->cfg.beta2;
            float eps = opt->cfg.eps;
            float wd = opt->cfg.weight_decay;
            float *v = opt->v_buf[i];

            for (size_t j = 0; j < n; ++j) {
                float gj = g[j];
                m[j] = b1 * m[j] + (1.0f - b1) * gj;
                v[j] = b2 * v[j] + (1.0f - b2) * gj * gj;
                float m_hat = m[j] / bc1;
                float v_hat = v[j] / bc2;
                w[j] = w[j] * (1.0f - lr * wd) - lr * m_hat / (sqrtf(v_hat) + eps);
            }
        }
    }
    return gnorm;
}
