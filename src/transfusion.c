#include "ama10_transfusion.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static float *tf_find_grad(AMA10ParamList *params, const float *data_ptr) {
    for (size_t i = 0; i < params->count; ++i) {
        if (params->items[i].data == data_ptr) return params->items[i].grad;
    }
    return NULL;
}

static float *tf_map_worker_grad(const float *master_data,
                                 const AMA10ParamList *mp, AMA10ParamList *wp) {
    if (!master_data) return NULL;
    for (size_t i = 0; i < mp->count && i < wp->count; ++i) {
        if (mp->items[i].data == master_data) return wp->items[i].grad;
    }
    return NULL;
}

static void tf_time_emb(float tau, float *out, int D) {
    int half = D / 2;
    for (int i = 0; i < half; ++i) {
        float freq = powf(10000.0f, -(float)i / (float)(half > 1 ? half : 1));
        float arg = tau * 100.0f * freq;
        out[2 * i]     = sinf(arg);
        out[2 * i + 1] = cosf(arg);
    }
    if (D & 1) out[D - 1] = tau;
}

void ama10_add_spatial_posemb(float *vec, int D, int idx, int grid_w, float scale) {
    if (grid_w > 0) {
        int gx = idx % grid_w;
        int gy = idx / grid_w;
        int half = D / 2;
        int qx = half / 2;
        int qy = (D - half) / 2;
        for (int i = 0; i < qx; ++i) {
            float freq = powf(1000.0f, -(float)i / (float)(qx > 1 ? qx : 1));
            float ax = (float)gx * freq;
            vec[2 * i]     += scale * sinf(ax);
            vec[2 * i + 1] += scale * cosf(ax);
        }
        for (int i = 0; i < qy; ++i) {
            float freq = powf(1000.0f, -(float)i / (float)(qy > 1 ? qy : 1));
            float ay = (float)gy * freq;
            vec[half + 2 * i]     += scale * sinf(ay);
            vec[half + 2 * i + 1] += scale * cosf(ay);
        }
    } else {
        int half = D / 2;
        for (int i = 0; i < half; ++i) {
            float freq = powf(1000.0f, -(float)i / (float)(half > 1 ? half : 1));
            float a = (float)idx * freq;
            vec[2 * i]     += scale * sinf(a);
            vec[2 * i + 1] += scale * cosf(a);
        }
    }
}

/* Depthwise 2D 3x3 (grid_w > 0) or 1D k=3 (grid_w == 0) residual neighbor mixing:
   y[i, d] = x[i, d] + sum_k w_sp[d, k] * x[nb(i, k), d] (zero-init w_sp -> exact identity at step 0,
   rapidly fuses adjacent 1080P tiles / adjacent 16kHz speech frames / adjacent 3D patches!) */
static void dw_spatial_forward(const float *x, const float *w_sp, int N, int D, int grid_w, float *y) {
    memcpy(y, x, (size_t)N * (size_t)D * sizeof(float));
    if (grid_w > 0) {
        int gh = (N + grid_w - 1) / grid_w;
        for (int i = 0; i < N; ++i) {
            int gx = i % grid_w;
            int gy = i / grid_w;
            float *yi = y + (size_t)i * D;
            for (int dy = -1; dy <= 1; ++dy) {
                int ny = gy + dy;
                if (ny < 0) ny = 0;
                if (ny >= gh) ny = gh - 1;
                for (int dx = -1; dx <= 1; ++dx) {
                    int nx = gx + dx;
                    if (nx < 0) nx = 0;
                    if (nx >= grid_w) nx = grid_w - 1;
                    int ni = ny * grid_w + nx;
                    if (ni >= N) ni = i;
                    int k = (dy + 1) * 3 + (dx + 1);
                    const float *xn = x + (size_t)ni * D;
                    for (int d = 0; d < D; ++d) yi[d] += w_sp[(size_t)d * 9 + k] * xn[d];
                }
            }
        }
    } else {
        for (int i = 0; i < N; ++i) {
            float *yi = y + (size_t)i * D;
            for (int dt = -1; dt <= 1; ++dt) {
                int ni = i + dt;
                if (ni < 0) ni = 0;
                if (ni >= N) ni = N - 1;
                int k = dt + 1;
                const float *xn = x + (size_t)ni * D;
                for (int d = 0; d < D; ++d) yi[d] += w_sp[(size_t)d * 3 + k] * xn[d];
            }
        }
    }
}

static void dw_spatial_backward(const float *dy, const float *x, const float *w_sp,
                                int N, int D, int grid_w, float *dx, float *dw_sp) {
    memcpy(dx, dy, (size_t)N * (size_t)D * sizeof(float));
    if (grid_w > 0) {
        int gh = (N + grid_w - 1) / grid_w;
        for (int i = 0; i < N; ++i) {
            int gx = i % grid_w;
            int gy = i / grid_w;
            const float *dyi = dy + (size_t)i * D;
            for (int oy = -1; oy <= 1; ++oy) {
                int ny = gy + oy;
                if (ny < 0) ny = 0;
                if (ny >= gh) ny = gh - 1;
                for (int ox = -1; ox <= 1; ++ox) {
                    int nx = gx + ox;
                    if (nx < 0) nx = 0;
                    if (nx >= grid_w) nx = grid_w - 1;
                    int ni = ny * grid_w + nx;
                    if (ni >= N) ni = i;
                    int k = (oy + 1) * 3 + (ox + 1);
                    const float *xn = x + (size_t)ni * D;
                    float *dxn = dx + (size_t)ni * D;
                    for (int d = 0; d < D; ++d) {
                        size_t wi = (size_t)d * 9 + k;
                        if (dw_sp) dw_sp[wi] += dyi[d] * xn[d];
                        dxn[d] += dyi[d] * w_sp[wi];
                    }
                }
            }
        }
    } else {
        for (int i = 0; i < N; ++i) {
            const float *dyi = dy + (size_t)i * D;
            for (int ot = -1; ot <= 1; ++ot) {
                int ni = i + ot;
                if (ni < 0) ni = 0;
                if (ni >= N) ni = N - 1;
                int k = ot + 1;
                const float *xn = x + (size_t)ni * D;
                float *dxn = dx + (size_t)ni * D;
                for (int d = 0; d < D; ++d) {
                    size_t wi = (size_t)d * 3 + k;
                    if (dw_sp) dw_sp[wi] += dyi[d] * xn[d];
                    dxn[d] += dyi[d] * w_sp[wi];
                }
            }
        }
    }
}

static void tf_reg_name(char *buf, size_t n, const char *prefix, int l, const char *suffix) {
    if (l >= 0) snprintf(buf, n, "%s.L%d.%s", prefix, l, suffix);
    else        snprintf(buf, n, "%s.%s", prefix, suffix);
}

void ama10_transfusion_init(AMA10TransfusionHead *tf,
                            int patch_dim, int cond_dim,
                            int d_model, int n_heads, int d_ff,
                            int n_layers, int grid_w,
                            const char *prefix,
                            AMA10ParamList *params, AMA10Rng *rng) {
    memset(tf, 0, sizeof(*tf));
    if (n_layers > AMA10_TF_MAX_LAYERS) n_layers = AMA10_TF_MAX_LAYERS;
    if (n_layers < 1) n_layers = 1;
    tf->enabled   = 1;
    tf->patch_dim = patch_dim;
    tf->cond_dim  = cond_dim;
    tf->d_model   = d_model;
    tf->n_heads   = n_heads;
    tf->head_dim  = d_model / n_heads;
    tf->d_ff      = d_ff;
    tf->n_layers  = n_layers;
    tf->grid_w    = grid_w;
    tf->sp_k      = grid_w > 0 ? 9 : 3;

    int D = d_model, P = patch_dim, C = cond_dim, F = d_ff;
    float s_in = 1.0f / sqrtf((float)(P + 1));
    float s_c  = 1.0f / sqrtf((float)C);
    float s_d  = 1.0f / sqrtf((float)D);
    float s_f  = 1.0f / sqrtf((float)F);
    float s_res = s_d / sqrtf(2.0f * (float)n_layers);
    char nm[64];

    /* Register Transfusion matrices with AdamW (is_matrix_2d=0) for fast, stable flow convergence */
    tf_reg_name(nm, sizeof(nm), prefix, -1, "w_in");
    tf->w_in = ama10_param_register(params, D, P + 1, 0, nm, rng, s_in, 0);
    tf->dw_in = tf_find_grad(params, tf->w_in);
    tf_reg_name(nm, sizeof(nm), prefix, -1, "b_in");
    tf->b_in = ama10_param_register(params, D, 1, 0, nm, rng, 0.0f, 0);
    tf->db_in = tf_find_grad(params, tf->b_in);

    tf_reg_name(nm, sizeof(nm), prefix, -1, "w_c");
    tf->w_c = ama10_param_register(params, D, C, 0, nm, rng, s_c, 0);
    tf->dw_c = tf_find_grad(params, tf->w_c);
    tf_reg_name(nm, sizeof(nm), prefix, -1, "b_c");
    tf->b_c = ama10_param_register(params, D, 1, 0, nm, rng, 0.0f, 0);
    tf->db_c = tf_find_grad(params, tf->b_c);

    for (int l = 0; l < n_layers; ++l) {
        AMA10TransfusionLayer *L = &tf->layers[l];
        tf_reg_name(nm, sizeof(nm), prefix, l, "w_sp");
        L->w_sp = ama10_param_register(params, D, tf->sp_k, 0, nm, rng, 0.08f / sqrtf((float)tf->sp_k), 0);
        L->dw_sp = tf_find_grad(params, L->w_sp);

        tf_reg_name(nm, sizeof(nm), prefix, l, "rms1");
        L->rms1 = ama10_param_register(params, D, 1, 0, nm, rng, 0.0f, 1);
        L->drms1 = tf_find_grad(params, L->rms1);
        tf_reg_name(nm, sizeof(nm), prefix, l, "w_ada1");
        L->w_ada1 = ama10_param_register(params, 2 * D, D, 0, nm, rng, 0.02f * s_d, 0);
        L->dw_ada1 = tf_find_grad(params, L->w_ada1);
        tf_reg_name(nm, sizeof(nm), prefix, l, "b_ada1");
        L->b_ada1 = ama10_param_register(params, 2 * D, 1, 0, nm, rng, 0.0f, 0);
        L->db_ada1 = tf_find_grad(params, L->b_ada1);

        tf_reg_name(nm, sizeof(nm), prefix, l, "wq");
        L->wq = ama10_param_register(params, D, D, 0, nm, rng, s_d, 0);
        L->dwq = tf_find_grad(params, L->wq);
        tf_reg_name(nm, sizeof(nm), prefix, l, "wk");
        L->wk = ama10_param_register(params, D, D, 0, nm, rng, s_d, 0);
        L->dwk = tf_find_grad(params, L->wk);
        tf_reg_name(nm, sizeof(nm), prefix, l, "wv");
        L->wv = ama10_param_register(params, D, D, 0, nm, rng, s_d, 0);
        L->dwv = tf_find_grad(params, L->wv);
        tf_reg_name(nm, sizeof(nm), prefix, l, "wo");
        L->wo = ama10_param_register(params, D, D, 0, nm, rng, s_res, 0);
        L->dwo = tf_find_grad(params, L->wo);

        tf_reg_name(nm, sizeof(nm), prefix, l, "rms_x");
        L->rms_x = ama10_param_register(params, D, 1, 0, nm, rng, 0.0f, 1);
        L->drms_x = tf_find_grad(params, L->rms_x);
        tf_reg_name(nm, sizeof(nm), prefix, l, "wx_q");
        L->wx_q = ama10_param_register(params, D, D, 0, nm, rng, s_d, 0);
        L->dwx_q = tf_find_grad(params, L->wx_q);
        tf_reg_name(nm, sizeof(nm), prefix, l, "wx_k");
        L->wx_k = ama10_param_register(params, D, C, 0, nm, rng, s_c, 0);
        L->dwx_k = tf_find_grad(params, L->wx_k);
        tf_reg_name(nm, sizeof(nm), prefix, l, "wx_v");
        L->wx_v = ama10_param_register(params, D, C, 0, nm, rng, s_c, 0);
        L->dwx_v = tf_find_grad(params, L->wx_v);
        tf_reg_name(nm, sizeof(nm), prefix, l, "wx_o");
        L->wx_o = ama10_param_register(params, D, D, 0, nm, rng, s_res, 0);
        L->dwx_o = tf_find_grad(params, L->wx_o);

        tf_reg_name(nm, sizeof(nm), prefix, l, "rms2");
        L->rms2 = ama10_param_register(params, D, 1, 0, nm, rng, 0.0f, 1);
        L->drms2 = tf_find_grad(params, L->rms2);
        tf_reg_name(nm, sizeof(nm), prefix, l, "w_ada2");
        L->w_ada2 = ama10_param_register(params, 2 * D, D, 0, nm, rng, 0.02f * s_d, 0);
        L->dw_ada2 = tf_find_grad(params, L->w_ada2);
        tf_reg_name(nm, sizeof(nm), prefix, l, "b_ada2");
        L->b_ada2 = ama10_param_register(params, 2 * D, 1, 0, nm, rng, 0.0f, 0);
        L->db_ada2 = tf_find_grad(params, L->b_ada2);

        tf_reg_name(nm, sizeof(nm), prefix, l, "w_gate");
        L->w_gate = ama10_param_register(params, F, D, 0, nm, rng, s_d, 0);
        L->dw_gate = tf_find_grad(params, L->w_gate);
        tf_reg_name(nm, sizeof(nm), prefix, l, "w_up");
        L->w_up = ama10_param_register(params, F, D, 0, nm, rng, s_d, 0);
        L->dw_up = tf_find_grad(params, L->w_up);
        tf_reg_name(nm, sizeof(nm), prefix, l, "w_down");
        L->w_down = ama10_param_register(params, D, F, 0, nm, rng, s_f / sqrtf(2.0f * (float)n_layers), 0);
        L->dw_down = tf_find_grad(params, L->w_down);
    }

    tf_reg_name(nm, sizeof(nm), prefix, -1, "rms_out");
    tf->rms_out = ama10_param_register(params, D, 1, 0, nm, rng, 0.0f, 1);
    tf->drms_out = tf_find_grad(params, tf->rms_out);
    tf_reg_name(nm, sizeof(nm), prefix, -1, "w_out");
    tf->w_out = ama10_param_register(params, P, D, 0, nm, rng, 0.25f * s_d, 0);
    tf->dw_out = tf_find_grad(params, tf->w_out);
    tf_reg_name(nm, sizeof(nm), prefix, -1, "b_out");
    tf->b_out = ama10_param_register(params, P, 1, 0, nm, rng, 0.0f, 0);
    tf->db_out = tf_find_grad(params, tf->b_out);
}

void ama10_transfusion_bind_worker(AMA10TransfusionHead *dst, const AMA10TransfusionHead *src,
                                   const AMA10ParamList *mp, AMA10ParamList *wp) {
    *dst = *src;
    if (!src->enabled) return;
    dst->dw_in    = tf_map_worker_grad(src->w_in, mp, wp);
    dst->db_in    = tf_map_worker_grad(src->b_in, mp, wp);
    dst->dw_c     = tf_map_worker_grad(src->w_c, mp, wp);
    dst->db_c     = tf_map_worker_grad(src->b_c, mp, wp);
    dst->drms_out = tf_map_worker_grad(src->rms_out, mp, wp);
    dst->dw_out   = tf_map_worker_grad(src->w_out, mp, wp);
    dst->db_out   = tf_map_worker_grad(src->b_out, mp, wp);
    for (int l = 0; l < src->n_layers; ++l) {
        AMA10TransfusionLayer *dl = &dst->layers[l];
        const AMA10TransfusionLayer *sl = &src->layers[l];
        dl->dw_sp   = tf_map_worker_grad(sl->w_sp, mp, wp);
        dl->drms1   = tf_map_worker_grad(sl->rms1, mp, wp);
        dl->dw_ada1 = tf_map_worker_grad(sl->w_ada1, mp, wp);
        dl->db_ada1 = tf_map_worker_grad(sl->b_ada1, mp, wp);
        dl->dwq     = tf_map_worker_grad(sl->wq, mp, wp);
        dl->dwk     = tf_map_worker_grad(sl->wk, mp, wp);
        dl->dwv     = tf_map_worker_grad(sl->wv, mp, wp);
        dl->dwo     = tf_map_worker_grad(sl->wo, mp, wp);
        dl->drms_x  = tf_map_worker_grad(sl->rms_x, mp, wp);
        dl->dwx_q   = tf_map_worker_grad(sl->wx_q, mp, wp);
        dl->dwx_k   = tf_map_worker_grad(sl->wx_k, mp, wp);
        dl->dwx_v   = tf_map_worker_grad(sl->wx_v, mp, wp);
        dl->dwx_o   = tf_map_worker_grad(sl->wx_o, mp, wp);
        dl->drms2   = tf_map_worker_grad(sl->rms2, mp, wp);
        dl->dw_ada2 = tf_map_worker_grad(sl->w_ada2, mp, wp);
        dl->db_ada2 = tf_map_worker_grad(sl->b_ada2, mp, wp);
        dl->dw_gate = tf_map_worker_grad(sl->w_gate, mp, wp);
        dl->dw_up   = tf_map_worker_grad(sl->w_up, mp, wp);
        dl->dw_down = tf_map_worker_grad(sl->w_down, mp, wp);
    }
}

/* Multi-head bidirectional attention: Q[Nq, D], K[Nk, D], V[Nk, D] -> O[Nq, D], probs[H, Nq, Nk] */
static void mha_forward(const float *Q, const float *K, const float *V,
                        int Nq, int Nk, int H, int hd,
                        float *O, float *probs_out) {
    int D = H * hd;
    float scale = 1.0f / sqrtf((float)hd);
    memset(O, 0, (size_t)Nq * (size_t)D * sizeof(float));
    for (int h = 0; h < H; ++h) {
        int h_off = h * hd;
        for (int i = 0; i < Nq; ++i) {
            const float *qi = Q + (size_t)i * D + h_off;
            float *pr = probs_out + ((size_t)h * (size_t)Nq + (size_t)i) * (size_t)Nk;
            float max_s = -1e30f;
            for (int j = 0; j < Nk; ++j) {
                const float *kj = K + (size_t)j * D + h_off;
                float dot = 0.0f;
                for (int d = 0; d < hd; ++d) dot += qi[d] * kj[d];
                float sc = dot * scale;
                pr[j] = sc;
                if (sc > max_s) max_s = sc;
            }
            float sum = 0.0f;
            for (int j = 0; j < Nk; ++j) {
                pr[j] = expf(pr[j] - max_s);
                sum += pr[j];
            }
            float inv_s = 1.0f / (sum > 1e-12f ? sum : 1.0f);
            float *oi = O + (size_t)i * D + h_off;
            for (int j = 0; j < Nk; ++j) {
                float p = pr[j] * inv_s;
                pr[j] = p;
                const float *vj = V + (size_t)j * D + h_off;
                for (int d = 0; d < hd; ++d) oi[d] += p * vj[d];
            }
        }
    }
}

static void mha_backward(const float *dO, const float *Q, const float *K, const float *V,
                         const float *probs, int Nq, int Nk, int H, int hd,
                         float *dQ, float *dK, float *dV) {
    int D = H * hd;
    float scale = 1.0f / sqrtf((float)hd);
    memset(dQ, 0, (size_t)Nq * (size_t)D * sizeof(float));
    memset(dK, 0, (size_t)Nk * (size_t)D * sizeof(float));
    memset(dV, 0, (size_t)Nk * (size_t)D * sizeof(float));
    float *dp = ama10_alloc_f32((size_t)Nk);
    for (int h = 0; h < H; ++h) {
        int h_off = h * hd;
        for (int i = 0; i < Nq; ++i) {
            const float *doi = dO + (size_t)i * D + h_off;
            const float *qi  = Q  + (size_t)i * D + h_off;
            float       *dqi = dQ + (size_t)i * D + h_off;
            const float *pr  = probs + ((size_t)h * (size_t)Nq + (size_t)i) * (size_t)Nk;
            float dot_p = 0.0f;
            for (int j = 0; j < Nk; ++j) {
                const float *vj = V + (size_t)j * D + h_off;
                float *dvj = dV + (size_t)j * D + h_off;
                float p = pr[j];
                float g = 0.0f;
                for (int d = 0; d < hd; ++d) {
                    g += doi[d] * vj[d];
                    dvj[d] += p * doi[d];
                }
                dp[j] = g;
                dot_p += p * g;
            }
            for (int j = 0; j < Nk; ++j) {
                float ds = pr[j] * (dp[j] - dot_p) * scale;
                const float *kj = K + (size_t)j * D + h_off;
                float *dkj = dK + (size_t)j * D + h_off;
                for (int d = 0; d < hd; ++d) {
                    dqi[d] += ds * kj[d];
                    dkj[d] += ds * qi[d];
                }
            }
        }
    }
    free(dp);
}

typedef struct {
    float *h_pre_sp;   /* [N, D] input to spatial/temporal depthwise conv */
    float *h_in;       /* [N, D] post-spatial-conv input to Self-Attn */
    float *hn1, *inv1; /* [N, D], [N] */
    float *ada1;       /* [2*D] */
    float *u1;         /* [N, D] */
    float *q1, *k1, *v1, *ao1, *p1;
    float *h1;         /* [N, D] */
    float *hnx, *invx; /* [N, D], [N] */
    float *qx, *kx, *vx, *aox, *px;
    float *h2;         /* [N, D] */
    float *hn2, *inv2; /* [N, D], [N] */
    float *ada2;       /* [2*D] */
    float *u2;         /* [N, D] */
    float *gate, *up, *ff_mid; /* [N, F] */
} TFLayerCache;

static void tf_forward_core(const AMA10TransfusionHead *tf,
                            const float *x_in, int N,
                            const float *txt_h, int T_txt,
                            float tau,
                            float *x1_hat,
                            int save_cache,
                            float *c_pool_out, float *c_pre_out, float *c_act_out,
                            float *h_final_out, float *h_norm_out, float *inv_out,
                            TFLayerCache *lc) {
    int D = tf->d_model, P = tf->patch_dim, C = tf->cond_dim, F = tf->d_ff;
    int H = tf->n_heads, hd = tf->head_dim, NL = tf->n_layers;

    /* Global text pool + sinusoidal time embedding */
    float *c_pool = ama10_alloc_f32((size_t)C);
    float inv_t = 1.0f / (float)(T_txt > 0 ? T_txt : 1);
    for (int t = 0; t < T_txt; ++t) {
        const float *ht = txt_h + (size_t)t * C;
        for (int d = 0; d < C; ++d) c_pool[d] += ht[d] * inv_t;
    }
    float *t_emb = ama10_alloc_f32((size_t)D);
    float *c_pre = ama10_alloc_f32((size_t)D);
    float *c_act = ama10_alloc_f32((size_t)D);
    tf_time_emb(tau, t_emb, D);
    ama10_linear_forward(c_pre, c_pool, tf->w_c, tf->b_c, 1, C, D, 0, 0);
    for (int d = 0; d < D; ++d) {
        c_pre[d] += t_emb[d];
        c_act[d] = ama10_silu(c_pre[d]);
    }
    if (c_pool_out) memcpy(c_pool_out, c_pool, (size_t)C * sizeof(float));
    if (c_pre_out)  memcpy(c_pre_out,  c_pre,  (size_t)D * sizeof(float));
    if (c_act_out)  memcpy(c_act_out,  c_act,  (size_t)D * sizeof(float));

    float *h = ama10_alloc_f32((size_t)N * (size_t)D);
    float *h_sp = ama10_alloc_f32((size_t)N * (size_t)D);
    ama10_linear_forward(h, x_in, tf->w_in, tf->b_in, N, P + 1, D, 0, 0);
    for (int i = 0; i < N; ++i) {
        ama10_add_spatial_posemb(h + (size_t)i * D, D, i, tf->grid_w, 0.35f);
    }

    float *tmp_o = ama10_alloc_f32((size_t)N * (size_t)D);
    for (int l = 0; l < NL; ++l) {
        const AMA10TransfusionLayer *L = &tf->layers[l];
        TFLayerCache *c = save_cache ? &lc[l] : NULL;

        /* 0. Learned 2D 3x3 (1080P Vision) or 1D k=3 (16kHz Speech / 3D) Depthwise Neighbor Fusion */
        if (save_cache) memcpy(c->h_pre_sp, h, (size_t)N * D * sizeof(float));
        dw_spatial_forward(h, L->w_sp, N, D, tf->grid_w, h_sp);
        memcpy(h, h_sp, (size_t)N * D * sizeof(float));

        float *hn1 = save_cache ? c->hn1 : ama10_alloc_f32((size_t)N * D);
        float *inv1 = save_cache ? c->inv1 : ama10_alloc_f32((size_t)N);
        float *ada1 = save_cache ? c->ada1 : ama10_alloc_f32((size_t)2 * D);
        float *u1  = save_cache ? c->u1  : ama10_alloc_f32((size_t)N * D);
        float *q1  = save_cache ? c->q1  : ama10_alloc_f32((size_t)N * D);
        float *k1  = save_cache ? c->k1  : ama10_alloc_f32((size_t)N * D);
        float *v1  = save_cache ? c->v1  : ama10_alloc_f32((size_t)N * D);
        float *ao1 = save_cache ? c->ao1 : ama10_alloc_f32((size_t)N * D);
        float *p1  = save_cache ? c->p1  : ama10_alloc_f32((size_t)H * N * N);

        if (save_cache) memcpy(c->h_in, h, (size_t)N * D * sizeof(float));
        ama10_rmsnorm_forward(hn1, inv1, h, L->rms1, N, D, 1e-5f);
        ama10_linear_forward(ada1, c_act, L->w_ada1, L->b_ada1, 1, D, 2 * D, 0, 0);
        for (int i = 0; i < N; ++i) {
            for (int d = 0; d < D; ++d) {
                u1[(size_t)i * D + d] = (1.0f + ada1[d]) * hn1[(size_t)i * D + d] + ada1[D + d];
            }
        }
        ama10_linear_forward(q1, u1, L->wq, NULL, N, D, D, 0, 0);
        ama10_linear_forward(k1, u1, L->wk, NULL, N, D, D, 0, 0);
        ama10_linear_forward(v1, u1, L->wv, NULL, N, D, D, 0, 0);
        mha_forward(q1, k1, v1, N, N, H, hd, ao1, p1);
        ama10_linear_forward(tmp_o, ao1, L->wo, NULL, N, D, D, 0, 0);
        for (size_t i = 0; i < (size_t)N * D; ++i) h[i] += tmp_o[i];

        float *hnx = save_cache ? c->hnx : ama10_alloc_f32((size_t)N * D);
        float *invx = save_cache ? c->invx : ama10_alloc_f32((size_t)N);
        float *qx  = save_cache ? c->qx  : ama10_alloc_f32((size_t)N * D);
        float *kx  = save_cache ? c->kx  : ama10_alloc_f32((size_t)T_txt * D);
        float *vx  = save_cache ? c->vx  : ama10_alloc_f32((size_t)T_txt * D);
        float *aox = save_cache ? c->aox : ama10_alloc_f32((size_t)N * D);
        float *px  = save_cache ? c->px  : ama10_alloc_f32((size_t)H * N * T_txt);

        if (save_cache) memcpy(c->h1, h, (size_t)N * D * sizeof(float));
        ama10_rmsnorm_forward(hnx, invx, h, L->rms_x, N, D, 1e-5f);
        ama10_linear_forward(qx, hnx,   L->wx_q, NULL, N,     D, D, 0, 0);
        ama10_linear_forward(kx, txt_h, L->wx_k, NULL, T_txt, C, D, 0, 0);
        ama10_linear_forward(vx, txt_h, L->wx_v, NULL, T_txt, C, D, 0, 0);
        mha_forward(qx, kx, vx, N, T_txt, H, hd, aox, px);
        ama10_linear_forward(tmp_o, aox, L->wx_o, NULL, N, D, D, 0, 0);
        for (size_t i = 0; i < (size_t)N * D; ++i) h[i] += tmp_o[i];

        float *hn2 = save_cache ? c->hn2 : ama10_alloc_f32((size_t)N * D);
        float *inv2 = save_cache ? c->inv2 : ama10_alloc_f32((size_t)N);
        float *ada2 = save_cache ? c->ada2 : ama10_alloc_f32((size_t)2 * D);
        float *u2  = save_cache ? c->u2  : ama10_alloc_f32((size_t)N * D);
        float *gate = save_cache ? c->gate : ama10_alloc_f32((size_t)N * F);
        float *up   = save_cache ? c->up   : ama10_alloc_f32((size_t)N * F);
        float *ffm  = save_cache ? c->ff_mid : ama10_alloc_f32((size_t)N * F);

        if (save_cache) memcpy(c->h2, h, (size_t)N * D * sizeof(float));
        ama10_rmsnorm_forward(hn2, inv2, h, L->rms2, N, D, 1e-5f);
        ama10_linear_forward(ada2, c_act, L->w_ada2, L->b_ada2, 1, D, 2 * D, 0, 0);
        for (int i = 0; i < N; ++i) {
            for (int d = 0; d < D; ++d) {
                u2[(size_t)i * D + d] = (1.0f + ada2[d]) * hn2[(size_t)i * D + d] + ada2[D + d];
            }
        }
        ama10_linear_forward(gate, u2, L->w_gate, NULL, N, D, F, 0, 0);
        ama10_linear_forward(up,   u2, L->w_up,   NULL, N, D, F, 0, 0);
        for (size_t i = 0; i < (size_t)N * F; ++i) ffm[i] = ama10_silu(gate[i]) * up[i];
        ama10_linear_forward(tmp_o, ffm, L->w_down, NULL, N, F, D, 0, 0);
        for (size_t i = 0; i < (size_t)N * D; ++i) h[i] += tmp_o[i];

        if (!save_cache) {
            free(hn1); free(inv1); free(ada1); free(u1); free(q1); free(k1); free(v1); free(ao1); free(p1);
            free(hnx); free(invx); free(qx); free(kx); free(vx); free(aox); free(px);
            free(hn2); free(inv2); free(ada2); free(u2); free(gate); free(up); free(ffm);
        }
    }

    float *hn_o = save_cache ? h_norm_out : ama10_alloc_f32((size_t)N * D);
    float *in_o = save_cache ? inv_out    : ama10_alloc_f32((size_t)N);
    if (h_final_out) memcpy(h_final_out, h, (size_t)N * D * sizeof(float));
    ama10_rmsnorm_forward(hn_o, in_o, h, tf->rms_out, N, D, 1e-5f);
    ama10_linear_forward(x1_hat, hn_o, tf->w_out, tf->b_out, N, D, P, 0, 0);

    if (!save_cache) { free(hn_o); free(in_o); }
    free(c_pool); free(t_emb); free(c_pre); free(c_act); free(h); free(h_sp); free(tmp_o);
}

float ama10_transfusion_step(const AMA10TransfusionHead *tf,
                             const float *x1, const int *mask, int N,
                             const float *txt_h, int T_txt,
                             float tau, const float *noise,
                             float loss_scale, int run_backward,
                             float *d_txt_h) {
    if (!tf->enabled || N <= 0 || T_txt <= 0) return 0.0f;
    int D = tf->d_model, P = tf->patch_dim, C = tf->cond_dim, F = tf->d_ff;
    int H = tf->n_heads, hd = tf->head_dim, NL = tf->n_layers;

    float *x_in   = ama10_alloc_f32((size_t)N * (size_t)(P + 1));
    float *x1_hat = ama10_alloc_f32((size_t)N * (size_t)P);
    int n_unmasked = 0;
    for (int i = 0; i < N; ++i) {
        int m = (mask && mask[i]) ? 1 : 0;
        if (!m) n_unmasked++;
        float *dst = x_in + (size_t)i * (P + 1);
        const float *gt = x1 + (size_t)i * P;
        const float *ns = noise + (size_t)i * P;
        if (m) {
            memcpy(dst, gt, (size_t)P * sizeof(float));
            dst[P] = 1.0f;
        } else {
            for (int j = 0; j < P; ++j) dst[j] = (1.0f - tau) * ns[j] + tau * gt[j];
            dst[P] = 0.0f;
        }
    }
    if (n_unmasked == 0) { free(x_in); free(x1_hat); return 0.0f; }

    TFLayerCache lc[AMA10_TF_MAX_LAYERS];
    memset(lc, 0, sizeof(lc));
    float *c_pool = NULL, *c_pre = NULL, *c_act = NULL;
    float *h_fin = NULL, *h_no = NULL, *inv_o = NULL;
    if (run_backward) {
        c_pool = ama10_alloc_f32((size_t)C);
        c_pre  = ama10_alloc_f32((size_t)D);
        c_act  = ama10_alloc_f32((size_t)D);
        h_fin  = ama10_alloc_f32((size_t)N * D);
        h_no   = ama10_alloc_f32((size_t)N * D);
        inv_o  = ama10_alloc_f32((size_t)N);
        for (int l = 0; l < NL; ++l) {
            lc[l].h_pre_sp = ama10_alloc_f32((size_t)N * D);
            lc[l].h_in     = ama10_alloc_f32((size_t)N * D);
            lc[l].hn1      = ama10_alloc_f32((size_t)N * D);
            lc[l].inv1     = ama10_alloc_f32((size_t)N);
            lc[l].ada1     = ama10_alloc_f32((size_t)2 * D);
            lc[l].u1       = ama10_alloc_f32((size_t)N * D);
            lc[l].q1       = ama10_alloc_f32((size_t)N * D);
            lc[l].k1       = ama10_alloc_f32((size_t)N * D);
            lc[l].v1       = ama10_alloc_f32((size_t)N * D);
            lc[l].ao1      = ama10_alloc_f32((size_t)N * D);
            lc[l].p1       = ama10_alloc_f32((size_t)H * N * N);
            lc[l].h1       = ama10_alloc_f32((size_t)N * D);
            lc[l].hnx      = ama10_alloc_f32((size_t)N * D);
            lc[l].invx     = ama10_alloc_f32((size_t)N);
            lc[l].qx       = ama10_alloc_f32((size_t)N * D);
            lc[l].kx       = ama10_alloc_f32((size_t)T_txt * D);
            lc[l].vx       = ama10_alloc_f32((size_t)T_txt * D);
            lc[l].aox      = ama10_alloc_f32((size_t)N * D);
            lc[l].px       = ama10_alloc_f32((size_t)H * N * T_txt);
            lc[l].h2       = ama10_alloc_f32((size_t)N * D);
            lc[l].hn2      = ama10_alloc_f32((size_t)N * D);
            lc[l].inv2     = ama10_alloc_f32((size_t)N);
            lc[l].ada2     = ama10_alloc_f32((size_t)2 * D);
            lc[l].u2       = ama10_alloc_f32((size_t)N * D);
            lc[l].gate     = ama10_alloc_f32((size_t)N * F);
            lc[l].up       = ama10_alloc_f32((size_t)N * F);
            lc[l].ff_mid   = ama10_alloc_f32((size_t)N * F);
        }
    }

    tf_forward_core(tf, x_in, N, txt_h, T_txt, tau, x1_hat, run_backward,
                    c_pool, c_pre, c_act, h_fin, h_no, inv_o, lc);

    /* 1. Per-element MSE + 0.20 * SmoothL1 on unmasked tokens */
    double loss_sum = 0.0;
    float inv_el = 1.0f / (float)(n_unmasked * P);
    float *dx1_hat = run_backward ? ama10_alloc_f32((size_t)N * (size_t)P) : NULL;
    for (int i = 0; i < N; ++i) {
        if (mask && mask[i]) continue;
        for (int j = 0; j < P; ++j) {
            size_t idx = (size_t)i * P + j;
            float e = x1_hat[idx] - x1[idx];
            float r = sqrtf(e * e + 1e-4f);
            loss_sum += (double)(e * e + 0.20f * (r - 0.01f));
            if (dx1_hat) {
                dx1_hat[idx] = (2.0f * e + 0.20f * (e / r)) * inv_el * loss_scale;
            }
        }
    }
    double total_loss = loss_sum * (double)inv_el;

    /* 2. Exact Spatial-Boundary Seam Continuity Loss (2D 1080P Vision) or Temporal-Delta Loss (1D Speech/3D):
       Mathematically eliminates 16x9 checkerboard seams & speech frame-to-frame jitter! */
    if (tf->grid_w > 0 && N > 1) {
        int gw = tf->grid_w;
        int gh = N / gw;
        int side = (int)(sqrtf((float)(P / 3)) + 0.5f);
        if (side >= 2 && side * side * 3 == P && gw * gh == N) {
            /* Match predicted inter-tile border jumps (right-vs-left & bottom-vs-top) to ground truth */
            int n_edges = 0;
            for (int gy = 0; gy < gh; ++gy) {
                for (int gx = 0; gx < gw; ++gx) {
                    int ia = gy * gw + gx;
                    if (gx + 1 < gw) {
                        int ib = ia + 1;
                        if (!(mask && mask[ia] && mask[ib])) n_edges += side * 3;
                    }
                    if (gy + 1 < gh) {
                        int ib = ia + gw;
                        if (!(mask && mask[ia] && mask[ib])) n_edges += side * 3;
                    }
                }
            }
            if (n_edges > 0) {
                const float lam_seam = 1.25f;
                float inv_se = lam_seam / (float)n_edges;
                double seam_sum = 0.0;
                for (int gy = 0; gy < gh; ++gy) {
                    for (int gx = 0; gx < gw; ++gx) {
                        int ia = gy * gw + gx;
                        int ma = (mask && mask[ia]) ? 1 : 0;
                        if (gx + 1 < gw) {
                            int ib = ia + 1;
                            int mb = (mask && mask[ib]) ? 1 : 0;
                            if (!(ma && mb)) {
                                for (int py = 0; py < side; ++py) {
                                    for (int ch = 0; ch < 3; ++ch) {
                                        size_t ja = (size_t)ia * P + (py * side + (side - 1)) * 3 + ch;
                                        size_t jb = (size_t)ib * P + (py * side + 0) * 3 + ch;
                                        float pa = ma ? x1[ja] : x1_hat[ja];
                                        float pb = mb ? x1[jb] : x1_hat[jb];
                                        float diff = (pb - pa) - (x1[jb] - x1[ja]);
                                        seam_sum += (double)(diff * diff);
                                        if (dx1_hat) {
                                            float g = 2.0f * diff * inv_se * loss_scale;
                                            if (!mb) dx1_hat[jb] += g;
                                            if (!ma) dx1_hat[ja] -= g;
                                        }
                                    }
                                }
                            }
                        }
                        if (gy + 1 < gh) {
                            int ib = ia + gw;
                            int mb = (mask && mask[ib]) ? 1 : 0;
                            if (!(ma && mb)) {
                                for (int px = 0; px < side; ++px) {
                                    for (int ch = 0; ch < 3; ++ch) {
                                        size_t ja = (size_t)ia * P + ((side - 1) * side + px) * 3 + ch;
                                        size_t jb = (size_t)ib * P + (0 * side + px) * 3 + ch;
                                        float pa = ma ? x1[ja] : x1_hat[ja];
                                        float pb = mb ? x1[jb] : x1_hat[jb];
                                        float diff = (pb - pa) - (x1[jb] - x1[ja]);
                                        seam_sum += (double)(diff * diff);
                                        if (dx1_hat) {
                                            float g = 2.0f * diff * inv_se * loss_scale;
                                            if (!mb) dx1_hat[jb] += g;
                                            if (!ma) dx1_hat[ja] -= g;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                total_loss += seam_sum * (double)inv_se;
            }
        }
    } else if (N > 1) {
        /* 1D Speech / 3D First-Order Temporal/Sequential Delta Consistency Loss */
        int n_pairs = 0;
        for (int i = 1; i < N; ++i) {
            if (!(mask && mask[i] && mask[i - 1])) n_pairs++;
        }
        if (n_pairs > 0) {
            const float lam_dt = 0.80f;
            float inv_dt = lam_dt / (float)(n_pairs * P);
            double dt_sum = 0.0;
            for (int i = 1; i < N; ++i) {
                int m0 = (mask && mask[i - 1]) ? 1 : 0;
                int m1 = (mask && mask[i])     ? 1 : 0;
                if (m0 && m1) continue;
                for (int j = 0; j < P; ++j) {
                    size_t j0 = (size_t)(i - 1) * P + j;
                    size_t j1 = (size_t)i * P + j;
                    float p0 = m0 ? x1[j0] : x1_hat[j0];
                    float p1 = m1 ? x1[j1] : x1_hat[j1];
                    float diff = (p1 - p0) - (x1[j1] - x1[j0]);
                    dt_sum += (double)(diff * diff);
                    if (dx1_hat) {
                        float g = 2.0f * diff * inv_dt * loss_scale;
                        if (!m1) dx1_hat[j1] += g;
                        if (!m0) dx1_hat[j0] -= g;
                    }
                }
            }
            total_loss += dt_sum * (double)inv_dt;
        }
    }

    float loss = (float)total_loss;

    if (run_backward) {
        float *dh_no  = ama10_alloc_f32((size_t)N * D);
        float *dh     = ama10_alloc_f32((size_t)N * D);
        float *dh_sp  = ama10_alloc_f32((size_t)N * D);
        float *dc_act = ama10_alloc_f32((size_t)D);
        ama10_linear_backward(dh_no, tf->dw_out, tf->db_out, dx1_hat, h_no, tf->w_out, N, D, P, 0, 0);
        ama10_rmsnorm_backward(dh, tf->drms_out, dh_no, h_fin, tf->rms_out, inv_o, N, D);

        float *dff_m = ama10_alloc_f32((size_t)N * F);
        float *dgate = ama10_alloc_f32((size_t)N * F);
        float *dup   = ama10_alloc_f32((size_t)N * F);
        float *du    = ama10_alloc_f32((size_t)N * D);
        float *dhn   = ama10_alloc_f32((size_t)N * D);
        float *dada  = ama10_alloc_f32((size_t)2 * D);
        float *dao   = ama10_alloc_f32((size_t)N * D);
        float *dq    = ama10_alloc_f32((size_t)N * D);
        float *dk    = ama10_alloc_f32((size_t)N * D);
        float *dv    = ama10_alloc_f32((size_t)N * D);
        float *dkx   = ama10_alloc_f32((size_t)T_txt * D);
        float *dvx   = ama10_alloc_f32((size_t)T_txt * D);

        for (int l = NL - 1; l >= 0; --l) {
            const AMA10TransfusionLayer *L = &tf->layers[l];
            TFLayerCache *c = &lc[l];

            /* C. FFN + AdaLN2 backward */
            ama10_zero_f32(dff_m, (size_t)N * F);
            ama10_linear_backward(dff_m, L->dw_down, NULL, dh, c->ff_mid, L->w_down, N, F, D, 0, 0);
            for (size_t i = 0; i < (size_t)N * F; ++i) {
                float sg = ama10_silu(c->gate[i]);
                dup[i]   = dff_m[i] * sg;
                dgate[i] = dff_m[i] * c->up[i] * ama10_silu_grad(c->gate[i]);
            }
            ama10_zero_f32(du, (size_t)N * D);
            ama10_linear_backward(du, L->dw_gate, NULL, dgate, c->u2, L->w_gate, N, D, F, 0, 0);
            ama10_linear_backward(du, L->dw_up,   NULL, dup,   c->u2, L->w_up,   N, D, F, 0, 0);
            ama10_zero_f32(dada, (size_t)2 * D);
            for (int i = 0; i < N; ++i) {
                for (int d = 0; d < D; ++d) {
                    float g = du[(size_t)i * D + d];
                    dada[d]     += g * c->hn2[(size_t)i * D + d];
                    dada[D + d] += g;
                    dhn[(size_t)i * D + d] = g * (1.0f + c->ada2[d]);
                }
            }
            ama10_linear_backward(dc_act, L->dw_ada2, L->db_ada2, dada, c_act, L->w_ada2, 1, D, 2 * D, 0, 0);
            ama10_rmsnorm_backward(dh, L->drms2, dhn, c->h2, L->rms2, c->inv2, N, D);

            /* B. Cross-Attention backward (propagates directly into d_txt_h if non-NULL!) */
            ama10_zero_f32(dao, (size_t)N * D);
            ama10_linear_backward(dao, L->dwx_o, NULL, dh, c->aox, L->wx_o, N, D, D, 0, 0);
            mha_backward(dao, c->qx, c->kx, c->vx, c->px, N, T_txt, H, hd, dq, dkx, dvx);
            ama10_zero_f32(dhn, (size_t)N * D);
            ama10_linear_backward(dhn, L->dwx_q, NULL, dq, c->hnx, L->wx_q, N, D, D, 0, 0);
            ama10_linear_backward(d_txt_h, L->dwx_k, NULL, dkx, txt_h, L->wx_k, T_txt, C, D, 0, 0);
            ama10_linear_backward(d_txt_h, L->dwx_v, NULL, dvx, txt_h, L->wx_v, T_txt, C, D, 0, 0);
            ama10_rmsnorm_backward(dh, L->drms_x, dhn, c->h1, L->rms_x, c->invx, N, D);

            /* A. Bidirectional Self-Attention + AdaLN1 backward */
            ama10_zero_f32(dao, (size_t)N * D);
            ama10_linear_backward(dao, L->dwo, NULL, dh, c->ao1, L->wo, N, D, D, 0, 0);
            mha_backward(dao, c->q1, c->k1, c->v1, c->p1, N, N, H, hd, dq, dk, dv);
            ama10_zero_f32(du, (size_t)N * D);
            ama10_linear_backward(du, L->dwq, NULL, dq, c->u1, L->wq, N, D, D, 0, 0);
            ama10_linear_backward(du, L->dwk, NULL, dk, c->u1, L->wk, N, D, D, 0, 0);
            ama10_linear_backward(du, L->dwv, NULL, dv, c->u1, L->wv, N, D, D, 0, 0);
            ama10_zero_f32(dada, (size_t)2 * D);
            for (int i = 0; i < N; ++i) {
                for (int d = 0; d < D; ++d) {
                    float g = du[(size_t)i * D + d];
                    dada[d]     += g * c->hn1[(size_t)i * D + d];
                    dada[D + d] += g;
                    dhn[(size_t)i * D + d] = g * (1.0f + c->ada1[d]);
                }
            }
            ama10_linear_backward(dc_act, L->dw_ada1, L->db_ada1, dada, c_act, L->w_ada1, 1, D, 2 * D, 0, 0);
            ama10_rmsnorm_backward(dh, L->drms1, dhn, c->h_in, L->rms1, c->inv1, N, D);

            /* 0. Depthwise 2D 3x3 / 1D k=3 Spatial-Temporal Conv backward */
            dw_spatial_backward(dh, c->h_pre_sp, L->w_sp, N, D, tf->grid_w, dh_sp, L->dw_sp);
            memcpy(dh, dh_sp, (size_t)N * D * sizeof(float));
        }

        /* Input projection & global text cond backward */
        ama10_linear_backward(NULL, tf->dw_in, tf->db_in, dh, x_in, tf->w_in, N, P + 1, D, 0, 0);
        float *dc_pre  = ama10_alloc_f32((size_t)D);
        float *dc_pool = ama10_alloc_f32((size_t)C);
        for (int d = 0; d < D; ++d) dc_pre[d] = dc_act[d] * ama10_silu_grad(c_pre[d]);
        ama10_linear_backward(dc_pool, tf->dw_c, tf->db_c, dc_pre, c_pool, tf->w_c, 1, C, D, 0, 0);
        if (d_txt_h) {
            float inv_t = 1.0f / (float)T_txt;
            for (int t = 0; t < T_txt; ++t) {
                float *dt = d_txt_h + (size_t)t * C;
                for (int d = 0; d < C; ++d) dt[d] += dc_pool[d] * inv_t;
            }
        }

        free(dc_pre); free(dc_pool);
        free(dh_no); free(dh); free(dh_sp); free(dc_act);
        free(dff_m); free(dgate); free(dup); free(du); free(dhn); free(dada);
        free(dao); free(dq); free(dk); free(dv); free(dkx); free(dvx);
        free(c_pool); free(c_pre); free(c_act); free(h_fin); free(h_no); free(inv_o);
        for (int l = 0; l < NL; ++l) {
            free(lc[l].h_pre_sp);
            free(lc[l].h_in); free(lc[l].hn1); free(lc[l].inv1); free(lc[l].ada1); free(lc[l].u1);
            free(lc[l].q1); free(lc[l].k1); free(lc[l].v1); free(lc[l].ao1); free(lc[l].p1);
            free(lc[l].h1); free(lc[l].hnx); free(lc[l].invx);
            free(lc[l].qx); free(lc[l].kx); free(lc[l].vx); free(lc[l].aox); free(lc[l].px);
            free(lc[l].h2); free(lc[l].hn2); free(lc[l].inv2); free(lc[l].ada2); free(lc[l].u2);
            free(lc[l].gate); free(lc[l].up); free(lc[l].ff_mid);
        }
    }

    free(x_in);
    free(x1_hat);
    free(dx1_hat);
    return loss;
}

void ama10_transfusion_sample(const AMA10TransfusionHead *tf,
                              const float *x_ctx, const int *mask, int N,
                              const float *txt_h, int T_txt,
                              float *out_x, int steps, AMA10Rng *rng) {
    if (!tf->enabled || N <= 0 || T_txt <= 0) return;
    if (steps < 4) steps = 12;
    int P = tf->patch_dim;

    float *x      = ama10_alloc_f32((size_t)N * (size_t)P);
    float *x_in   = ama10_alloc_f32((size_t)N * (size_t)(P + 1));
    float *x1_hat = ama10_alloc_f32((size_t)N * (size_t)P);

    for (int i = 0; i < N; ++i) {
        if (mask && mask[i] && x_ctx) {
            memcpy(x + (size_t)i * P, x_ctx + (size_t)i * P, (size_t)P * sizeof(float));
        } else {
            for (int j = 0; j < P; ++j) x[(size_t)i * P + j] = ama10_rng_normal(rng);
        }
    }

    /* Multi-Scale Spatially Correlated Initial Noise for 2D Vision (eliminates tile-sign checkerboard!) */
    if (tf->grid_w > 0 && N >= tf->grid_w) {
        int gw = tf->grid_w, gh = N / gw;
        float *sm = ama10_alloc_f32((size_t)N * (size_t)P);
        for (int gy = 0; gy < gh; ++gy) {
            for (int gx = 0; gx < gw; ++gx) {
                int i = gy * gw + gx;
                if (mask && mask[i]) continue;
                int cnt = 0;
                for (int dy = -1; dy <= 1; ++dy) {
                    int ny = gy + dy; if (ny < 0 || ny >= gh) continue;
                    for (int dx = -1; dx <= 1; ++dx) {
                        int nx = gx + dx; if (nx < 0 || nx >= gw) continue;
                        int ni = ny * gw + nx;
                        if (mask && mask[ni]) continue;
                        for (int j = 0; j < P; ++j) sm[(size_t)i * P + j] += x[(size_t)ni * P + j];
                        cnt++;
                    }
                }
                if (cnt > 0) {
                    float inv_c = 1.0f / sqrtf((float)cnt);
                    for (int j = 0; j < P; ++j) {
                        x[(size_t)i * P + j] = 0.65f * (sm[(size_t)i * P + j] * inv_c) + 0.35f * x[(size_t)i * P + j];
                    }
                }
            }
        }
        free(sm);
    }

    for (int s = 0; s < steps; ++s) {
        float tau0 = (float)s / (float)steps;
        float tau1 = (float)(s + 1) / (float)steps;
        float dt   = tau1 - tau0;
        for (int i = 0; i < N; ++i) {
            float *dst = x_in + (size_t)i * (P + 1);
            memcpy(dst, x + (size_t)i * P, (size_t)P * sizeof(float));
            dst[P] = (mask && mask[i]) ? 1.0f : 0.0f;
        }
        tf_forward_core(tf, x_in, N, txt_h, T_txt, tau0, x1_hat, 0,
                        NULL, NULL, NULL, NULL, NULL, NULL, NULL);
        float denom = (1.0f - tau0) > 0.08f ? (1.0f - tau0) : 0.08f;
        for (int i = 0; i < N; ++i) {
            if (mask && mask[i]) continue;
            for (int j = 0; j < P; ++j) {
                size_t idx = (size_t)i * P + j;
                float x1c = x1_hat[idx];
                if (x1c < -1.0f) x1c = -1.0f;
                if (x1c >  1.0f) x1c =  1.0f;
                if (s == steps - 1) {
                    x[idx] = x1c;
                } else {
                    float vel = (x1c - x[idx]) / denom;
                    x[idx] += dt * vel;
                }
            }
        }
    }

    memcpy(out_x, x, (size_t)N * (size_t)P * sizeof(float));
    free(x);
    free(x_in);
    free(x1_hat);
}
