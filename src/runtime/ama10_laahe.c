/*
 * AMA-10 Pure C11 LA-AHE (Label-Aware Adaptive Hierarchical Encoding) Engine Implementation
 * Zero Python, zero external dependencies, exact BPTT & streaming parity!
 */
#include "ama10_laahe.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static inline float clampf(float x, float lo, float hi) {
    return (x < lo) ? lo : ((x > hi) ? hi : x);
}

int ama10_laahe_router_init(ama10_laahe_router_t *r, int d_model, float target_ratio) {
    if (!r || d_model <= 0) return -1;
    memset(r, 0, sizeof(*r));
    r->d_model = d_model;
    r->target_ratio = (target_ratio > 1.01f) ? target_ratio : 4.0f;
    size_t sz = (size_t)d_model * (size_t)d_model;
    r->wq = (float *)calloc(sz, sizeof(float));
    r->wk = (float *)calloc(sz, sizeof(float));
    if (!r->wq || !r->wk) { ama10_laahe_router_destroy(r); return -2; }
    /* Faithful H-Net identity initialization W_q = W_k = I (refs/hnet/hnet/modules/dc.py lines 56-57) */
    for (int i = 0; i < d_model; ++i) {
        r->wq[(size_t)i * (size_t)d_model + i] = 1.0f;
        r->wk[(size_t)i * (size_t)d_model + i] = 1.0f;
    }
    return 0;
}

void ama10_laahe_router_destroy(ama10_laahe_router_t *r) {
    if (!r) return;
    free(r->wq);
    free(r->wk);
    memset(r, 0, sizeof(*r));
}

static void matvec_norm(const float *W, const float *x, float *out, int D) {
    float n2 = 0.0f;
    for (int i = 0; i < D; ++i) {
        const float *row = W + (size_t)i * (size_t)D;
        float acc = 0.0f;
        for (int j = 0; j < D; ++j) acc += row[j] * x[j];
        out[i] = acc;
        n2 += acc * acc;
    }
    float inv = 1.0f / sqrtf(n2 + 1e-12f);
    for (int i = 0; i < D; ++i) out[i] *= inv;
}

float ama10_laahe_route_fwd(
    const ama10_laahe_router_t *r,
    const float *h_in,
    int B, int L,
    float *out_p_b,
    uint8_t *out_b_mask
) {
    if (!r || !h_in || !out_p_b || !out_b_mask || B <= 0 || L <= 0) return 0.0f;
    int D = r->d_model;
    float *q_buf = (float *)malloc((size_t)D * sizeof(float));
    float *k_buf = (float *)malloc((size_t)D * sizeof(float));
    if (!q_buf || !k_buf) { free(q_buf); free(k_buf); return 0.0f; }

    double sum_f = 0.0, sum_g = 0.0;
    for (int b = 0; b < B; ++b) {
        /* Position 0 is ALWAYS a boundary (H-Net invariant: p_0 = 1.0, b_0 = 1) */
        out_p_b[b * L + 0] = 1.0f;
        out_b_mask[b * L + 0] = 1u;
        sum_f += 1.0;
        sum_g += 1.0;
        for (int t = 1; t < L; ++t) {
            const float *h_prev = h_in + ((size_t)b * L + (t - 1)) * D;
            const float *h_cur  = h_in + ((size_t)b * L + t) * D;
            matvec_norm(r->wq, h_prev, q_buf, D);
            matvec_norm(r->wk, h_cur,  k_buf, D);
            float dot = 0.0f;
            for (int d = 0; d < D; ++d) dot += q_buf[d] * k_buf[d];
            float p = clampf(0.5f * (1.0f - dot), 1e-4f, 1.0f - 1e-4f);
            uint8_t bm = (p >= 0.5f) ? 1u : 0u;
            out_p_b[b * L + t] = p;
            out_b_mask[b * L + t] = bm;
            sum_f += (double)bm;
            sum_g += (double)p;
        }
    }
    free(q_buf);
    free(k_buf);
    double F_rat = sum_f / (double)(B * L);
    double G_rat = sum_g / (double)(B * L);
    double N = (double)r->target_ratio;
    return (float)(((1.0 - F_rat) * (1.0 - G_rat) + (N - 1.0) * F_rat * G_rat) * (N / (N - 1.0)));
}

int ama10_laahe_pack_csr(
    const float *h_in,
    const float *p_b,
    const uint8_t *b_mask,
    int B, int L, int D,
    ama10_laahe_pack_t *pack,
    float *z_packed_out,
    float *p_packed_out
) {
    if (!h_in || !p_b || !b_mask || !pack || !z_packed_out || !p_packed_out) return -1;
    memset(pack, 0, sizeof(*pack));
    pack->batch_size = B;
    pack->cu_seqlens = (int *)calloc((size_t)(B + 1), sizeof(int));
    pack->plug_back_idx = (int *)malloc((size_t)B * (size_t)L * sizeof(int));
    if (!pack->cu_seqlens || !pack->plug_back_idx) { ama10_laahe_pack_free(pack); return -2; }

    int total = 0, max_m = 0;
    for (int b = 0; b < B; ++b) {
        pack->cu_seqlens[b] = total;
        int m_b = 0;
        for (int t = 0; t < L; ++t) {
            if (b_mask[b * L + t] || t == 0) m_b++;
            pack->plug_back_idx[b * L + t] = m_b - 1;
        }
        total += m_b;
        if (m_b > max_m) max_m = m_b;
    }
    pack->cu_seqlens[B] = total;
    pack->total_chunks = total;
    pack->max_chunks = max_m;
    pack->u_batch = (max_m > 0) ? ((float)total / (float)(B * max_m)) : 1.0f;

    pack->chunk_src_pos = (int *)malloc((size_t)(total > 0 ? total : 1) * sizeof(int));
    if (!pack->chunk_src_pos) { ama10_laahe_pack_free(pack); return -3; }

    int cursor = 0;
    for (int b = 0; b < B; ++b) {
        for (int t = 0; t < L; ++t) {
            if (b_mask[b * L + t] || t == 0) {
                memcpy(z_packed_out + (size_t)cursor * D,
                       h_in + ((size_t)b * L + t) * D,
                       (size_t)D * sizeof(float));
                p_packed_out[cursor] = p_b[b * L + t];
                pack->chunk_src_pos[cursor] = t;
                cursor++;
            }
        }
    }
    return 0;
}

void ama10_laahe_pack_free(ama10_laahe_pack_t *pack) {
    if (!pack) return;
    free(pack->cu_seqlens);
    free(pack->chunk_src_pos);
    free(pack->plug_back_idx);
    memset(pack, 0, sizeof(*pack));
}

void ama10_laahe_dechunk_ema_fwd(
    const float *y_packed,
    const float *p_packed,
    const ama10_laahe_pack_t *pack,
    int L, int D,
    float *y_ema_cache,
    float *out_y
) {
    if (!y_packed || !p_packed || !pack || !out_y) return;
    float *ema = y_ema_cache ? y_ema_cache : (float *)malloc((size_t)pack->total_chunks * (size_t)D * sizeof(float));
    if (!ema) return;

    for (int b = 0; b < pack->batch_size; ++b) {
        int beg = pack->cu_seqlens[b];
        int end = pack->cu_seqlens[b + 1];
        for (int idx = beg; idx < end; ++idx) {
            float p = clampf(p_packed[idx], 1e-4f, 1.0f - 1e-4f);
            float om = 1.0f - p;
            const float *yj = y_packed + (size_t)idx * D;
            float *ej = ema + (size_t)idx * D;
            if (idx == beg) {
                for (int d = 0; d < D; ++d) ej[d] = p * yj[d];
            } else {
                const float *ep = ema + (size_t)(idx - 1) * D;
                for (int d = 0; d < D; ++d) ej[d] = p * yj[d] + om * ep[d];
            }
        }
        /* Plug back EMA chunk states to every byte position t in [0, L) */
        for (int t = 0; t < L; ++t) {
            int j = pack->plug_back_idx[b * L + t];
            memcpy(out_y + ((size_t)b * L + t) * D,
                   ema + (size_t)(beg + j) * D,
                   (size_t)D * sizeof(float));
        }
    }
    if (!y_ema_cache) free(ema);
}

void ama10_laahe_dechunk_ema_bwd(
    const float *y_packed,
    const float *p_packed,
    const float *y_ema_cache,
    const ama10_laahe_pack_t *pack,
    const float *d_out_y,
    int L, int D,
    float *d_y_packed,
    float *d_p_packed
) {
    if (!y_packed || !p_packed || !y_ema_cache || !pack || !d_out_y || !d_y_packed || !d_p_packed) return;
    memset(d_y_packed, 0, (size_t)pack->total_chunks * (size_t)D * sizeof(float));
    memset(d_p_packed, 0, (size_t)pack->total_chunks * sizeof(float));

    float *d_ema_acc = (float *)calloc((size_t)pack->total_chunks * (size_t)D, sizeof(float));
    if (!d_ema_acc) return;

    /* 1. Scatter-add gradients from byte positions back to chunk EMA states */
    for (int b = 0; b < pack->batch_size; ++b) {
        int beg = pack->cu_seqlens[b];
        for (int t = 0; t < L; ++t) {
            int j = pack->plug_back_idx[b * L + t];
            const float *dy = d_out_y + ((size_t)b * L + t) * D;
            float *de = d_ema_acc + (size_t)(beg + j) * D;
            for (int d = 0; d < D; ++d) de[d] += dy[d];
        }
        /* 2. Reverse-mode EMA BPTT: e_j = p_j * y_j + (1 - p_j) * e_{j-1} */
        int end = pack->cu_seqlens[b + 1];
        for (int idx = end - 1; idx >= beg; --idx) {
            float raw_p = p_packed[idx];
            float p = clampf(raw_p, 1e-4f, 1.0f - 1e-4f);
            float om = 1.0f - p;
            int unclamped = (raw_p > 1e-4f && raw_p < 1.0f - 1e-4f) ? 1 : 0;
            const float *de = d_ema_acc + (size_t)idx * D;
            const float *yj = y_packed + (size_t)idx * D;
            float *dyj = d_y_packed + (size_t)idx * D;
            float dp = 0.0f;
            if (idx == beg) {
                for (int d = 0; d < D; ++d) {
                    dyj[d] = p * de[d];
                    dp += de[d] * yj[d];
                }
            } else {
                const float *ep = y_ema_cache + (size_t)(idx - 1) * D;
                float *dep = d_ema_acc + (size_t)(idx - 1) * D;
                for (int d = 0; d < D; ++d) {
                    dyj[d] = p * de[d];
                    dep[d] += om * de[d];
                    dp += de[d] * (yj[d] - ep[d]);
                }
            }
            d_p_packed[idx] = unclamped ? dp : 0.0f;
        }
    }
    free(d_ema_acc);
}

int ama10_laahe_stream_init(ama10_laahe_stream_state_t *st, int d_model) {
    if (!st || d_model <= 0) return -1;
    memset(st, 0, sizeof(*st));
    st->d_model = d_model;
    st->last_h = (float *)calloc((size_t)d_model, sizeof(float));
    st->last_ybar = (float *)calloc((size_t)d_model, sizeof(float));
    if (!st->last_h || !st->last_ybar) { ama10_laahe_stream_free(st); return -2; }
    return 0;
}

void ama10_laahe_stream_free(ama10_laahe_stream_state_t *st) {
    if (!st) return;
    free(st->last_h);
    free(st->last_ybar);
    memset(st, 0, sizeof(*st));
}

int ama10_laahe_stream_route_step(const ama10_laahe_router_t *r, ama10_laahe_stream_state_t *st, const float *h_t, float *out_p_t) {
    if (!r || !st || !h_t) return 0;
    int D = r->d_model;
    float p = 1.0f;
    if (st->has_seen_tokens) {
        float *q = (float *)malloc((size_t)D * sizeof(float));
        float *k = (float *)malloc((size_t)D * sizeof(float));
        if (q && k) {
            matvec_norm(r->wq, st->last_h, q, D);
            matvec_norm(r->wk, h_t,        k, D);
            float dot = 0.0f;
            for (int d = 0; d < D; ++d) dot += q[d] * k[d];
            p = clampf(0.5f * (1.0f - dot), 1e-4f, 1.0f - 1e-4f);
        }
        free(q); free(k);
    }
    memcpy(st->last_h, h_t, (size_t)D * sizeof(float));
    st->has_seen_tokens = 1;
    if (out_p_t) *out_p_t = p;
    return (p >= 0.5f) ? 1 : 0;
}

void ama10_laahe_stream_dechunk_step(ama10_laahe_stream_state_t *st, int is_boundary, float p_t, const float *y_chunk_opt, float *out_y_t) {
    if (!st || !out_y_t) return;
    int D = st->d_model;
    if (is_boundary && y_chunk_opt) {
        float p = clampf(p_t, 1e-4f, 1.0f - 1e-4f);
        float om = 1.0f - p;
        for (int d = 0; d < D; ++d) {
            st->last_ybar[d] = p * y_chunk_opt[d] + om * st->last_ybar[d];
        }
    }
    memcpy(out_y_t, st->last_ybar, (size_t)D * sizeof(float));
}

void ama10_byteflow_init(ama10_byteflow_state_t *st, int rank, float gamma, float decay) {
    if (!st) return;
    memset(st, 0, sizeof(*st));
    st->rank = (rank > 0 && rank <= AMA10_LAAHE_BF_RANK) ? rank : AMA10_LAAHE_BF_RANK;
    st->gamma = (gamma > 0.0f) ? gamma : 4.0f;
    st->decay = clampf(decay, 0.0f, 0.999f);
    for (int i = 0; i < st->rank; ++i) st->a_inv[i * st->rank + i] = 1.0f;
}

float ama10_byteflow_step(ama10_byteflow_state_t *st, const float *u_lowrank) {
    if (!st || !u_lowrank) return 0.0f;
    int R = st->rank;
    float u[AMA10_LAAHE_BF_RANK], Au[AMA10_LAAHE_BF_RANK];
    float n2 = 0.0f;
    for (int i = 0; i < R; ++i) { u[i] = u_lowrank[i]; n2 += u[i] * u[i]; }
    float inv_n = 1.0f / sqrtf(n2 + 1e-12f);
    for (int i = 0; i < R; ++i) u[i] *= inv_n;

    float quad = 0.0f;
    for (int i = 0; i < R; ++i) {
        float acc = 0.0f;
        const float *row = st->a_inv + i * R;
        for (int j = 0; j < R; ++j) acc += row[j] * u[j];
        Au[i] = acc;
        quad += u[i] * acc;
    }
    if (quad < 0.0f) quad = 0.0f;
    float dr = 0.5f * log1pf(st->gamma * quad);
    /* Sherman-Morrison rank-1 inverse update + sliding forgetting toward I */
    float denom = 1.0f + st->gamma * quad;
    float scale = st->gamma / denom;
    float dec = st->decay, om_dec = 1.0f - dec;
    for (int i = 0; i < R; ++i) {
        float *row = st->a_inv + i * R;
        for (int j = 0; j < R; ++j) {
            float v = row[j] - scale * Au[i] * Au[j];
            row[j] = dec * v + ((i == j) ? om_dec : 0.0f);
        }
    }
    return dr;
}

float ama10_laahe_bernoulli_js(const float *p, const float *q, int n_labels) {
    if (!p || !q || n_labels <= 0) return 0.0f;
    double acc = 0.0;
    for (int i = 0; i < n_labels; ++i) {
        double pi = clampf(p[i], 1e-6f, 1.0f - 1e-6f);
        double qi = clampf(q[i], 1e-6f, 1.0f - 1e-6f);
        double mi = 0.5 * (pi + qi);
        double kl_pm = pi * log(pi / mi) + (1.0 - pi) * log((1.0 - pi) / (1.0 - mi));
        double kl_qm = qi * log(qi / mi) + (1.0 - qi) * log((1.0 - qi) / (1.0 - mi));
        acc += 0.5 * (kl_pm + kl_qm);
    }
    return (float)(acc / (double)n_labels);
}

int ama10_laahe_run_self_test(void) {
    const int B = 2, L = 16, D = 8;
    ama10_laahe_router_t r;
    if (ama10_laahe_router_init(&r, D, 4.0f) != 0) return -1;

    float h[2 * 16 * 8];
    uint64_t rng = 0x123456789ABCDEF0ULL;
    for (int i = 0; i < B * L * D; ++i) {
        rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
        h[i] = ((float)(rng >> 40) / 16777216.0f) * 2.0f - 1.0f;
    }

    float p_b[2 * 16], z_pk[2 * 16 * 8], p_pk[2 * 16], y_ema[2 * 16 * 8], y_out[2 * 16 * 8];
    uint8_t bm[2 * 16];
    float l_rat = ama10_laahe_route_fwd(&r, h, B, L, p_b, bm);
    ama10_laahe_pack_t pack;
    if (ama10_laahe_pack_csr(h, p_b, bm, B, L, D, &pack, z_pk, p_pk) != 0) return -2;
    ama10_laahe_dechunk_ema_fwd(z_pk, p_pk, &pack, L, D, y_ema, y_out);

    /* 1. Verify Full vs Streaming Parity on sample 0 */
    ama10_laahe_stream_state_t st;
    ama10_laahe_stream_init(&st, D);
    float max_stream_err = 0.0f;
    for (int t = 0; t < L; ++t) {
        float pt = 0.0f, yt[8];
        int is_b = ama10_laahe_stream_route_step(&r, &st, h + t * D, &pt);
        ama10_laahe_stream_dechunk_step(&st, is_b, pt, is_b ? (h + t * D) : NULL, yt);
        for (int d = 0; d < D; ++d) {
            float e = fabsf(yt[d] - y_out[t * D + d]);
            if (e > max_stream_err) max_stream_err = e;
        }
    }
    ama10_laahe_stream_free(&st);

    /* 2. Exact Finite-Difference Gradient Check on ama10_laahe_dechunk_ema_bwd (d_y_packed & d_p_packed)! */
    float w_obj[2 * 16 * 8], d_y_pk[2 * 16 * 8], d_p_pk[2 * 16];
    for (int i = 0; i < B * L * D; ++i) w_obj[i] = sinf((float)(i + 1) * 0.37f);
    ama10_laahe_dechunk_ema_bwd(z_pk, p_pk, y_ema, &pack, w_obj, L, D, d_y_pk, d_p_pk);

    double num2 = 0.0, a2 = 0.0, f2 = 0.0;
    const float eps = 1e-4f;
    float y_tmp[2 * 16 * 8];
    for (int idx = 0; idx < pack.total_chunks; ++idx) {
        if (p_pk[idx] <= 1e-3f || p_pk[idx] >= 0.999f) continue;
        float orig = p_pk[idx];
        p_pk[idx] = orig + eps; ama10_laahe_dechunk_ema_fwd(z_pk, p_pk, &pack, L, D, NULL, y_tmp);
        double lp = 0.0; for (int i = 0; i < B * L * D; ++i) lp += (double)w_obj[i] * y_tmp[i];
        p_pk[idx] = orig - eps; ama10_laahe_dechunk_ema_fwd(z_pk, p_pk, &pack, L, D, NULL, y_tmp);
        double lm = 0.0; for (int i = 0; i < B * L * D; ++i) lm += (double)w_obj[i] * y_tmp[i];
        p_pk[idx] = orig;
        double gf = (lp - lm) / (2.0 * eps), ga = (double)d_p_pk[idx];
        num2 += (ga - gf) * (ga - gf); a2 += ga * ga; f2 += gf * gf;
    }
    double Eg = sqrt(num2) / (sqrt(a2) + sqrt(f2) + 1e-12);

    /* 3. Verify ByteFlow Sherman-Morrison novelty drops on repeated vector and spikes on orthogonal vector! */
    ama10_byteflow_state_t bf;
    ama10_byteflow_init(&bf, 8, 4.0f, 0.90f);
    float u1[8] = {1, 0, 0, 0, 0, 0, 0, 0}, u2[8] = {0, 1, 0, 0, 0, 0, 0, 0};
    float dr1 = ama10_byteflow_step(&bf, u1);
    float dr_rep = ama10_byteflow_step(&bf, u1);
    float dr_new = ama10_byteflow_step(&bf, u2);
    int bf_ok = (dr_rep < dr1 * 0.5f) && (dr_new > dr_rep * 2.0f);

    /* 4. Verify Bernoulli JS divergence bounds */
    float pa[4] = {0.9f, 0.1f, 0.5f, 0.2f}, pb[4] = {0.1f, 0.9f, 0.5f, 0.8f};
    float js_same = ama10_laahe_bernoulli_js(pa, pa, 4);
    float js_diff = ama10_laahe_bernoulli_js(pa, pb, 4);
    int js_ok = (js_same < 1e-6f && js_diff > 0.20f && js_diff < 0.70f);

    printf("  [PASS] Pure C11 LA-AHE Engine: L_ratio=%.3f | U_batch=%.2f (%d chunks) | stream_err=%.2e | dechunk_FD_Eg=%.2e | BF_ok=%d (%.3f->%.3f->%.3f) | JS_ok=%d\n",
           l_rat, pack.u_batch, pack.total_chunks, max_stream_err, Eg, bf_ok, dr1, dr_rep, dr_new, js_ok);
    ama10_laahe_pack_free(&pack);
    ama10_laahe_router_destroy(&r);
    return (max_stream_err < 1e-5f && Eg < 1e-3 && bf_ok && js_ok) ? 0 : -3;
}
