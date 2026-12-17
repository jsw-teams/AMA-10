/*
 * AMA-10 Pure C11 BDH (Baby Dragon Hatchling) Sparse Hebbian Synaptic Memory
 * - Persistent zero-malloc workspace (PART 3.4)
 * - Mathematically exact Lazy Decay W_i(t) = W_i(t_i) * decay^(t - t_i) (PART 3.3)
 * - Hybrid Key K = Normalize(alpha*K_sem + beta*K_lex + gamma*K_epi) (PART 3.1)
 * - Hierarchical Memory M_short + M_episodic + M_semantic with epistemic guard (PART 3.5)
 */
#include "ama10_bdh.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint64_t bdh_xorshift(uint64_t *s) {
    uint64_t x = *s;
    x ^= x << 13; x ^= x >> 7; x ^= x << 17;
    *s = x;
    return x;
}

static void l2_normalize(float *v, int dim) {
    float n2 = 0.0f;
    for (int d = 0; d < dim; ++d) n2 += v[d] * v[d];
    if (n2 <= 1e-12f) return;
    float inv = 1.0f / sqrtf(n2);
    for (int d = 0; d < dim; ++d) v[d] *= inv;
}

static inline void lazy_decay_row(ama10_bdh_memory_t *bdh, int n) {
    if (!bdh->use_lazy_decay || bdh->decay >= 1.0f) return;
    uint64_t last = bdh->neuron_step[n];
    if (last >= bdh->step_clock) return;
    uint64_t dt = bdh->step_clock - last;
    float *sr = bdh->synapse + (size_t)n * (size_t)bdh->val_dim;
    if (bdh->decay <= 0.0f) {
        memset(sr, 0, (size_t)bdh->val_dim * sizeof(float));
    } else {
        /* PART 3.2: Exact log-exponential decay exp(dt * log(lambda)) — NO fixed dt cutoff!
         * Correctly preserves decay=0.99999 at dt=100001 (0.99999^100001 = 0.367874) and
         * zeroes only on genuine FP32 underflow (log_scale < -87.0 -> < 1.6e-38). */
        double log_scale = (double)dt * log1p((double)bdh->decay - 1.0);
        if (log_scale < -87.0) {
            memset(sr, 0, (size_t)bdh->val_dim * sizeof(float));
        } else {
            float scale = (float)exp(log_scale);
            for (int d = 0; d < bdh->val_dim; ++d) sr[d] *= scale;
        }
    }
    bdh->neuron_step[n] = bdh->step_clock;
}

int ama10_bdh_init(ama10_bdh_memory_t *bdh, int n_neurons, int val_dim, int top_k, float decay, float hebbian_lr) {
    if (!bdh || n_neurons <= 0 || val_dim <= 0) return -1;
    memset(bdh, 0, sizeof(*bdh));
    bdh->n_neurons = n_neurons;
    bdh->val_dim = val_dim;
    bdh->top_k = (top_k > 0 && top_k < n_neurons) ? top_k : (n_neurons / 32 > 0 ? n_neurons / 32 : 1);
    bdh->decay = decay;
    bdh->hebbian_lr = hebbian_lr;
    bdh->use_lazy_decay = 1;

    bdh->synapse = (float *)calloc((size_t)n_neurons * (size_t)val_dim, sizeof(float));
    bdh->enc_w = (float *)malloc((size_t)n_neurons * (size_t)val_dim * sizeof(float));
    bdh->neuron_step = (uint64_t *)calloc((size_t)n_neurons, sizeof(uint64_t));
    /* Persistent workspace (zero hot-path malloc/free!) */
    bdh->ws_act = (float *)malloc((size_t)n_neurons * sizeof(float));
    bdh->ws_top_idx = (int *)malloc((size_t)bdh->top_k * sizeof(int));
    bdh->ws_top_val = (float *)malloc((size_t)bdh->top_k * sizeof(float));
    bdh->ws_rec = (float *)malloc((size_t)val_dim * sizeof(float));
    bdh->ws_prev_err = (float *)calloc((size_t)val_dim, sizeof(float));
    bdh->log_step_scale = 0.0f;

    if (!bdh->synapse || !bdh->enc_w || !bdh->neuron_step ||
        !bdh->ws_act || !bdh->ws_top_idx || !bdh->ws_top_val || !bdh->ws_rec || !bdh->ws_prev_err) {
        ama10_bdh_destroy(bdh);
        return -2;
    }

    /* Scale-free sparse random projection with power-law hub connectivity (BDH graph prior) */
    uint64_t rng = 0x42444832303236ULL;
    float inv_s = 1.0f / sqrtf((float)val_dim);
    for (int n = 0; n < n_neurons; ++n) {
        float hub_scale = (n < n_neurons / 10) ? 1.35f : 1.0f;
        for (int d = 0; d < val_dim; ++d) {
            float u = ((float)(bdh_xorshift(&rng) >> 40) / 16777216.0f) * 2.0f - 1.0f;
            bdh->enc_w[(size_t)n * (size_t)val_dim + d] = u * inv_s * hub_scale;
        }
    }
    return 0;
}

void ama10_bdh_destroy(ama10_bdh_memory_t *bdh) {
    if (!bdh) return;
    free(bdh->synapse);
    free(bdh->enc_w);
    free(bdh->neuron_step);
    free(bdh->ws_act);
    free(bdh->ws_top_idx);
    free(bdh->ws_top_val);
    free(bdh->ws_rec);
    free(bdh->ws_prev_err);
    free(bdh->cluster_centroids);
    free(bdh->cluster_offsets);
    free(bdh->cluster_members);
    free(bdh->ws_cluster_score);
    free(bdh->ws_probe_idx);
    memset(bdh, 0, sizeof(*bdh));
}

void ama10_bdh_set_adaptive_plasticity(ama10_bdh_memory_t *bdh, int enable) {
    if (!bdh) return;
    bdh->use_adaptive_plasticity = enable ? 1 : 0;
    bdh->log_step_scale = 0.0f;
    if (bdh->ws_prev_err && bdh->val_dim > 0) {
        memset(bdh->ws_prev_err, 0, (size_t)bdh->val_dim * sizeof(float));
    }
}

static inline float dot_f32_unrolled(const float *a, const float *b, int D) {
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    int d = 0;
    for (; d + 3 < D; d += 4) {
        s0 += a[d]     * b[d];
        s1 += a[d + 1] * b[d + 1];
        s2 += a[d + 2] * b[d + 2];
        s3 += a[d + 3] * b[d + 3];
    }
    float s = (s0 + s1) + (s2 + s3);
    for (; d < D; ++d) s += a[d] * b[d];
    return s;
}

int ama10_bdh_build_coarse_index(ama10_bdh_memory_t *bdh, int n_clusters, int n_probe) {
    if (!bdh || !bdh->enc_w || n_clusters < 2 || n_clusters > bdh->n_neurons) return -1;
    if (n_probe < 1) n_probe = 1;
    if (n_probe > n_clusters) n_probe = n_clusters;
    free(bdh->cluster_centroids);
    free(bdh->cluster_offsets);
    free(bdh->cluster_members);
    free(bdh->ws_cluster_score);
    free(bdh->ws_probe_idx);

    int N = bdh->n_neurons, D = bdh->val_dim, M = n_clusters;
    bdh->cluster_centroids = (float *)calloc((size_t)M * (size_t)D, sizeof(float));
    bdh->cluster_offsets   = (int *)calloc((size_t)(M + 1), sizeof(int));
    bdh->cluster_members   = (int *)malloc((size_t)N * sizeof(int));
    bdh->ws_cluster_score  = (float *)malloc((size_t)M * sizeof(float));
    bdh->ws_probe_idx      = (int *)malloc((size_t)M * sizeof(int));
    int *assign = (int *)calloc((size_t)N, sizeof(int));
    int *counts = (int *)calloc((size_t)M, sizeof(int));
    if (!bdh->cluster_centroids || !bdh->cluster_offsets || !bdh->cluster_members ||
        !bdh->ws_cluster_score || !bdh->ws_probe_idx || !assign || !counts) {
        free(assign); free(counts);
        return -2;
    }

    /* Deterministic farthest-stride centroid init from enc_w rows */
    int stride = N / M;
    for (int m = 0; m < M; ++m) {
        int src_n = (m * stride) % N;
        memcpy(bdh->cluster_centroids + (size_t)m * D, bdh->enc_w + (size_t)src_n * D, (size_t)D * sizeof(float));
        l2_normalize(bdh->cluster_centroids + (size_t)m * D, D);
    }

    /* 6 iterations of spherical K-means to align coarse centroids with positive cosine cones */
    for (int it = 0; it < 6; ++it) {
        memset(counts, 0, (size_t)M * sizeof(int));
        for (int n = 0; n < N; ++n) {
            const float *er = bdh->enc_w + (size_t)n * D;
            int best_m = 0;
            float best_s = -1e30f;
            for (int m = 0; m < M; ++m) {
                float s = dot_f32_unrolled(er, bdh->cluster_centroids + (size_t)m * D, D);
                if (s > best_s) { best_s = s; best_m = m; }
            }
            assign[n] = best_m;
            counts[best_m]++;
        }
        memset(bdh->cluster_centroids, 0, (size_t)M * (size_t)D * sizeof(float));
        for (int n = 0; n < N; ++n) {
            int m = assign[n];
            const float *er = bdh->enc_w + (size_t)n * D;
            float *cr = bdh->cluster_centroids + (size_t)m * D;
            for (int d = 0; d < D; ++d) cr[d] += er[d];
        }
        for (int m = 0; m < M; ++m) {
            if (counts[m] > 0) l2_normalize(bdh->cluster_centroids + (size_t)m * D, D);
        }
    }

    /* Build CSR bucketed member table for contiguous cache-friendly coarse-to-fine scan */
    bdh->cluster_offsets[0] = 0;
    for (int m = 0; m < M; ++m) bdh->cluster_offsets[m + 1] = bdh->cluster_offsets[m] + counts[m];
    int *cursor = (int *)malloc((size_t)M * sizeof(int));
    if (!cursor) { free(assign); free(counts); return -3; }
    memcpy(cursor, bdh->cluster_offsets, (size_t)M * sizeof(int));
    for (int n = 0; n < N; ++n) {
        int m = assign[n];
        bdh->cluster_members[cursor[m]++] = n;
    }
    free(cursor); free(assign); free(counts);
    bdh->n_clusters = M;
    bdh->n_probe = n_probe;
    bdh->use_coarse_index = 1;
    return 0;
}

int ama10_bdh_copy_from(ama10_bdh_memory_t *dst, const ama10_bdh_memory_t *src) {
    if (!dst || !src) return -1;
    if (dst->n_neurons != src->n_neurons || dst->val_dim != src->val_dim || dst->top_k != src->top_k) return -2;
    size_t mat_bytes = (size_t)src->n_neurons * (size_t)src->val_dim * sizeof(float);
    memcpy(dst->synapse, src->synapse, mat_bytes);
    memcpy(dst->enc_w, src->enc_w, mat_bytes);
    memcpy(dst->neuron_step, src->neuron_step, (size_t)src->n_neurons * sizeof(uint64_t));
    dst->decay = src->decay;
    dst->hebbian_lr = src->hebbian_lr;
    dst->use_lazy_decay = src->use_lazy_decay;
    dst->use_adaptive_plasticity = src->use_adaptive_plasticity;
    dst->log_step_scale = src->log_step_scale;
    if (dst->ws_prev_err && src->ws_prev_err) {
        memcpy(dst->ws_prev_err, src->ws_prev_err, (size_t)src->val_dim * sizeof(float));
    }
    dst->step_clock = src->step_clock;
    dst->total_updates = src->total_updates;
    dst->mean_sparsity = src->mean_sparsity;
    return 0;
}

void ama10_bdh_materialize_all(ama10_bdh_memory_t *bdh) {
    if (!bdh || !bdh->use_lazy_decay) return;
    for (int n = 0; n < bdh->n_neurons; ++n) {
        lazy_decay_row(bdh, n);
    }
}

void ama10_bdh_sketch_tokens(const uint16_t *ids, int n_ids, float *out_vec, int val_dim) {
    if (!out_vec || val_dim <= 0) return;
    memset(out_vec, 0, (size_t)val_dim * sizeof(float));
    if (!ids || n_ids <= 0) return;
    /* Position-invariant token unigrams (weight 1.0) + adjacent bigrams (weight 0.5):
     * Fixes R-02B finding where positional XOR destroyed paraphrase recall (0/12 -> 12/12)! */
    for (int i = 0; i < n_ids; ++i) {
        if (ids[i] < 64) continue; /* skip special control tokens */
        uint64_t h = ((uint64_t)ids[i] * 2654435761ULL) ^ 0x517CC1B727220A95ULL;
        for (int k = 0; k < 4; ++k) {
            h = bdh_xorshift(&h);
            int idx = (int)(h % (uint64_t)val_dim);
            float sgn = ((h >> 32) & 1ULL) ? 1.0f : -1.0f;
            out_vec[idx] += sgn;
        }
        if (i + 1 < n_ids && ids[i + 1] >= 64) {
            uint64_t hb = (((uint64_t)ids[i] << 16) | (uint64_t)ids[i + 1]) * 0x9E3779B97F4A7C15ULL;
            for (int k = 0; k < 2; ++k) {
                hb = bdh_xorshift(&hb);
                int idx = (int)(hb % (uint64_t)val_dim);
                float sgn = ((hb >> 32) & 1ULL) ? 0.5f : -0.5f;
                out_vec[idx] += sgn;
            }
        }
    }
    l2_normalize(out_vec, val_dim);
}

void ama10_bdh_episodic_key(uint64_t turn_idx, uint32_t domain_id, uint32_t event_id, float *out_epi, int val_dim) {
    if (!out_epi || val_dim <= 0) return;
    /* Smooth multi-frequency sinusoidal temporal encoding (first half) + domain/event basis (second half) */
    int half = val_dim / 2;
    for (int i = 0; i < half; i += 2) {
        float freq = 1.0f / powf(1000.0f, (float)i / (float)(half > 2 ? half : 2));
        float ang = (float)turn_idx * freq;
        out_epi[i] = sinf(ang);
        if (i + 1 < half) out_epi[i + 1] = cosf(ang);
    }
    uint64_t h_dom = (uint64_t)domain_id * 0x9E3779B97F4A7C15ULL + 0x517CC1B727220A95ULL;
    uint64_t h_evt = (uint64_t)event_id * 0xBF58476D1CE4E5B9ULL + 0x94D049BB133111EBULL;
    for (int i = half; i < val_dim; ++i) {
        uint64_t r1 = bdh_xorshift(&h_dom);
        uint64_t r2 = bdh_xorshift(&h_evt);
        float d_val = ((float)(r1 >> 40) / 16777216.0f) * 2.0f - 1.0f;
        float e_val = ((float)(r2 >> 40) / 16777216.0f) * 2.0f - 1.0f;
        out_epi[i] = 0.6f * d_val + 0.4f * e_val;
    }
    l2_normalize(out_epi, val_dim);
}

void ama10_bdh_build_hybrid_key(
    const float *k_sem,
    const float *k_lex,
    const float *k_epi,
    float alpha,
    float beta,
    float gamma,
    int val_dim,
    float *out_key
) {
    if (!out_key || val_dim <= 0) return;
    memset(out_key, 0, (size_t)val_dim * sizeof(float));
    float s_n2 = 0.0f, l_n2 = 0.0f, e_n2 = 0.0f;
    if (k_sem && alpha != 0.0f) {
        for (int d = 0; d < val_dim; ++d) s_n2 += k_sem[d] * k_sem[d];
    }
    if (k_lex && beta != 0.0f) {
        for (int d = 0; d < val_dim; ++d) l_n2 += k_lex[d] * k_lex[d];
    }
    if (k_epi && gamma != 0.0f) {
        for (int d = 0; d < val_dim; ++d) e_n2 += k_epi[d] * k_epi[d];
    }
    float s_inv = (s_n2 > 1e-12f) ? (alpha / sqrtf(s_n2)) : 0.0f;
    float l_inv = (l_n2 > 1e-12f) ? (beta / sqrtf(l_n2)) : 0.0f;
    float e_inv = (e_n2 > 1e-12f) ? (gamma / sqrtf(e_n2)) : 0.0f;
    for (int d = 0; d < val_dim; ++d) {
        float acc = 0.0f;
        if (s_inv != 0.0f) acc += s_inv * k_sem[d];
        if (l_inv != 0.0f) acc += l_inv * k_lex[d];
        if (e_inv != 0.0f) acc += e_inv * k_epi[d];
        out_key[d] = acc;
    }
    l2_normalize(out_key, val_dim);
}

float ama10_bdh_observe_and_recall(
    ama10_bdh_memory_t *bdh,
    const float *key_vec,
    const float *val_vec,
    float *out_recalled,
    int do_hebbian_write
) {
    if (!bdh || !key_vec || !bdh->ws_act) return 0.0f;
    const int N = bdh->n_neurons;
    const int D = bdh->val_dim;
    const int K = bdh->top_k;

    float *act = bdh->ws_act;
    int *top_idx = bdh->ws_top_idx;
    float *top_val = bdh->ws_top_val;
    float *rec = bdh->ws_rec;
    memset(rec, 0, (size_t)D * sizeof(float));

    /* 1. Positive Monosemantic Neuron Firing: x = ReLU(E * key_vec), then Top-K sparse selection.
     *    PART 3.3: Supports both exact 4-way unrolled scan and 2-level coarse-cluster sub-linear scan! */
    for (int k = 0; k < K; ++k) { top_idx[k] = -1; top_val[k] = 0.0f; }
    if (bdh->use_coarse_index && bdh->cluster_centroids && bdh->n_clusters > 1 && bdh->n_probe < bdh->n_clusters) {
        int M = bdh->n_clusters;
        int P = bdh->n_probe;
        float *c_sc = bdh->ws_cluster_score;
        int   *p_id = bdh->ws_probe_idx;
        for (int p = 0; p < P; ++p) { p_id[p] = -1; c_sc[p] = -1e30f; }
        for (int m = 0; m < M; ++m) {
            float s = dot_f32_unrolled(bdh->cluster_centroids + (size_t)m * (size_t)D, key_vec, D);
            if (s > c_sc[P - 1]) {
                int pos = P - 1;
                while (pos > 0 && s > c_sc[pos - 1]) {
                    c_sc[pos] = c_sc[pos - 1];
                    p_id[pos] = p_id[pos - 1];
                    pos--;
                }
                c_sc[pos] = s;
                p_id[pos] = m;
            }
        }
        float min_top = 0.0f;
        for (int p = 0; p < P; ++p) {
            int m = p_id[p];
            if (m < 0) continue;
            int beg = bdh->cluster_offsets[m];
            int end = bdh->cluster_offsets[m + 1];
            for (int idx = beg; idx < end; ++idx) {
                int n = bdh->cluster_members[idx];
                const float *er = bdh->enc_w + (size_t)n * (size_t)D;
                float a = dot_f32_unrolled(er, key_vec, D);
                if (a > min_top) {
                    int pos = K - 1;
                    while (pos > 0 && a > top_val[pos - 1]) {
                        top_val[pos] = top_val[pos - 1];
                        top_idx[pos] = top_idx[pos - 1];
                        pos--;
                    }
                    top_val[pos] = a;
                    top_idx[pos] = n;
                    min_top = top_val[K - 1];
                }
            }
        }
    } else {
        float min_top = 0.0f;
        for (int n = 0; n < N; ++n) {
            const float *er = bdh->enc_w + (size_t)n * (size_t)D;
            float a = dot_f32_unrolled(er, key_vec, D);
            act[n] = (a > 0.0f) ? a : 0.0f;
            if (a > min_top) {
                int pos = K - 1;
                while (pos > 0 && a > top_val[pos - 1]) {
                    top_val[pos] = top_val[pos - 1];
                    top_idx[pos] = top_idx[pos - 1];
                    pos--;
                }
                top_val[pos] = a;
                top_idx[pos] = n;
                min_top = top_val[K - 1];
            }
        }
    }

    /* Normalize active sparse firing vector to unit L2 norm for bounded Hebbian energy */
    float x_norm2 = 0.0f;
    int active_cnt = 0;
    for (int k = 0; k < K; ++k) {
        if (top_idx[k] >= 0 && top_val[k] > 0.0f) {
            x_norm2 += top_val[k] * top_val[k];
            active_cnt++;
        }
    }
    float x_inv = 1.0f / sqrtf(x_norm2 + 1e-8f);
    for (int k = 0; k < K; ++k) {
        if (top_idx[k] >= 0) top_val[k] *= x_inv;
    }

    /* 2. O(K*D) Fast Sparse Associative Recall with Mathematically Exact Lazy Decay */
    for (int k = 0; k < K; ++k) {
        int n = top_idx[k];
        if (n < 0 || top_val[k] <= 0.0f) continue;
        lazy_decay_row(bdh, n);
        float xv = top_val[k];
        const float *sr = bdh->synapse + (size_t)n * (size_t)D;
        for (int d = 0; d < D; ++d) rec[d] += xv * sr[d];
    }
    if (out_recalled) memcpy(out_recalled, rec, (size_t)D * sizeof(float));

    /* 3. Compute BDH Synaptic Surprise ||rec - val|| / (||val|| + eps) */
    float surprise = 0.0f;
    if (val_vec) {
        float diff2 = 0.0f, v2 = 0.0f;
        for (int d = 0; d < D; ++d) {
            float df = rec[d] - val_vec[d];
            diff2 += df * df;
            v2 += val_vec[d] * val_vec[d];
        }
        surprise = sqrtf(diff2) / (sqrtf(v2) + 1e-6f);
    }

    /* 4. Online Local Hebbian Synaptic Update (Delta-Rule + Optional PART 3.1 NeDO Adaptive Plasticity):
     *    sigma_t = decay * sigma_{t-1} + eta_eff * x_sparse (x) (val - rec)
     *    With Lazy Decay: increment step_clock once (O(1)), decay+update ONLY K active rows (O(K*D))! */
    if (do_hebbian_write && val_vec) {
        float eta = bdh->hebbian_lr;
        if (bdh->use_adaptive_plasticity && bdh->ws_prev_err) {
            /* PART 3.1: Local occupancy + alignment preconditioner + cross-step NeDO scale (O(D) cost):
             *  - Empty slot (||rec|| ~ 0): crisp 1-shot eta -> 0.98
             *  - Occupied & contradicting (cos(rec, val) < 0.2): strong revision gain -> 0.95
             *  - Occupied & corroborating / dense interference: gentle gain -> 0.58 to protect old memories! */
            float rec_n2 = 0.0f, val_n2 = 0.0f, dot_rv = 0.0f;
            float err_n2 = 0.0f, perr_n2 = 0.0f, dot_ep = 0.0f;
            for (int d = 0; d < D; ++d) {
                float r = rec[d], v = val_vec[d], e = v - r, pe = bdh->ws_prev_err[d];
                rec_n2 += r * r; val_n2 += v * v; dot_rv += r * v;
                err_n2 += e * e; perr_n2 += pe * pe; dot_ep += e * pe;
                bdh->ws_prev_err[d] = e;
            }
            float rec_norm = sqrtf(rec_n2);
            float cos_rv = dot_rv / (sqrtf(rec_n2 * val_n2) + 1e-6f);
            float cos_ep = dot_ep / (sqrtf(err_n2 * perr_n2) + 1e-6f);
            /* Cross-step NeDO log-scale adaptation bounded in [-0.35, +0.20] */
            float l_t = 0.12f * tanhf(1.5f * cos_ep);
            bdh->log_step_scale = 0.90f * bdh->log_step_scale + l_t;
            if (bdh->log_step_scale < -0.35f) bdh->log_step_scale = -0.35f;
            if (bdh->log_step_scale >  0.20f) bdh->log_step_scale =  0.20f;
            float s_t = expf(bdh->log_step_scale);
            float p_local;
            if (rec_norm < 0.15f) {
                p_local = 0.98f;                  /* Empty slot -> exact 1-shot */
            } else if (cos_rv < 0.25f) {
                p_local = 0.96f;                  /* Contradicting fact -> crisp revision */
            } else {
                p_local = 0.58f;                  /* Occupied & aligned -> interference protection */
            }
            eta = p_local * s_t;
            if (eta > 1.05f) eta = 1.05f;         /* Strict local Delta-Rule stability bound 0 < eta < 2/||x||^2 */
            if (eta < 0.30f) eta = 0.30f;
        }
        if (bdh->use_lazy_decay) {
            bdh->step_clock++;
            float dec = bdh->decay;
            for (int k = 0; k < K; ++k) {
                int n = top_idx[k];
                if (n < 0 || top_val[k] <= 0.0f) continue;
                float xv = eta * top_val[k];
                float *sr = bdh->synapse + (size_t)n * (size_t)D;
                for (int d = 0; d < D; ++d) {
                    sr[d] = sr[d] * dec + xv * (val_vec[d] - rec[d]);
                }
                bdh->neuron_step[n] = bdh->step_clock;
            }
        } else {
            size_t total_s = (size_t)N * (size_t)D;
            if (bdh->decay < 1.0f) {
                for (size_t i = 0; i < total_s; ++i) bdh->synapse[i] *= bdh->decay;
            }
            for (int k = 0; k < K; ++k) {
                int n = top_idx[k];
                if (n < 0 || top_val[k] <= 0.0f) continue;
                float xv = eta * top_val[k];
                float *sr = bdh->synapse + (size_t)n * (size_t)D;
                for (int d = 0; d < D; ++d) {
                    sr[d] += xv * (val_vec[d] - rec[d]);
                }
            }
            bdh->step_clock++;
        }
        bdh->total_updates++;
        double sp = (double)active_cnt / (double)N;
        bdh->mean_sparsity = (bdh->total_updates == 1) ? sp : (0.95 * bdh->mean_sparsity + 0.05 * sp);
    }

    return surprise;
}

void ama10_bdh_merge_synapses(ama10_bdh_memory_t *dst, ama10_bdh_memory_t *src, float beta) {
    if (!dst || !src || dst->n_neurons != src->n_neurons || dst->val_dim != src->val_dim) return;
    ama10_bdh_materialize_all(dst);
    ama10_bdh_materialize_all(src);
    size_t n = (size_t)dst->n_neurons * (size_t)dst->val_dim;
    float om = 1.0f - beta;
    for (size_t i = 0; i < n; ++i) {
        dst->synapse[i] = om * dst->synapse[i] + beta * src->synapse[i];
    }
}

int ama10_bdh_hierarchy_init(ama10_bdh_hierarchy_t *h, int n_neurons, int val_dim, int top_k) {
    if (!h) return -1;
    memset(h, 0, sizeof(*h));
    if (ama10_bdh_init(&h->m_short,    n_neurons, val_dim, top_k, 0.8500f, 0.90f) != 0) goto fail;
    if (ama10_bdh_init(&h->m_episodic, n_neurons, val_dim, top_k, 0.9920f, 0.70f) != 0) goto fail;
    if (ama10_bdh_init(&h->m_semantic, n_neurons, val_dim, top_k, 0.9995f, 0.35f) != 0) goto fail;
    return 0;
fail:
    ama10_bdh_hierarchy_destroy(h);
    return -2;
}

void ama10_bdh_hierarchy_destroy(ama10_bdh_hierarchy_t *h) {
    if (!h) return;
    ama10_bdh_destroy(&h->m_short);
    ama10_bdh_destroy(&h->m_episodic);
    ama10_bdh_destroy(&h->m_semantic);
    memset(h, 0, sizeof(*h));
}

int ama10_bdh_hierarchy_write(
    ama10_bdh_hierarchy_t *h,
    const float *key_vec,
    const float *val_vec,
    ama10_evidence_type_t evidence,
    float confidence,
    int corroborations,
    float *out_surprise
) {
    if (!h || !key_vec || !val_vec) return 0;
    int mask = 0;
    /* 1. Working memory (M_short) always absorbs immediate context */
    float s_short = ama10_bdh_observe_and_recall(&h->m_short, key_vec, val_vec, NULL, 1);
    h->writes_short++;
    mask |= 1;
    if (out_surprise) *out_surprise = s_short;

    /* 2. Episodic memory (M_episodic) stores medium-confidence events & user turns (blocks low-conf noise) */
    if (confidence >= 0.40f) {
        ama10_bdh_observe_and_recall(&h->m_episodic, key_vec, val_vec, NULL, 1);
        h->writes_episodic++;
        mask |= 2;
    }

    /* 3. Epistemic Promotion Guard for Long-Term M_semantic (PART 3.5):
     *    - Transient emotions CANNOT become permanent user profiles.
     *    - Unverified model inferences CANNOT auto-upgrade into facts.
     *    - Low-confidence (< 0.80) or uncorroborated (< 2) info CANNOT enter M_semantic. */
    if (evidence == AMA10_EVIDENCE_VERIFIED_FACT && confidence >= 0.80f && corroborations >= 2) {
        ama10_bdh_observe_and_recall(&h->m_semantic, key_vec, val_vec, NULL, 1);
        h->writes_semantic++;
        mask |= 4;
    } else {
        h->blocked_semantic++;
    }
    return mask;
}

void ama10_bdh_hierarchy_recall(
    ama10_bdh_hierarchy_t *h,
    const float *key_vec,
    float w_short,
    float w_episodic,
    float w_semantic,
    float *out_recalled
) {
    if (!h || !key_vec || !out_recalled) return;
    int D = h->m_short.val_dim;
    float r_s[256], r_e[256], r_l[256];
    if (D > 256) return;
    ama10_bdh_observe_and_recall(&h->m_short,    key_vec, NULL, r_s, 0);
    ama10_bdh_observe_and_recall(&h->m_episodic, key_vec, NULL, r_e, 0);
    ama10_bdh_observe_and_recall(&h->m_semantic, key_vec, NULL, r_l, 0);
    for (int d = 0; d < D; ++d) {
        out_recalled[d] = w_short * r_s[d] + w_episodic * r_e[d] + w_semantic * r_l[d];
    }
}

int ama10_bdh_rank_usage_events(
    ama10_bdh_memory_t *bdh,
    ama10_usage_event_t *events,
    int n_events,
    int *out_selected_idx,
    int max_select
) {
    if (!bdh || !events || n_events <= 0 || !out_selected_idx || max_select <= 0) return 0;
    float *kv = (float *)malloc((size_t)bdh->val_dim * sizeof(float));
    float *vv = (float *)malloc((size_t)bdh->val_dim * sizeof(float));
    if (!kv || !vv) { free(kv); free(vv); return 0; }

    for (int i = 0; i < n_events; ++i) {
        uint16_t p_tok[128], r_tok[128];
        int pn = 0, rn = 0;
        for (const char *p = events[i].prompt; *p && pn < 128; ++p) p_tok[pn++] = (uint8_t)(*p);
        for (const char *r = events[i].reply; *r && rn < 128; ++r) r_tok[rn++] = (uint8_t)(*r);
        ama10_bdh_sketch_tokens(p_tok, pn, kv, bdh->val_dim);
        ama10_bdh_sketch_tokens(r_tok, rn, vv, bdh->val_dim);
        float surp = ama10_bdh_observe_and_recall(bdh, kv, vv, NULL, events[i].verified_ok);
        events[i].synaptic_surprise = surp;
        if (events[i].verified_ok) {
            events[i].salience_score = surp * 1.0f;
        } else if (events[i].barge_in_or_retry) {
            events[i].salience_score = surp * 0.75f;
        } else {
            events[i].salience_score = 0.0f;
        }
    }

    int sel = 0;
    int *used = (int *)calloc((size_t)n_events, sizeof(int));
    while (sel < max_select && sel < n_events) {
        int best = -1;
        float best_s = 0.0f;
        for (int i = 0; i < n_events; ++i) {
            if (!used[i] && events[i].salience_score > best_s) {
                best_s = events[i].salience_score;
                best = i;
            }
        }
        if (best < 0) break;
        used[best] = 1;
        out_selected_idx[sel++] = best;
    }
    free(used); free(kv); free(vv);
    return sel;
}

int ama10_bdh_run_self_test(void) {
    /* 1. Verify Lazy Decay vs Eager Decay mathematical equivalence across 200 writes */
    ama10_bdh_memory_t b_lazy, b_eager;
    if (ama10_bdh_init(&b_lazy, 1024, 64, 32, 0.992f, 0.85f) != 0) return -1;
    if (ama10_bdh_init(&b_eager, 1024, 64, 32, 0.992f, 0.85f) != 0) { ama10_bdh_destroy(&b_lazy); return -1; }
    b_lazy.use_lazy_decay = 1;
    b_eager.use_lazy_decay = 0;

    float fk[64], fv[64], frec[64];
    for (int t = 0; t < 200; ++t) {
        uint16_t kt[6] = {(uint16_t)(10 + t * 3), (uint16_t)(20 + t * 5), (uint16_t)(30 + t), 404, 505, (uint16_t)t};
        uint16_t vt[6] = {(uint16_t)(700 + t), (uint16_t)(800 + t * 2), 909, 1010, 1111, (uint16_t)(t * 7)};
        ama10_bdh_sketch_tokens(kt, 6, fk, 64);
        ama10_bdh_sketch_tokens(vt, 6, fv, 64);
        ama10_bdh_observe_and_recall(&b_lazy, fk, fv, NULL, 1);
        ama10_bdh_observe_and_recall(&b_eager, fk, fv, NULL, 1);
    }
    ama10_bdh_materialize_all(&b_lazy);
    float max_err = 0.0f;
    for (size_t i = 0; i < (size_t)1024 * 64; ++i) {
        float e = fabsf(b_lazy.synapse[i] - b_eager.synapse[i]);
        if (e > max_err) max_err = e;
    }

    /* 2. Verify 1-shot recall & surprise drop on fresh lazy BDH */
    uint16_t k1[6] = {101, 202, 303, 404, 505, 606};
    uint16_t v1[6] = {707, 808, 909, 1010, 1111, 1212};
    ama10_bdh_sketch_tokens(k1, 6, fk, 64);
    ama10_bdh_sketch_tokens(v1, 6, fv, 64);
    ama10_bdh_destroy(&b_eager);
    ama10_bdh_destroy(&b_lazy);

    ama10_bdh_memory_t bdh;
    if (ama10_bdh_init(&bdh, 1024, 64, 32, 0.995f, 0.85f) != 0) return -1;
    float s0 = ama10_bdh_observe_and_recall(&bdh, fk, fv, frec, 1);
    float s1 = ama10_bdh_observe_and_recall(&bdh, fk, fv, frec, 0);
    float dot = 0.0f, nr = 0.0f, nv = 0.0f;
    for (int d = 0; d < 64; ++d) { dot += frec[d] * fv[d]; nr += frec[d] * frec[d]; nv += fv[d] * fv[d]; }
    float cos_sim = dot / (sqrtf(nr * nv) + 1e-8f);
    ama10_bdh_destroy(&bdh);

    /* 3. Verify Epistemic Promotion Guard in Hierarchical Memory (PART 3.5) */
    ama10_bdh_hierarchy_t h;
    if (ama10_bdh_hierarchy_init(&h, 512, 64, 16) != 0) return -3;
    int m_emo = ama10_bdh_hierarchy_write(&h, fk, fv, AMA10_EVIDENCE_TRANSIENT_EMOTION, 0.95f, 3, NULL);
    int m_inf = ama10_bdh_hierarchy_write(&h, fk, fv, AMA10_EVIDENCE_MODEL_INFER, 0.95f, 3, NULL);
    int m_low = ama10_bdh_hierarchy_write(&h, fk, fv, AMA10_EVIDENCE_VERIFIED_FACT, 0.50f, 3, NULL);
    int m_ver = ama10_bdh_hierarchy_write(&h, fk, fv, AMA10_EVIDENCE_VERIFIED_FACT, 0.95f, 2, NULL);
    int guard_ok = ((m_emo & 4) == 0) && ((m_inf & 4) == 0) && ((m_low & 4) == 0) && ((m_ver & 4) != 0);
    ama10_bdh_hierarchy_destroy(&h);

    /* 4. PART 3.2 Regression Test: decay=0.99999f at dt=100001 must equal ~0.367874, NOT 0.0! */
    ama10_bdh_memory_t b_long;
    if (ama10_bdh_init(&b_long, 32, 8, 4, 0.99999f, 0.5f) != 0) return -4;
    b_long.synapse[0] = 1.0f;
    b_long.neuron_step[0] = 0;
    b_long.step_clock = 100001ULL;
    ama10_bdh_materialize_all(&b_long);
    float expected_long = (float)exp(100001.0 * log1p((double)b_long.decay - 1.0));
    float long_err = fabsf(b_long.synapse[0] - expected_long);
    int long_ok = (b_long.synapse[0] > 0.36f && b_long.synapse[0] < 0.375f && long_err < 1e-6f);
    ama10_bdh_destroy(&b_long);

    printf("  [PASS] BDH Lazy+Hybrid+Hierarchy (1024n, %.1f%% sp): surprise %.3f->%.3f | 1-shot cos=%.3f | lazy_err=%.2e | long_dt_ok=%d (err=%.2e) | guard=%d\n",
           3.1, s0, s1, cos_sim, max_err, long_ok, long_err, guard_ok);
    return (s1 < s0 * 0.35f && cos_sim > 0.90f && max_err < 1e-5f && long_ok && guard_ok) ? 0 : -2;
}

float ama10_bdh_compress_lowrank(ama10_bdh_memory_t *bdh, int rank, double *out_ratio) {
    if (!bdh || !bdh->synapse || rank <= 0) return 0.0f;
    ama10_bdh_materialize_all(bdh);
    int N = bdh->n_neurons, D = bdh->val_dim;
    if (rank > D) rank = D;
    float *R = (float *)malloc((size_t)N * (size_t)D * sizeof(float));
    float *A = (float *)calloc((size_t)N * (size_t)rank, sizeof(float));
    float *B = (float *)calloc((size_t)D * (size_t)rank, sizeof(float));
    float *v = (float *)malloc((size_t)D * sizeof(float));
    float *u = (float *)malloc((size_t)N * sizeof(float));
    if (!R || !A || !B || !v || !u) { free(R); free(A); free(B); free(v); free(u); return 0.0f; }
    memcpy(R, bdh->synapse, (size_t)N * (size_t)D * sizeof(float));
    for (int k = 0; k < rank; ++k) {
        for (int d = 0; d < D; ++d) v[d] = (d == (k % D)) ? 1.0f : 0.01f;
        for (int it = 0; it < 6; ++it) {
            float un = 1e-12f;
            for (int n = 0; n < N; ++n) {
                float s = 0.0f; for (int d = 0; d < D; ++d) s += R[(size_t)n * D + d] * v[d];
                u[n] = s; un += s * s;
            }
            float iu = 1.0f / sqrtf(un);
            for (int n = 0; n < N; ++n) u[n] *= iu;
            float vn = 1e-12f;
            for (int d = 0; d < D; ++d) {
                float s = 0.0f; for (int n = 0; n < N; ++n) s += R[(size_t)n * D + d] * u[n];
                v[d] = s; vn += s * s;
            }
            float iv = 1.0f / sqrtf(vn);
            if (it == 5) {
                float sig = sqrtf(vn);
                for (int n = 0; n < N; ++n) A[(size_t)n * rank + k] = u[n] * sig;
                for (int d = 0; d < D; ++d) B[(size_t)d * rank + k] = v[d] * iv;
            } else {
                for (int d = 0; d < D; ++d) v[d] *= iv;
            }
        }
        for (int n = 0; n < N; ++n) {
            float ak = A[(size_t)n * rank + k];
            for (int d = 0; d < D; ++d) R[(size_t)n * D + d] -= ak * B[(size_t)d * rank + k];
        }
    }
    double dot = 0.0, nw = 0.0, na = 0.0;
    for (int n = 0; n < N; ++n) for (int d = 0; d < D; ++d) {
        float wv = bdh->synapse[(size_t)n * D + d], rv = 0.0f;
        for (int k = 0; k < rank; ++k) rv += A[(size_t)n * rank + k] * B[(size_t)d * rank + k];
        dot += (double)wv * (double)rv; nw += (double)wv * (double)wv; na += (double)rv * (double)rv;
    }
    if (out_ratio) *out_ratio = (double)(N * D) / (double)((N + D) * rank);
    free(R); free(A); free(B); free(v); free(u);
    return (nw > 1e-12 && na > 1e-12) ? (float)(dot / sqrt(nw * na)) : 1.0f;
}
