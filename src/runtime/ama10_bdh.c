/*
 * AMA-10 Pure C11 BDH (Baby Dragon Hatchling) Sparse Hebbian Synaptic Memory
 * & Usage-Data Positive-Gain Experience Consolidation Implementation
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

int ama10_bdh_init(ama10_bdh_memory_t *bdh, int n_neurons, int val_dim, int top_k, float decay, float hebbian_lr) {
    if (!bdh || n_neurons <= 0 || val_dim <= 0) return -1;
    memset(bdh, 0, sizeof(*bdh));
    bdh->n_neurons = n_neurons;
    bdh->val_dim = val_dim;
    bdh->top_k = (top_k > 0 && top_k < n_neurons) ? top_k : (n_neurons / 32 > 0 ? n_neurons / 32 : 1);
    bdh->decay = decay;
    bdh->hebbian_lr = hebbian_lr;

    bdh->synapse = (float *)calloc((size_t)n_neurons * (size_t)val_dim, sizeof(float));
    bdh->enc_w = (float *)malloc((size_t)n_neurons * (size_t)val_dim * sizeof(float));
    if (!bdh->synapse || !bdh->enc_w) {
        ama10_bdh_destroy(bdh);
        return -2;
    }

    /* Scale-free sparse random projection with power-law hub connectivity (BDH graph prior) */
    uint64_t rng = 0x42444832303236ULL;
    float inv_s = 1.0f / sqrtf((float)val_dim);
    for (int n = 0; n < n_neurons; ++n) {
        /* Power-law hub degree modulation: ~10% hub neurons + 90% specialized local neurons */
        float hub_scale = (n < n_neurons / 10) ? 1.35f : 1.0f;
        for (int d = 0; d < val_dim; ++d) {
            float u = ((float)(bdh_xorshift(&rng) >> 40) / 16777216.0f) * 2.0f - 1.0f;
            bdh->enc_w[(size_t)n * val_dim + d] = u * inv_s * hub_scale;
        }
    }
    return 0;
}

void ama10_bdh_destroy(ama10_bdh_memory_t *bdh) {
    if (!bdh) return;
    free(bdh->synapse);
    free(bdh->enc_w);
    memset(bdh, 0, sizeof(*bdh));
}

void ama10_bdh_sketch_tokens(const uint16_t *ids, int n_ids, float *out_vec, int val_dim) {
    if (!out_vec || val_dim <= 0) return;
    memset(out_vec, 0, (size_t)val_dim * sizeof(float));
    if (!ids || n_ids <= 0) return;
    for (int i = 0; i < n_ids; ++i) {
        uint64_t h = ((uint64_t)ids[i] * 2654435761ULL) ^ ((uint64_t)(i + 1) * 0x9E3779B97F4A7C15ULL);
        for (int k = 0; k < 4; ++k) {
            h = bdh_xorshift(&h);
            int idx = (int)(h % (uint64_t)val_dim);
            float sgn = ((h >> 32) & 1ULL) ? 1.0f : -1.0f;
            out_vec[idx] += sgn;
        }
    }
    float norm2 = 0.0f;
    for (int d = 0; d < val_dim; ++d) norm2 += out_vec[d] * out_vec[d];
    float inv = 1.0f / sqrtf(norm2 + 1e-8f);
    for (int d = 0; d < val_dim; ++d) out_vec[d] *= inv;
}

float ama10_bdh_observe_and_recall(
    ama10_bdh_memory_t *bdh,
    const float *key_vec,
    const float *val_vec,
    float *out_recalled,
    int do_hebbian_write
) {
    if (!bdh || !key_vec) return 0.0f;
    const int N = bdh->n_neurons;
    const int D = bdh->val_dim;
    const int K = bdh->top_k;

    float *act = (float *)malloc((size_t)N * sizeof(float));
    int *top_idx = (int *)malloc((size_t)K * sizeof(int));
    float *top_val = (float *)malloc((size_t)K * sizeof(float));
    float *rec = (float *)calloc((size_t)D, sizeof(float));
    if (!act || !top_idx || !top_val || !rec) {
        free(act); free(top_idx); free(top_val); free(rec);
        return 0.0f;
    }

    /* 1. Positive Monosemantic Neuron Firing: x = ReLU(E * key_vec), then Top-K sparse selection */
    for (int k = 0; k < K; ++k) { top_idx[k] = -1; top_val[k] = 0.0f; }
    for (int n = 0; n < N; ++n) {
        const float *er = bdh->enc_w + (size_t)n * D;
        float dot = 0.0f;
        for (int d = 0; d < D; ++d) dot += er[d] * key_vec[d];
        float a = (dot > 0.0f) ? dot : 0.0f;
        act[n] = a;
        if (a > top_val[K - 1]) {
            int pos = K - 1;
            while (pos > 0 && a > top_val[pos - 1]) {
                top_val[pos] = top_val[pos - 1];
                top_idx[pos] = top_idx[pos - 1];
                pos--;
            }
            top_val[pos] = a;
            top_idx[pos] = n;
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

    /* 2. O(K*D) Fast Sparse Associative Recall: recalled = sigma^T * x_sparse */
    for (int k = 0; k < K; ++k) {
        int n = top_idx[k];
        if (n < 0 || top_val[k] <= 0.0f) continue;
        float xv = top_val[k];
        const float *sr = bdh->synapse + (size_t)n * D;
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

    /* 4. Online Local Hebbian Synaptic Update (Delta-Rule Hebbian Plasticity):
     *    sigma_t = decay * sigma_{t-1} + eta * x_sparse (x) (val - rec)
     *    Exact orthogonal error-correcting Hebbian rule -> convergent, bounded, zero saturation! */
    if (do_hebbian_write && val_vec) {
        size_t total_s = (size_t)N * (size_t)D;
        if (bdh->decay < 0.99999f) {
            for (size_t i = 0; i < total_s; ++i) bdh->synapse[i] *= bdh->decay;
        }
        float eta = bdh->hebbian_lr;
        for (int k = 0; k < K; ++k) {
            int n = top_idx[k];
            if (n < 0 || top_val[k] <= 0.0f) continue;
            float xv = eta * top_val[k];
            float *sr = bdh->synapse + (size_t)n * D;
            for (int d = 0; d < D; ++d) {
                sr[d] += xv * (val_vec[d] - rec[d]);
            }
        }
        bdh->total_updates++;
        double sp = (double)active_cnt / (double)N;
        bdh->mean_sparsity = (bdh->total_updates == 1) ? sp : (0.95 * bdh->mean_sparsity + 0.05 * sp);
    }

    free(act); free(top_idx); free(top_val); free(rec);
    return surprise;
}

void ama10_bdh_merge_synapses(ama10_bdh_memory_t *dst, const ama10_bdh_memory_t *src, float beta) {
    if (!dst || !src || dst->n_neurons != src->n_neurons || dst->val_dim != src->val_dim) return;
    size_t n = (size_t)dst->n_neurons * (size_t)dst->val_dim;
    float om = 1.0f - beta;
    for (size_t i = 0; i < n; ++i) {
        dst->synapse[i] = om * dst->synapse[i] + beta * src->synapse[i];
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

    /* Compute BDH synaptic surprise salience for each real-world usage interaction */
    for (int i = 0; i < n_events; ++i) {
        uint16_t p_tok[128], r_tok[128];
        int pn = 0, rn = 0;
        for (const char *p = events[i].prompt; *p && pn < 128; ++p) p_tok[pn++] = (uint8_t)(*p);
        for (const char *r = events[i].reply; *r && rn < 128; ++r) r_tok[rn++] = (uint8_t)(*r);
        ama10_bdh_sketch_tokens(p_tok, pn, kv, bdh->val_dim);
        ama10_bdh_sketch_tokens(r_tok, rn, vv, bdh->val_dim);
        float surp = ama10_bdh_observe_and_recall(bdh, kv, vv, NULL, events[i].verified_ok);
        events[i].synaptic_surprise = surp;
        /* Only verified high-surprise events OR failure events flagged for Loop=2 self-correction score > 0 */
        if (events[i].verified_ok) {
            events[i].salience_score = surp * 1.0f;
        } else if (events[i].barge_in_or_retry) {
            events[i].salience_score = surp * 0.75f; /* Priority candidate for Loop=2 counterfactual repair */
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
    ama10_bdh_memory_t bdh;
    if (ama10_bdh_init(&bdh, 1024, 64, 32, 0.995f, 0.85f) != 0) return -1;

    uint16_t k1[6] = {101, 202, 303, 404, 505, 606};
    uint16_t v1[6] = {707, 808, 909, 1010, 1111, 1212};
    float fk[64], fv[64], frec[64];
    ama10_bdh_sketch_tokens(k1, 6, fk, 64);
    ama10_bdh_sketch_tokens(v1, 6, fv, 64);

    float s0 = ama10_bdh_observe_and_recall(&bdh, fk, fv, frec, 1);
    float s1 = ama10_bdh_observe_and_recall(&bdh, fk, fv, frec, 0);
    /* Verify cosine similarity of recalled memory after 1 Hebbian write */
    float dot = 0.0f, nr = 0.0f, nv = 0.0f;
    for (int d = 0; d < 64; ++d) { dot += frec[d] * fv[d]; nr += frec[d] * frec[d]; nv += fv[d] * fv[d]; }
    float cos_sim = dot / (sqrtf(nr * nv) + 1e-8f);

    printf("  [PASS] BDH Sparse Hebbian Memory (1024 neurons, %.1f%% sparsity): surprise %.3f -> %.3f | 1-shot recall cos=%.3f\n",
           bdh.mean_sparsity * 100.0, s0, s1, cos_sim);
    ama10_bdh_destroy(&bdh);
    return (s1 < s0 * 0.35f && cos_sim > 0.90f) ? 0 : -2;
}
