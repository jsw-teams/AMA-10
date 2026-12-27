#ifndef AMA10_HKV_H
#define AMA10_HKV_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * AMA-10 (2026.12.29) Pure-C11 Frontier Edge Modules:
 *   1. PS-HKV (PS-DC-Aware Hierarchical Importance-Aware KV Cache, inspired by HiKV arXiv:2607.22389):
 *      - Stage I  : Fixed-budget token eviction protecting attention sinks, recent sliding window,
 *                   and Top-K chunks ranked by combined (attention mass + PS-DC boundary score p_t).
 *      - Stage II : Channel-sliced asymmetric INT8 quantization with Top-25% high-salience channels
 *                   preserved in FP32, bounding edge KV RAM at 32K+ context with <1% attention error.
 *   2. BDH-CLEF Active-Inference Free-Energy Depth Controller (inspired by BDH-CQ arXiv:2608.09888
 *      + Active Inference Free Energy Principle):
 *      - Computes normalized latent surprise F_r = ||h_r - h_{r-1}||_2 / (||h_r||_2 + eps)
 *        to early-exit simple context at R=1 and deepen complex causal reasoning to R=2..4.
 */

typedef struct {
    int      n_kv_heads;
    int      head_dim;
    int      max_budget;    /* Maximum retained KV slots per GQA layer */
    int      n_sink;        /* Protected initial attention sink tokens (e.g. 4) */
    int      n_recent;      /* Protected recent sliding window tokens */
    int      count;         /* Current stored slots <= max_budget */
    int      total_seen;    /* Total tokens ingested */

    /* Stage I metadata */
    int     *orig_pos;      /* [max_budget] original sequence position */
    float   *importance;    /* [max_budget] EMA attention + PS-DC boundary importance */

    /* Stage II compressed KV storage: INT8 base + per-(slot,head) scale + top-25% FP32 outliers */
    int8_t  *k_q8;          /* [max_budget * n_kv_heads * head_dim] */
    int8_t  *v_q8;          /* [max_budget * n_kv_heads * head_dim] */
    float   *k_scale;       /* [max_budget * n_kv_heads] */
    float   *v_scale;       /* [max_budget * n_kv_heads] */
    int      n_fp32_ch;     /* Top high-salience channels preserved in FP32 (head_dim / 4) */
    uint8_t *k_hi_idx;      /* [max_budget * n_kv_heads * n_fp32_ch] */
    float   *k_hi_val;      /* [max_budget * n_kv_heads * n_fp32_ch] */
    uint8_t *v_hi_idx;      /* [max_budget * n_kv_heads * n_fp32_ch] */
    float   *v_hi_val;      /* [max_budget * n_kv_heads * n_fp32_ch] */
} AMA10PSHKVCache;

void   ama10_pshkv_init(AMA10PSHKVCache *c, int n_kv_heads, int head_dim,
                        int max_budget, int n_sink, int n_recent);
void   ama10_pshkv_free(AMA10PSHKVCache *c);
void   ama10_pshkv_reset(AMA10PSHKVCache *c);

/* Append one (K, V) token [n_kv_heads * head_dim] with PS-DC boundary score p_t in [0, 1].
   Automatically runs Stage-I importance eviction when full and Stage-II channel-sliced INT8 packing. */
void   ama10_pshkv_append(AMA10PSHKVCache *c, const float *k_vec, const float *v_vec,
                          int orig_pos, float psdc_boundary_prob);

/* Run exact causal GQA attention over the compressed PS-HKV cache and update Stage-I importance scores */
void   ama10_pshkv_attend(AMA10PSHKVCache *c, const float *q_vec, int n_heads,
                          float scale, float *out_vec);

/* Report memory footprint in bytes of the compressed PS-HKV cache */
size_t ama10_pshkv_memory_bytes(const AMA10PSHKVCache *c);

/* Active-Inference Free-Energy Latent Surprise F_r = ||h_curr - h_prev||_2 / (||h_curr||_2 + eps) */
float  ama10_active_inference_free_energy(const float *h_curr, const float *h_prev, int n);

/* Decide whether BDH-CLEF should continue iterative latent reasoning (1=deepen, 0=early exit) */
int    ama10_bdh_clef_should_continue(float free_energy, int cur_step, int min_steps,
                                      int max_steps, float fe_threshold);

#ifdef __cplusplus
}
#endif

#endif /* AMA10_HKV_H */
