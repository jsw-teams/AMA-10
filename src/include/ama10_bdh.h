/*
 * AMA-10 Pure C11 BDH (Baby Dragon Hatchling) Sparse Hebbian Synaptic Memory
 * & Usage-Data Positive-Gain Experience Consolidation Engine
 *
 * Implements biologically inspired sparse positive monosemantic neurons (~3% Top-K ReLU),
 * online O(1) Hebbian synaptic plasticity (sigma_t = decay * sigma_{t-1} + x_sparse (x) v),
 * synaptic surprise salience scoring, and strictly positive-gain usage-data RSI filtering.
 *
 * Creators: developer toewpq & collaborator Antigravity
 */
#ifndef AMA10_BDH_H
#define AMA10_BDH_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    int n_neurons;      /* Sparse neuron population (e.g., 1024) */
    int val_dim;        /* Synaptic value projection dimension (e.g., 64) */
    int top_k;          /* Sparse active firing budget (e.g., 32 -> 3.1% sparsity) */
    float decay;        /* Synaptic retention factor lambda in (0, 1) */
    float hebbian_lr;   /* Fast online Hebbian plasticity rate eta */
    float *synapse;     /* [n_neurons, val_dim] fast associative synaptic matrix sigma */
    float *enc_w;       /* [n_neurons, val_dim] sparse scale-free encoder projection */
    uint64_t total_updates;
    double mean_sparsity;
} ama10_bdh_memory_t;

typedef struct {
    char lang[8];
    char prompt[384];
    char reply[512];
    int verified_ok;         /* 1 if passed unit test / math / human positive feedback */
    int barge_in_or_retry;   /* 1 if user interrupted or corrected -> trigger Loop=2 self-fix */
    float synaptic_surprise; /* High BDH delta ||sigma^T x - v|| -> high learning value */
    float salience_score;    /* Combined selection priority for Positive-Gain RSI */
} ama10_usage_event_t;

int ama10_bdh_init(ama10_bdh_memory_t *bdh, int n_neurons, int val_dim, int top_k, float decay, float hebbian_lr);
void ama10_bdh_destroy(ama10_bdh_memory_t *bdh);

/* Encode a token sequence into a deterministic normalized semantic sketch [val_dim] */
void ama10_bdh_sketch_tokens(const uint16_t *ids, int n_ids, float *out_vec, int val_dim);

/* Online BDH Step: sparse Top-K ReLU neuron firing -> synaptic recall -> surprise -> Hebbian update.
 * Returns synaptic_surprise in [0, +inf) (0 = already consolidated, high = novel experience). */
float ama10_bdh_observe_and_recall(
    ama10_bdh_memory_t *bdh,
    const float *key_vec,
    const float *val_vec,
    float *out_recalled,
    int do_hebbian_write
);

/* Compositional BDH Synaptic Merge (Pathway BDH continual graph merging without forgetting) */
void ama10_bdh_merge_synapses(ama10_bdh_memory_t *dst, const ama10_bdh_memory_t *src, float beta);

/* Score & rank real-world usage events by BDH synaptic surprise * verified reward for Positive-Gain RSI */
int ama10_bdh_rank_usage_events(
    ama10_bdh_memory_t *bdh,
    ama10_usage_event_t *events,
    int n_events,
    int *out_selected_idx,
    int max_select
);

/* Self-test verifying sparse positive firing, O(1) associative recall, surprise drop, and merge */
int ama10_bdh_run_self_test(void);

#ifdef __cplusplus
}
#endif

#endif /* AMA10_BDH_H */
