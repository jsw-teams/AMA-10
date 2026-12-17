/*
 * AMA-10 Pure C11 BDH (Baby Dragon Hatchling) Sparse Hebbian Synaptic Memory
 * - Persistent zero-malloc workspace (PART 3.4)
 * - Mathematically exact Lazy Decay W_i(t) = W_i(t_i) * decay^(t - t_i) (PART 3.3)
 * - Hybrid Key K = Normalize(alpha*K_sem + beta*K_lex + gamma*K_epi) (PART 3.1)
 * - Hierarchical Memory M_short + M_episodic + M_semantic with epistemic promotion guard (PART 3.5)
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

typedef enum {
    AMA10_EVIDENCE_RAW               = 0, /* Direct observation / user statement */
    AMA10_EVIDENCE_TRANSIENT_EMOTION = 1, /* Temporary mood/emotion -> BLOCKED from M_semantic */
    AMA10_EVIDENCE_MODEL_INFER       = 2, /* Unverified model inference -> BLOCKED from M_semantic */
    AMA10_EVIDENCE_VERIFIED_FACT     = 3  /* Externally verified / corroborated fact -> eligible for M_semantic */
} ama10_evidence_type_t;

typedef struct {
    int n_neurons;            /* Sparse neuron population (e.g., 1024) */
    int val_dim;              /* Synaptic value projection dimension (e.g., 64) */
    int top_k;                /* Sparse active firing budget (e.g., 32 -> 3.1% sparsity) */
    float decay;              /* Synaptic retention factor lambda in (0, 1) */
    float hebbian_lr;         /* Fast online Hebbian plasticity rate eta */
    int use_lazy_decay;       /* 1 = mathematically exact O(K*D) lazy decay; 0 = eager O(N*D) baseline */
    float *synapse;           /* [n_neurons, val_dim] fast associative synaptic matrix sigma */
    float *enc_w;             /* [n_neurons, val_dim] sparse scale-free encoder projection */
    uint64_t *neuron_step;    /* [n_neurons] last materialized global write step for exact Lazy Decay */
    uint64_t step_clock;      /* Global write clock for Lazy Decay */
    /* Persistent Workspace (zero hot-path malloc/free!) */
    float *ws_act;            /* [n_neurons] */
    int   *ws_top_idx;        /* [top_k] */
    float *ws_top_val;        /* [top_k] */
    float *ws_rec;            /* [val_dim] */
    /* PART 3.1: NeDO-Inspired Adaptive Local Plasticity state (O(D) overhead, zero per-synapse NN!) */
    int    use_adaptive_plasticity;
    float *ws_prev_err;       /* [val_dim] previous error vector e_{t-1} */
    float  log_step_scale;    /* cross-step log scale log(s_t) */
    /* PART 3.3: 2-Level Coarse-to-Fine Cluster Routing Index (reduces O(N*D) full query path!) */
    int    use_coarse_index;
    int    n_clusters;        /* M coarse centroids */
    int    n_probe;           /* P clusters probed per query (P < M) */
    float *cluster_centroids; /* [n_clusters, val_dim] */
    int   *cluster_offsets;   /* [n_clusters + 1] CSR offsets */
    int   *cluster_members;   /* [n_neurons] neuron IDs grouped by cluster */
    float *ws_cluster_score;  /* [n_clusters] */
    int   *ws_probe_idx;      /* [n_clusters] */
    uint64_t total_updates;
    double mean_sparsity;
} ama10_bdh_memory_t;

typedef struct {
    ama10_bdh_memory_t m_short;    /* Fast working memory (high decay, high plasticity) */
    ama10_bdh_memory_t m_episodic; /* Medium-term event/episode memory */
    ama10_bdh_memory_t m_semantic; /* Slow long-term semantic memory (strict epistemic guard!) */
    uint64_t writes_short;
    uint64_t writes_episodic;
    uint64_t writes_semantic;
    uint64_t blocked_semantic;     /* Count of transient/unverified/low-conf writes blocked from M_semantic */
} ama10_bdh_hierarchy_t;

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
int ama10_bdh_copy_from(ama10_bdh_memory_t *dst, const ama10_bdh_memory_t *src);
/* PART 3.1: Toggle NeDO-inspired occupancy/alignment adaptive local plasticity */
void ama10_bdh_set_adaptive_plasticity(ama10_bdh_memory_t *bdh, int enable);
/* PART 3.3: Build 2-level spherical coarse-cluster index over enc_w for sub-linear O((M + N*P/M)*D) query */
int ama10_bdh_build_coarse_index(ama10_bdh_memory_t *bdh, int n_clusters, int n_probe);

/* Materialize all pending lazy decays so bdh->synapse matches eager state bit-for-bit */
void ama10_bdh_materialize_all(ama10_bdh_memory_t *bdh);

/* Encode a token sequence into a deterministic normalized lexical hash sketch [val_dim] */
void ama10_bdh_sketch_tokens(const uint16_t *ids, int n_ids, float *out_vec, int val_dim);

/* Encode episodic context (turn_idx, domain_id, event_id) into smooth sinusoidal episodic key [val_dim] */
void ama10_bdh_episodic_key(uint64_t turn_idx, uint32_t domain_id, uint32_t event_id, float *out_epi, int val_dim);

/* Build Hybrid Key K = Normalize(alpha*Norm(K_sem) + beta*Norm(K_lex) + gamma*Norm(K_epi)) (PART 3.1) */
void ama10_bdh_build_hybrid_key(
    const float *k_sem,
    const float *k_lex,
    const float *k_epi,
    float alpha,
    float beta,
    float gamma,
    int val_dim,
    float *out_key
);

/* Online BDH Step: sparse Top-K ReLU neuron firing -> lazy decay -> recall -> surprise -> Hebbian update.
 * Uses persistent workspace (0 heap allocations per call). */
float ama10_bdh_observe_and_recall(
    ama10_bdh_memory_t *bdh,
    const float *key_vec,
    const float *val_vec,
    float *out_recalled,
    int do_hebbian_write
);

/* Compositional BDH Synaptic Merge (materializes lazy decays first) */
void ama10_bdh_merge_synapses(ama10_bdh_memory_t *dst, ama10_bdh_memory_t *src, float beta);

/* Hierarchical Memory API (PART 3.5): M = M_short + M_episodic + M_semantic */
int ama10_bdh_hierarchy_init(ama10_bdh_hierarchy_t *h, int n_neurons, int val_dim, int top_k);
void ama10_bdh_hierarchy_destroy(ama10_bdh_hierarchy_t *h);

/* Hierarchical write with epistemic guard:
 * - Always writes to M_short
 * - Writes to M_episodic if confidence >= 0.40 and evidence != TRANSIENT_EMOTION (or raw event)
 * - Writes to M_semantic ONLY IF evidence == VERIFIED_FACT && confidence >= 0.80 && corroborations >= 2
 * Returns bitmask: bit0=short, bit1=episodic, bit2=semantic. */
int ama10_bdh_hierarchy_write(
    ama10_bdh_hierarchy_t *h,
    const float *key_vec,
    const float *val_vec,
    ama10_evidence_type_t evidence,
    float confidence,
    int corroborations,
    float *out_surprise
);

/* Hierarchical recall blending M_short, M_episodic, and M_semantic */
void ama10_bdh_hierarchy_recall(
    ama10_bdh_hierarchy_t *h,
    const float *key_vec,
    float w_short,
    float w_episodic,
    float w_semantic,
    float *out_recalled
);

/* Score & rank real-world usage events by BDH synaptic surprise * verified reward for Positive-Gain RSI */
int ama10_bdh_rank_usage_events(
    ama10_bdh_memory_t *bdh,
    ama10_usage_event_t *events,
    int n_events,
    int *out_selected_idx,
    int max_select
);

/* Mandate 4/5: Low-Rank Synaptic Compression W ~= A B^T (returns cosine similarity) */
float ama10_bdh_compress_lowrank(ama10_bdh_memory_t *bdh, int rank, double *out_ratio);

/* Self-test verifying sparse firing, lazy==eager equivalence, hybrid key, and epistemic hierarchy guard */
int ama10_bdh_run_self_test(void);

#ifdef __cplusplus
}
#endif

#endif /* AMA10_BDH_H */
