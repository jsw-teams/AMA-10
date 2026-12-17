/*
 * AMA-10 Pure C11 LA-AHE (Label-Aware Adaptive Hierarchical Encoding) Engine
 *  - H-Net Cosine Boundary Routing (W_q, W_k, p_0=1.0, b_t = 1[p_t>=0.5]) + Exact L_ratio
 *  - EwokOS-Inspired Compact Variable-Length Batch Packing (CSR cu_seqlens + U_batch)
 *  - Exact Differentiable Causal EMA Dechunking (Forward, Reverse-Mode BPTT, & Streaming Step)
 *  - Low-Rank Sherman-Morrison ByteFlow Coding-Rate Increment (O(d_r^2)/byte, zero full inversion)
 *  - Exact Multi-Label Bernoulli Jensen-Shannon Divergence D_JS(p_t^z, p_{t-1}^z)
 *
 * Creators: developer toewpq & collaborator Antigravity
 */
#ifndef AMA10_LAAHE_H
#define AMA10_LAAHE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define AMA10_LAAHE_BF_RANK 16

typedef struct {
    int d_model;
    float target_ratio;     /* Target compression ratio N > 1 (e.g. 4.0) */
    float *wq;              /* [d_model, d_model] identity-initialized */
    float *wk;              /* [d_model, d_model] identity-initialized */
} ama10_laahe_router_t;

typedef struct {
    int batch_size;
    int total_chunks;       /* Compact sum_i M_i (ZERO padding in CSR packed stream!) */
    int max_chunks;         /* max_i M_i */
    float u_batch;          /* Dense padded utilization sum(M_i) / (B * max M_i) */
    int *cu_seqlens;        /* [batch_size + 1] CSR offsets into packed Z */
    int *chunk_src_pos;     /* [total_chunks] original position t in [0, L) */
    int *plug_back_idx;     /* [batch_size * L] maps each byte (b,t) -> local chunk j in [0, M_b) */
} ama10_laahe_pack_t;

typedef struct {
    int d_model;
    int has_seen_tokens;
    float *last_h;          /* [d_model] previous hidden state h_{t-1} */
    float *last_ybar;       /* [d_model] EMA dechunk state y_bar_{j-1} */
} ama10_laahe_stream_state_t;

typedef struct {
    int rank;               /* <= AMA10_LAAHE_BF_RANK */
    float gamma;
    float decay;
    float a_inv[AMA10_LAAHE_BF_RANK * AMA10_LAAHE_BF_RANK]; /* Sliding damped covariance inverse */
} ama10_byteflow_state_t;

int  ama10_laahe_router_init(ama10_laahe_router_t *r, int d_model, float target_ratio);
void ama10_laahe_router_destroy(ama10_laahe_router_t *r);

/* Causal H-Net boundary routing over H[B, L, D]: writes p_b[B, L], b_mask[B, L], returns L_ratio */
float ama10_laahe_route_fwd(
    const ama10_laahe_router_t *r,
    const float *h_in,      /* [B, L, D] */
    int B, int L,
    float *out_p_b,         /* [B, L] */
    uint8_t *out_b_mask     /* [B, L] */
);

/* EwokOS-inspired compact CSR variable-length packing: extracts Z_packed[total_chunks, D] & p_packed[total_chunks] */
int ama10_laahe_pack_csr(
    const float *h_in,      /* [B, L, D] */
    const float *p_b,       /* [B, L] */
    const uint8_t *b_mask,  /* [B, L] */
    int B, int L, int D,
    ama10_laahe_pack_t *pack_out,
    float *z_packed_out,    /* caller buf >= B*L*D */
    float *p_packed_out     /* caller buf >= B*L */
);
void ama10_laahe_pack_free(ama10_laahe_pack_t *pack);

/* Exact H-Net Causal EMA Dechunking Forward: Y_packed[total_chunks, D] -> out_y[B, L, D]
 * Also stores Y_ema[total_chunks, D] if non-NULL for exact reverse-mode BPTT! */
void ama10_laahe_dechunk_ema_fwd(
    const float *y_packed,  /* [total_chunks, D] */
    const float *p_packed,  /* [total_chunks] */
    const ama10_laahe_pack_t *pack,
    int L, int D,
    float *y_ema_cache,     /* optional [total_chunks, D] */
    float *out_y            /* [B, L, D] */
);

/* Exact Reverse-Mode BPTT through Causal EMA Dechunking (Section 5.2 & 8):
 * Accumulates exact dL/dY_packed[total_chunks, D] and dL/dp_packed[total_chunks] from d_out_y[B, L, D]! */
void ama10_laahe_dechunk_ema_bwd(
    const float *y_packed,
    const float *p_packed,
    const float *y_ema_cache,
    const ama10_laahe_pack_t *pack,
    const float *d_out_y,   /* [B, L, D] */
    int L, int D,
    float *d_y_packed,      /* [total_chunks, D] */
    float *d_p_packed       /* [total_chunks] */
);

/* Streaming byte-by-byte router + EMA dechunk step (Section 13.4) */
int  ama10_laahe_stream_init(ama10_laahe_stream_state_t *st, int d_model);
void ama10_laahe_stream_free(ama10_laahe_stream_state_t *st);
int  ama10_laahe_stream_route_step(const ama10_laahe_router_t *r, ama10_laahe_stream_state_t *st, const float *h_t, float *out_p_t);
void ama10_laahe_stream_dechunk_step(ama10_laahe_stream_state_t *st, int is_boundary, float p_t, const float *y_chunk_opt, float *out_y_t);

/* Section 5.4: Low-Rank Incremental ByteFlow Coding-Rate Increment via Sherman-Morrison (O(rank^2)/byte!) */
void  ama10_byteflow_init(ama10_byteflow_state_t *st, int rank, float gamma, float decay);
float ama10_byteflow_step(ama10_byteflow_state_t *st, const float *u_lowrank);

/* Section 7: Exact per-attribute Multi-Label Bernoulli Jensen-Shannon Divergence D_JS(p, q) */
float ama10_laahe_bernoulli_js(const float *p, const float *q, int n_labels);

/* Pure C11 Self-Test: Prefix Invariance, Full==Streaming Parity, Exact Dechunk BPTT FD (E_g < 1e-5), ByteFlow, JS! */
int ama10_laahe_run_self_test(void);

#ifdef __cplusplus
}
#endif

#endif /* AMA10_LAAHE_H */
