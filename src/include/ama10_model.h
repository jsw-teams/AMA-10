/*
 * AMA-10 Pure C11 1.29B / 1M-Token Native GPU Model, Training, & Positive-Gain RSI Header
 * Zero Python: runs directly on RTX 4050 via CUDA VMM + cuBLAS TF32 + NVRTC sm_89.
 */
#ifndef AMA10_MODEL_H
#define AMA10_MODEL_H

#include "ama10_cuda.h"
#include "ama10_gpu_kernels.h"
#include "ama10_runtime.h"
#include "ama10_vmm.h"

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    int vocab_size;          /* 8192 (v1) or 32768 (v2) */
    int hidden_size;         /* 1024 (v1) or 768 (v2) */
    int num_layers;          /* 18 (v1) or 16 (v2) */
    int num_heads;           /* 16 (v1) or 12 (v2) */
    int num_kv_heads;        /* 4 */
    int head_dim;            /* 64 */
    int ffn_dim;             /* 2048 (dense) or 1024 (per-expert SwiGLU FFN in Sparse Top-2 MoE) */
    int num_experts;         /* 1 (dense) or 4 (True Sparse Top-2 MoE, Mixtral/Llama GGUF exact!) */
    int top_k_experts;       /* 1 (dense) or 2 (active experts per token -> 2x1024 = 2048 active!) */
    int think_loops;         /* 1 (standard 16L GGUF exact) or 2+ (Adaptive Looped Latent Depth: 24L!) */
    int irope_global_every;  /* 0: standard Llama/Mixtral/GGUF RoPE on all layers */
    int local_window;        /* 128 (v1) or 0 (v2: full causal attention) */
    int max_seq_len;         /* 224 (v1) or 1024 (v2) */
    int native_context_len;  /* 1,048,576 (1M tokens via VMM Q8 KV) */
    int batch_size;          /* 4 (v1) or 1 (v2 @ T=1024) */
    int tie_word_embeddings; /* 0 (v1) or 1 (v2: exact Llama-3.2/Qwen2.5 tied embeddings) */
    int use_ternary_residual;/* 1 (v1) or 0 (v2: clean LlamaForCausalLM/GGUF exact mode) */
    int use_fp16_tc;         /* 0 (v1 TF32) or 1 (v2 sm_89 FP16 Tensor Core cublasGemmEx) */
    int ce_chunk_size;       /* 0 (full) or 256 (Apple Cut Cross-Entropy chunking) */
    uint64_t packed_2bit_params;  /* 943,718,400 (236 MB GPU VMM) */
    uint64_t ple_host_params;     /* 251,658,240 (INT8 host RAM, 0 MB GPU) */
} ama10_config_t;

typedef struct {
    /* Layer trainable weight pointers inside vmm_weights */
    CUdeviceptr ln1_w, ln2_w;
    CUdeviceptr wq, wk, wv, wo;
    CUdeviceptr w_router; /* [E, D] MoE token router (0 if dense) */
    CUdeviceptr w_gate, w_up, w_down; /* Stacked [E, F, D], [E, F, D], [E, D, F] */
    CUdeviceptr ternary_scale;
    /* Layer 2-bit packed ternary weights inside vmm_packed_2bit */
    CUdeviceptr qw_2bit;
    /* Layer gradient pointers inside vmm_grads */
    CUdeviceptr d_ln1_w, d_ln2_w;
    CUdeviceptr d_wq, d_wk, d_wv, d_wo;
    CUdeviceptr d_w_router;
    CUdeviceptr d_w_gate, d_w_up, d_w_down;
    /* Layer saved activations inside vmm_acts (for exact backward) */
    CUdeviceptr x_in, x_norm1, rstd1;
    CUdeviceptr q, k, v, attn_out, lse, attn_proj;
    CUdeviceptr h_mid, x_norm2, rstd2;
    CUdeviceptr router_probs; /* [BT, E] */
    CUdeviceptr moe_gates;    /* [E, BT] sparse Top-K renormalized gates (0 for unselected experts) */
    CUdeviceptr moe_top_idx;  /* int32 [BT, K] selected expert indices */
    CUdeviceptr moe_e_idx;    /* int32 [E, BT] sorted active token indices per expert */
    CUdeviceptr moe_e_cnt;    /* int32 [E] active token count per expert */
    int h_moe_cnt[8];         /* Cached host-side active token counts for zero-sync backward */
    CUdeviceptr ffn_g, ffn_u, ffn_act, ffn_out;
} ama10_layer_t;

typedef struct {
    ama10_config_t cfg;
    ama10_cuda_ctx_t cu;
    ama10_gpu_kernels_t kern;

    /* Pure C11 CUDA VMM Arenas (Zero PyTorch Caching Bloat!) */
    ama10_vmm_arena_t vmm_packed_2bit;   /* 236 MB physical 2-bit ternary bank */
    ama10_vmm_arena_t vmm_weights;       /* Trainable FP32 master weights */
    ama10_vmm_arena_t vmm_weights_bf16;  /* Persistent BF16 Tensor Core weight mirror (eliminates 96% f32->bf16 overhead!) */
    ama10_vmm_arena_t vmm_grads;         /* FP32 grads (physically shrunk to 0 MB during eval!) */
    ama10_vmm_arena_t vmm_opt_8bit;      /* GPU Blockwise 8-bit AdamW states */
    ama10_vmm_arena_t vmm_acts;          /* Static pre-planned activation arena */

    /* Host-RAM INT8 PLE table (0 MB GPU VRAM, gathered via C11 ama10_ple_int8_gather) */
    int8_t *ple_table_int8;
    float ple_scale;

    /* Global weights & grads */
    CUdeviceptr w_embed, w_final_ln, w_lm_head;
    CUdeviceptr d_w_embed, d_w_final_ln, d_w_lm_head;
    size_t total_trainable_elems;
    uint64_t total_logical_params;

    /* 8-bit Blockwise AdamW buffers covering all trainable_elems */
    CUdeviceptr opt_q_m;   /* int8  [total_trainable_elems] */
    CUdeviceptr opt_s_m;   /* float [ceil(total_trainable_elems / 256)] */
    CUdeviceptr opt_q_v;   /* uint8 [total_trainable_elems] */
    CUdeviceptr opt_s_v;   /* float [ceil(total_trainable_elems / 256)] */
    int opt_step;

    /* Shared scratch & batch buffers in vmm_acts */
    CUdeviceptr d_ids, d_targets, d_mask;
    CUdeviceptr h_final, h_final_norm, rstd_final;
    CUdeviceptr logits, d_logits;
    CUdeviceptr d_x, d_x_tmp, d_q, d_k, d_v, d_attn, d_attn_D, d_ffn_g, d_ffn_u, d_ffn_act;
    /* Shared MoE scratch & Loop latent buffer in vmm_acts (saves 384 MB per-layer FFN VRAM!) */
    CUdeviceptr moe_x, d_moe_x, moe_g, moe_u, moe_act, moe_out, d_moe_out;
    CUdeviceptr router_logits, d_router_logits, d_moe_gates, moe_load_f;
    CUdeviceptr loop_buf, loop_x4_save;
    CUdeviceptr fp16_a, fp16_b; /* Shared BF16 Tensor Core staging buffers in vmm_acts */
    CUdeviceptr d_loss_sum, d_valid_cnt, d_grad_sq;

    ama10_layer_t *layers;
    int training_buffers_active;
    float unlikelihood_alpha; /* Bigram Unlikelihood weight (Welleck et al., ICLR 2020); 0.0f during pretrain/eval */
    float last_loop_delta_l2; /* Measured normalized rel_dH = ||h_new - h_prev||_2 / ||h_prev||_2 for Loop>1 */
    float loop_stop_thresh;   /* Adaptive Stopping threshold on rel_dH (0.0f = disabled; e.g. 0.45f = Stop_k) */
    int last_loop_steps;      /* Actual loop count executed on last forward pass (1..think_loops) */
    int disable_kv_cache;     /* 0 = O(T) incremental KV-cache enabled (default); 1 = O(T^2) full-prefix reference */
} ama10_model_t;

typedef struct {
    uint64_t p_core;             /* True core transformer weights (embed + norms + attn + router + experts) */
    uint64_t p_core_active;      /* Active core weights per token forward at top_k/E (Loop=1) */
    uint64_t p_optional;         /* Optional on-demand modality encoders (e.g., vision) */
    uint64_t p_adapter;          /* Optional adapters / BDH synaptic state */
    uint64_t p_total;            /* p_core + p_optional + p_adapter */
    uint64_t p_active;           /* p_core_active + active optional + active adapter */
    uint64_t p_trainable;        /* Trainable core parameters */
    uint64_t p_unused_legacy;    /* Legacy 2-bit/PLE params (0 when disabled) */
    int active_experts;          /* top_k_experts */
    int total_experts;           /* num_experts */
    int effective_layers;        /* num_layers + 8 * (think_loops - 1) */
    int layer_evals_per_fwd;     /* num_layers + 12 * (think_loops - 1) */
    float loop_compute_mult;     /* layer_evals_per_fwd / num_layers */
} ama10_param_stats_t;

void ama10_model_compute_param_stats(
    const ama10_model_t *m,
    uint64_t p_optional,
    uint64_t p_adapter,
    int optional_active,
    int adapter_active,
    ama10_param_stats_t *out
);

void ama10_config_default_1_3b(ama10_config_t *cfg);
int ama10_model_init(ama10_model_t *m, const ama10_config_t *cfg, int device_id);
void ama10_model_destroy(ama10_model_t *m);

/* Load/Save native C11 binary checkpoint */
int ama10_model_save(ama10_model_t *m, const char *path);
int ama10_model_load(ama10_model_t *m, const char *path);

/* Physically shrink/re-commit gradient+optimizer VMM arenas between train & eval! */
int ama10_model_enter_eval_vmm(ama10_model_t *m);
int ama10_model_enter_train_vmm(ama10_model_t *m);

/* Zero-extra-VRAM Gradient Accumulation API + Single-Step wrapper */
void ama10_model_zero_grads(ama10_model_t *m);
float ama10_model_accum_step(
    ama10_model_t *m,
    const uint16_t *h_ids,
    const uint8_t *h_mask,
    int B,
    int T
);
void ama10_model_opt_step(ama10_model_t *m, float lr, float grad_scale);

/* Run 1 forward + backward + GPU Blockwise 8-Bit AdamW step; returns mean token CE loss */
float ama10_model_train_step(
    ama10_model_t *m,
    const uint16_t *h_ids,
    const uint8_t *h_mask,
    int B,
    int T,
    float lr
);

/* Compute exact mean CE loss & perplexity on a token dataset (no_grad) */
float ama10_model_eval_ppl(ama10_model_t *m, const ama10_token_dataset_t *ds, int max_samples);

/* Extract L2-normalized mean-pooled final-layer contextual hidden state (h_final_norm[D]) for BDH semantic keys */
int ama10_model_extract_hidden(ama10_model_t *m, const uint16_t *ids, int T, float *out_pooled_d);

/* Autoregressive generation (greedy, temperature, or nucleus top-p; ZERO repetition_penalty) in pure C11 */
int ama10_model_generate(
    ama10_model_t *m,
    const uint16_t *prompt_ids,
    int prompt_len,
    uint16_t *out_new_ids,
    int max_new_tokens,
    uint16_t eos_id,
    uint16_t turn_end_id,
    float temperature,
    uint64_t *rng_state
);

int ama10_model_generate_top_p(
    ama10_model_t *m,
    const uint16_t *prompt_ids,
    int prompt_len,
    uint16_t *out_new_ids,
    int max_new_tokens,
    uint16_t eos_id,
    uint16_t turn_end_id,
    float temperature,
    float top_p,
    uint64_t *rng_state
);

/* Live 1,048,576 (1M)-Token Q8 KV-Cache Needle Retrieval on Pure C11 CUDA VMM Pages */
int ama10_run_1m_context_vmm_check(
    ama10_model_t *m,
    int needle_pos,
    int *out_found_pos,
    double *out_scan_ms,
    double *out_vmm_mb,
    double *out_hw_used_mb
);

/* Snapshot/Restore/EMA-Lerp trainable weights on GPU/Host for Positive-Gain RSI Trust-Region Search */
int ama10_model_snapshot_weights(ama10_model_t *m, float *host_buf);
int ama10_model_restore_weights(ama10_model_t *m, const float *host_buf);
int ama10_model_lerp_weights(ama10_model_t *m, const float *anchor_host, const float *cand_host, float alpha);

#ifdef __cplusplus
}
#endif

#endif /* AMA10_MODEL_H */
