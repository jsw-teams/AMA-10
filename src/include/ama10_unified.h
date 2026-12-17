/*
 * AMA-10 Unified 1.034B MoE + Complete LA-AHE + BDH + CSM + NeDO + Cognitive Policy Engine
 * - 100% Pure C11 + SINGLE OpenCL Compute Backend (ZERO CUDA, ZERO NVRTC, ZERO cuBLAS, ZERO Python!)
 * - ONE single production model path (NO split BPE/LA-AHE models, NO --infer-only, NO manual modality flags!)
 * - Autonomous cognitive policy a_t ~ pi_phi(a | h_t, S_t, M_t, z_t, rho_t) manages modality invocation,
 *   quantization (BF16/INT8/INT4), recursive depth K (trainable V_psi / V_k*), BDH plasticity & train/infer buffers
 * - Includes Knowledge & Weight Migration theta_new = T_phi(theta_old, A_old, A_new) (Mandate 6)
 */
#ifndef AMA10_UNIFIED_H
#define AMA10_UNIFIED_H

#include "ama10_bdh.h"
#include "ama10_jepa_core.h"
#include "ama10_jepa_v224_checkpoint.h"
#include "ama10_ocl_kernels.h"
#include "ama10_opencl.h"
#include "ama10_ocl_upload.h"
#include "ama10_runtime.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define AMA10_MAX_LAYERS 32
#define AMA10_MAX_EXPERTS 16
#define AMA10_MAX_LOOPS 4
#define AMA10_BDH_HEADS 12
#define AMA10_BDH_DIM 64
#define AMA10_BDH_TOTAL (AMA10_BDH_HEADS * AMA10_BDH_DIM)
#define AMA10_MORPH_MAX 8
#define AMA10_LAYER_IS_GQA(l) (((l) % 4) == 3)

/* Exact 92-byte (23x4B) AMU1 binary-compatible configuration struct */
typedef struct {
    int byte_vocab_size;    /* 320: raw bytes 0..255, trained EOS 256, controls 257..318, PAD 319 */
    int hidden_size;        /* Production AMA-10 v4: 768 feature dimensions */
    int num_layers;         /* 16 */
    int num_heads;          /* 12 */
    int num_kv_heads;       /* 4; GQA repeat ratio is 3 */
    int head_dim;           /* 64 */
    int ffn_dim;            /* 1536 per expert (1.029B total / 198.77M active) */
    int num_experts;        /* 13 */
    int top_k_experts;      /* 2 */
    int max_byte_len;       /* e.g. 256 or 512 raw UTF-8 bytes */
    int max_core_len;       /* compressed chunk core length <= max_byte_len */
    int batch_size;         /* B (supports B=1..8 for high arithmetic-intensity Tensor Core saturation!) */
    float target_ratio;     /* LA-AHE target compression ratio R (default 4.0) */
    float lambda_ratio;     /* lambda_r */
    float lambda_label;     /* lambda_z */
    float lambda_inv;       /* lambda_i */
    float lambda_val;       /* lambda_v */
    float lambda_mem;       /* lambda_m */
    float lambda_comp;      /* lambda_c */
    float label_dropout;    /* default 0.50 */
    int use_joint_a12;      /* 1 = complete H-Net + SemJS + ByteFlow precision dR_t + BLT H_t */
    int use_muon_opt;       /* 1 = Muon NS-5 on 2D matrices + 8-bit AdamW on emb/norm/router */
    int use_nedo_ctrl;      /* 1 = NeDO h_{k+1}=h_k+exp(l_k)*d_k */
} ama10_unified_cfg_t;

typedef struct {
    double dev_mem_mb;
    double dev_used_mb;
    double free_ram_mb;
    double mem_budget_mb;
    double latency_budget_ms;
    double energy_budget_j;
    double compute_budget_gflops;
    int    is_unified_mem;
    int    compute_units;
} ama10_resource_state_t;

#define AMA10_MOD_TEXT   (1u << 0)
#define AMA10_MOD_VISION (1u << 1)
#define AMA10_MOD_AUDIO  (1u << 2)
#define AMA10_MOD_VIDEO  (1u << 3)

typedef struct {
    uint32_t modality_mask;
    int      quant_bits;
    int      think_loops;
    int      enable_bdh_write;
    int      enable_local_learn;
    float    policy_score_J;
} ama10_cognitive_action_t;

typedef struct {
    double m_weights_mb;
    double m_kv_mb;
    double m_scratch_mb;
    double m_bdh_mb;
    double m_csm_mb;
    double m_adaptive_mb;
    double m_runtime_mb;
    double m_grads_mb;
    double m_opt_host_mb;
    double m_total_dev_mb;
    double host_ram_mb;
} ama10_memory_audit_t;

typedef struct {
    int is_gqa; /* 1 = Global QK-Norm GQA Anchor (L3,7,11,15); 0 = Pure 16-Head Sparse BDH-GPU Synaptic Layer (12 layers!) */
    ama10_cl_mem_t ln1_w, ln2_w, w_router;
    ama10_cl_mem_t q_norm_w, k_norm_w;
    ama10_cl_mem_t wq, wk, wv, wo;
    ama10_cl_mem_t w_gate, w_up, w_down;
    /* New common JEPA mixer: BF16 forward caches plus FP32 online masters.
       Layouts are Wx[768,D] and Wo[D,828]. Legacy tensors below remain
       read-only migration inputs and are not used by the production path. */
    ama10_cl_mem_t jepa_wx, jepa_wo, jepa_wx_master, jepa_wo_master;
    ama10_cl_mem_t d_jepa_wx, d_jepa_wo;
    ama10_cl_mem_t dg_jepa_wx, sg_jepa_wx, dg_jepa_wo, sg_jepa_wo;
    ama10_cl_mem_t d_jepa_gate_fast, d_jepa_gate_slow, d_jepa_threshold;
    ama10_cl_mem_t m_jepa_gate_fast, v_jepa_gate_fast;
    ama10_cl_mem_t m_jepa_gate_slow, v_jepa_gate_slow;
    ama10_cl_mem_t m_jepa_threshold, v_jepa_threshold;
    size_t opt_off_jepa_wx, opt_off_jepa_wo;
    /* Full-Potential 16-Head Scale-Invariant Learned-Threshold Sparse Positive Hebbian BDH-GPU Block */
    ama10_cl_mem_t w_bdh_x, w_bdh_v, w_bdh_g, w_bdh_o, a_bdh_lam, b_bdh_thr;
    ama10_cl_mem_t da_bdh_lam, m_bdh_lam, v_bdh_lam, db_bdh_thr, m_bdh_thr, v_bdh_thr;
    ama10_cl_mem_t dg_bdh_x, dg_bdh_v, dg_bdh_g, dg_bdh_o;
    ama10_cl_mem_t sg_bdh_x, sg_bdh_v, sg_bdh_g, sg_bdh_o;
    ama10_cl_mem_t bdh_xraw, bdh_xhat, bdh_invn, bdh_v, bdh_g, bdh_yrec, bdh_yout, bdh_znorm, bdh_S_mem, bdh_Z_mem;
    size_t opt_off_bdh_x, opt_off_bdh_v, opt_off_bdh_g, opt_off_bdh_o;
    ama10_cl_mem_t qw_q, qw_k, qw_v, qw_o, qw_gate, qw_up, qw_down;
    ama10_cl_mem_t sw_q, sw_k, sw_v, sw_o, sw_gate, sw_up, sw_down;
    ama10_cl_mem_t qw_bdh_x, qw_bdh_v, qw_bdh_g, qw_bdh_o;
    ama10_cl_mem_t sw_bdh_x, sw_bdh_v, sw_bdh_g, sw_bdh_o;
    int lowrank_rank;
    float *lr_shared_gate;
    ama10_cl_mem_t d_ln1, d_ln2, d_w_router, d_q_norm, d_k_norm;
    ama10_cl_mem_t m_ln1, v_ln1, m_ln2, v_ln2, m_w_router, v_w_router;
    ama10_cl_mem_t m_q_norm, v_q_norm, m_k_norm, v_k_norm;
    ama10_cl_mem_t dg_q, dg_k, dg_v, dg_o, dg_gate, dg_up, dg_down;
    ama10_cl_mem_t sg_q, sg_k, sg_v, sg_o, sg_gate, sg_up, sg_down;
    ama10_cl_mem_t moe_out_bf16;
    ama10_cl_mem_t x_in, q, k, v, q_rstd, k_rstd, attn_out, lse, h_mid;
    ama10_cl_mem_t router_probs, moe_gates, moe_top_idx, moe_e_idx, moe_e_cnt;
    ama10_cl_mem_t rstd1, rstd2;
    int h_moe_cnt[AMA10_MAX_EXPERTS];
    ama10_cl_mem_t pk_q8, pk_sc, pv_q8, pv_sc;
    size_t opt_off_wq, opt_off_wk, opt_off_wv, opt_off_wo;
    size_t opt_off_gate, opt_off_up, opt_off_down;
} ama10_uni_layer_t;

typedef struct {
    int32_t valid;
    int32_t mode; /* 1=byte-stream, 2=joint V224 JEPA/core, 3=joint JEPA + typed SFT */
    int32_t run_step, run_steps, eval_every, save_every, wsd_decay;
    int32_t batch, seq, grad_accum, sft_mask;
    int32_t cur_shard, stagnation_evals; /* mode 3: cur_shard stores typed-SFT epoch */
    float peak_lr, lr_scale, bpb_ema, best_val_bpb, last_saved_best;
    uint64_t byte_offset; /* mode 3: typed-SFT row cursor; modes 1/2 retain their existing meaning */
    uint8_t shard_data_sha256[32];
    uint8_t training_plan_sha256[32];
    uint32_t source_opt8_binding; /* 0=none, 1=OPT9 hash-bound, 2=legacy raw shape-only */
    uint8_t source_opt8_sha256[32];
} ama10_train_resume_t;

enum {
    AMA10_TRAIN_MODE_BYTE_STREAM = 1,
    AMA10_TRAIN_MODE_JEPA_V224 = 2,
    AMA10_TRAIN_MODE_JEPA_V224_TYPED_SFT = 3
};

enum {
    AMA10_OPT_UPDATE_BYTE_EMBED = 1u << 0,
    AMA10_OPT_UPDATE_LANGUAGE_HEAD = 1u << 1,
    AMA10_OPT_UPDATE_CORE = 1u << 2,
    AMA10_OPT_UPDATE_ALL = AMA10_OPT_UPDATE_BYTE_EMBED |
                           AMA10_OPT_UPDATE_LANGUAGE_HEAD |
                           AMA10_OPT_UPDATE_CORE
};

typedef struct {
    ama10_unified_cfg_t cfg;
    ama10_ocl_ctx_t ocl;
    ama10_ocl_kernels_t kern;
    ama10_ocl_upload_chunk_t transfer_chunk;
    ama10_synaptic_graph_t jepa_graph;
    ama10_jepa_core_t jepa_core;
    /* Optional QCPS candidate state is owned here once enabled. AMJ1 stores
       its weights; the matching OPT generation stores Adam state and cursor. */
    ama10_jepa_v224_checkpoint_state_t *jepa_v224_state;
    int jepa_v224_state_owned;
    int training_poisoned;
    int jepa_migration_schema; /* 0=fresh, 1=CORE source mapped, 2=AMJ1 native */
    int jepa_runtime_error;
    /* Reused device staging for layer-major terminal-state cotangents. The
       single set is uploaded and consumed layer by layer on the in-order
       OpenCL queue, and remains allocated until train resources are released. */
    ama10_cl_mem_t d_jepa_terminal_fast, d_jepa_terminal_slow, d_jepa_terminal_previous;
    size_t jepa_terminal_edge_capacity_bytes, jepa_terminal_node_capacity_bytes;
    int weights_valid; /* cleared before load; set only after full verified load completes */
    ama10_train_resume_t train_resume; /* persisted with the matching optimizer generation */

    /* Self-Designed AMA-Morph Lossless Cell Interface + Zero-Bypass AMA-CellDec Byte Speller */
    ama10_cl_mem_t w_byte_emb, w_bos_core, w_slot_enc, w_len_enc, w_slot_dec, w_pref_slot, w_dec_ln, w_ln_f;
    ama10_cl_mem_t w_dec_gate, w_dec_up, w_dec_down; /* BF16 SwiGLU Byte-Spelling FFN (D -> 2*D -> D), Muon NS-5 */
    ama10_cl_mem_t dg_dec_gate, dg_dec_up, dg_dec_down;
    ama10_cl_mem_t sg_dec_gate, sg_dec_up, sg_dec_down;
    size_t opt_off_dec_gate, opt_off_dec_up, opt_off_dec_down;
    ama10_cl_mem_t d_byte_emb, d_bos_core, d_slot_enc, d_len_enc, d_slot_dec, d_pref_slot, d_dec_ln, d_ln_f;
    ama10_cl_mem_t m_byte_emb, v_byte_emb, m_bos_core, v_bos_core, m_slot_enc, v_slot_enc, m_len_enc, v_len_enc;
    ama10_cl_mem_t m_slot_dec, v_slot_dec, m_pref_slot, v_pref_slot, m_dec_ln, v_dec_ln, m_ln_f, v_ln_f;
    ama10_cl_mem_t d_bdh_tmp, d_bdh_dxh, d_bdh_dxr, d_bdh_dv, d_bdh_dg;

    ama10_cl_mem_t w_core_ln, d_core_ln, m_core_ln, v_core_ln;
    ama10_uni_layer_t layers[AMA10_MAX_LAYERS];

    ama10_cl_mem_t d_ids, d_targets, d_mask;
    ama10_cl_mem_t d_cell_start, d_cell_len, d_cell_cnt;
    ama10_cl_mem_t d_byte_cell_idx, d_byte_open_start, d_byte_open_len;
    ama10_cl_mem_t d_z_in, d_z_out, d_u_dec, d_u_dec_norm, d_u_dec_rstd;
    ama10_cl_mem_t d_dec_g, d_dec_u, d_dec_act, d_dec_out;
    ama10_cl_mem_t d_y_dec, d_y_norm, d_rstd_f, d_logits, d_dlogits, d_du_dec;
    ama10_cl_mem_t d_xnorm_shared, d_tmp_shared, d_h_final, d_h_final_norm, d_rstd_core;
    ama10_cl_mem_t d_dx, d_dx_tmp, d_dq, d_dk, d_dv, d_dattn;
    ama10_cl_mem_t d_moe_x, d_dmoe_x, d_moe_g, d_moe_u, d_moe_act, d_moe_out, d_dmoe_out;
    ama10_cl_mem_t d_router_logits, d_drouter_logits, d_dmoe_gates, d_moe_load_f;
    ama10_cl_mem_t d_loop_h[AMA10_MAX_LOOPS], d_nedo_r[AMA10_MAX_LOOPS], d_nedo_ls[AMA10_MAX_LOOPS];
    ama10_cl_mem_t d_nedo_phi, d_bdh_proj, d_scalars, d_loss_z, d_ones;
    ama10_cl_mem_t d_grad_stage, d_muon_a, d_muon_a2, d_muon_b, d_muon_xn;
    ama10_cl_mem_t d_opt_qm_stage[2], d_opt_qv_stage, d_opt_sm_stage[2], d_opt_sv_stage;
    size_t grad_stage_elems;
    size_t opt_stage_elems;

    int paged_kv_pages, paged_kv_page_sz;
    ama10_cl_mem_t d_page_table;

    uint16_t *h_tgt_buf;

    /* Per-component step-time & FLOPs profiler */
    double prof_fwd_ms, prof_bwd_ms, prof_opt_ms, prof_step_flops;

    size_t   total_core_bf16_elems;
    size_t   legacy_core_bf16_elems;
    uint64_t total_params;
    uint64_t active_params;
    int8_t  *opt_host_qm;
    uint8_t *opt_host_qv;
    float   *opt_host_sm;
    float   *opt_host_sv;
    ama10_cl_mem_t d_opt_qm_gpu;
    ama10_cl_mem_t d_opt_sm_gpu;
    size_t   opt_gpu_elems;
    float    vram_cap_ratio;
    int      opt_host_dirty;
    uint8_t  expert_touched[AMA10_MAX_LAYERS][AMA10_MAX_EXPERTS];
    uint8_t  expert_grad_inited[AMA10_MAX_LAYERS][AMA10_MAX_EXPERTS];
    uint32_t expert_last_step[AMA10_MAX_LAYERS][AMA10_MAX_EXPERTS];
    uint64_t opt_experts_skipped, opt_experts_updated, opt_nvme_bytes_written;
    char     opt_offload_path[512];
    uint8_t *ram_best_buf;
    size_t   ram_best_bytes;

    int train_resources_active;
    int accum_first_micro;
    int checkpoint_boundary; /* 1 only after optimizer update or completed generation restore */
    void *generation_lock_handle; /* exclusive C11 x-mode lock held across training */
    char generation_lock_target[900];
    void *source_generation_lock_handle; /* read snapshot lease, independent of candidate writer lock */
    char source_generation_lock_target[900];
    int active_quant_bits;
    int freeze_core_layers;
    int opt_step;
    uint64_t d_unique_bytes;
    uint64_t d_seen_bytes;

    ama10_bdh_memory_t bdh;
    float csm_state[64];
    float nedo_phi[4];
    float value_stop_w[4];
    float value_stop_m[4], value_stop_v[4];
    int   value_stop_steps;
    float policy_w[16];

    float last_loss_byte, last_bpb, last_loss_ratio, last_loss_label;
    float last_loss_inv, last_loss_value, last_loss_mem, last_loss_comp;
    float last_comp_ratio, last_u_batch;
    int   last_max_m, last_loop_steps;
} ama10_unified_t;

typedef struct {
    uint32_t magic;
    uint32_t version;
    int32_t  opt_step;
    int32_t  cur_shard_id;
    uint64_t sub_cursor;
    uint64_t d_unique_bytes;
    uint64_t d_seen_bytes;
    uint64_t rng_state;
    float    dyn_lr;
    float    nedo_phi[4];
    float    value_stop_w[4];
    float    policy_w[16];
    float    csm_state[64];
    uint64_t bdh_hash;
    uint64_t checksum_fnv1a;
} ama10_uni_tx_meta_t;

void ama10_unified_default_cfg(ama10_unified_cfg_t *cfg);
int  ama10_unified_init(ama10_unified_t *m, const ama10_unified_cfg_t *cfg, int ocl_platform, int ocl_device);
void ama10_unified_destroy(ama10_unified_t *m);

int  ama10_unified_acquire_train_resources(ama10_unified_t *m);
void ama10_unified_release_train_resources(ama10_unified_t *m);
int  ama10_unified_quantize_weights(ama10_unified_t *m, int bits);
void ama10_unified_audit_memory(ama10_unified_t *m, ama10_memory_audit_t *out);

void  ama10_unified_probe_resources(ama10_unified_t *m, ama10_resource_state_t *out_rho);
void  ama10_unified_cognitive_decide(ama10_unified_t *m, const uint8_t *raw_input, size_t input_len, int has_learning_signal, ama10_cognitive_action_t *out_act);
void  ama10_unified_update_csm(ama10_unified_t *m, const float *mod_feat_8, float bdh_surprise, const ama10_cognitive_action_t *act);
float ama10_unified_train_value_stop(ama10_unified_t *m, const float *loop_losses, const float *loop_costs, const float (*phi_k)[4], int K, float lr);

void  ama10_unified_zero_grads(ama10_unified_t *m);
float ama10_unified_accum_step(ama10_unified_t *m, const uint16_t *h_bytes, int B, int L);
float ama10_unified_accum_step_masked(ama10_unified_t *m, const uint16_t *h_bytes, const uint8_t *h_mask, int B, int L);
float ama10_unified_accum_step_masked_scaled(ama10_unified_t *m, const uint16_t *h_bytes,
                                             const uint8_t *h_mask, int B, int L,
                                             float loss_scale);
void  ama10_unified_opt_step(ama10_unified_t *m, float lr, float grad_scale);
void  ama10_unified_opt_step_groups(ama10_unified_t *m, float lr, float grad_scale,
                                    uint32_t update_groups);
int   ama10_unified_enable_jepa_v224_state(ama10_unified_t *m);
int   ama10_unified_jepa_embed_backward_bytes(ama10_unified_t *m,
                                               const uint8_t *bytes, int len);
float ama10_unified_eval_bpb(ama10_unified_t *m, const uint8_t *raw_bytes, size_t n_bytes, float *out_r, float *out_u);
float ama10_unified_score_continuation(ama10_unified_t *m, const uint8_t *ctx, int ctx_len, const uint8_t *cont, int cont_len, int *out_is_greedy);
ama10_unified_t *ama10_unified_open_handle(const char *ckpt_path, int max_byte_len, int ocl_platform, int ocl_device);
void  ama10_unified_close_handle(ama10_unified_t *m);
int   ama10_unified_generate_handle(ama10_unified_t *m, const uint8_t *prompt, int prompt_len, uint8_t *out_bytes, int max_new_bytes, float temp, uint64_t seed);
int   ama10_unified_generate(ama10_unified_t *m, const uint8_t *prompt, int prompt_len, uint8_t *out_bytes, int max_new_bytes, float temp, uint64_t *rng, double *out_ttft_ms, double *out_bytes_s);
int   ama10_unified_bench_long_ctx(ama10_unified_t *m, int prefill_len, int decode_len, double *out_ttft_ms, double *out_tok_s, double *out_bytes_s);

/* Long-dialogue session with per-layer JEPA context traces. */
typedef struct {
    int max_cells;
    int core_pos;
    int total_bytes;
    int rope_base;
    uint16_t open_bytes[AMA10_MORPH_MAX];
    int open_len;
    int open_cls;
    int utf8_rem;
    int has_core_cell;
    uint64_t upload_sequence;
    ama10_cl_mem_t d_last_h_core;
    /* Per-session state: [layer_count,B=1,4836] fast/slow and
       [layer_count,B=1,828] previous activity. Restored per streamed cell. */
    float *jepa_state_fast;
    float *jepa_state_slow;
    float *jepa_previous_activity;
} ama10_dialogue_session_t;

int  ama10_dialogue_init(ama10_unified_t *m, ama10_dialogue_session_t *s, int max_cells);
void ama10_dialogue_reset(ama10_unified_t *m, ama10_dialogue_session_t *s);
void ama10_dialogue_free(ama10_unified_t *m, ama10_dialogue_session_t *s);
/* Feed exactly one trusted raw-byte or typed control ID; EOS/PAD/reserved IDs are rejected. */
int  ama10_dialogue_feed_token(ama10_unified_t *m, ama10_dialogue_session_t *s, uint16_t token_id);
/* Feed lossless raw bytes as IDs 0..255, including NUL; bytes never become typed controls. */
int  ama10_dialogue_feed_bytes(ama10_unified_t *m, ama10_dialogue_session_t *s, const uint8_t *bytes, int len);
/* Feed [MSG_START, role, raw content, optional MSG_END]; accepts only named message roles. */
int  ama10_dialogue_feed_message(ama10_unified_t *m, ama10_dialogue_session_t *s,
                                 uint16_t role_token_id, const uint8_t *content,
                                 int content_len, int append_end);
int  ama10_dialogue_generate(
    ama10_unified_t *m, ama10_dialogue_session_t *s,
    uint8_t *out_bytes, int max_new_bytes, float temp, float top_p,
    const char *stop_str, int stream_stdout, uint64_t *rng,
    double *out_ttft_ms, double *out_bytes_s
);

/* Generation paths accepted by load/save/recovery/verification/lease APIs are
 * canonical workspace-relative paths using forward slashes (for example
 * "runs/p4_warehouse/checkpoints/candidate.amj1"). Absolute/drive/UNC/rooted
 * paths, backslashes, empty/repeated components, dot components, trailing
 * dots/spaces, ADS colons, non-ASCII/unsupported characters (components allow
 * ASCII letters, digits, dot, underscore and hyphen), and reserved Win32
 * device-name components are rejected to keep one lock identity per file.
 * Standalone checkpoint writes acquire the generation lock. The atomic
 * transaction may write only its .txn-new stage while owning the base lock. */
int ama10_unified_save(ama10_unified_t *m, const char *path);
int ama10_unified_path_is_protected_baseline(const char *path);
int ama10_unified_load(ama10_unified_t *m, const char *path);
int ama10_unified_load_readonly(ama10_unified_t *m, const char *path);
/* OPT9/OPT8-sidecar writes derive and lock the corresponding checkpoint from
 * the exact .opt path; source leases are read-only. */
int ama10_unified_flush_opt_cache(ama10_unified_t *m);
int ama10_unified_restore_opt_cache(ama10_unified_t *m);
int ama10_unified_import_source_optimizer(ama10_unified_t *m,
                                          uint32_t *out_binding,
                                          uint8_t source_opt8_sha256[32]);
/* Commit serializes against all generation readers/writers. It auto-acquires
 * a per-commit lock unless m already owns the target's session lock. */
int ama10_unified_commit_training_checkpoint(ama10_unified_t *m, const char *path);
/* Recovery acquires the same exclusive lock; it fails without touching files
 * if another writer owns it. */
int ama10_unified_checkpoint_recover_generation(const char *path);
/* Hold an exclusive generation lock across an entire writer session. The
 * lock is released by generation_lock_release() or unified_destroy(). */
int ama10_unified_generation_lock_acquire(ama10_unified_t *m, const char *path);
int ama10_unified_generation_lock_release(ama10_unified_t *m);
/* Hold a separate source-generation lease across a consistent readonly AMJ1/
 * CORE + ATX1 + OPT8 import snapshot. It may coexist with a distinct candidate
 * writer lock and is released after fingerprint binding or by unified_destroy. */
int ama10_unified_source_generation_lock_acquire(ama10_unified_t *m, const char *path);
int ama10_unified_source_generation_lock_release(ama10_unified_t *m);
/* Recovery variant for the owner of the matching generation lock. */
int ama10_unified_checkpoint_recover_generation_owned(ama10_unified_t *m,
                                                       const char *path);
int ama10_unified_checkpoint_generation_verify(ama10_unified_t *m, const char *path);
int ama10_unified_checkpoint_generation_verify_readonly(ama10_unified_t *m, const char *path);
int ama10_unified_snapshot_to_ram(ama10_unified_t *m);
int ama10_unified_lerp_from_ram(ama10_unified_t *m, float alpha);
int ama10_unified_lerp_files_chunked(ama10_unified_t *m, const char *stable_ckpt, const char *cand_ckpt, float alpha);
/* The legacy weights/OPT9/ATX1/BDH/meta snapshot is read/written under one
 * weights.ama generation lock for the full multi-file operation. */
int ama10_unified_tx_save_atomic(const char *tx_dir, ama10_unified_t *m, ama10_uni_tx_meta_t *meta);
int ama10_unified_tx_restore_atomic(const char *tx_dir, ama10_unified_t *m, ama10_uni_tx_meta_t *out_meta);
int ama10_unified_migrate_from_legacy_bpe1b(ama10_unified_t *m, const char *legacy_ckpt_path, const char *legacy_opt_path, const char *vocab_path, const char *byte_corpus_path, int stage1_codec_steps, int stage2_joint_steps, const char *out_unified_ckpt);
int ama10_unified_migrate_prune_amu1(ama10_unified_t *dst, const char *src_amu1_path, const char *dst_amu1_path);

float ama10_unified_eval_lowrank_expert_basis(ama10_unified_t *m, int layer_idx, int rank, double *out_compress_ratio);
float ama10_unified_ngram_rep_rate(const uint8_t *buf, int len, int n);
int   ama10_unified_self_test(int ocl_platform, int ocl_device);
int   ama10_unified_checkpoint_self_test(int ocl_platform, int ocl_device);
int   ama10_unified_jepa_opt_codec_self_test(void);

/* Unified 1.029B OpenCL Core Multimodal Entry Points: S_{t+1} = F_theta(S_t, Z_t^(m), M_t, a_t) */
int   ama10_unified_core_forward_embeds(ama10_unified_t *m, const float *h_embeds, int B, int M, float *out_hidden);
int   ama10_unified_core_backward_embeds(ama10_unified_t *m, const float *h_d_hidden, int B, int M, float *out_d_embeds, int update_core_grads);
/* JEPA training bridge. Input/output tensors are host FP32 and row-major:
   embeds/hidden/d_hidden/d_embeds [B,M,D]. State arrays are layer-major
   [L,B,AMA10_JEPA_GRAPH_EDGES] (4836) for fast/slow traces and
   [L,B,AMA10_JEPA_GRAPH_NODES] (828) for previous activities. Forward
   acquires training caches, resets the per-record context, runs the loaded
   shared core, and exports final hidden states plus each layer's terminal state.
   Backward adds these terminal state cotangents to d_hidden and runs the core
   cross-token reverse path. Parameter-gradient accumulation follows
   update_core_grads; d_embeds is optional. Terminal cotangent host arrays must
   remain valid until backward returns. Their device staging is persistent and
   reused in layer order; the bridge finishes the queue before returning. */
int   ama10_unified_jepa_context_forward(ama10_unified_t *m, const float *h_embeds,
                                         int B, int M, float *out_hidden,
                                         float *out_fast, float *out_slow,
                                         float *out_previous_activity);
int   ama10_unified_jepa_context_backward(ama10_unified_t *m,
                                          const float *h_d_hidden,
                                          const float *terminal_d_fast,
                                          const float *terminal_d_slow,
                                          const float *terminal_d_previous_activity,
                                          int B, int M, float *out_d_embeds,
                                          int update_core_grads);
int   ama10_unified_embed_text_bytes(ama10_unified_t *m, const uint8_t *bytes, int len, float *out_embeds);
int   ama10_unified_encode_text_ctx(ama10_unified_t *m, const uint8_t *bytes, int len, float *out_pooled_D);
int   ama10_unified_extract_thinker_hidden(ama10_unified_t *m, const uint8_t *bytes, int len, float *out_hidden_LD);
int   ama10_unified_prefix_byte_train_step(ama10_unified_t *m, const float *h_prefix, int P, const uint8_t *target_bytes, int L_txt, float *out_d_prefix, int update_core_grads, float *out_ce);
int   ama10_unified_prefix_generate(ama10_unified_t *m, const float *h_prefix, int P, const uint8_t *prompt_bytes, int prompt_len, uint8_t *out_bytes, int max_new_bytes, float temp, uint64_t *rng);

#ifdef __cplusplus
}
#endif

#endif /* AMA10_UNIFIED_H */
