/*
 * AMA-10 100% Pure C11 Unified OpenCL C 1.2/3.0 Kernel Suite Header
 * - Auto-Probed Hardware Tensor Core BF16 MMA (SM89 inline PTX mma.sync.aligned.m16n8k16),
 *   Warp-Shuffle Attention, Intel FP16 half4 + Subgroups, and Portable OpenCL 1.2 Fallback!
 * - CLBlast-Style Device- & Shape-Aware GEMM Autotuner omega* = argmin_omega T_kernel(omega, M, N, K)
 * - Roofline Model Calibration P <= min(P_peak, BW * I), I = FLOPs / Bytes
 * - Complete Forward, Backward, Offset-Aware MoE, GPU-Resident CSR LA-AHE, NeDO, BDH, Paged Q8 KV,
 *   Native INT8/INT4, and Zero-Copy Muon NS-5 / 8-bit AdamW.
 */
#ifndef AMA10_OCL_KERNELS_H
#define AMA10_OCL_KERNELS_H

#include "ama10_opencl.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    AMA10_GEMM_PORTABLE_32x32 = 0,
    AMA10_GEMM_PORTABLE_64x64 = 1,
    AMA10_GEMM_FP16_64x64     = 2,
    AMA10_GEMM_MMA_32x64      = 3,
    AMA10_GEMM_MMA_64x64      = 4,
    AMA10_GEMM_MMA_128x64     = 5,
    AMA10_GEMM_MMA_128x128    = 6,
    AMA10_GEMM_MMA_64x64_K32  = 7,
    AMA10_GEMM_MMA_128x64_K32 = 8,
    AMA10_GEMM_MMA_128x128_K32= 9,
    AMA10_GEMM_CFG_COUNT      = 10
} ama10_gemm_cfg_id_t;

typedef struct {
    int    best_cfg_bf16[3];     /* Best omega* for f32_bf16 across [0=Small-M, 1=Med-M, 2=Large-M] */
    int    best_cfg_f32[3];      /* Best omega* for f32_f32  across [0=Small-M, 1=Med-M, 2=Large-M] */
    double gflops_bf16[3];       /* Achieved GFLOP/s for each bucket */
    double gflops_f32[3];        /* Achieved GFLOP/s for each bucket */
    double max_err_bf16;         /* Max numerical error verified across NN/NT/TN/TT */
    double max_err_f32;
    double peak_gflops_est;      /* Measured hardware peak GFLOP/s (Roofline P_peak) */
    double bw_gbs;               /* Measured memory bandwidth GB/s (Roofline BW) */
    int    tuned;
} ama10_gemm_tune_t;

typedef struct {
    ama10_cl_program_t prog_gemm;
    ama10_cl_program_t prog_core;
    ama10_cl_program_t prog_opt_laahe;

    /* Autotuned GEMM Family (Portable 32x32/64x64 + Optional FP16 half4 + Optional SM89 PTX BF16 MMA) */
    ama10_cl_kernel_t k_sgemm_32x32;
    ama10_cl_kernel_t k_sgemm_gen;
    ama10_cl_kernel_t k_bgemm_f32_bf16_32x32;
    ama10_cl_kernel_t k_bgemm_f32_bf16;
    ama10_cl_kernel_t k_bgemm_bf16_bf16;
    ama10_cl_kernel_t k_hgemm_f32_f32_64x64;
    ama10_cl_kernel_t k_hgemm_f32_bf16_64x64;
    ama10_cl_kernel_t k_mma_f32_bf16_32x64;
    ama10_cl_kernel_t k_mma_f32_bf16_64x64;
    ama10_cl_kernel_t k_mma_f32_bf16_128x64;
    ama10_cl_kernel_t k_mma_f32_bf16_128x128;
    ama10_cl_kernel_t k_mma_f32_bf16_64x64_k32;
    ama10_cl_kernel_t k_mma_f32_bf16_128x64_k32;
    ama10_cl_kernel_t k_mma_f32_bf16_128x128_k32;
    ama10_cl_kernel_t k_mma_f32_f32_32x64;
    ama10_cl_kernel_t k_mma_f32_f32_64x64;
    ama10_cl_kernel_t k_mma_f32_f32_128x64;
    ama10_cl_kernel_t k_mma_f32_f32_128x128;
    ama10_cl_kernel_t k_mma_f32_f32_64x64_k32;
    ama10_cl_kernel_t k_mma_f32_f32_128x64_k32;
    ama10_cl_kernel_t k_mma_f32_f32_128x128_k32;
    ama10_cl_kernel_t k_mma_bf16_bf16_64x64;
    ama10_cl_kernel_t k_mma_bf16_to_bf16_64x64_k32;
    ama10_cl_kernel_t k_mma_bf16_to_bf16_128x64_k32;
    ama10_cl_kernel_t k_mma_bf16_to_bf16_128x128_k32;
    ama10_cl_kernel_t k_bgemm_bf16_to_bf16_portable;

    /* Native Low-Bit Quantized Decode GEMV & Sparse MoE */
    ama10_cl_kernel_t k_gemv_bf16_nt;
    ama10_cl_kernel_t k_gemv_q8_nt;
    ama10_cl_kernel_t k_gemv_q4_nt;
    ama10_cl_kernel_t k_moe_bf16_gate_up;
    ama10_cl_kernel_t k_moe_bf16_down;
    ama10_cl_kernel_t k_moe_q8_gate_up;
    ama10_cl_kernel_t k_moe_q8_down;
    ama10_cl_kernel_t k_moe_q4_gate_up;
    ama10_cl_kernel_t k_moe_q4_down;

    /* Transformer + Offset-Aware MoE + NeDO + BDH + Paged Q8 KV + Cut-CE */
    ama10_cl_kernel_t k_embed_fwd_f32;
    ama10_cl_kernel_t k_embed_fwd_bf16;
    ama10_cl_kernel_t k_embed_bwd;
    ama10_cl_kernel_t k_hash_ngram_embed_fwd;
    ama10_cl_kernel_t k_hash_ngram_embed_bwd;
    ama10_cl_kernel_t k_bdh_relu_norm_fwd;
    ama10_cl_kernel_t k_bdh_relu_norm_bwd;
    ama10_cl_kernel_t k_bdh_dual_fwd;
    ama10_cl_kernel_t k_bdh_dual_bwd;
    ama10_cl_kernel_t k_bdh_state_step_fwd;
    ama10_cl_kernel_t k_synaptic_bound_fwd;
    ama10_cl_kernel_t k_synaptic_bound_bwd;
    ama10_cl_kernel_t k_synaptic_residual_fwd;
    ama10_cl_kernel_t k_synaptic_residual_bwd;
    ama10_cl_kernel_t k_synaptic_trace_update;
    ama10_cl_kernel_t k_synaptic_graph_readout;
    ama10_cl_kernel_t k_jepa_context_seq;
    ama10_cl_kernel_t k_jepa_context_bwd_nodes;
    ama10_cl_kernel_t k_jepa_context_bwd_gates;
    ama10_cl_kernel_t k_jepa_reduce_batch;
    ama10_cl_kernel_t k_jepa_bptt_checkpoint;
    ama10_cl_kernel_t k_jepa_bptt_replay_chunk;
    ama10_cl_kernel_t k_jepa_bptt_pair_adjoint;
    ama10_cl_kernel_t k_jepa_bptt_node_vjp;
    ama10_cl_kernel_t k_jepa_bptt_edge_vjp;
    ama10_cl_kernel_t k_jepa_bptt_previous_vjp;
    ama10_cl_kernel_t k_rmsnorm_fwd;
    ama10_cl_kernel_t k_rmsnorm_bwd;
    ama10_cl_kernel_t k_qk_rmsnorm_fwd;
    ama10_cl_kernel_t k_qk_rmsnorm_bwd;
    ama10_cl_kernel_t k_rope_fwd;
    ama10_cl_kernel_t k_rope_bwd;
    ama10_cl_kernel_t k_attn_fwd;
    ama10_cl_kernel_t k_attn_bwd;
    ama10_cl_kernel_t k_attn_bwd_kv;
    ama10_cl_kernel_t k_quantize_kv_q8_page;
    ama10_cl_kernel_t k_attn_decode_paged_q8;
    ama10_cl_kernel_t k_silu_mul_fwd;
    ama10_cl_kernel_t k_silu_mul_bwd;
    ama10_cl_kernel_t k_silu_1d_fwd;
    ama10_cl_kernel_t k_silu_1d_bwd;
    ama10_cl_kernel_t k_dilated_ctx3_fwd;
    ama10_cl_kernel_t k_dilated_ctx3_bwd;
    ama10_cl_kernel_t k_add_f32;
    ama10_cl_kernel_t k_scale_f32;
    ama10_cl_kernel_t k_axpby_f32;
    ama10_cl_kernel_t k_ema_lerp;
    ama10_cl_kernel_t k_moe_router_fwd;
    ama10_cl_kernel_t k_moe_router_bwd;
    ama10_cl_kernel_t k_moe_build_indices;
    ama10_cl_kernel_t k_gather_rows;
    ama10_cl_kernel_t k_scatter_add;
    ama10_cl_kernel_t k_scatter_add_save_bf16;
    ama10_cl_kernel_t k_scatter_bwd;
    ama10_cl_kernel_t k_scatter_bwd_bf16;
    ama10_cl_kernel_t k_nedo_step_fwd;
    ama10_cl_kernel_t k_nedo_step_bwd;
    ama10_cl_kernel_t k_bdh_gated_fuse_fwd;
    ama10_cl_kernel_t k_bdh_hebbian_step;
    ama10_cl_kernel_t k_rel_delta_sq;
    ama10_cl_kernel_t k_ce_loss_fwd_bwd;

    /* Optimizer (Offset-Aware Muon NS-5 / 8-bit AdamW) + GPU-Resident CSR LA-AHE */
    ama10_cl_kernel_t k_f32_to_bf16;
    ama10_cl_kernel_t k_bf16_to_f32;
    ama10_cl_kernel_t k_accum_f32_to_bf16;
    ama10_cl_kernel_t k_accum_f32_to_q8_sr;
    ama10_cl_kernel_t k_grad_norm_sq_f32;
    ama10_cl_kernel_t k_grad_norm_sq_bf16;
    ama10_cl_kernel_t k_adamw_f32;
    ama10_cl_kernel_t k_adamw_f32_offset;
    ama10_cl_kernel_t k_adamw_8bit_bf16_sr;
    ama10_cl_kernel_t k_muon_nesterov_prep_bf16;
    ama10_cl_kernel_t k_muon_nesterov_prep_q8;
    ama10_cl_kernel_t k_muon_apply_wd_bf16_sr;
    ama10_cl_kernel_t k_muon_apply_wd_bf16_from_bf16_sr;
    ama10_cl_kernel_t k_muon_apply_wd_f32;
    ama10_cl_kernel_t k_scale_by_inv_sqrt;
    ama10_cl_kernel_t k_scale_f32_to_bf16;
    ama10_cl_kernel_t k_axpby_bf16;
    /* Self-Designed AMA-Morph Causal Cell Interface & Zero-Bypass AMA-CellDec */
    ama10_cl_kernel_t k_morph_segment;
    ama10_cl_kernel_t k_morph_encode_fwd;
    ama10_cl_kernel_t k_morph_encode_bwd;
    ama10_cl_kernel_t k_celldec_fuse_fwd;
    ama10_cl_kernel_t k_celldec_fuse_bwd;

    int attn_wg_size;         /* 32 on PTX warp-shuffle path, 64 on subgroup/portable path */
    int force_portable_gemm;  /* 0 = autotuned omega* (default), 1 = force portable FP32 (A/B benchmark!) */
    ama10_gemm_tune_t tune;
} ama10_ocl_kernels_t;

const char *ama10_gemm_cfg_name(int cfg_id);
int  ama10_ocl_kernels_init(ama10_ocl_kernels_t *k, ama10_ocl_ctx_t *ctx);
void ama10_ocl_kernels_destroy(ama10_ocl_kernels_t *k);
int  ama10_ocl_autotune_gemm(ama10_ocl_ctx_t *ctx, ama10_ocl_kernels_t *k, int force_retune, int verbose);

int ama10_ocl_sgemm(
    ama10_ocl_ctx_t *ctx, ama10_ocl_kernels_t *k,
    int transA, int transB, int M, int N, int K,
    float alpha, ama10_cl_mem_t A, size_t offA, int lda,
    ama10_cl_mem_t B, size_t offB, int ldb,
    float beta, ama10_cl_mem_t C, size_t offC, int ldc
);
int ama10_ocl_bgemm_f32_bf16(
    ama10_ocl_ctx_t *ctx, ama10_ocl_kernels_t *k,
    int transA, int transB, int M, int N, int K,
    float alpha, ama10_cl_mem_t A_f32, size_t offA, int lda,
    ama10_cl_mem_t B_bf16, size_t offB, int ldb,
    float beta, ama10_cl_mem_t C_f32, size_t offC, int ldc
);
/* Fast BF16-A x BF16-B -> FP32-C GEMM */
int ama10_ocl_bgemm_bf16_bf16(
    ama10_ocl_ctx_t *ctx, ama10_ocl_kernels_t *k,
    int transA, int transB, int M, int N, int K,
    float alpha, ama10_cl_mem_t A_bf16, size_t offA, int lda,
    ama10_cl_mem_t B_bf16, size_t offB, int ldb,
    float beta, ama10_cl_mem_t C_f32, size_t offC, int ldc
);

/* Native BF16-A x BF16-B + beta*C_in_bf16 -> BF16-C_out GEMM (2x lower BW for Muon NS-5, ZERO copy_d2d!) */
int ama10_ocl_bgemm_bf16_to_bf16(
    ama10_ocl_ctx_t *ctx, ama10_ocl_kernels_t *k,
    int transA, int transB, int M, int N, int K,
    float alpha, ama10_cl_mem_t A_bf16, size_t offA, int lda,
    ama10_cl_mem_t B_bf16, size_t offB, int ldb,
    float beta, ama10_cl_mem_t C_in_bf16, ama10_cl_mem_t C_out_bf16, size_t offC, int ldc
);

#ifdef __cplusplus
}
#endif

#endif /* AMA10_OCL_KERNELS_H */
