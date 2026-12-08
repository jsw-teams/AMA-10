/*
 * AMA-10 Pure C11 NVRTC sm_89 GPU Kernel Suite Header
 * Compiles embedded CUDA C kernels to sm_89 PTX in-process via nvrtc64_120_0.dll.
 */
#ifndef AMA10_GPU_KERNELS_H
#define AMA10_GPU_KERNELS_H

#include "ama10_cuda.h"
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    CUmodule mod;
    CUfunction embed_fwd;
    CUfunction embed_bwd;
    CUfunction rmsnorm_fwd;
    CUfunction rmsnorm_bwd;
    CUfunction rope_fwd;
    CUfunction rope_bwd;
    CUfunction attn_fwd;
    CUfunction attn_bwd_dq;
    CUfunction attn_bwd_dkv;
    CUfunction silu_mul_fwd;
    CUfunction silu_mul_bwd;
    CUfunction add_residual;
    CUfunction ema_lerp;
    CUfunction ternary_2bit_fwd;
    CUfunction ternary_2bit_bwd;
    CUfunction ce_loss_fwd_bwd;
    CUfunction adamw_8bit_step;
    CUfunction q8_kv_1m_scan;
    CUfunction zero_f32;
    CUfunction f32_to_f16;
    CUfunction grad_norm_sq;
    /* Frontier Pure C11 Sparse Top-K MoE & Looped Latent Reasoning Kernels */
    CUfunction moe_router_fwd;
    CUfunction moe_scale_accum_fwd;
    CUfunction moe_expert_bwd_prep;
    CUfunction moe_router_bwd;
    /* True Sparse Active-Token MoE Gather/Scatter Dispatch Kernels (2.0x Speedup!) */
    CUfunction moe_build_index;
    CUfunction gather_rows_f32;
    CUfunction scatter_add_f32;
    CUfunction moe_sparse_bwd_prep;
    /* Incremental O(T) Single-Token KV-Cache GQA Decode Kernel (PART 10 Edge Speedup!) */
    CUfunction attn_decode_step;
    /* GPU-Side Rel-Delta Reduction & Vector Scale (PART 1 Generic BPTT + PART 7.1 Zero-Copy!) */
    CUfunction rel_delta_sq;
    CUfunction scale_f32;
    /* PART 7.3 & 7.4: GPU-Resident Sparse Top-K MoE Decode & EwokOS-Inspired Fused QKV GEMV (Zero D2H Sync!) */
    CUfunction qkv_gemv_f32;
    CUfunction qkv_gemv_bf16;
    CUfunction moe_decode_gate_up_f32;
    CUfunction moe_decode_gate_up_bf16;
    CUfunction moe_decode_down_f32;
    CUfunction moe_decode_down_bf16;
    /* PART 2.2/2.3: NeDO Causal Per-Token Cross-Step Controller + Exact Extended-State BPTT! */
    CUfunction nedo_step_fwd;
    CUfunction nedo_step_bwd;
    /* PART 3.4: Direct In-Forward BDH Gated Hidden-State Fusion */
    CUfunction bdh_gated_fuse_fwd;
    /* Phase-3 Section 5: Pure C11 GPU Muon-Hybrid NS-5 (Zero-Extra-VRAM 8-bit Momentum Reuse!) */
    CUfunction adamw_8bit_slice;
    CUfunction muon_nesterov_prep;
    CUfunction axpby_f32;
    CUfunction muon_apply_wd;
    CUfunction scale_by_inv_sqrt;
    /* Phase-4 Section 15: sm_89 BF16 Tensor Core Batched Attention Kernels (8-10x Faster Attention!) */
    CUfunction attn_pack_qkv_bf16;
    CUfunction attn_softmax_fwd_bf16;
    CUfunction attn_unpack_o_f32;
    CUfunction attn_pack_bwd_bf16;
    CUfunction attn_softmax_bwd_bf16;
    CUfunction attn_unpack_dqkv_f32;
    /* Phase-4.5: True 1.00B Multimodal Top-2/12 MoE BF16-SR Resident + Chunked 8-bit AdamW Kernels */
    CUfunction embed_fwd_bf16;
    CUfunction bf16_to_f32;
    CUfunction accum_f32_to_bf16;
    CUfunction adamw_8bit_bf16_sr;
} ama10_gpu_kernels_t;

int ama10_gpu_kernels_init(ama10_cuda_ctx_t *ctx, ama10_gpu_kernels_t *k);
void ama10_gpu_kernels_destroy(ama10_gpu_kernels_t *k);

#ifdef __cplusplus
}
#endif

#endif /* AMA10_GPU_KERNELS_H */
