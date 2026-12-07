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
} ama10_gpu_kernels_t;

int ama10_gpu_kernels_init(ama10_cuda_ctx_t *ctx, ama10_gpu_kernels_t *k);
void ama10_gpu_kernels_destroy(ama10_gpu_kernels_t *k);

#ifdef __cplusplus
}
#endif

#endif /* AMA10_GPU_KERNELS_H */
