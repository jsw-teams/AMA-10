#ifndef AMA10_CORE_RESIDUAL_VJP_H
#define AMA10_CORE_RESIDUAL_VJP_H

#include "ama10_core.h"
#include "ama10_ocl_kernels.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    ama10_ocl_ctx_t *ctx;
    ama10_ocl_kernels_t *gemm;
    ama10_cl_program_t program;
    ama10_cl_kernel_t rmsnorm_fwd;
    ama10_cl_kernel_t rmsnorm_bwd;
    ama10_cl_kernel_t residual_fwd;
    ama10_cl_kernel_t residual_bwd;
    ama10_cl_kernel_t gelu_fwd;
    ama10_cl_kernel_t gelu_bwd;
    ama10_cl_mem_t hidden_out;
    ama10_cl_mem_t norm;
    ama10_cl_mem_t up;
    ama10_cl_mem_t gelu;
    ama10_cl_mem_t down;
    ama10_cl_mem_t d_down;
    ama10_cl_mem_t d_gelu;
    ama10_cl_mem_t d_up;
    ama10_cl_mem_t d_norm;
    ama10_cl_mem_t d_branch_out;
    ama10_cl_mem_t d_hidden_out;
    size_t batch_capacity;
    size_t hidden_bytes;
    size_t ffn_bytes;
    size_t wout_gradient_bytes;
    size_t ffn_gradient_bytes;
    int initialized;
} ama10_core_residual_vjp_t;

typedef struct {
    ama10_cl_mem_t wout;       /* FP32 [1024,1024] */
    ama10_cl_mem_t ffn_up;     /* FP32 [1024,3072] */
    ama10_cl_mem_t ffn_down;   /* FP32 [3072,1024] */
    ama10_cl_mem_t hidden_in;  /* FP32 [batch,1024] */
    ama10_cl_mem_t activity;   /* FP32 [batch,1024] */
} ama10_core_residual_vjp_grads_t;

int ama10_core_residual_vjp_init(ama10_core_residual_vjp_t *vjp,
                                ama10_ocl_ctx_t *ctx,
                                ama10_ocl_kernels_t *gemm,
                                uint32_t batch_capacity);
void ama10_core_residual_vjp_destroy(ama10_core_residual_vjp_t *vjp);

/* Computes the exact VJP of the two residual branches in one CORE layer.
 * `d_hidden_next` is an externally supplied FP32 gradient. Input hidden and
 * node activity are treated as detached values; their gradients are returned.
 * All gradient outputs are FP32 and must be distinct from inputs and each
 * other. Weight gradients are with respect to decoded real-valued weights
 * represented by the BF16 payload (the payload itself is never modified). */
int ama10_core_residual_vjp_compute(
    ama10_core_residual_vjp_t *vjp,
    const ama10_core_device_weights_t *weights,
    uint32_t layer,
    uint32_t batch,
    ama10_cl_mem_t hidden_in,
    ama10_cl_mem_t activity,
    ama10_cl_mem_t d_hidden_next,
    const ama10_core_residual_vjp_grads_t *out_grads);

int ama10_core_residual_vjp_self_test(ama10_ocl_ctx_t *ctx,
                                     ama10_ocl_kernels_t *gemm,
                                     double *out_max_relative_error,
                                     uint64_t *out_peak_extra_bytes);

#ifdef __cplusplus
}
#endif

#endif /* AMA10_CORE_RESIDUAL_VJP_H */
