#ifndef AMA10_CORE_INPUT_PROJECTION_VJP_H
#define AMA10_CORE_INPUT_PROJECTION_VJP_H

#include "ama10_core.h"
#include "ama10_ocl_kernels.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Reusable scratch for the local VJP of
 *   norm[b,d] = hidden[b,d] / sqrt(mean(hidden[b,:]^2) + 1e-6)
 *   z[b,n] = sum_d W_in[n,d] * norm[b,d].
 * The RMSNorm is unscaled, matching ama10_core_layer.c. The VJP is local to
 * this projection and does not differentiate recurrent node dynamics. */
typedef struct {
    ama10_ocl_ctx_t *ctx;
    ama10_ocl_kernels_t *gemm;
    ama10_cl_program_t program;
    ama10_cl_kernel_t rmsnorm_fwd;
    ama10_cl_kernel_t rmsnorm_bwd;
    ama10_cl_mem_t norm;
    ama10_cl_mem_t d_norm;
    size_t batch_capacity;
    size_t hidden_bytes;
    int initialized;
} ama10_core_input_projection_vjp_t;

typedef struct {
    ama10_cl_mem_t w_in;   /* FP32 [1024,1024], gradient of decoded BF16 values */
    ama10_cl_mem_t hidden; /* FP32 [batch,1024] */
} ama10_core_input_projection_vjp_grads_t;

/* Returns 0 on success; -1 for invalid context/capacity, overflow, or a
 * scratch buffer above the device's maximum allocation; -2 for OpenCL
 * program, kernel, or scratch allocation failure. Scratch is two FP32
 * matrices of batch_capacity*1024 entries each. */
int ama10_core_input_projection_vjp_init(
    ama10_core_input_projection_vjp_t *vjp,
    ama10_ocl_ctx_t *ctx,
    ama10_ocl_kernels_t *gemm,
    uint32_t batch_capacity);
void ama10_core_input_projection_vjp_destroy(
    ama10_core_input_projection_vjp_t *vjp);

/* Forward projection using the same manifest-bound W_in and unscaled
 * RMSNorm as the layer implementation. `hidden` and `z` are FP32 row-major
 * [batch,1024] device buffers; `z` must be distinct from input, weights and
 * this object's scratch. Returns -1 for bad arguments, -2 for checkpoint/
 * descriptor validation, -3 for size/buffer/alias validation, or -4 for an
 * OpenCL launch failure. Scratch is reused; no host compute/allocation occurs. */
int ama10_core_input_projection_vjp_forward(
    ama10_core_input_projection_vjp_t *vjp,
    const ama10_core_device_weights_t *weights,
    uint32_t layer,
    uint32_t batch,
    ama10_cl_mem_t hidden,
    ama10_cl_mem_t z);

/* Returns 0 on success; -1 for invalid arguments/layer/batch; -2 for an
 * invalid payload, manifest, or W_in tensor descriptor; -3 for size,
 * allocation, or alias validation; -4 for OpenCL kernel/GEMM enqueue failure.
 * Inputs and outputs are device buffers. `hidden` and `d_projection` are
 * FP32 row-major [batch,1024]. Output gradients are FP32 and must be distinct
 * from all inputs, the BF16 payload, one another, and this object's scratch.
 * No host numerical work or allocation occurs in compute(). The operation is
 * local to one projection and omits recurrent node-dynamics gradients. */
int ama10_core_input_projection_vjp_compute(
    ama10_core_input_projection_vjp_t *vjp,
    const ama10_core_device_weights_t *weights,
    uint32_t layer,
    uint32_t batch,
    ama10_cl_mem_t hidden,
    ama10_cl_mem_t d_projection,
    const ama10_core_input_projection_vjp_grads_t *out_grads);
/* Synthetic selected-layer OpenCL check against a CPU FP64 reference for z,
 * dW_in and d_hidden, plus centered finite differences for W_in and hidden.
 * Forward z uses max-absolute tolerance 1e-3; normalized VJP/FD error limit
 * remains 3e-3. `out_peak_extra_bytes` reports additional OpenCL allocations.
 * Returns 0 on pass, -1 on setup/reference/allocation failure, or -4 when a
 * numerical tolerance is exceeded. */
int ama10_core_input_projection_vjp_self_test(
    ama10_ocl_ctx_t *ctx,
    ama10_ocl_kernels_t *gemm,
    double *out_max_relative_error,
    uint64_t *out_peak_extra_bytes);

#ifdef __cplusplus
}
#endif

#endif /* AMA10_CORE_INPUT_PROJECTION_VJP_H */
