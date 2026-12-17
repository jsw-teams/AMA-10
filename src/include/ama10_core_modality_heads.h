#ifndef AMA10_CORE_MODALITY_HEADS_H
#define AMA10_CORE_MODALITY_HEADS_H

#include "ama10_core.h"
#include "ama10_ocl_kernels.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Shared OpenCL readout VJP for the CORE image-flow, audio-frame, and
 * physical-horizon heads. A row mask is a uint32 [batch,time] array; any
 * nonzero element marks that row as valid. Loss and gradients are averaged
 * over valid scalar outputs (valid rows multiplied by feature width). */
typedef struct {
    ama10_ocl_ctx_t *ctx;
    ama10_ocl_kernels_t *gemm;
    ama10_cl_program_t program;
    ama10_cl_kernel_t huber;
    ama10_cl_kernel_t reduce;
    ama10_cl_kernel_t scale_gradient;
    ama10_cl_kernel_t validate;
    ama10_cl_kernel_t validate_reduce;
    ama10_cl_mem_t d_prediction;
    ama10_cl_mem_t terms;
    ama10_cl_mem_t device_loss;
    ama10_cl_mem_t gradient_scale;
    size_t element_capacity;
    int initialized;
} ama10_core_modality_heads_t;

int ama10_core_modality_heads_init(ama10_core_modality_heads_t *heads,
                                  ama10_ocl_ctx_t *ctx,
                                  ama10_ocl_kernels_t *gemm);
void ama10_core_modality_heads_destroy(ama10_core_modality_heads_t *heads);

/* Computes a BF16 manifest-bound readout and smooth-L1/Huber objective.
 * `hidden` is FP32 [batch,time,1024], `target` and `prediction` are FP32
 * [batch,time,D], `row_mask` is uint32 [batch,time], `d_hidden` is FP32
 * [batch,time,1024], and `d_head` is FP32 [1024,D]. Supported tensor IDs are
 * T_IMAGE_FLOW (D=192), T_AUDIO_OUTPUT (D=80), T_AUDIO_SPECTRUM (D=771),
 * and T_PHYSICAL_OUTPUT (D=4). The spectrum layout is log magnitude, cosine
 * phase, then sine phase, each with 257 bins. The function writes `out_tensor_id` to the exact manifest ID so a
 * manifest-wide optimizer can activate/store the corresponding tensor.
 * Returns 0 on success; -1 for invalid arguments/unsupported tensor ID;
 * -2 for bad descriptor/payload; -3 for size, mask, buffer, or alias failure;
 * -4 for allocation/kernel/GEMM failure; -5 for non-finite loss/input values
 * or an empty valid-row mask. Output buffers must be pairwise distinct and
 * distinct from all inputs and the BF16 payload. */
int ama10_core_modality_heads_compute(
    ama10_core_modality_heads_t *heads,
    const ama10_core_device_weights_t *weights,
    uint32_t tensor_id,
    uint32_t batch,
    uint32_t time,
    ama10_cl_mem_t hidden,
    ama10_cl_mem_t target,
    ama10_cl_mem_t row_mask,
    ama10_cl_mem_t prediction,
    ama10_cl_mem_t d_hidden,
    ama10_cl_mem_t d_head,
    float *out_loss,
    uint32_t *out_tensor_id);

#ifdef __cplusplus
}
#endif

#endif /* AMA10_CORE_MODALITY_HEADS_H */
