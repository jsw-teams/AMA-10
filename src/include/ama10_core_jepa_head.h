#ifndef AMA10_CORE_JEPA_HEAD_H
#define AMA10_CORE_JEPA_HEAD_H

#include "ama10_core_joint_optimizer.h"
#include "ama10_core_objective.h"
#include "ama10_ocl_kernels.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Shared BF16 latent predictor with the relational JEPA objective. The
 * prediction and d_prediction scratch are [max_rows,1024] FP32; max_rows is
 * bounded by the objective's 256-row contrastive limit. */
typedef struct {
    ama10_ocl_ctx_t *ctx;
    ama10_ocl_kernels_t *gemm;
    ama10_core_objective_t objective;
    ama10_cl_program_t program;
    ama10_cl_kernel_t validate;
    ama10_cl_kernel_t scale_context_gradient;
    ama10_cl_mem_t prediction;
    ama10_cl_mem_t d_prediction;
    ama10_cl_mem_t validation_status;
    uint32_t max_rows;
    size_t matrix_bytes;
    size_t validation_status_bytes;
    size_t predictor_payload_element_offset;
    int objective_ready;
    int initialized;
} ama10_core_jepa_head_t;

int ama10_core_jepa_head_init(ama10_core_jepa_head_t *head,
                              ama10_ocl_ctx_t *ctx,
                              ama10_ocl_kernels_t *gemm,
                              uint32_t max_rows);
void ama10_core_jepa_head_destroy(ama10_core_jepa_head_t *head);

/* Computes T_PREDICTOR(contexts), the JEPA objective, and both exact VJPs.
 * `contexts`, `target_latents`, and `d_context_out` are distinct device FP32
 * [rows,1024] buffers. `d_context_out` is overwritten with the objective's
 * direct context gradient plus d_prediction*T_PREDICTOR^T. Predictor weight
 * gradients are accumulated with beta=1 into the joint optimizer's manifest
 * T_PREDICTOR gradient view, then that descriptor is marked active. */
int ama10_core_jepa_head_compute(
    ama10_core_jepa_head_t *head,
    const ama10_core_device_weights_t *weights,
    ama10_cl_mem_t contexts,
    ama10_cl_mem_t target_latents,
    uint32_t rows,
    float variance_floor,
    float prediction_variance_weight,
    float contrastive_weight,
    float temperature,
    ama10_core_joint_optimizer_t *optimizer,
    ama10_cl_mem_t d_context_out,
    float *out_loss);

/* Weighted form for joint multitask windows. The objective's d_context and
 * predictor dW are both scaled by objective_weight before returning/accumulating. */
int ama10_core_jepa_head_compute_weighted(
    ama10_core_jepa_head_t *head,
    const ama10_core_device_weights_t *weights,
    ama10_cl_mem_t contexts,
    ama10_cl_mem_t target_latents,
    uint32_t rows,
    float variance_floor,
    float prediction_variance_weight,
    float contrastive_weight,
    float temperature,
    float objective_weight,
    ama10_core_joint_optimizer_t *optimizer,
    ama10_cl_mem_t d_context_out,
    float *out_loss);

/* Device test of the integrated forward/objective/backward path. It uses a
 * 4 MiB synthetic predictor gradient view rather than the full optimizer.
 * If compute() fails, the test returns -100 + its compute() error code. */
int ama10_core_jepa_head_self_test(ama10_ocl_ctx_t *ctx,
                                   ama10_ocl_kernels_t *gemm,
                                   double *out_max_weight_gradient_error,
                                   double *out_max_context_gradient_error,
                                   float *out_loss);

#ifdef __cplusplus
}
#endif

#endif /* AMA10_CORE_JEPA_HEAD_H */
