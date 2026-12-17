#ifndef AMA10_CORE_PREDICTOR_H
#define AMA10_CORE_PREDICTOR_H

#include "ama10_core.h"
#include "ama10_core_objective.h"

#ifdef __cplusplus
extern "C" {
#endif

/* The predictor head is optimized with MSE plus a detached target-variance
 * matching term. The weight balances the per-coordinate variance penalty
 * against the mean squared latent prediction error. */
#define AMA10_CORE_PREDICTOR_VARIANCE_MATCH_WEIGHT 16.0f

/* Head-only optimizer for the manifest's T_PREDICTOR BF16 [1024,1024] slice.
 * The supplied context/target are device FP32 row-major [batch,1024]. Targets
 * are read-only; all other CORE tensors remain untouched. */
typedef struct {
    ama10_ocl_ctx_t *ctx;
    ama10_core_objective_t objective;
    ama10_cl_program_t program;
    ama10_cl_kernel_t init_master;
    ama10_cl_kernel_t forward_kernel;
    ama10_cl_kernel_t batch_grad;
    ama10_cl_kernel_t adam_writeback;
    ama10_cl_mem_t packed_bf16_weights; /* borrowed; caller owns it */
    ama10_cl_mem_t master_f32;
    ama10_cl_mem_t adam_m_f32;
    ama10_cl_mem_t adam_v_f32;
    ama10_cl_mem_t gradient_f32;
    ama10_cl_mem_t prediction_f32;
    ama10_cl_mem_t d_prediction_f32;
    ama10_cl_mem_t d_context_f32;
    size_t payload_bytes;
    size_t predictor_payload_offset;
    size_t batch_capacity;
    uint64_t optimizer_step;
    int initialized;
} ama10_core_predictor_t;

int ama10_core_predictor_init(ama10_core_predictor_t *predictor,
                              ama10_ocl_ctx_t *ctx,
                              ama10_cl_mem_t packed_bf16_payload,
                              size_t available_payload_bytes,
                              const ama10_core_manifest_t *manifest);
void ama10_core_predictor_destroy(ama10_core_predictor_t *predictor);

/* Synchronous forward. output must hold batch*1024 FP32 values. */
int ama10_core_predictor_forward(ama10_core_predictor_t *predictor,
                                 ama10_cl_mem_t context_f32,
                                 uint32_t batch,
                                 ama10_cl_mem_t output_f32);

/* One AdamW step, H=1. The shared objective combines latent MSE with per-feature
 * matching of online prediction variance to detached target variance. */
int ama10_core_predictor_step(ama10_core_predictor_t *predictor,
                              ama10_cl_mem_t context_f32,
                              ama10_cl_mem_t frozen_target_f32,
                              uint32_t batch,
                              float learning_rate,
                              float weight_decay,
                              float prediction_variance_weight,
                              float *out_pre_update_loss);

/* Same AdamW update with a batch-relative cosine/log-sum-exp pairing term.
 * This preserves the original step API and targets; only online predictions
 * receive gradients. `contrastive_temperature` must be positive. */
int ama10_core_predictor_step_relational(
    ama10_core_predictor_t *predictor,
    ama10_cl_mem_t context_f32,
    ama10_cl_mem_t frozen_target_f32,
    uint32_t batch,
    float learning_rate,
    float weight_decay,
    float prediction_variance_weight,
    float contrastive_weight,
    float contrastive_temperature,
    float *out_pre_update_loss);

/* Synthetic-only OpenCL test: manifest-relative import, C reference/FD,
 * same-batch loss decrease, finite master parameters, and allocation cleanup.
 * Does not open or write any checkpoint. */
int ama10_core_predictor_self_test(ama10_ocl_ctx_t *ctx,
                                  double *out_max_gradient_abs_error,
                                  double *out_mse_before,
                                  double *out_mse_after);

#ifdef __cplusplus
}
#endif
#endif
