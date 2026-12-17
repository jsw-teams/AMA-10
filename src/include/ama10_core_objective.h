#ifndef AMA10_CORE_OBJECTIVE_H
#define AMA10_CORE_OBJECTIVE_H

#include "ama10_opencl.h"

#include <stddef.h>
#include <stdint.h>

typedef struct {
    ama10_ocl_ctx_t *ctx;
    ama10_cl_program_t program;
    ama10_cl_kernel_t prediction;
    ama10_cl_kernel_t variance;
    ama10_cl_kernel_t prediction_variance;
    ama10_cl_kernel_t relational;
    ama10_cl_kernel_t reduce;
    ama10_cl_mem_t prediction_terms;
    ama10_cl_mem_t variance_terms;
    ama10_cl_mem_t contrastive_terms;
    size_t prediction_capacity;
    size_t variance_capacity;
    size_t contrastive_capacity;
    int initialized;
} ama10_core_objective_t;

int ama10_core_objective_init(ama10_core_objective_t *objective,
                              ama10_ocl_ctx_t *ctx);
void ama10_core_objective_destroy(ama10_core_objective_t *objective);
/* Requires batch >= 2; gradient outputs must be distinct from each other and inputs. */
int ama10_core_objective_compute(ama10_core_objective_t *objective,
                                 ama10_cl_mem_t prediction,
                                 ama10_cl_mem_t target,
                                 ama10_cl_mem_t online_context,
                                 ama10_cl_mem_t d_prediction,
                                 ama10_cl_mem_t d_online_context,
                                 uint32_t batch, uint32_t horizons,
                                 uint32_t width, float variance_floor,
                                 float *out_loss);
/* Extended JEPA objective. In addition to prediction MSE and the optional
 * online-context variance floor, `prediction_variance_weight` penalizes each
 * latent coordinate when online prediction batch variance falls below the
 * detached target batch variance. Its gradient is accumulated into
 * d_prediction. A weight of zero is equivalent to compute(). */
int ama10_core_objective_compute_ex(ama10_core_objective_t *objective,
                                    ama10_cl_mem_t prediction,
                                    ama10_cl_mem_t target,
                                    ama10_cl_mem_t online_context,
                                    ama10_cl_mem_t d_prediction,
                                    ama10_cl_mem_t d_online_context,
                                    uint32_t batch, uint32_t horizons,
                                    uint32_t width, float variance_floor,
                                    float prediction_variance_weight,
                                    float *out_loss);
/* Relational predictive objective. Adds row-wise paired retrieval likelihood
 * over cosine similarities between online predictions and detached targets.
 * Each row's matching target is the positive; other target rows in the same
 * minibatch are negatives. The term is stable log-sum-exp cross entropy of
 * cosine/temperature and contributes an exact gradient to d_prediction.
 * Requires 2 <= batch*horizons <= 256, contrastive_weight >= 0 and temperature
 * > 0. A zero weight is identical to compute_ex(). */
int ama10_core_objective_compute_relational(
    ama10_core_objective_t *objective,
    ama10_cl_mem_t prediction,
    ama10_cl_mem_t target,
    ama10_cl_mem_t online_context,
    ama10_cl_mem_t d_prediction,
    ama10_cl_mem_t d_online_context,
    uint32_t batch, uint32_t horizons, uint32_t width,
    float variance_floor, float prediction_variance_weight,
    float contrastive_weight, float temperature, float *out_loss);
int ama10_core_objective_self_test(ama10_ocl_ctx_t *ctx,
                                  double *out_loss_error,
                                  double *out_gradient_error);

#endif
