/*
 * AMA external-prediction JEPA objective.
 * Pure C11 host API; tensor storage and predictor parameters belong to caller.
 */
#ifndef AMA10_JEPA_OBJECTIVE_H
#define AMA10_JEPA_OBJECTIVE_H

#include "ama10_opencl.h"

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define AMA10_JEPA_MAX_WIDTH 1024

typedef struct ama10_jepa_objective ama10_jepa_objective_t;

typedef enum {
    AMA10_JEPA_TARGET_GRADIENT_DETACHED = 0,
    AMA10_JEPA_TARGET_GRADIENT_SYMMETRIC = 1
} ama10_jepa_target_gradient_mode_t;

typedef struct {
    size_t rows;
    size_t width;
    size_t padded_width;
    size_t sketch_rank;
    float prediction_loss;
    float variance_loss;
    float covariance_loss;
    float anti_collapse_loss;
    int anti_collapse_skipped;
} ama10_jepa_objective_result_t;

typedef struct {
    double max_forward_normalized_error;
    double max_gradient_normalized_error;
    double max_sampled_centered_fd_normalized_error;
} ama10_jepa_objective_test_metrics_t;

/* Reusable OpenCL workspace for D in [2,1024], with R=min(64,nextpow2(D)).
   Collapse pressure uses direct per-coordinate variance over all D channels;
   the R-dimensional Walsh view is reserved for a compact covariance penalty. */
int ama10_jepa_objective_init(ama10_jepa_objective_t **out_objective,
                              ama10_ocl_ctx_t *ctx,
                              size_t max_rows,
                              size_t width);
void ama10_jepa_objective_destroy(ama10_jepa_objective_t **objective);

/*
 * External-prediction interface, all tensors row-major [N,D]:
 *   prediction: output of caller-owned QCPS/predictor
 *   online_reg_view: online representation used only by variance/covariance loss
 *   target: teacher or online target representation, supplied by caller
 *   d_prediction: exact derivative of mean squared prediction loss
 *
 * The objective is mean((prediction-target)^2). In DETACHED mode, the target
 * branch gradient is defined as zero; this mode does not implement or imply EMA.
 * In SYMMETRIC mode, backward returns d_target=-d_prediction. The caller owns
 * any target-weight update policy. The anti-collapse derivative is always
 * returned separately for online_reg_view. If target and online_reg_view alias,
 * the caller must add both returned gradients before propagating to that tensor.
 *
 * Forward accepts no predictor weights and owns no prediction head. It caches
 * borrowed buffers until backward. A handle is single-flight and not thread-safe.
 */
int ama10_jepa_objective_forward(ama10_jepa_objective_t *objective,
                                 size_t rows,
                                 ama10_jepa_target_gradient_mode_t target_gradient_mode,
                                 ama10_cl_mem_t prediction,
                                 ama10_cl_mem_t online_reg_view,
                                 ama10_cl_mem_t target,
                                 ama10_cl_mem_t d_prediction,
                                 ama10_jepa_objective_result_t *out_result);

/*
 * All output buffers are overwritten. d_target and d_online_reg_view are
 * independent [N,D] outputs. Caller applies loss/GA scaling through d_prediction.
 */
int ama10_jepa_objective_backward(ama10_jepa_objective_t *objective,
                                  ama10_cl_mem_t d_target,
                                  ama10_cl_mem_t d_online_reg_view);

/* Host FP32 reference for the complete loss and all three branch gradients. */
int ama10_jepa_objective_cpu_reference(size_t rows, size_t width,
                                       ama10_jepa_target_gradient_mode_t target_gradient_mode,
                                       const float *prediction,
                                       const float *online_reg_view,
                                       const float *target,
                                       float *d_prediction,
                                       float *d_target,
                                       float *d_online_reg_view,
                                       ama10_jepa_objective_result_t *out_result);

/* OpenCL/CPU all-element parity, both target modes, N=1, and sampled centered FD. */
int ama10_jepa_objective_self_test(ama10_ocl_ctx_t *ctx,
                                   ama10_jepa_objective_test_metrics_t *out_metrics);

#ifdef __cplusplus
}
#endif

#endif
