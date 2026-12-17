#ifndef AMA10_CORE_BRANCH_OPTIMIZER_H
#define AMA10_CORE_BRANCH_OPTIMIZER_H

#include "ama10_core_residual_vjp.h"
#include "ama10_core_input_projection_vjp.h"
#include "ama10_core_synaptic_vjp.h"

#ifdef __cplusplus
extern "C" {
#endif

enum {
    AMA10_CORE_BRANCH_OPT_WOUT = 0,
    AMA10_CORE_BRANCH_OPT_FFN_UP = 1,
    AMA10_CORE_BRANCH_OPT_FFN_DOWN = 2,
    AMA10_CORE_BRANCH_OPT_W_IN = 3,
    AMA10_CORE_BRANCH_OPT_EDGE_BASE = 4,
    AMA10_CORE_BRANCH_OPT_EDGE_FAST_GAIN = 5,
    AMA10_CORE_BRANCH_OPT_EDGE_SLOW_GAIN = 6,
    AMA10_CORE_BRANCH_OPT_EDGE_QUERY = 7,
    AMA10_CORE_BRANCH_OPT_THRESHOLD = 8,
    AMA10_CORE_BRANCH_OPT_TIME_CONSTANTS = 9,
    AMA10_CORE_BRANCH_OPT_GROUPS = 10
};

/* FP32 parameter-gradient views for the six differentiable sparse-dynamics
 * tensors. Shapes follow ama10_core_synaptic_vjp_outputs_t. */
typedef struct {
    ama10_cl_mem_t edge_base;
    ama10_cl_mem_t edge_fast_gain;
    ama10_cl_mem_t edge_slow_gain;
    ama10_cl_mem_t edge_query;
    ama10_cl_mem_t time_constants;
    ama10_cl_mem_t threshold;
} ama10_core_branch_optimizer_synaptic_grads_t;

typedef struct {
    ama10_ocl_ctx_t *ctx;
    ama10_core_device_weights_t *weights; /* borrowed; candidate payload is updated in place */
    ama10_cl_mem_t payload_buffer;
    ama10_cl_program_t program;
    ama10_cl_kernel_t decode_bf16;
    ama10_cl_kernel_t accumulate_layer;
    ama10_cl_kernel_t adamw_write_bf16;
    ama10_cl_mem_t offsets[AMA10_CORE_BRANCH_OPT_GROUPS];
    ama10_cl_mem_t master[AMA10_CORE_BRANCH_OPT_GROUPS];
    ama10_cl_mem_t moment1[AMA10_CORE_BRANCH_OPT_GROUPS];
    ama10_cl_mem_t moment2[AMA10_CORE_BRANCH_OPT_GROUPS];
    ama10_cl_mem_t accumulated_gradient[AMA10_CORE_BRANCH_OPT_GROUPS];
    ama10_cl_mem_t parameter_gradient_stage[AMA10_CORE_BRANCH_OPT_GROUPS];
    ama10_core_residual_vjp_grads_t layer_gradients;
    ama10_core_input_projection_vjp_grads_t input_projection_gradients;
    ama10_core_branch_optimizer_synaptic_grads_t synaptic_gradients;
    size_t group_elements[AMA10_CORE_BRANCH_OPT_GROUPS];
    size_t layer_elements[AMA10_CORE_BRANCH_OPT_GROUPS];
    size_t group_bytes[AMA10_CORE_BRANCH_OPT_GROUPS];
    size_t stage_bytes[AMA10_CORE_BRANCH_OPT_GROUPS];
    size_t batch_capacity;
    size_t hidden_stage_bytes;
    uint64_t step;
    uint32_t active_group_mask; /* only stored groups receive AdamW/weight decay */
    int initialized;
} ama10_core_branch_optimizer_t;

/* Allocates FP32 master, Adam moments, and accumulated gradients for all 16
 * layers' W_out/FFN-up/FFN-down, W_in, and sparse-dynamics parameter tensors.
 * New optimizer state adds 342,622,208 bytes for four FP32 arrays over the
 * 21,413,888 new parameters, plus 896 bytes of offsets and 5,353,472 bytes of
 * per-layer gradient staging. One additional batch*1024 FP32 buffer stages
 * the input-projection hidden gradient. This state total is independent of
 * checkpoint payload storage. Tensor shape/offset comes from the manifest. */
int ama10_core_branch_optimizer_init(ama10_core_branch_optimizer_t *optimizer,
                                    ama10_ocl_ctx_t *ctx,
                                    ama10_core_device_weights_t *weights,
                                    uint32_t batch_capacity);
void ama10_core_branch_optimizer_destroy(ama10_core_branch_optimizer_t *optimizer);

/* Clears accumulated gradients, reusable staging, and the active-group mask. */
int ama10_core_branch_optimizer_zero_grad(ama10_core_branch_optimizer_t *optimizer);

/* Returns device FP32 outputs to pass to ama10_core_residual_vjp_compute. */
ama10_core_residual_vjp_grads_t *ama10_core_branch_optimizer_gradients(
    ama10_core_branch_optimizer_t *optimizer);

/* Typed staging views to pass directly to the W_in and sparse-dynamics VJPs.
 * input_projection_gradients()->hidden is an independent [batch,1024] output
 * buffer; the caller routes/adds it with residual hidden gradients. */
ama10_core_input_projection_vjp_grads_t *
ama10_core_branch_optimizer_input_projection_gradients(
    ama10_core_branch_optimizer_t *optimizer);
ama10_core_branch_optimizer_synaptic_grads_t *
ama10_core_branch_optimizer_synaptic_gradients(
    ama10_core_branch_optimizer_t *optimizer);

/* Adds the current W_out/up/down staging gradients into one layer's flat slices. */
int ama10_core_branch_optimizer_store_layer_gradient(
    ama10_core_branch_optimizer_t *optimizer, uint32_t layer);
/* Accumulates one layer's W_in gradient or all six sparse-dynamics parameter
 * gradients (which the sparse VJP has already reduced across the batch). */
int ama10_core_branch_optimizer_store_input_projection_layer_gradient(
    ama10_core_branch_optimizer_t *optimizer, uint32_t layer);
int ama10_core_branch_optimizer_store_synaptic_layer_gradient(
    ama10_core_branch_optimizer_t *optimizer, uint32_t layer);

/* Applies one AdamW step only to groups stored since zero_grad(). A stored
 * group remains active even when its accumulated values are zero, so decoupled
 * weight decay still applies there. Defaults: beta1=0.9, beta2=0.999,
 * epsilon=1e-8. */
int ama10_core_branch_optimizer_apply(ama10_core_branch_optimizer_t *optimizer,
                                     float learning_rate,
                                     float weight_decay);

int ama10_core_branch_optimizer_self_test(ama10_ocl_ctx_t *ctx,
                                          double *out_max_abs_error,
                                          uint64_t *out_peak_extra_bytes);

#ifdef __cplusplus
}
#endif

#endif /* AMA10_CORE_BRANCH_OPTIMIZER_H */
