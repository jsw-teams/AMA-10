#ifndef AMA10_CORE_EVENT_BPTT_H
#define AMA10_CORE_EVENT_BPTT_H

#include "ama10_core_branch_optimizer.h"
#include "ama10_core_vision_train.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Full reverse pass through the ordered visible-patch events and CORE layers.
 * The implementation processes one record at a time to preserve exact
 * variable-length state semantics while reusing batch-one OpenCL VJPs. */
typedef struct {
    ama10_ocl_ctx_t *ctx;
    ama10_ocl_kernels_t *gemm;
    ama10_core_residual_vjp_t residual_vjp;
    ama10_core_input_projection_vjp_t input_vjp;
    ama10_core_synaptic_vjp_t synaptic_vjp;
    ama10_core_synaptic_vjp_params_t synaptic_params;
    ama10_core_synaptic_vjp_inputs_t synaptic_inputs;
    ama10_core_synaptic_vjp_outputs_t synaptic_outputs;
    ama10_cl_program_t program;
    ama10_cl_kernel_t gather;
    ama10_cl_kernel_t add;
    ama10_cl_mem_t hidden;
    ama10_cl_mem_t activity;
    ama10_cl_mem_t query;
    ama10_cl_mem_t previous_activity;
    ama10_cl_mem_t fast_input;
    ama10_cl_mem_t slow_input;
    ama10_cl_mem_t projection;
    ama10_cl_mem_t d_projection;
    ama10_cl_mem_t direct_activity;
    ama10_cl_mem_t d_query;
    ama10_cl_mem_t d_previous_activity;
    ama10_cl_mem_t d_fast;
    ama10_cl_mem_t d_slow;
    ama10_cl_mem_t d_activity;
    ama10_cl_mem_t residual_hidden_gradient;
    ama10_cl_mem_t hidden_gradient[2];
    ama10_cl_mem_t carry_activity[AMA10_CORE_LAYERS];
    ama10_cl_mem_t carry_fast[AMA10_CORE_LAYERS];
    ama10_cl_mem_t carry_slow[AMA10_CORE_LAYERS];
    size_t width_bytes;
    size_t node_bytes;
    size_t edge_bytes;
    size_t query_bytes;
    int residual_ready;
    int input_ready;
    int synaptic_ready;
    int initialized;
} ama10_core_event_bptt_t;

int ama10_core_event_bptt_init(ama10_core_event_bptt_t *bptt,
                               ama10_ocl_ctx_t *ctx,
                               ama10_ocl_kernels_t *gemm);
void ama10_core_event_bptt_destroy(ama10_core_event_bptt_t *bptt);

/* Accumulates the gradient of a JEPA context objective into the already
 * zeroed branch optimizer. `d_context` is [batch,1024]. The tape must follow
 * ama10_core_vision_event_tape_t layout and each event count must be 1..4.
 * Residual/FFN gradients are accumulated only at each record's final event;
 * W_in and sparse-dynamics gradients include all events. Does not apply the
 * optimizer or mutate model weights. */
int ama10_core_event_bptt_run(
    ama10_core_event_bptt_t *bptt,
    const ama10_core_device_weights_t *weights,
    const ama10_core_vision_event_tape_t *tape,
    uint32_t batch,
    ama10_cl_mem_t d_context,
    ama10_core_branch_optimizer_t *optimizer);

#ifdef __cplusplus
}
#endif

#endif /* AMA10_CORE_EVENT_BPTT_H */
