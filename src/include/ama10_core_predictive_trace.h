#ifndef AMA10_CORE_PREDICTIVE_TRACE_H
#define AMA10_CORE_PREDICTIVE_TRACE_H

#include "ama10_core.h"

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define AMA10_CORE_PREDICTIVE_TRACE_WIDTH AMA10_CORE_WIDTH
#define AMA10_CORE_PREDICTIVE_TRACE_INPUT_WIDTH (2u * AMA10_CORE_WIDTH)

/* Byte/event-scale predictive state used by the dynamic-cell router. The
 * event at t is compared with state carried from t-1 before either trace is
 * updated. Parameters are unconstrained logits; sigmoid maps them to stable
 * per-feature time constants in (0,1). */
typedef struct {
    float fast_logit[AMA10_CORE_WIDTH];
    float slow_logit[AMA10_CORE_WIDTH];
} ama10_core_predictive_trace_params_t;

typedef struct {
    float fast[AMA10_CORE_WIDTH];
    float slow[AMA10_CORE_WIDTH];
} ama10_core_predictive_trace_state_t;

typedef struct {
    float fast_logit[AMA10_CORE_WIDTH];
    float slow_logit[AMA10_CORE_WIDTH];
} ama10_core_predictive_trace_gradient_t;

typedef struct {
    ama10_ocl_ctx_t *ctx;
    ama10_cl_program_t program;
    ama10_cl_kernel_t forward;
    ama10_cl_kernel_t backward;
    ama10_cl_mem_t fast_logits;
    ama10_cl_mem_t slow_logits;
    ama10_cl_mem_t router_inputs;
    ama10_cl_mem_t fast_tape;
    ama10_cl_mem_t slow_tape;
    ama10_cl_mem_t d_router_inputs;
    ama10_cl_mem_t d_features;
    ama10_cl_mem_t terminal_fast_cotangent;
    ama10_cl_mem_t terminal_slow_cotangent;
    ama10_cl_mem_t initial_fast_cotangent;
    ama10_cl_mem_t initial_slow_cotangent;
    ama10_cl_mem_t fast_logit_gradient;
    ama10_cl_mem_t slow_logit_gradient;
    uint32_t max_events;
    uint32_t forward_length;
    ama10_cl_mem_t forward_features;
    float forward_fast_logit[AMA10_CORE_WIDTH];
    float forward_slow_logit[AMA10_CORE_WIDTH];
    size_t vector_bytes;
    size_t router_bytes;
    size_t tape_bytes;
    size_t initialized;
    int parameters_bound; /* fixed read-only inference parameters are resident */
} ama10_core_predictive_trace_t;

void ama10_core_predictive_trace_params_default(
    ama10_core_predictive_trace_params_t *params);
void ama10_core_predictive_trace_state_reset(
    ama10_core_predictive_trace_state_t *state);

int ama10_core_predictive_trace_forward_cpu(
    const ama10_core_predictive_trace_params_t *params,
    ama10_core_predictive_trace_state_t *state,
    const float *features, uint32_t event_count, float *router_inputs);

/* Exact VJP of the explicitly defined recurrence, including gradients through
 * both trace states across the complete block. `terminal_state_gradient` is
 * dL/df_T, dL/ds_T; output initial_state_gradient is the cotangent to pass to
 * the preceding block. Parameter gradients are for decay logits. */
int ama10_core_predictive_trace_backward_cpu(
    const ama10_core_predictive_trace_params_t *params,
    const ama10_core_predictive_trace_state_t *initial_state,
    const float *features, uint32_t event_count,
    const float *d_router_inputs,
    const ama10_core_predictive_trace_state_t *terminal_state_gradient,
    float *d_features,
    ama10_core_predictive_trace_state_t *initial_state_gradient,
    ama10_core_predictive_trace_gradient_t *parameter_gradient);

int ama10_core_predictive_trace_init(
    ama10_core_predictive_trace_t *trace,
    ama10_ocl_ctx_t *ctx, uint32_t max_events);
void ama10_core_predictive_trace_destroy(
    ama10_core_predictive_trace_t *trace);

/* Keeps decay logits resident for inference. Forward calls reuse these values
 * until unbind; default training behavior remains per-call parameter upload. */
int ama10_core_predictive_trace_bind_params(
    ama10_core_predictive_trace_t *trace,
    const ama10_core_predictive_trace_params_t *params);
void ama10_core_predictive_trace_unbind_params(
    ama10_core_predictive_trace_t *trace);

/* Input and returned router buffer are device FP32 arrays. The host state is
 * updated to the final state. The router buffer remains valid until the next
 * call on this workspace. */
int ama10_core_predictive_trace_forward_opencl(
    ama10_core_predictive_trace_t *trace,
    const ama10_core_predictive_trace_params_t *params,
    ama10_core_predictive_trace_state_t *state,
    ama10_cl_mem_t features, uint32_t event_count,
    ama10_cl_mem_t *out_router_inputs);

/* Device-resident VJP for training pipelines. Both input buffers and the
 * returned d_features buffer remain on the OpenCL device; only the 2*WIDTH
 * recurrent-state cotangent and 2*WIDTH decay-logit gradient are copied to
 * host memory. The returned d_features handle belongs to this workspace and
 * remains valid until its next backward call or destroy. */
int ama10_core_predictive_trace_backward_device(
    ama10_core_predictive_trace_t *trace,
    const ama10_core_predictive_trace_params_t *params,
    ama10_cl_mem_t features_device,
    ama10_cl_mem_t d_router_inputs_device,
    uint32_t event_count,
    const ama10_core_predictive_trace_state_t *terminal_state_gradient,
    ama10_cl_mem_t *out_d_features_device,
    ama10_core_predictive_trace_state_t *initial_state_gradient,
    ama10_core_predictive_trace_gradient_t *parameter_gradient);

/* Backward applies to the most recent matching forward call. d_router_inputs
 * is host FP32 [T,2048]; d_features and all returned cotangents are host
 * arrays. Gradients cross host-checkpointed chunks through the state VJP. */
int ama10_core_predictive_trace_backward_opencl(
    ama10_core_predictive_trace_t *trace,
    const ama10_core_predictive_trace_params_t *params,
    ama10_cl_mem_t features, uint32_t event_count,
    const float *d_router_inputs,
    const ama10_core_predictive_trace_state_t *terminal_state_gradient,
    float *d_features,
    ama10_core_predictive_trace_state_t *initial_state_gradient,
    ama10_core_predictive_trace_gradient_t *parameter_gradient);

/* CPU/OpenCL parity, finite-difference VJP, and no-detach chunk composition. */
int ama10_core_predictive_trace_self_test(
    ama10_ocl_ctx_t *ctx, double *out_max_forward_error,
    double *out_max_vjp_error, double *out_max_finite_difference_error);

#ifdef __cplusplus
}
#endif

#endif /* AMA10_CORE_PREDICTIVE_TRACE_H */
