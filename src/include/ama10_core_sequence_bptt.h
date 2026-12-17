#ifndef AMA10_CORE_SEQUENCE_BPTT_H
#define AMA10_CORE_SEQUENCE_BPTT_H

#include "ama10_core_joint_optimizer.h"
#include "ama10_core_model.h"
#include "ama10_core_input_projection_vjp.h"
#include "ama10_core_residual_vjp.h"
#include "ama10_core_synaptic_vjp.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Recompute-based sequence BPTT workspace. Activation memory depends on
 * chunk_size and ceil(sequence_capacity/chunk_size), not sequence length. */
typedef struct {
    ama10_ocl_ctx_t *ctx;
    ama10_ocl_kernels_t *gemm;
    ama10_core_model_t model;
    ama10_core_residual_vjp_t residual_vjp;
    ama10_core_input_projection_vjp_t input_vjp;
    ama10_core_synaptic_vjp_t synaptic_vjp;
    ama10_core_synaptic_vjp_params_t synaptic_params_by_layer[AMA10_CORE_LAYERS];
    ama10_core_synaptic_vjp_inputs_t synaptic_inputs;
    ama10_core_synaptic_vjp_outputs_t synaptic_outputs;
    ama10_core_residual_vjp_grads_t residual_grads;
    ama10_core_input_projection_vjp_grads_t projection_grads;
    ama10_cl_program_t program;
    ama10_cl_kernel_t gather;
    ama10_cl_kernel_t add;
    ama10_cl_kernel_t accumulate;
    ama10_cl_mem_t chunk_hidden;
    ama10_cl_mem_t chunk_activity;
    ama10_cl_mem_t chunk_fast;
    ama10_cl_mem_t chunk_slow;
    ama10_cl_mem_t stage_hidden;
    ama10_cl_mem_t stage_activity;
    ama10_cl_mem_t stage_fast;
    ama10_cl_mem_t stage_slow;
    ama10_cl_mem_t boundary_activity;
    ama10_cl_mem_t boundary_fast;
    ama10_cl_mem_t boundary_slow;
    ama10_cl_mem_t event_input;
    ama10_cl_mem_t event_query;
    ama10_cl_mem_t event_output;
    ama10_cl_mem_t hidden;
    ama10_cl_mem_t activity;
    ama10_cl_mem_t previous_activity;
    ama10_cl_mem_t fast_input;
    ama10_cl_mem_t slow_input;
    ama10_cl_mem_t projection;
    ama10_cl_mem_t d_projection;
    ama10_cl_mem_t projection_hidden_gradient;
    ama10_cl_mem_t direct_activity;
    ama10_cl_mem_t d_query;
    ama10_cl_mem_t d_fast;
    ama10_cl_mem_t d_slow;
    ama10_cl_mem_t d_activity;
    ama10_cl_mem_t hidden_gradient[2];
    ama10_cl_mem_t query_gradient_accum[2];
    ama10_cl_mem_t residual_hidden_gradient;
    ama10_cl_mem_t carry_activity[AMA10_CORE_LAYERS];
    ama10_cl_mem_t carry_fast[AMA10_CORE_LAYERS];
    ama10_cl_mem_t carry_slow[AMA10_CORE_LAYERS];
    ama10_cl_mem_t parameter_gradient[AMA10_CORE_LAYER_TENSORS];
    uint32_t sequence_capacity;
    uint32_t chunk_size;
    uint32_t chunk_capacity;
    uint32_t forward_length;
    ama10_cl_mem_t forward_payload;
    ama10_cl_mem_t forward_inputs;
    ama10_cl_mem_t forward_queries;
    uint8_t forward_table_sha256[32];
    size_t width_bytes;
    size_t node_bytes;
    size_t edge_bytes;
    size_t query_bytes;
    size_t chunk_hidden_bytes;
    size_t chunk_activity_bytes;
    size_t chunk_trace_bytes;
    size_t boundary_node_bytes;
    size_t boundary_trace_bytes;
    int model_ready;
    int residual_ready;
    int input_ready;
    int synaptic_ready;
    int forward_ready;
    int initialized;
} ama10_core_sequence_bptt_t;

/* sequence_capacity is capped by caller intent (for example 4096); chunk_size
 * controls activation replay storage (for example 32). All activations and
 * optimizer state remain on the supplied OpenCL device. */
int ama10_core_sequence_bptt_init(ama10_core_sequence_bptt_t *bptt,
                                 ama10_ocl_ctx_t *ctx,
                                 ama10_ocl_kernels_t *gemm,
                                 uint32_t sequence_capacity,
                                 uint32_t chunk_size);
void ama10_core_sequence_bptt_destroy(ama10_core_sequence_bptt_t *bptt);

/* Inputs/queries/outputs are device FP32 buffers with rows
 * [sequence_length,1024], [sequence_length,32], [sequence_length,1024].
 * Forward stores only chunk activations and chunk-start synaptic states. */
int ama10_core_sequence_bptt_forward(
    ama10_core_sequence_bptt_t *bptt,
    const ama10_core_device_weights_t *weights,
    uint32_t sequence_length,
    ama10_cl_mem_t inputs,
    ama10_cl_mem_t queries,
    ama10_cl_mem_t outputs);

/* Exact recurrent-state bridge for host-checkpointed streams. State is packed
 * per layer as [activity(1024), fast(8192), slow(8192)] FP32 values. The
 * packed count is AMA10_CORE_LAYERS*(AMA10_CORE_NODES+2*AMA10_CORE_EDGES).
 * These APIs preserve the current online model state; no position or layer
 * state is truncated. */
size_t ama10_core_sequence_bptt_state_float_count(void);
int ama10_core_sequence_bptt_state_export(
    ama10_core_sequence_bptt_t *bptt,
    float *host_state,
    size_t host_state_floats);
int ama10_core_sequence_bptt_state_import(
    ama10_core_sequence_bptt_t *bptt,
    const float *host_state,
    size_t host_state_floats);

/* Stateful forward begins from the supplied exact recurrent state, recomputes
 * its internal chunk checkpoints, and exports the exact final recurrent state.
 * `state_floats` must equal state_float_count() for both arrays. */
int ama10_core_sequence_bptt_forward_stateful(
    ama10_core_sequence_bptt_t *bptt,
    const ama10_core_device_weights_t *weights,
    uint32_t sequence_length,
    ama10_cl_mem_t inputs,
    ama10_cl_mem_t queries,
    ama10_cl_mem_t outputs,
    const float *host_initial_state,
    size_t state_floats,
    float *host_final_state);

/* Seed/return the exact cotangent of recurrent boundary state. Cotangent
 * layout matches state_import/export. Passing NULL seed means zero terminal
 * cotangent; passing NULL output discards the incoming-state cotangent. */
int ama10_core_sequence_bptt_cotangent_export(
    ama10_core_sequence_bptt_t *bptt,
    float *host_cotangent,
    size_t host_cotangent_floats);
int ama10_core_sequence_bptt_cotangent_import(
    ama10_core_sequence_bptt_t *bptt,
    const float *host_cotangent,
    size_t host_cotangent_floats);

/* Replays chunks in reverse from saved boundary states, computes exact
 * event/layer cotangents, adds each parameter slice into joint_optimizer's
 * gradient view and marks it active with store_tensor(). The caller must keep
 * weights and input/query values unchanged between forward and backward and
 * zero the joint optimizer gradients before the accumulation window. */
int ama10_core_sequence_bptt_backward(
    ama10_core_sequence_bptt_t *bptt,
    const ama10_core_device_weights_t *weights,
    uint32_t sequence_length,
    ama10_cl_mem_t inputs,
    ama10_cl_mem_t queries,
    ama10_cl_mem_t d_outputs,
    ama10_core_joint_optimizer_t *optimizer,
    ama10_cl_mem_t d_inputs,
    ama10_cl_mem_t d_queries);

/* Stateful counterpart to backward(). It seeds reverse replay with the
 * cotangent arriving from the following outer segment and exports the
 * cotangent of this segment's incoming state for the preceding segment. */
int ama10_core_sequence_bptt_backward_stateful(
    ama10_core_sequence_bptt_t *bptt,
    const ama10_core_device_weights_t *weights,
    uint32_t sequence_length,
    ama10_cl_mem_t inputs,
    ama10_cl_mem_t queries,
    ama10_cl_mem_t d_outputs,
    ama10_core_joint_optimizer_t *optimizer,
    ama10_cl_mem_t d_inputs,
    ama10_cl_mem_t d_queries,
    const float *host_final_state_cotangent,
    size_t state_cotangent_floats,
    float *host_initial_state_cotangent);

/* C reference check for the exact 16-layer query-cotangent accumulation
 * kernel used by backward(); max absolute error is returned to the caller. */
int ama10_core_sequence_bptt_query_accum_self_test(
    ama10_core_sequence_bptt_t *bptt,
    double *out_max_abs_error);

#ifdef __cplusplus
}
#endif

#endif /* AMA10_CORE_SEQUENCE_BPTT_H */
