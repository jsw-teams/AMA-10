#ifndef AMA10_CORE_SYNAPTIC_VJP_H
#define AMA10_CORE_SYNAPTIC_VJP_H

#include "ama10_core.h"

#ifdef __cplusplus
extern "C" {
#endif

/* FP32 parameter views of one decoded CORE layer. Shapes:
   edge_base/edge_fast_gain/edge_slow_gain [8192],
   edge_query [8192,32], time_constants [2,1024], threshold [1024].
   These values should be the exact real values used by forward (BF16 weights
   decoded to FP32 by ama10_core_synaptic_vjp_load_params or an equivalent
   checked manifest decoder). */
typedef struct {
    ama10_cl_mem_t edge_base;
    ama10_cl_mem_t edge_fast_gain;
    ama10_cl_mem_t edge_slow_gain;
    ama10_cl_mem_t edge_query;
    ama10_cl_mem_t time_constants;
    ama10_cl_mem_t threshold;
} ama10_core_synaptic_vjp_params_t;

/* Forward-state and output-cotangent views, all FP32:
   z/previous_activity/d_activity [batch,1024], query [batch,32],
   fast/slow/d_next_fast/d_next_slow [batch,8192]. z is the precomputed
   W_in * RMSNorm(hidden) projection. */
typedef struct {
    ama10_cl_mem_t z;
    ama10_cl_mem_t query;
    ama10_cl_mem_t previous_activity;
    ama10_cl_mem_t fast;
    ama10_cl_mem_t slow;
    ama10_cl_mem_t d_activity;
    ama10_cl_mem_t d_next_fast;
    ama10_cl_mem_t d_next_slow;
} ama10_core_synaptic_vjp_inputs_t;

/* Exact local VJP outputs for the sparse node/eligibility dynamics:
   d_z/d_previous_activity/d_activity [batch,1024], d_query [batch,32],
   d_fast/d_slow [batch,8192], d_edge_* [8192], d_edge_query [8192,32],
   d_time_constants [2,1024], d_threshold [1024]. All are FP32 device buffers.
   d_activity is the cotangent of this layer's activity output after combining
   the supplied direct activity cotangent and both trace-output cotangents.
   Parameter gradients are summed across the batch; state/input gradients
   retain the batch dimension. */
typedef struct {
    ama10_cl_mem_t d_z;
    ama10_cl_mem_t d_query;
    ama10_cl_mem_t d_previous_activity;
    ama10_cl_mem_t d_fast;
    ama10_cl_mem_t d_slow;
    ama10_cl_mem_t d_activity;
    ama10_cl_mem_t d_edge_base;
    ama10_cl_mem_t d_edge_fast_gain;
    ama10_cl_mem_t d_edge_slow_gain;
    ama10_cl_mem_t d_edge_query;
    ama10_cl_mem_t d_time_constants;
    ama10_cl_mem_t d_threshold;
} ama10_core_synaptic_vjp_outputs_t;

typedef struct {
    ama10_ocl_ctx_t *ctx;
    ama10_cl_program_t program;
    ama10_cl_kernel_t forward;
    ama10_cl_kernel_t trace_backward;
    ama10_cl_kernel_t node_backward;
    ama10_cl_kernel_t edge_backward;
    ama10_cl_kernel_t previous_backward;
    ama10_cl_kernel_t query_backward;
    ama10_cl_kernel_t parameter_reduce;
    ama10_cl_kernel_t decode_bf16;
    ama10_cl_mem_t source;
    ama10_cl_mem_t target;
    ama10_cl_mem_t incoming_offsets;
    ama10_cl_mem_t incoming_edges;
    ama10_cl_mem_t outgoing_offsets;
    ama10_cl_mem_t outgoing_edges;
    ama10_cl_mem_t activity;
    ama10_cl_mem_t probabilities;
    ama10_cl_mem_t dlogits;
    ama10_cl_mem_t dmessages;
    ama10_cl_mem_t trace_dpre;
    ama10_cl_mem_t trace_dpost;
    ama10_cl_mem_t trace_dbase;
    ama10_cl_mem_t trace_drf;
    ama10_cl_mem_t trace_drs;
    ama10_cl_mem_t trace_dfast;
    ama10_cl_mem_t trace_dslow;
    ama10_cl_mem_t dnode_leak;
    ama10_cl_mem_t dnode_threshold;
    size_t batch_capacity;
    size_t node_batch_bytes;
    size_t edge_batch_bytes;
    size_t query_batch_bytes;
    int initialized;
} ama10_core_synaptic_vjp_t;

int ama10_core_synaptic_vjp_init(ama10_core_synaptic_vjp_t *vjp,
                                 ama10_ocl_ctx_t *ctx,
                                 uint32_t batch_capacity);
void ama10_core_synaptic_vjp_destroy(ama10_core_synaptic_vjp_t *vjp);

/* Decode one layer's six BF16 sparse-dynamics tensors from the validated
   weight payload into caller-owned FP32 device buffers in `params`:
   edge_base/fast_gain/slow_gain [8192], edge_query [8192,32],
   time_constants [2,1024], threshold [1024]. Descriptor shape, dtype, file
   offset, payload bounds, destination capacity and destination aliasing are
   checked before any decode launches. The six destination buffers must be
   distinct from one another, the source payload, and this VJP object's scratch. */
int ama10_core_synaptic_vjp_load_params(
    ama10_core_synaptic_vjp_t *vjp,
    const ama10_core_device_weights_t *weights,
    uint32_t layer,
    const ama10_core_synaptic_vjp_params_t *params);

/* Computes the exact VJP of one CORE local node + edge-trace transition.
   The graph topology is fixed; all forward values and cotangents are device
   buffers. `d_activity` combines direct loss gradient with derivatives routed
   back from next_fast/next_slow. This function does not unroll earlier visible
   events or layers, and it leaves W_in/RMSNorm projection backpropagation to
   the caller via returned d_z. Outputs must be distinct from one another and
   from all inputs/parameters. */
int ama10_core_synaptic_vjp_compute(
    ama10_core_synaptic_vjp_t *vjp,
    uint32_t batch,
    const ama10_core_synaptic_vjp_params_t *params,
    const ama10_core_synaptic_vjp_inputs_t *inputs,
    const ama10_core_synaptic_vjp_outputs_t *outputs);

/* Synthetic OpenCL test: CPU FP64 analytic parity and centered finite
   differences for node, trace, edge, query, and time-constant gradients. */
int ama10_core_synaptic_vjp_self_test(ama10_ocl_ctx_t *ctx,
                                     double *out_max_abs_error,
                                     double *out_max_fd_relative_error,
                                     uint64_t *out_peak_extra_bytes);

#ifdef __cplusplus
}
#endif

#endif /* AMA10_CORE_SYNAPTIC_VJP_H */
