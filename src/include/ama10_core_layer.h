#ifndef AMA10_CORE_LAYER_H
#define AMA10_CORE_LAYER_H

#include "ama10_core.h"
#include "ama10_ocl_kernels.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    ama10_ocl_ctx_t *ctx;
    ama10_ocl_kernels_t *gemm;
    ama10_cl_program_t program;
    ama10_cl_program_t sequence_program;
    ama10_cl_kernel_t rmsnorm;
    ama10_cl_kernel_t node_step;
    ama10_cl_kernel_t trace_step;
    ama10_cl_kernel_t gelu;
    ama10_cl_kernel_t tanh_add;
    ama10_cl_kernel_t sequence_step;
    ama10_cl_mem_t sequence_norm;
    ama10_cl_mem_t sequence_hidden;
    ama10_cl_mem_t sequence_branch;
    ama10_cl_mem_t sequence_ffn;
    ama10_cl_mem_t sequence_activity;
    ama10_cl_mem_t sequence_fast;
    ama10_cl_mem_t sequence_slow;
    ama10_cl_mem_t d_source;
    ama10_cl_mem_t d_target;
    ama10_cl_mem_t d_incoming_offsets;
    ama10_cl_mem_t d_incoming_edges;
    int initialized;
} ama10_core_layer_t;

typedef struct {
    double win_projection_rms;
    double gated_message_rms;
    double threshold_preactivation_rms;
    double active_fraction;
    double activity_rms;
    double wout_residual_rms;
    double gelu_hidden_rms;
    double ffn_residual_rms;
    double final_hidden_rms;
    double inplace_hidden_max_abs;
    double input_hidden_rms;
    double normalized_input_rms;
    double normalized_ffn_input_rms;
    double wout_tanh_saturation_fraction;
    double ffn_tanh_saturation_fraction;
    double activity_max_abs;
    double trace_max_abs;
} ama10_core_layer_diagnostics_t;

int ama10_core_layer_init(ama10_core_layer_t *layer, ama10_ocl_ctx_t *ctx,
                          ama10_ocl_kernels_t *gemm);
void ama10_core_layer_destroy(ama10_core_layer_t *layer);

/* All buffers are device-side FP32 except weights, which are a loaded CORE BF16 payload. */
int ama10_core_layer_forward(ama10_core_layer_t *layer,
                             const ama10_core_device_weights_t *weights,
                             uint32_t layer_index, uint32_t batch_size,
                             ama10_cl_mem_t input_hidden,
                             ama10_cl_mem_t query,
                             ama10_cl_mem_t previous_activity,
                             ama10_cl_mem_t fast_trace,
                             ama10_cl_mem_t slow_trace,
                             ama10_cl_mem_t output_hidden,
                             ama10_cl_mem_t next_activity,
                             ama10_cl_mem_t next_fast_trace,
                             ama10_cl_mem_t next_slow_trace);

/* Causal time scan for one stream: all sequence positions share one recurrent
 * state and are processed in order inside one OpenCL workgroup invocation. */
int ama10_core_layer_forward_sequence(
    ama10_core_layer_t *layer,
    const ama10_core_device_weights_t *weights,
    uint32_t layer_index,
    uint32_t sequence_count,
    ama10_cl_mem_t input_hidden_sequence,
    ama10_cl_mem_t query_sequence,
    ama10_cl_mem_t output_hidden_sequence,
    ama10_cl_mem_t activity_state,
    ama10_cl_mem_t fast_trace_state,
    ama10_cl_mem_t slow_trace_state);

int ama10_core_layer_checkpoint_self_test(ama10_ocl_ctx_t *ctx,
                                          ama10_ocl_kernels_t *gemm,
                                          const char *checkpoint,
                                          double *out_hidden_max_abs,
                                          double *out_activity_max_abs,
                                          double *out_trace_max_abs,
                                          double *out_hidden_rms,
                                          ama10_core_layer_diagnostics_t *out_diagnostics,
                                          uint64_t *out_peak_extra_bytes);

#ifdef __cplusplus
}
#endif
#endif
