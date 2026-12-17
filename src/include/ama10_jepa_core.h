/* AMA's typed, context-only sparse synaptic core interface. */
#ifndef AMA10_JEPA_CORE_H
#define AMA10_JEPA_CORE_H

#include "ama10_opencl.h"
#include "ama10_ocl_kernels.h"
#include "ama10_synaptic_graph.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define AMA10_JEPA_CELL_NODES 768
#define AMA10_JEPA_GRAPH_NODES 828
#define AMA10_JEPA_GRAPH_EDGES 4836
#define AMA10_JEPA_QUERY_DIMS 8
#define AMA10_JEPA_SKETCH_MAX 64
#define AMA10_JEPA_BPTT_CHECKPOINT_TOKENS 32

typedef enum {
    AMA10_JEPA_TEXT = 0,
    AMA10_JEPA_IMAGE = 1,
    AMA10_JEPA_AUDIO = 2,
    AMA10_JEPA_VIDEO = 3
} ama10_jepa_modality_t;

typedef struct {
    ama10_jepa_modality_t modality;
    uint32_t first_position;
    uint32_t end_position;
    uint32_t horizon;
    uint32_t action;
} ama10_jepa_query_t;

typedef struct {
    ama10_cl_mem_t source, target, incoming_offsets, incoming_edges;
    ama10_cl_mem_t outgoing_offsets, outgoing_edges;
    ama10_cl_mem_t projection, activity, training_activity_cache;
    ama10_cl_mem_t state_fast, state_slow, previous_activity;
    ama10_cl_mem_t state_start_fast, state_start_slow, previous_start_activity;
    ama10_cl_mem_t bptt_checkpoint_fast, bptt_checkpoint_slow;
    ama10_cl_mem_t bptt_chunk_fast, bptt_chunk_slow;
    ama10_cl_mem_t bptt_cotangent_fast, bptt_cotangent_slow;
    ama10_cl_mem_t bptt_terminal_previous_activity;
    ama10_cl_mem_t initial_gradient_fast, initial_gradient_slow;
    ama10_cl_mem_t initial_gradient_previous_activity;
    ama10_cl_mem_t d_activity, d_pre_nodes, gate_fast_grad_batch, gate_slow_grad_batch;
    ama10_cl_mem_t threshold_grad_batch;
    /* Trainable raw logits and thresholds have an untied layer-major layout:
       raw_gate_*[L_syn, E], threshold[L_syn, 828]. Rho is fixed in the kernel. */
    ama10_cl_mem_t gate_fast_raw, gate_slow_raw, threshold;
    int layer_count;
    int batch_capacity;
    int token_capacity;
    int hidden_size;
    int training_cache_enabled;
    int initialized;
} ama10_jepa_core_t;

int ama10_jepa_core_init(ama10_jepa_core_t *core, ama10_ocl_ctx_t *ctx,
                         const ama10_synaptic_graph_t *graph,
                         int batch_capacity, int token_capacity, int hidden_size,
                         int layer_count);
void ama10_jepa_core_destroy(ama10_jepa_core_t *core, ama10_ocl_ctx_t *ctx);
int ama10_jepa_core_reset(ama10_jepa_core_t *core, ama10_ocl_ctx_t *ctx, int batch_size);
int ama10_jepa_core_enable_training_cache(ama10_jepa_core_t *core, ama10_ocl_ctx_t *ctx, int enable);
int ama10_jepa_core_save_state(ama10_jepa_core_t *core, ama10_ocl_ctx_t *ctx,
                               int batch_size, float *out_fast, float *out_slow,
                               float *out_previous_activity);
int ama10_jepa_core_restore_state(ama10_jepa_core_t *core, ama10_ocl_ctx_t *ctx,
                                  int batch_size, const float *fast, const float *slow,
                                  const float *previous_activity);
/* Exact BPTT returns the cotangent at the forward call's initial trace/activity
   state. These values define the explicit boundary gradient for a preceding chunk. */
int ama10_jepa_core_save_initial_gradients(ama10_jepa_core_t *core, ama10_ocl_ctx_t *ctx,
                                           int layer_index, int batch_size,
                                           float *out_fast, float *out_slow,
                                           float *out_previous_activity);

/* input is [B,T,D], wx is BF16 [768,D], wo is BF16 [D,828], output is [B,T,D].
   State advances only from input context activations, never from target/query data. */
int ama10_jepa_context_forward(ama10_jepa_core_t *core, ama10_ocl_ctx_t *ctx,
                               ama10_ocl_kernels_t *kernels,
                               ama10_cl_mem_t input, ama10_cl_mem_t wx, ama10_cl_mem_t wo,
                               ama10_cl_mem_t output, int batch_size, int token_count,
                               int layer_index, int reset_state);
/* FP32 master-weight path used for optimizer/EMA training and deterministic FD checks. */
int ama10_jepa_context_forward_f32(ama10_jepa_core_t *core, ama10_ocl_ctx_t *ctx,
                                   ama10_ocl_kernels_t *kernels,
                                   ama10_cl_mem_t input, ama10_cl_mem_t wx_f32, ama10_cl_mem_t wo_f32,
                                   ama10_cl_mem_t output, int batch_size, int token_count,
                                   int layer_index, int reset_state);

/* Exact reverse-mode backward for one layer's finite context sequence. Uses
   32-token trace checkpoints plus replay, so temporary trace storage is
   O(B*E*(ceil(T/32)+32)), not O(B*T*E). d_output/d_input are [B,T,D], dWx is
   [768,D], dWo is [D,828], gates are [4836], thresholds are [828], and
   parameter gradients are FP32 accumulators. Initial trace/activity cotangents
   are retained by ama10_jepa_core_save_initial_gradients(). */
int ama10_jepa_context_backward(ama10_jepa_core_t *core, ama10_ocl_ctx_t *ctx,
                                ama10_ocl_kernels_t *kernels,
                                ama10_cl_mem_t input, ama10_cl_mem_t wx, ama10_cl_mem_t wo,
                                ama10_cl_mem_t d_output, ama10_cl_mem_t d_input,
                                ama10_cl_mem_t d_wx, ama10_cl_mem_t d_wo,
                                ama10_cl_mem_t d_gate_fast_raw, ama10_cl_mem_t d_gate_slow_raw,
                                ama10_cl_mem_t d_threshold,
                                int batch_size, int token_count, int layer_index,
                                int accumulate_parameter_grads);
int ama10_jepa_context_backward_f32(ama10_jepa_core_t *core, ama10_ocl_ctx_t *ctx,
                                    ama10_ocl_kernels_t *kernels,
                                    ama10_cl_mem_t input, ama10_cl_mem_t wx_f32, ama10_cl_mem_t wo_f32,
                                    ama10_cl_mem_t d_output, ama10_cl_mem_t d_input,
                                    ama10_cl_mem_t d_wx, ama10_cl_mem_t d_wo,
                                    ama10_cl_mem_t d_gate_fast_raw, ama10_cl_mem_t d_gate_slow_raw,
                                    ama10_cl_mem_t d_threshold,
                                    int batch_size, int token_count, int layer_index,
                                    int accumulate_parameter_grads);
/* Injects predictor/JEPA gradients on the final fast/slow trace and final
   activity state. Buffers are row-major [B,E], [B,E], and [B,828]. Passing
   null terminal buffers is equivalent to the standard language-only backward. */
int ama10_jepa_context_backward_terminal(ama10_jepa_core_t *core, ama10_ocl_ctx_t *ctx,
                                         ama10_ocl_kernels_t *kernels,
                                         ama10_cl_mem_t input, ama10_cl_mem_t wx, ama10_cl_mem_t wo,
                                         ama10_cl_mem_t d_output, ama10_cl_mem_t d_input,
                                         ama10_cl_mem_t d_wx, ama10_cl_mem_t d_wo,
                                         ama10_cl_mem_t d_gate_fast_raw, ama10_cl_mem_t d_gate_slow_raw,
                                         ama10_cl_mem_t d_threshold,
                                         ama10_cl_mem_t terminal_d_fast, ama10_cl_mem_t terminal_d_slow,
                                         ama10_cl_mem_t terminal_d_previous_activity,
                                         int batch_size, int token_count, int layer_index,
                                         int accumulate_parameter_grads);
int ama10_jepa_context_backward_terminal_f32(ama10_jepa_core_t *core, ama10_ocl_ctx_t *ctx,
                                              ama10_ocl_kernels_t *kernels,
                                              ama10_cl_mem_t input, ama10_cl_mem_t wx_f32, ama10_cl_mem_t wo_f32,
                                              ama10_cl_mem_t d_output, ama10_cl_mem_t d_input,
                                              ama10_cl_mem_t d_wx, ama10_cl_mem_t d_wo,
                                              ama10_cl_mem_t d_gate_fast_raw, ama10_cl_mem_t d_gate_slow_raw,
                                              ama10_cl_mem_t d_threshold,
                                              ama10_cl_mem_t terminal_d_fast, ama10_cl_mem_t terminal_d_slow,
                                              ama10_cl_mem_t terminal_d_previous_activity,
                                              int batch_size, int token_count, int layer_index,
                                              int accumulate_parameter_grads);

/* Device test for multi-token state visibility and chunk/save/restore equivalence. */
int ama10_jepa_core_sequence_self_test(ama10_ocl_ctx_t *ctx, ama10_ocl_kernels_t *kernels,
                                       double *out_output_max_error,
                                       double *out_state_max_error,
                                       double *out_hub_min_sensitivity);
int ama10_jepa_core_backward_self_test(ama10_ocl_ctx_t *ctx, ama10_ocl_kernels_t *kernels,
                                       double *out_max_relative_error,
                                       double *out_max_absolute_error);

#ifdef __cplusplus
}
#endif
#endif
