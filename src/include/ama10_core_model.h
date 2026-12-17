#ifndef AMA10_CORE_MODEL_H
#define AMA10_CORE_MODEL_H

#include "ama10_core_layer.h"

typedef struct {
    ama10_core_layer_t layer;
    ama10_ocl_ctx_t *ctx;
    uint32_t batch_capacity;
    size_t hidden_bytes;
    size_t node_bytes;
    size_t edge_bytes;
    ama10_cl_mem_t hidden_scratch[2];
    ama10_cl_mem_t sequence_hidden[2];
    ama10_cl_mem_t activity[AMA10_CORE_LAYERS];
    ama10_cl_mem_t activity_next[AMA10_CORE_LAYERS];
    ama10_cl_mem_t fast[AMA10_CORE_LAYERS];
    ama10_cl_mem_t fast_next[AMA10_CORE_LAYERS];
    ama10_cl_mem_t slow[AMA10_CORE_LAYERS];
    ama10_cl_mem_t slow_next[AMA10_CORE_LAYERS];
    int initialized;
} ama10_core_model_t;

int ama10_core_model_init(ama10_core_model_t *model, ama10_ocl_ctx_t *ctx,
                          ama10_ocl_kernels_t *gemm, uint32_t batch_capacity);
void ama10_core_model_destroy(ama10_core_model_t *model);
int ama10_core_model_reset(ama10_core_model_t *model);
int ama10_core_model_forward_event(ama10_core_model_t *model,
                                   const ama10_core_device_weights_t *weights,
                                   uint32_t batch_size,
                                   ama10_cl_mem_t input_event,
                                   ama10_cl_mem_t query,
                                   ama10_cl_mem_t output_state);
/* Sequentially scans up to 128 causal positions through every layer. Unlike
 * `batch_size`, sequence_count denotes time positions that share recurrent
 * activity and synaptic traces. One layer kernel handles the whole segment. */
int ama10_core_model_forward_event_sequence(
    ama10_core_model_t *model,
    const ama10_core_device_weights_t *weights,
    uint32_t sequence_count,
    ama10_cl_mem_t input_event_sequence,
    ama10_cl_mem_t query_sequence,
    ama10_cl_mem_t output_state_sequence);
/* Compares the causal sequence kernel with repeated one-event reference
 * execution at lengths 1, 16, and 128 using caller-provided device inputs. */
int ama10_core_model_sequence_parity_self_test(
    ama10_ocl_ctx_t *ctx,
    ama10_ocl_kernels_t *gemm,
    const ama10_core_device_weights_t *weights,
    ama10_cl_mem_t real_input_sequence,
    ama10_cl_mem_t real_query_sequence,
    double *out_max_abs,
    double *out_rms_error);
/* Training variant that records each layer's hidden input and post-synaptic
   activity for the latest event into caller-owned FP32 buffers laid out as
   [layer,batch,width]. Each buffer must hold LAYERS*batch*WIDTH floats and be
   distinct from all model inputs, outputs, and the other tape buffer. */
int ama10_core_model_forward_event_tape(
    ama10_core_model_t *model,
    const ama10_core_device_weights_t *weights,
    uint32_t batch_size,
    ama10_cl_mem_t input_event,
    ama10_cl_mem_t query,
    ama10_cl_mem_t output_state,
    ama10_cl_mem_t layer_hidden_inputs,
    ama10_cl_mem_t layer_activities);
/* Full one-event training tape. In addition to hidden inputs and post-event
   activities, records the post-event fast/slow traces. Layouts are
   [layer,batch,width], [layer,batch,nodes], and [layer,batch,edges]. The
   trace rows contain the state produced by this event (the same state that
   becomes the next event's input after the model swaps its state buffers). */
int ama10_core_model_forward_event_state_tape(
    ama10_core_model_t *model,
    const ama10_core_device_weights_t *weights,
    uint32_t batch_size,
    ama10_cl_mem_t input_event,
    ama10_cl_mem_t query,
    ama10_cl_mem_t output_state,
    ama10_cl_mem_t layer_hidden_inputs,
    ama10_cl_mem_t layer_activities,
    ama10_cl_mem_t layer_fast_traces,
    ama10_cl_mem_t layer_slow_traces);
/* Compares legacy and full tapes over four stateful events using the supplied
   weights. Intended for API qualification; no training or parameter updates. */
int ama10_core_model_event_state_tape_self_test(
    ama10_ocl_ctx_t *ctx, ama10_ocl_kernels_t *gemm,
    const ama10_core_device_weights_t *weights,
    double *out_max_abs_error);
/* Diagnostic variant used by real-data probes. Reads each layer output back
   for RMS measurement; production forward keeps the no-readback path above. */
int ama10_core_model_forward_event_probe(ama10_core_model_t *model,
                                        const ama10_core_device_weights_t *weights,
                                        uint32_t batch_size,
                                        ama10_cl_mem_t input_event,
                                        ama10_cl_mem_t query,
                                        ama10_cl_mem_t output_state,
                                        double layer_output_rms[AMA10_CORE_LAYERS]);
int ama10_core_model_stack_self_test(ama10_ocl_ctx_t *ctx,
                                     ama10_ocl_kernels_t *gemm,
                                     const char *checkpoint,
                                     double *out_hidden_rms,
                                     double *out_event_delta_rms,
                                     uint64_t *out_peak_extra_bytes);

#endif
