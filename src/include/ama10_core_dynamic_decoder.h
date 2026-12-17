#ifndef AMA10_CORE_DYNAMIC_DECODER_H
#define AMA10_CORE_DYNAMIC_DECODER_H

#include "ama10_opencl.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define AMA10_CORE_DD_CONTEXT_WIDTH 1024u
#define AMA10_CORE_DD_HIDDEN_WIDTH 128u
#define AMA10_CORE_DD_VOCAB 320u
#define AMA10_CORE_DD_HISTORY 8u

/* A causal byte decoder: each row uses the previous cell context and only
 * the previous eight discrete symbols. The row predicts the current target. */
typedef struct {
    float context_weights[AMA10_CORE_DD_CONTEXT_WIDTH *
                          AMA10_CORE_DD_HIDDEN_WIDTH];
    float history_embedding[AMA10_CORE_DD_VOCAB *
                            AMA10_CORE_DD_HIDDEN_WIDTH];
    float history_gain[AMA10_CORE_DD_HISTORY *
                       AMA10_CORE_DD_HIDDEN_WIDTH];
    float hidden_bias[AMA10_CORE_DD_HIDDEN_WIDTH];
    float output_weights[AMA10_CORE_DD_HIDDEN_WIDTH * AMA10_CORE_DD_VOCAB];
    float output_bias[AMA10_CORE_DD_VOCAB];
} ama10_core_dynamic_decoder_params_t;

typedef ama10_core_dynamic_decoder_params_t
    ama10_core_dynamic_decoder_gradient_t;

typedef struct {
    ama10_ocl_ctx_t *ctx;
    ama10_cl_program_t program;
    ama10_cl_kernel_t hidden_kernel;
    ama10_cl_kernel_t logits_kernel;
    ama10_cl_kernel_t ce_kernel;
    ama10_cl_kernel_t loss_kernel;
    ama10_cl_kernel_t dhidden_kernel;
    ama10_cl_kernel_t dcontext_kernel;
    ama10_cl_kernel_t gwcontext_kernel;
    ama10_cl_kernel_t gembedding_kernel;
    ama10_cl_kernel_t ggain_kernel;
    ama10_cl_kernel_t gbias_kernel;
    ama10_cl_kernel_t gwoutput_kernel;
    ama10_cl_kernel_t gboutput_kernel;
    ama10_cl_mem_t context;
    ama10_cl_mem_t active_context; /* borrowed device buffer for latest forward */
    ama10_cl_mem_t history_ids;
    ama10_cl_mem_t params;
    ama10_cl_mem_t hidden;
    ama10_cl_mem_t logits;
    ama10_cl_mem_t targets;
    ama10_cl_mem_t mask;
    ama10_cl_mem_t d_logits;
    ama10_cl_mem_t d_hidden;
    ama10_cl_mem_t d_context;
    ama10_cl_mem_t loss_terms;
    ama10_cl_mem_t loss;
    ama10_cl_mem_t gradients;
    uint32_t capacity;
    uint32_t last_positions;
    size_t context_bytes;
    size_t history_bytes;
    size_t hidden_bytes;
    size_t logits_bytes;
    size_t target_bytes;
    size_t loss_terms_bytes;
    size_t gradient_bytes;
    int initialized;
    int forward_ready;
    int ce_ready;
    int parameters_bound; /* read-only inference binding; prevents per-step DMA */
} ama10_core_dynamic_decoder_t;

void ama10_core_dynamic_decoder_default(
    ama10_core_dynamic_decoder_params_t *params, uint64_t seed);

int ama10_core_dynamic_decoder_init(ama10_core_dynamic_decoder_t *decoder,
                                    ama10_ocl_ctx_t *ctx,
                                    uint32_t capacity);
void ama10_core_dynamic_decoder_destroy(
    ama10_core_dynamic_decoder_t *decoder);

/* Uploads the byte decoder's fixed schema-6 tensors once for inference.
 * Forward calls reuse them until unbind; optimizer/training code keeps the
 * default per-call upload behavior unless it explicitly binds. */
int ama10_core_dynamic_decoder_bind_params(
    ama10_core_dynamic_decoder_t *decoder,
    const ama10_core_dynamic_decoder_params_t *params);
void ama10_core_dynamic_decoder_unbind_params(
    ama10_core_dynamic_decoder_t *decoder);

int ama10_core_dynamic_decoder_forward_cpu(
    const ama10_core_dynamic_decoder_params_t *params,
    const float *context, const uint16_t *history_ids, uint32_t positions,
    float *hidden, float *logits);
int ama10_core_dynamic_decoder_masked_ce_cpu(
    const float *logits, const uint16_t *targets, const uint8_t *assistant_mask,
    uint32_t positions, float *loss, float *d_logits);
int ama10_core_dynamic_decoder_backward_cpu(
    const ama10_core_dynamic_decoder_params_t *params,
    const float *context, const uint16_t *history_ids, uint32_t positions,
    const float *hidden, const float *d_logits, float *d_context,
    ama10_core_dynamic_decoder_gradient_t *gradients);

int ama10_core_dynamic_decoder_forward_opencl(
    ama10_core_dynamic_decoder_t *decoder,
    const ama10_core_dynamic_decoder_params_t *params,
    const float *context, const uint16_t *history_ids, uint32_t positions,
    float *out_logits);
/* Device-resident path: context_device is borrowed for the current forward /
 * backward pair. It must belong to decoder->ctx and hold [positions,1024]
 * FP32 values. The function returns the internal device logits handle without
 * copying context or logits through host memory. history_ids are uploaded. */
int ama10_core_dynamic_decoder_forward_device(
    ama10_core_dynamic_decoder_t *decoder,
    const ama10_core_dynamic_decoder_params_t *params,
    ama10_cl_mem_t context_device, const uint16_t *history_ids,
    uint32_t positions, ama10_cl_mem_t *out_logits_device);
int ama10_core_dynamic_decoder_masked_ce_opencl(
    ama10_core_dynamic_decoder_t *decoder,
    const uint16_t *targets, const uint8_t *assistant_mask,
    uint32_t positions, float *out_loss);
/* CE uploads only target/mask, leaves d_logits on the selected OpenCL device,
 * and returns the scalar loss. */
int ama10_core_dynamic_decoder_masked_ce_device(
    ama10_core_dynamic_decoder_t *decoder,
    const uint16_t *targets, const uint8_t *assistant_mask,
    uint32_t positions, float *out_loss);
int ama10_core_dynamic_decoder_backward_opencl(
    ama10_core_dynamic_decoder_t *decoder,
    const ama10_core_dynamic_decoder_params_t *params,
    const float *context, const uint16_t *history_ids, uint32_t positions,
    float *out_d_context,
    ama10_core_dynamic_decoder_gradient_t *out_gradients);
/* The host backward wrapper consumes the exact GPU inputs retained by the
 * immediately preceding forward call; context/history_ids are retained in the
 * signature for compatibility and must be non-NULL, but are not re-uploaded. */
/* Device-resident VJP path: returns d_context as an OpenCL handle; only the
 * compact parameter gradient is transferred to host for optimizer update. */
int ama10_core_dynamic_decoder_backward_device(
    ama10_core_dynamic_decoder_t *decoder,
    const ama10_core_dynamic_decoder_params_t *params,
    uint32_t positions, ama10_cl_mem_t *out_d_context_device,
    ama10_core_dynamic_decoder_gradient_t *out_gradients);

int ama10_core_dynamic_decoder_self_test(
    ama10_ocl_ctx_t *ctx, double *out_max_forward_error,
    double *out_max_vjp_error, double *out_max_finite_difference_error);

#ifdef __cplusplus
}
#endif

#endif /* AMA10_CORE_DYNAMIC_DECODER_H */
