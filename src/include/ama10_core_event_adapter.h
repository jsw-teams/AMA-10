#ifndef AMA10_CORE_EVENT_ADAPTER_H
#define AMA10_CORE_EVENT_ADAPTER_H

#include "ama10_core_joint_optimizer.h"
#include "ama10_ocl_kernels.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    AMA10_CORE_EVENT_TOKEN = 0,
    AMA10_CORE_EVENT_IMAGE = 1,
    AMA10_CORE_EVENT_AUDIO = 2,
    AMA10_CORE_EVENT_PHYSICAL = 3
} ama10_core_event_kind_t;

/* The long-mode basis has a 2^24 joint period; reject larger absolute IDs so
 * callers cannot silently wrap global context positions. */
#define AMA10_CORE_MAX_LONG_POSITION (UINT64_C(1) << 24) - UINT64_C(1)

/* Shared projection and generated position features for flattened [positions,dim]
 * event batches. TOKEN input_features are FP32 token embeddings returned by
 * ama10_core_token_objective_lookup(); other kinds are raw FP32 features with
 * the modality width below. Query features are FP32 [positions,32]. Host
 * legacy uint32 position IDs are monotonic offsets below 65536. Long-stream
 * callers use the uint64 forward API below; its IDs count global cells/bytes
 * and are not reduced modulo the segment capacity. */
typedef struct {
    ama10_ocl_ctx_t *ctx;
    ama10_ocl_kernels_t *gemm;
    ama10_cl_program_t program;
    ama10_cl_kernel_t add_components;
    ama10_cl_kernel_t generate_position_basis;
    ama10_cl_kernel_t reduce_modality;
    ama10_cl_kernel_t add_token_gradient;
    ama10_cl_mem_t query_projection;
    ama10_cl_mem_t position_ids;
    ama10_cl_mem_t position_features;
    uint64_t *host_position_ids64; /* conversion scratch for the legacy API */
    uint32_t max_positions;
    size_t query_projection_bytes;
    size_t position_ids_bytes;
    size_t position_features_bytes;
    ama10_cl_mem_t last_input_features;
    ama10_cl_mem_t last_query_features;
    ama10_cl_mem_t last_weights_payload;
    uint32_t last_positions;
    ama10_core_event_kind_t last_kind;
    int has_forward;
    int initialized;
} ama10_core_event_adapter_t;

int ama10_core_event_adapter_init(ama10_core_event_adapter_t *adapter,
                                  ama10_ocl_ctx_t *ctx,
                                  ama10_ocl_kernels_t *gemm,
                                  uint32_t max_positions);
void ama10_core_event_adapter_destroy(ama10_core_event_adapter_t *adapter);

int ama10_core_event_adapter_forward(
    ama10_core_event_adapter_t *adapter,
    const ama10_core_device_weights_t *weights,
    ama10_core_event_kind_t kind,
    uint32_t positions,
    ama10_cl_mem_t input_features,
    ama10_cl_mem_t query_features,
    const uint32_t *host_position_ids,
    ama10_cl_mem_t output_events);

/* Long-context path. Global IDs remain uint64 through OpenCL basis creation;
 * the multiscale spectrum has a 2^24 period and distinguishes positions over
 * the requested 1M-byte horizon. `positions` is still only this segment's
 * batch length and remains bounded by adapter initialization capacity. */
int ama10_core_event_adapter_forward_u64(
    ama10_core_event_adapter_t *adapter,
    const ama10_core_device_weights_t *weights,
    ama10_core_event_kind_t kind,
    uint32_t positions,
    ama10_cl_mem_t input_features,
    ama10_cl_mem_t query_features,
    const uint64_t *global_position_ids,
    ama10_cl_mem_t output_events);

/* Device test for legacy Fourier features and uint64 long-stream features
 * through 1,048,575, BF16 position projection,
 * and its FP32 weight gradient; compares CPU and OpenCL at byte offsets 0,
 * 1, 4095, 16383, and 65535. */
int ama10_core_event_adapter_position_basis_self_test(
    ama10_ocl_ctx_t *ctx, ama10_ocl_kernels_t *gemm,
    double *out_max_abs_error, double *out_gradient_max_abs_error);

/* Exact linear-projection VJP and row-embedding reductions. For TOKEN,
 * d_input_features is the token-embedding cotangent and can be passed to
 * ama10_core_token_objective_lookup_vjp(); the returned d_query_features is
 * also suitable for upstream query construction. */
int ama10_core_event_adapter_backward(
    ama10_core_event_adapter_t *adapter,
    const ama10_core_device_weights_t *weights,
    ama10_core_event_kind_t kind,
    uint32_t positions,
    ama10_cl_mem_t input_features,
    ama10_cl_mem_t query_features,
    ama10_cl_mem_t d_output_events,
    ama10_core_joint_optimizer_t *optimizer,
    ama10_cl_mem_t d_input_features,
    ama10_cl_mem_t d_query_features);

/* Adds the tied token-table gradient stage from masked output CE and input
 * lookup VJP to the manifest-wide TOKEN_EMBED gradient, then activates it. */
int ama10_core_event_adapter_accumulate_token_table_gradient(
    ama10_core_event_adapter_t *adapter,
    ama10_cl_mem_t token_gradient_stage,
    ama10_core_joint_optimizer_t *optimizer);

#ifdef __cplusplus
}
#endif

#endif /* AMA10_CORE_EVENT_ADAPTER_H */
