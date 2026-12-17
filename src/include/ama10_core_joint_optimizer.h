#ifndef AMA10_CORE_JOINT_OPTIMIZER_H
#define AMA10_CORE_JOINT_OPTIMIZER_H

#include "ama10_core.h"

#ifdef __cplusplus
extern "C" {
#endif

#define AMA10_CORE_JOINT_GLOBAL_LAYER UINT16_MAX
#define AMA10_CORE_JOINT_ACTIVE_WORDS \
    ((AMA10_CORE_TENSOR_COUNT + 63u) / 64u)

/* A view into the contiguous FP32 gradient accumulation array. Offsets are
 * expressed in FP32 elements, so a GEMM destination byte offset is
 * element_offset*sizeof(float). The caller adds each loss contribution into
 * this slice before calling store_tensor(). */
typedef struct {
    ama10_cl_mem_t buffer;
    uint64_t element_offset;
    uint64_t elements;
    uint8_t rank;
    uint32_t dims[4];
} ama10_core_joint_gradient_view_t;

/* Manifest-wide AdamW state for the complete CORE payload. Four contiguous
 * online FP32 arrays cover every descriptor (master, first/second moments,
 * gradients); one retained FP32 target master adds a fifth. For the schema-6
 * 141,924,884-element layout the state totals 2,838,497,680 bytes, before the
 * independent BF16 online/target payloads and small status data. */
typedef struct {
    ama10_ocl_ctx_t *ctx;
    ama10_core_device_weights_t *weights; /* borrowed; BF16 payload updated in place */
    ama10_core_device_weights_t *target_weights; /* borrowed slow-target payload */
    ama10_cl_program_t program;
    ama10_cl_kernel_t decode_bf16;
    ama10_cl_kernel_t validate_update;
    ama10_cl_kernel_t adamw_write_bf16;
    ama10_cl_kernel_t validate_target_ema;
    ama10_cl_kernel_t target_ema_write_bf16;
    ama10_cl_mem_t master;
    ama10_cl_mem_t moment1;
    ama10_cl_mem_t moment2;
    ama10_cl_mem_t gradient;
    ama10_cl_mem_t target_master;
    ama10_cl_mem_t validation_status;
    ama10_core_tensor_desc_t descriptors[AMA10_CORE_TENSOR_COUNT];
    uint64_t element_offsets[AMA10_CORE_TENSOR_COUNT];
    uint64_t payload_offsets[AMA10_CORE_TENSOR_COUNT];
    uint64_t active[AMA10_CORE_JOINT_ACTIVE_WORDS];
    size_t tensor_count;
    size_t state_array_bytes;
    size_t status_bytes;
    uint64_t step;
    int target_update_pending;
    int initialized;
} ama10_core_joint_optimizer_t;

int ama10_core_joint_optimizer_init(
    ama10_core_joint_optimizer_t *optimizer,
    ama10_ocl_ctx_t *ctx,
    ama10_core_device_weights_t *weights,
    ama10_core_device_weights_t *target_weights);
void ama10_core_joint_optimizer_destroy(
    ama10_core_joint_optimizer_t *optimizer);
int ama10_core_joint_optimizer_zero_grad(
    ama10_core_joint_optimizer_t *optimizer);

int ama10_core_joint_optimizer_gradient_view(
    ama10_core_joint_optimizer_t *optimizer,
    uint32_t tensor_id,
    uint16_t layer,
    ama10_core_joint_gradient_view_t *out_view);

/* Marks one descriptor active after its gradient slice has been accumulated.
 * Active descriptors receive AdamW and decoupled decay, including when their
 * gradient is exactly zero. All other descriptors remain byte-identical. */
int ama10_core_joint_optimizer_store_tensor(
    ama10_core_joint_optimizer_t *optimizer,
    uint32_t tensor_id,
    uint16_t layer);

int ama10_core_joint_optimizer_apply(
    ama10_core_joint_optimizer_t *optimizer,
    float learning_rate,
    float weight_decay);

/* Run immediately after a successful online apply. The FP32 target master is
 * retained across updates, then each active target BF16 slice is rewritten. */
int ama10_core_joint_optimizer_update_target_ema(
    ama10_core_joint_optimizer_t *optimizer,
    float beta);

int ama10_core_joint_optimizer_self_test(
    ama10_ocl_ctx_t *ctx,
    double *out_max_abs_error,
    uint64_t *out_peak_extra_bytes);

#ifdef __cplusplus
}
#endif

#endif /* AMA10_CORE_JOINT_OPTIMIZER_H */
