#ifndef AMA10_CORE_DYNAMIC_PARAMS_H
#define AMA10_CORE_DYNAMIC_PARAMS_H

#include "ama10_core_dynamic_cells.h"
#include "ama10_core_dynamic_decoder.h"
#include "ama10_core_hier_memory.h"
#include "ama10_core_joint_optimizer.h"
#include "ama10_core_predictive_trace.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    ama10_core_dynamic_router_params_t router;
    ama10_core_predictive_trace_params_t traces;
    ama10_core_dynamic_decoder_params_t decoder;
    ama10_core_hier_memory_params_t memory;
} ama10_core_dynamic_params_t;

typedef struct {
    ama10_core_dynamic_router_gradient_t router;
    ama10_core_predictive_trace_gradient_t traces;
    ama10_core_dynamic_decoder_gradient_t decoder;
    ama10_core_hier_memory_gradient_t memory;
} ama10_core_dynamic_gradients_t;

typedef struct {
    ama10_ocl_ctx_t *ctx;
    ama10_cl_program_t program;
    ama10_cl_kernel_t add_scaled;
    ama10_cl_mem_t staging;
    size_t staging_bytes;
    int initialized;
} ama10_core_dynamic_params_binding_t;

/* Copies schema-6 online or EMA-target tensors from the optimizer's FP32
 * masters. Router threshold is an inference/training policy parameter (0.5)
 * and is intentionally not stored in the trainable tensor table. */
int ama10_core_dynamic_params_load_online(
    const ama10_core_joint_optimizer_t *optimizer,
    ama10_core_dynamic_params_t *out_params);
int ama10_core_dynamic_params_load_target(
    const ama10_core_joint_optimizer_t *optimizer,
    ama10_core_dynamic_params_t *out_params);

int ama10_core_dynamic_params_binding_init(
    ama10_core_dynamic_params_binding_t *binding, ama10_ocl_ctx_t *ctx);
void ama10_core_dynamic_params_binding_destroy(
    ama10_core_dynamic_params_binding_t *binding);

/* Adds all router, temporal-trace and byte-decoder gradients to their schema
 * 6 joint-optimizer slices and marks the corresponding descriptors active.
 * On error after any slice was added, caller must zero the optimizer gradient
 * accumulator before retrying. */
int ama10_core_dynamic_params_accumulate(
    ama10_core_dynamic_params_binding_t *binding,
    ama10_core_joint_optimizer_t *optimizer,
    const ama10_core_dynamic_gradients_t *gradients,
    float scale);

#ifdef __cplusplus
}
#endif

#endif /* AMA10_CORE_DYNAMIC_PARAMS_H */
