#ifndef AMA10_CORE_HIER_MEMORY_H
#define AMA10_CORE_HIER_MEMORY_H

#include "ama10_core_dynamic_cells.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define AMA10_CORE_HM_LEVELS 12u
#define AMA10_CORE_HM_PER_LEVEL 16u
#define AMA10_CORE_HM_RECENT_CELLS 64u
#define AMA10_CORE_HM_WIDTH AMA10_CORE_HIER_MEMORY_WIDTH
#define AMA10_CORE_HM_STATE_SCHEMA 1u
#define AMA10_CORE_HM_AUX_SCHEMA 1u
#define AMA10_CORE_HM_FLOATS \
    (AMA10_CORE_HM_RECENT_CELLS * AMA10_CORE_HM_WIDTH * 2u + \
     AMA10_CORE_HM_LEVELS * AMA10_CORE_HM_PER_LEVEL * \
         AMA10_CORE_HM_WIDTH * 2u + \
     AMA10_CORE_HM_LEVELS * AMA10_CORE_WIDTH)
#define AMA10_CORE_HM_FLOAT_BYTES \
    (AMA10_CORE_HM_FLOATS * sizeof(float))

/* Pointer-free online memory state. Each dyadic slot stores projected
 * key/value for one completed contiguous 2^level-supercell block. */
typedef struct {
    uint32_t schema_version;
    uint32_t payload_bytes;
    uint64_t next_cell_ordinal;
    uint64_t next_supercell_ordinal;
    uint32_t recent_head;
    uint32_t recent_count;
    uint32_t dyadic_head[AMA10_CORE_HM_LEVELS];
    uint32_t dyadic_count[AMA10_CORE_HM_LEVELS];
    uint64_t block_page_count[AMA10_CORE_HM_LEVELS];
    float recent_key[AMA10_CORE_HM_RECENT_CELLS][AMA10_CORE_HM_WIDTH];
    float recent_value[AMA10_CORE_HM_RECENT_CELLS][AMA10_CORE_HM_WIDTH];
    float dyadic_key[AMA10_CORE_HM_LEVELS][AMA10_CORE_HM_PER_LEVEL]
                    [AMA10_CORE_HM_WIDTH];
    float dyadic_value[AMA10_CORE_HM_LEVELS][AMA10_CORE_HM_PER_LEVEL]
                      [AMA10_CORE_HM_WIDTH];
    float open_block[AMA10_CORE_HM_LEVELS][AMA10_CORE_WIDTH];
} ama10_core_hier_memory_state_t;

/* Cotangent transported between stream segments. Discrete indices/counts
 * have no cotangent; overwritten ring slots are handled by reverse replay. */
typedef struct {
    uint32_t schema_version;
    uint32_t payload_bytes;
    float d_recent_key[AMA10_CORE_HM_RECENT_CELLS][AMA10_CORE_HM_WIDTH];
    float d_recent_value[AMA10_CORE_HM_RECENT_CELLS][AMA10_CORE_HM_WIDTH];
    float d_dyadic_key[AMA10_CORE_HM_LEVELS][AMA10_CORE_HM_PER_LEVEL]
                      [AMA10_CORE_HM_WIDTH];
    float d_dyadic_value[AMA10_CORE_HM_LEVELS][AMA10_CORE_HM_PER_LEVEL]
                        [AMA10_CORE_HM_WIDTH];
    float d_open_block[AMA10_CORE_HM_LEVELS][AMA10_CORE_WIDTH];
} ama10_core_hier_memory_aux_t;

typedef struct {
    float query[AMA10_CORE_HM_WIDTH][AMA10_CORE_WIDTH];
    float key[AMA10_CORE_HM_WIDTH][AMA10_CORE_WIDTH];
    float value[AMA10_CORE_HM_WIDTH][AMA10_CORE_WIDTH];
    float output[AMA10_CORE_WIDTH][AMA10_CORE_HM_WIDTH];
    float merge_decay_logit[AMA10_CORE_WIDTH];
} ama10_core_hier_memory_params_t;

typedef struct {
    float query[AMA10_CORE_HM_WIDTH][AMA10_CORE_WIDTH];
    float key[AMA10_CORE_HM_WIDTH][AMA10_CORE_WIDTH];
    float value[AMA10_CORE_HM_WIDTH][AMA10_CORE_WIDTH];
    float output[AMA10_CORE_WIDTH][AMA10_CORE_HM_WIDTH];
    float merge_decay_logit[AMA10_CORE_WIDTH];
} ama10_core_hier_memory_gradient_t;

typedef struct {
    uint64_t first_cell_ordinal;
    uint64_t cell_count;
    uint64_t page_ordinal;
} ama10_core_hier_page_span_t;

typedef struct {
    ama10_ocl_ctx_t *ctx;
    ama10_cl_program_t program;
    ama10_cl_kernel_t forward;
    ama10_cl_kernel_t backward;
    ama10_cl_mem_t query_weights;
    ama10_cl_mem_t key_weights;
    ama10_cl_mem_t value_weights;
    ama10_cl_mem_t output_weights;
    ama10_cl_mem_t cells;
    ama10_cl_mem_t pages;
    ama10_cl_mem_t fused_cells;
    ama10_cl_mem_t d_cells;
    ama10_cl_mem_t d_page_features;
    ama10_cl_mem_t state;
    uint32_t max_cells;
    size_t cell_bytes;
    size_t page_bytes;
    size_t d_cells_bytes;
    size_t d_page_features_bytes;
    size_t initialized;
    int params_bound;
    int state_bound;
} ama10_core_hier_memory_t;

/* Report from the opt-in CPU/OpenCL operator parity check. It uses a fixed
 * deterministic synthetic fixture and is never called by production train or
 * inference paths. `*_max_abs_error` cover the complete corresponding tensor.
 * Finite-difference coordinates are selected deterministically from the
 * largest-magnitude CPU analytic gradient in each requested tensor. */
typedef struct {
    uint32_t schema_version;
    uint32_t payload_bytes;
    uint32_t fixture_cell_count;
    uint32_t fixture_page_count;
    uint32_t pending_page_count;
    uint32_t passed;
    uint64_t query_fd_flat_index;
    uint64_t output_fd_flat_index;
    uint64_t merge_fd_index;
    float forward_max_abs_error;
    float state_max_abs_error;
    float d_cells_max_abs_error;
    float d_pages_max_abs_error;
    float aux_max_abs_error;
    float parameter_gradient_max_abs_error;
    float query_fd_analytic;
    float query_fd_opencl_analytic;
    float query_fd_numeric;
    float query_fd_relative_error;
    float query_fd_opencl_relative_error;
    float output_fd_analytic;
    float output_fd_opencl_analytic;
    float output_fd_numeric;
    float output_fd_relative_error;
    float output_fd_opencl_relative_error;
    float merge_fd_analytic;
    float merge_fd_opencl_analytic;
    float merge_fd_numeric;
    float merge_fd_relative_error;
    float merge_fd_opencl_relative_error;
} ama10_core_hier_memory_selftest_report_t;

void ama10_core_hier_memory_state_reset(
    ama10_core_hier_memory_state_t *state,
    uint64_t cell_ordinal, uint64_t supercell_ordinal);
int ama10_core_hier_memory_state_validate(
    const ama10_core_hier_memory_state_t *state);
void ama10_core_hier_memory_aux_reset(
    ama10_core_hier_memory_aux_t *aux);
int ama10_core_hier_memory_aux_validate(
    const ama10_core_hier_memory_aux_t *aux);
void ama10_core_hier_memory_params_default(
    ama10_core_hier_memory_params_t *params, uint64_t seed);

int ama10_core_hier_memory_init(ama10_core_hier_memory_t *memory,
                                ama10_ocl_ctx_t *ctx,
                                uint32_t max_cells);
void ama10_core_hier_memory_destroy(ama10_core_hier_memory_t *memory);
int ama10_core_hier_memory_bind_params(
    ama10_core_hier_memory_t *memory,
    const ama10_core_hier_memory_params_t *params);
void ama10_core_hier_memory_unbind_params(
    ama10_core_hier_memory_t *memory);
int ama10_core_hier_memory_bind_state(
    ama10_core_hier_memory_t *memory,
    const ama10_core_hier_memory_state_t *state);
int ama10_core_hier_memory_export_state(
    ama10_core_hier_memory_t *memory,
    ama10_core_hier_memory_state_t *state);

/* Causal forward: output row j is cell_j + memory_read(cell_j, state_before_j).
 * Then cell_j is inserted in the recent ring; any page ending after cell_j is
 * merged into dyadic memory for subsequent rows. Page span offsets/counts
 * refer to the global cell ordinals in `cell_offset` space. */
int ama10_core_hier_memory_forward_cpu(
    const ama10_core_hier_memory_params_t *params,
    ama10_core_hier_memory_state_t *state,
    uint64_t cell_offset, const float *cells, uint32_t cell_count,
    const ama10_core_hier_page_span_t *page_spans,
    const float *page_features, uint32_t page_count,
    float *out_fused_cells);
int ama10_core_hier_memory_forward_opencl_device(
    ama10_core_hier_memory_t *memory,
    const ama10_core_hier_memory_params_t *params,
    ama10_core_hier_memory_state_t *state,
    uint64_t cell_offset, ama10_cl_mem_t cells_device,
    uint32_t cell_count,
    const ama10_core_hier_page_span_t *page_spans,
    ama10_cl_mem_t page_features_device, uint32_t page_count,
    ama10_cl_mem_t *out_fused_cells_device);

/* VJP by deterministic segment replay. `initial_state` is the exact state
 * before forward, `future_aux` is the next-segment state cotangent. Outputs
 * include the incoming state cotangent and gradients for cell/page producers
 * and all four projection tensors. OpenCL backward writes module-owned
 * `d_cells`/`d_page_features`; returned handles are borrowed until the next
 * backward call on this object or destroy. `d_page_features` is valid only
 * when page_count>0. */
int ama10_core_hier_memory_backward_cpu(
    const ama10_core_hier_memory_params_t *params,
    const ama10_core_hier_memory_state_t *initial_state,
    uint64_t cell_offset, const float *cells, uint32_t cell_count,
    const ama10_core_hier_page_span_t *page_spans,
    const float *page_features, uint32_t page_count,
    const float *d_fused_cells,
    const ama10_core_hier_memory_aux_t *future_aux,
    float *d_cells, float *d_page_features,
    ama10_core_hier_memory_aux_t *initial_aux,
    ama10_core_hier_memory_gradient_t *parameter_gradient);
int ama10_core_hier_memory_backward_opencl_device(
    ama10_core_hier_memory_t *memory,
    const ama10_core_hier_memory_params_t *params,
    const ama10_core_hier_memory_state_t *initial_state,
    uint64_t cell_offset, ama10_cl_mem_t cells_device,
    uint32_t cell_count,
    const ama10_core_hier_page_span_t *page_spans,
    ama10_cl_mem_t page_features_device, uint32_t page_count,
    ama10_cl_mem_t d_fused_cells_device,
    const ama10_core_hier_memory_aux_t *future_aux,
    ama10_cl_mem_t *d_cells_device,
    ama10_cl_mem_t *d_page_features_device,
    ama10_core_hier_memory_aux_t *initial_aux,
    ama10_core_hier_memory_gradient_t *parameter_gradient);

/* Explicit operator-only acceptance API. The synthetic fixture includes one
 * pending page ending exactly at cell_offset, so page_count == cell_count+1.
 * It compares 128-lane OpenCL and CPU forward, state, backward inputs, aux and
 * parameter gradients, then finite-differences query/output/merge gradients.
 * `relative_tolerance` applies to CPU/OpenCL tensor comparisons; pass zero to
 * use the built-in 3e-3 tolerance. This function is deliberately separate from
 * production training and may allocate temporary device buffers/workspaces. */
int ama10_core_hier_memory_selftest_opencl_vs_cpu(
    ama10_ocl_ctx_t *ctx, uint64_t seed, float relative_tolerance,
    ama10_core_hier_memory_selftest_report_t *out_report);

#ifdef __cplusplus
}
#endif

#endif
