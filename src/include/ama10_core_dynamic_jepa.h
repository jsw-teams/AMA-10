#ifndef AMA10_CORE_DYNAMIC_JEPA_H
#define AMA10_CORE_DYNAMIC_JEPA_H

#include "ama10_core_dynamic_cells.h"
#include "ama10_core_jepa_head.h"
#include "ama10_core_sequence_bptt.h"

#ifdef __cplusplus
extern "C" {
#endif

#define AMA10_CORE_DYNAMIC_JEPA_MAX_HORIZONS 8u
#define AMA10_CORE_DYNAMIC_JEPA_MAX_BATCH 256u
#define AMA10_CORE_DYNAMIC_JEPA_TARGET_RING_CELLS 16u
#define AMA10_CORE_DYNAMIC_JEPA_TARGET_RING_SCHEMA 2u
#define AMA10_CORE_DYNAMIC_JEPA_STREAM_STATE_SCHEMA 2u
#define AMA10_CORE_DYNAMIC_JEPA_BDH_STATE_FLOATS \
    (AMA10_CORE_LAYERS * \
     (AMA10_CORE_NODES + 2u * AMA10_CORE_EDGES))

/* Pointer-free versioned reverse-lookahead payload. Each row carries the EMA
 * target feature and the exact online-router span/record identity needed to
 * enforce Assistant-only targets and forbid cross-record pairs. */
typedef struct {
    uint32_t schema_version;
    uint32_t payload_bytes;
    uint32_t rows;
    uint32_t reserved;
    float latents[AMA10_CORE_DYNAMIC_JEPA_TARGET_RING_CELLS *
                  AMA10_CORE_WIDTH];
    ama10_core_dynamic_cell_span_t spans[
        AMA10_CORE_DYNAMIC_JEPA_TARGET_RING_CELLS];
    uint64_t record_ids[AMA10_CORE_DYNAMIC_JEPA_TARGET_RING_CELLS];
} ama10_core_dynamic_jepa_target_ring_t;

/* Pointer-free target-core checkpoint component. Embed this payload in the
 * versioned dynamic stream router_state. `ema_target_bdh_state` is the exact
 * post-segment recurrent state; `segment_target_prefix` stores that segment's
 * first up-to-sixteen EMA outputs so reverse replay can carry a global future
 * ring across arbitrarily short segments. */
typedef struct {
    uint32_t schema_version;
    uint32_t payload_bytes;
    uint32_t bdh_state_floats;
    uint32_t reserved;
    float ema_target_bdh_state[AMA10_CORE_DYNAMIC_JEPA_BDH_STATE_FLOATS];
    ama10_core_dynamic_jepa_target_ring_t segment_target_prefix;
} ama10_core_dynamic_jepa_stream_state_t;

/* CPU-built, deterministic pairs over online-router cell boundaries. Horizon
 * is measured in dynamic-cell steps. Pairs cross neither record boundaries
 * nor non-Assistant target cells. The EMA target is supplied separately by
 * the caller after rerunning the exact same cells through target weights. */
typedef struct {
    uint32_t pair_count;
    uint32_t horizon_count;
    uint32_t horizon_values[AMA10_CORE_DYNAMIC_JEPA_MAX_HORIZONS];
    uint32_t horizon_pair_counts[AMA10_CORE_DYNAMIC_JEPA_MAX_HORIZONS];
    uint32_t *anchors;
    uint32_t *targets;
} ama10_core_dynamic_jepa_pair_plan_t;

typedef struct {
    ama10_ocl_ctx_t *ctx;
    ama10_core_jepa_head_t *head; /* borrowed, already initialized for <=256 rows */
    ama10_cl_program_t program;
    ama10_cl_kernel_t gather;
    ama10_cl_kernel_t scatter_add;
    ama10_cl_mem_t anchors_device;
    ama10_cl_mem_t targets_device;
    ama10_cl_mem_t offsets_device;
    ama10_cl_mem_t paired_contexts;
    ama10_cl_mem_t paired_targets;
    ama10_cl_mem_t paired_context_gradient;
    uint32_t max_cells;
    size_t pair_matrix_bytes;
    size_t indices_bytes;
    size_t offsets_bytes;
    int initialized;
} ama10_core_dynamic_jepa_t;

typedef struct {
    uint32_t cells;
    uint32_t pairs;
    uint32_t batches;
    uint32_t horizon_count;
    uint32_t horizon_pair_counts[AMA10_CORE_DYNAMIC_JEPA_MAX_HORIZONS];
    float loss;
} ama10_core_dynamic_jepa_report_t;

/* Validates strictly increasing positive horizons. Cell spans must be ordered
 * and nonempty. `cell_record_ids` is derived from the byte stream's record IDs
 * over each span. `assistant_target_mask` on the future cell gates the target;
 * the context anchor itself may be any role. `out_plan` must be zero-initialized
 * or previously freed with pair_plan_destroy. A one-pair local batch is still
 * trained with its detached prediction term; batch-statistic and negative
 * terms are disabled for that row because they need multiple examples. */
int ama10_core_dynamic_jepa_pair_plan_build(
    const ama10_core_dynamic_cell_span_t *spans,
    const uint64_t *cell_record_ids, uint32_t window_cell_count,
    uint32_t anchor_count,
    const uint32_t *horizon_values, uint32_t horizon_count,
    ama10_core_dynamic_jepa_pair_plan_t *out_plan);
void ama10_core_dynamic_jepa_pair_plan_destroy(
    ama10_core_dynamic_jepa_pair_plan_t *plan);

int ama10_core_dynamic_jepa_init(
    ama10_core_dynamic_jepa_t *jepa, ama10_ocl_ctx_t *ctx,
    ama10_core_jepa_head_t *head, uint32_t max_cells);
void ama10_core_dynamic_jepa_destroy(ama10_core_dynamic_jepa_t *jepa);

/* Stateful EMA target-core pass used by the stream commit callback. It always
 * reads optimizer->target_weights (never online weights), advances the full
 * BDH state across exactly `cells` frozen online-router cell inputs, and writes
 * the EMA core's [cells,1024] features plus final state. On reverse replay,
 * supply the checkpointed expected_final_state to demand bitwise deterministic
 * reproduction. The optimizer step and target-update-pending flag must remain
 * unchanged; no target or online gradient is produced. */
int ama10_core_dynamic_jepa_target_forward_stateful(
    ama10_core_sequence_bptt_t *target_core,
    ama10_core_joint_optimizer_t *optimizer,
    uint32_t cells, ama10_cl_mem_t inputs, ama10_cl_mem_t queries,
    ama10_cl_mem_t out_target_latents,
    const float *initial_target_state, size_t target_state_floats,
    const float *expected_final_target_state,
    float *out_final_target_state);

/* Capture this segment's first min(cells,16) EMA features into a fixed
 * [16,1024] pointer-free checkpoint prefix and clear unused rows. The stream
 * reverse callback carries the prefix from segment i+1 as the lookahead for
 * segment i, then replaces it with this segment's prefix. */
int ama10_core_dynamic_jepa_target_prefix_capture(
    ama10_ocl_ctx_t *ctx, ama10_cl_mem_t target_latents, uint32_t cells,
    float out_prefix[AMA10_CORE_DYNAMIC_JEPA_TARGET_RING_CELLS *
                     AMA10_CORE_WIDTH],
    uint32_t *out_prefix_rows);

void ama10_core_dynamic_jepa_target_ring_reset(
    ama10_core_dynamic_jepa_target_ring_t *ring);
int ama10_core_dynamic_jepa_target_ring_validate(
    const ama10_core_dynamic_jepa_target_ring_t *ring);
void ama10_core_dynamic_jepa_stream_state_reset(
    ama10_core_dynamic_jepa_stream_state_t *state);
int ama10_core_dynamic_jepa_stream_state_validate(
    const ama10_core_dynamic_jepa_stream_state_t *state);

/* Build the next reverse-lookahead ring as prefix16(current segment target
 * rows, existing future ring). Metadata stays paired row-for-row with target
 * latents, including when a short segment requires rows from multiple future
 * segments. */
int ama10_core_dynamic_jepa_target_ring_prepend(
    ama10_ocl_ctx_t *ctx, ama10_cl_mem_t current_target_latents,
    uint32_t current_cells,
    const ama10_core_dynamic_cell_span_t *current_spans,
    const uint64_t *current_record_ids,
    const ama10_core_dynamic_jepa_target_ring_t *future_ring,
    ama10_core_dynamic_jepa_target_ring_t *out_ring);

/* Construct row metadata for `[current segment; future ring]` in the same
 * order as target_window_compose(). */
int ama10_core_dynamic_jepa_target_window_metadata_compose(
    const ama10_core_dynamic_cell_span_t *current_spans,
    const uint64_t *current_record_ids, uint32_t current_cells,
    const ama10_core_dynamic_jepa_target_ring_t *future_ring,
    ama10_core_dynamic_cell_span_t *out_spans,
    uint64_t *out_record_ids, uint32_t out_window_capacity_cells,
    uint32_t *out_window_cells);

/* Assemble `[current segment EMA rows; future segment prefix rows]` into the
 * target window consumed by dynamic_jepa_compute(). */
int ama10_core_dynamic_jepa_target_window_compose(
    ama10_ocl_ctx_t *ctx, ama10_cl_mem_t current_target_latents,
    uint32_t current_cells,
    const float future_prefix[AMA10_CORE_DYNAMIC_JEPA_TARGET_RING_CELLS *
                              AMA10_CORE_WIDTH],
    uint32_t future_prefix_rows, ama10_cl_mem_t out_window,
    uint32_t out_window_capacity_cells, uint32_t *out_window_cells);

/* `window_cell_count` includes current online anchors followed by up to the
 * largest horizon of future EMA-only lookahead rows; `anchor_count` is the
 * current segment's online core-cell count and must be <= window_cell_count.
 * This permits cross-segment future targets without duplicating online
 * anchors. The caller carries the complete EMA target BDH recurrent state in
 * stream router_state/opaque checkpoint alongside the router trace/cursor.
 * For each segment it runs the online core and EMA core over exactly the same
 * frozen cell spans. EMA state advances causally across segments and is frozen,
 * with EMA parameters, until optimizer.apply completes; reverse replay
 * recomputes target rows from the saved pre-segment EMA state. A max-horizon
 * target ring (16 rows) supplies future rows across segment boundaries without
 * retaining all target latents. The target forward receives no cotangent.
 *
 * Builds pairs, gathers online/EMA latents on device, and evaluates all pairs
 * in balanced batches capped by both 256 and head->max_rows. The online input
 * is [anchor_count,1024] device FP32; the EMA target input is
 * [window_cell_count,1024]. Target row i is the EMA core's feature for the
 * exact online-router span i; future rows in the window are EMA-only lookahead.
 * The EMA target buffer is read-only: no target gradient is produced. The
 * online context cotangent is zeroed then accumulated into `d_online_context`;
 * it can be added to decoder CE's core-context cotangent. Predictor parameter
 * gradients accumulate into the schema T_PREDICTOR manifest slice. `optimizer`
 * must have a cleared gradient window before the first objective in that
 * window. Cell-rate penalty is intentionally a separate loss/cotangent owned
 * by the caller. `global_pair_count` is the valid pair total over the complete
 * stream update, accumulated in its forward pass; pass the local plan count for
 * a standalone segment objective. Each batch is weighted by its row count over
 * this global denominator, so segment losses/gradients add to the stream-wide
 * pair mean. Relational negatives and variance statistics are still computed
 * within each <=256-row batch. */
int ama10_core_dynamic_jepa_compute(
    ama10_core_dynamic_jepa_t *jepa,
    const ama10_core_dynamic_cell_span_t *spans,
    const uint64_t *cell_record_ids, uint32_t window_cell_count,
    uint32_t anchor_count, uint64_t global_pair_count,
    const uint32_t *horizon_values, uint32_t horizon_count,
    ama10_cl_mem_t online_latents, ama10_cl_mem_t ema_target_latents,
    float variance_floor, float prediction_variance_weight,
    float contrastive_weight, float temperature,
    ama10_core_joint_optimizer_t *optimizer,
    ama10_cl_mem_t d_online_context,
    ama10_core_dynamic_jepa_report_t *out_report);

#ifdef __cplusplus
}
#endif

#endif /* AMA10_CORE_DYNAMIC_JEPA_H */
