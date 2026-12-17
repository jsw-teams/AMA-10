#ifndef AMA10_CORE_STREAM_BPTT_H
#define AMA10_CORE_STREAM_BPTT_H

#include "ama10_core_sequence_bptt.h"

#ifdef __cplusplus
extern "C" {
#endif

#define AMA10_CORE_STREAM_BPTT_MAX_SEGMENT_CELLS 4096u
#define AMA10_CORE_STREAM_SOURCE_UNKNOWN 0u
#define AMA10_CORE_STREAM_SOURCE_TRAIN 1u
#define AMA10_CORE_STREAM_READ_END 1
#define AMA10_CORE_STREAM_POSITION_FLAG_END_WINDOW UINT32_C(0x00000001)
#define AMA10_CORE_STREAM_POSITION_FLAGS_KNOWN \
    AMA10_CORE_STREAM_POSITION_FLAG_END_WINDOW

/* Opaque sampler/router state is checkpointed byte-for-byte. cell_ordinal
 * counts model cells, byte_ordinal counts original UTF-8/raw bytes consumed.
 * callback_cursor is owned by the data source (record id/offset, epoch,
 * permutation cursor and RNG state belong here). router_state carries the
 * dynamic segmenter's pending accumulator and smoothing state. */
typedef struct {
    uint64_t cell_ordinal;
    uint64_t byte_ordinal;
    uint64_t source_record_id;
    uint64_t source_byte_offset;
    uint64_t sampler_epoch;
    uint64_t sampler_position;
    uint64_t rng_state[4];
    uint32_t source_split;
    uint32_t flags; /* Opaque callback bits; END_WINDOW stops first-pass reads. */
    uint8_t source_sha256[32];
    uint8_t *router_state;
    uint8_t *callback_cursor;
} ama10_core_stream_position_t;

/* The callback must reproduce each segment exactly when called again with
 * the same starting position and unchanged weights. It writes [cells,1024]
 * inputs and [cells,32] queries to the provided OpenCL buffers. Return 0 for
 * a nonempty segment, STREAM_READ_END for end-of-stream, or a negative error.
 * Every emitted cell must be complete; a dynamic cell may not be cut at an
 * outer checkpoint. The callback must identify train-only sources in `after`.
 */
typedef int (*ama10_core_stream_read_segment_fn)(
    void *user,
    uint64_t segment_index,
    const ama10_core_stream_position_t *before,
    uint32_t max_cells,
    ama10_ocl_ctx_t *ctx,
    ama10_cl_mem_t inputs,
    ama10_cl_mem_t queries,
    ama10_core_stream_position_t *after,
    uint32_t *out_cells);

/* Optional state commit after the recurrent core has produced this segment.
 * The callback may update versioned opaque router_state/callback_cursor bytes
 * in `after` from `outputs` before the checkpoint is finalized. It is invoked
 * identically during initial forward and deterministic reverse replay. The
 * expected checkpoint is NULL on first pass and points at the saved after
 * position during replay, allowing stateful auxiliary models to verify their
 * own exact recomputation before the runner's full-payload comparison. */
typedef int (*ama10_core_stream_commit_segment_state_fn)(
    void *user,
    uint64_t segment_index,
    const ama10_core_stream_position_t *before,
    uint32_t cells,
    ama10_ocl_ctx_t *ctx,
    ama10_cl_mem_t outputs,
    const ama10_core_stream_position_t *expected_after,
    ama10_core_stream_position_t *after);

/* Called after exact segment replay and forward recomputation. It calculates
 * all objectives for the segment (including byte/assistant-mask CE and local
 * JEPA terms) and writes d_outputs [cells,1024]. Loss is an unnormalized sum;
 * global denominators can be accumulated during the first streaming pass and
 * supplied through `user` so segmented gradients equal one whole-sequence
 * objective. The future auxiliary cotangent is the byte payload emitted by
 * the next segment's backward_input callback; callbacks can inject gradients
 * into cached cross-segment output state by adding to d_outputs. */
typedef int (*ama10_core_stream_make_gradient_fn)(
    void *user,
    uint64_t segment_index,
    const ama10_core_stream_position_t *before,
    const ama10_core_stream_position_t *after,
    uint32_t cells,
    ama10_ocl_ctx_t *ctx,
    ama10_cl_mem_t outputs,
    ama10_cl_mem_t d_outputs,
    const void *future_auxiliary_cotangent,
    size_t auxiliary_cotangent_bytes,
    double *out_loss_sum);

/* Runs the input/adapter/dynamic-router VJP after core BPTT. The future opaque
 * cotangent comes from the next outer segment; the callback must overwrite
 * incoming_auxiliary_cotangent with the cotangent at `before`. It may add
 * input/router parameter gradients to optimizer->gradient. Set the configured
 * cotangent size to zero when no auxiliary recurrent router state exists. */
typedef int (*ama10_core_stream_backward_input_fn)(
    void *user,
    uint64_t segment_index,
    const ama10_core_stream_position_t *before,
    const ama10_core_stream_position_t *after,
    uint32_t cells,
    ama10_ocl_ctx_t *ctx,
    ama10_core_joint_optimizer_t *optimizer,
    ama10_cl_mem_t d_inputs,
    ama10_cl_mem_t d_queries,
    const void *future_auxiliary_cotangent,
    size_t auxiliary_cotangent_bytes,
    void *incoming_auxiliary_cotangent);

typedef struct {
    uint32_t segment_capacity; /* <= 4096; <= sequence workspace capacity */
    uint64_t max_cells; /* maximum cells in this full-context update */
    uint32_t router_state_schema_version;
    uint32_t callback_cursor_schema_version;
    uint32_t auxiliary_cotangent_schema_version;
    size_t router_state_bytes;
    size_t callback_cursor_bytes;
    size_t auxiliary_cotangent_bytes;
    uint64_t max_segments; /* 0 keeps ceil(max_cells/segment_capacity). */
    uint64_t max_host_checkpoint_bytes; /* 0 means no explicit cap */
} ama10_core_stream_bptt_config_t;

typedef struct {
    ama10_core_stream_read_segment_fn read_segment;
    ama10_core_stream_commit_segment_state_fn commit_segment_state;
    ama10_core_stream_make_gradient_fn make_output_gradient;
    ama10_core_stream_backward_input_fn backward_input;
} ama10_core_stream_bptt_ops_t;

typedef struct {
    ama10_core_sequence_bptt_t *sequence; /* borrowed, one active segment tape */
    ama10_core_joint_optimizer_t *optimizer; /* borrowed; never applied here */
    ama10_core_stream_bptt_config_t config;
    ama10_core_stream_bptt_ops_t ops;
    void *user;
    ama10_cl_mem_t inputs;
    ama10_cl_mem_t queries;
    ama10_cl_mem_t outputs;
    ama10_cl_mem_t d_outputs;
    ama10_cl_mem_t d_inputs;
    ama10_cl_mem_t d_queries;
    size_t input_bytes;
    size_t query_bytes;
    size_t output_bytes;
    uint64_t device_workspace_bytes; /* runner staging buffers only */
    int initialized;
} ama10_core_stream_bptt_t;

typedef struct {
    uint64_t segments;
    uint64_t cells;
    uint64_t raw_bytes;
    uint64_t optimizer_step_before;
    uint64_t optimizer_step_after;
    uint64_t host_checkpoint_bytes;
    uint64_t device_workspace_bytes; /* runner staging buffers only */
    double loss_sum;
} ama10_core_stream_bptt_report_t;

/* Checkpoint budget: (ceil(max_cells/segment_capacity)+1) outer states, each
 * containing 1,114,112 FP32 BDH state bytes plus opaque router/cursor payload
 * and scalar metadata. Inner sequence_bptt tape stays on device and is sized
 * only for segment_capacity and its local BPTT chunk size; arrays are indexed
 * only by the active segment. */
int ama10_core_stream_bptt_checkpoint_bytes(
    const ama10_core_stream_bptt_config_t *config,
    uint64_t *out_bytes);

int ama10_core_stream_bptt_init(
    ama10_core_stream_bptt_t *stream,
    ama10_core_sequence_bptt_t *sequence,
    ama10_core_joint_optimizer_t *optimizer,
    const ama10_core_stream_bptt_config_t *config,
    const ama10_core_stream_bptt_ops_t *ops,
    void *user);
void ama10_core_stream_bptt_destroy(ama10_core_stream_bptt_t *stream);

/* Full-sequence forward checkpoint pass followed by deterministic reverse
 * replay. Recurrent BDH cotangents cross every outer boundary; no detach or
 * optimizer update occurs. The callback/adapter owns objective construction;
 * this API is not itself wired to production CE or JEPA. The caller applies
 * AdamW/EMA once after success. If an error occurs during reverse replay,
 * optimizer gradients may contain a partial sum and the caller must clear it
 * before retrying. */
int ama10_core_stream_bptt_run(
    ama10_core_stream_bptt_t *stream,
    const ama10_core_stream_position_t *initial_position,
    const float *initial_bdh_state,
    size_t state_floats,
    ama10_core_stream_position_t *out_final_position,
    float *out_final_bdh_state,
    ama10_core_stream_bptt_report_t *out_report);

/* Numerical equivalence check: two outer segments vs one whole sequence,
 * including full parameter gradients, input/query gradients and boundary
 * state cotangents. Uses a tiny deterministic sequence. It requires an empty
 * optimizer gradient/active bitmap and leaves that accumulator empty. */
int ama10_core_stream_bptt_segment_parity_self_test(
    ama10_core_sequence_bptt_t *sequence,
    ama10_core_joint_optimizer_t *optimizer,
    double *out_max_gradient_abs_error,
    double *out_max_input_abs_error,
    double *out_max_state_abs_error);

#ifdef __cplusplus
}
#endif

#endif /* AMA10_CORE_STREAM_BPTT_H */
