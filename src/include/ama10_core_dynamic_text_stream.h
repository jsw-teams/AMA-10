#ifndef AMA10_CORE_DYNAMIC_TEXT_STREAM_H
#define AMA10_CORE_DYNAMIC_TEXT_STREAM_H

#include "ama10_core_stream_bptt.h"
#include "ama10_core_train_stream_data.h"
#include "ama10_core_event_adapter.h"
#include "ama10_core_dynamic_jepa.h"
#include "ama10_core_hier_memory.h"

#ifdef __cplusplus
extern "C" {
#endif

#define AMA10_CORE_DYNAMIC_TEXT_STREAM_STATE_SCHEMA 4u
#define AMA10_CORE_DYNAMIC_TEXT_STREAM_TARGET_STATE_FLOATS \
    AMA10_CORE_DYNAMIC_JEPA_BDH_STATE_FLOATS
#define AMA10_CORE_DYNAMIC_TEXT_STREAM_AUX_SCHEMA 2u
#define AMA10_CORE_DYNAMIC_TEXT_STREAM_HISTORY 8u
#define AMA10_CORE_DYNAMIC_TEXT_STREAM_UTF8_PENDING 4u
#define AMA10_CORE_DYNAMIC_TEXT_STREAM_POSITION_LIMIT UINT64_C(16777216)

/* Versioned, pointer-free checkpoint payload for one continuous text stream.
 * Opaque router_state bytes in stream BPTT hold this object. callback_cursor
 * holds ama10_core_train_stream_cursor_t separately. Floats and counters are
 * copied byte-for-byte by the runner and replayed from the deterministic
 * train cursor; the raw byte tape is never retained. */
typedef struct {
    uint32_t schema_version;
    uint32_t payload_bytes;
    uint64_t next_event_ordinal;
    uint64_t next_byte_ordinal;
    uint64_t next_cell_ordinal;
    uint64_t open_first_event_ordinal;
    uint64_t open_first_byte_ordinal;
    uint64_t open_event_count;
    uint64_t open_byte_count;
    uint64_t open_record_id;
    uint32_t open_role_id;
    uint32_t open_modality_id;
    uint32_t open_assistant_target_mask;
    uint32_t previous_role_id;
    uint32_t previous_modality_id;
    uint32_t previous_assistant_target_mask;
    uint32_t has_previous_event;
    uint32_t utf8_pending_count;
    uint32_t parser_role_id;
    uint32_t parser_modality_id;
    uint32_t parser_assistant_target_mask;
    uint32_t decoder_history_count;
    uint32_t decoder_history_head;
    uint32_t last_core_output_valid;
    uint32_t has_pending_token;
    uint32_t pending_token;
    uint32_t pending_assistant_target;
    uint32_t pending_record_boundary;
    uint64_t pending_record_id;
    uint64_t pending_record_file_offset;
    uint64_t pending_record_token_offset;
    uint64_t open_supercell_first_cell_ordinal;
    uint64_t open_supercell_cell_count;
    uint64_t open_supercell_record_id;
    uint32_t open_supercell_role_id;
    uint32_t open_supercell_modality_id;
    uint32_t open_supercell_assistant_target_mask;
    uint32_t previous_supercell_role_id;
    uint32_t previous_supercell_modality_id;
    uint32_t previous_supercell_assistant_target_mask;
    uint32_t has_previous_supercell;
    uint32_t reserved[4];
    uint8_t utf8_pending[AMA10_CORE_DYNAMIC_TEXT_STREAM_UTF8_PENDING];
    uint16_t decoder_byte_history[AMA10_CORE_DYNAMIC_TEXT_STREAM_HISTORY];
    uint16_t reserved_history[AMA10_CORE_DYNAMIC_TEXT_STREAM_HISTORY];
    float open_cell_scan_state[AMA10_CORE_WIDTH];
    float trace_fast[AMA10_CORE_WIDTH];
    float trace_slow[AMA10_CORE_WIDTH];
    float open_supercell_scan_state[AMA10_CORE_WIDTH];
    float supercell_trace_fast[AMA10_CORE_WIDTH];
    float supercell_trace_slow[AMA10_CORE_WIDTH];
    /* EMA page state advances over the online learned page partition. The
     * stop-gradient target therefore stays aligned even when a page spans
     * stream segments; its scan and trace are checkpointed for exact replay. */
    uint64_t target_open_supercell_first_cell_ordinal;
    uint64_t target_open_supercell_cell_count;
    float target_open_supercell_scan_state[AMA10_CORE_WIDTH];
    float target_supercell_trace_fast[AMA10_CORE_WIDTH];
    float target_supercell_trace_slow[AMA10_CORE_WIDTH];
    float last_core_output[AMA10_CORE_WIDTH];
    ama10_core_hier_memory_state_t hierarchical_memory;
    /* Versioned EMA target-core BDH state plus this segment's target prefix.
     * Its prefix holds features+spans+record IDs, so reverse JEPA can carry a
     * future ring across short segments and enforce assistant/record masks. */
    ama10_core_dynamic_jepa_stream_state_t target_jepa;
    ama10_core_dynamic_jepa_target_ring_t target_supercell_prefix;
} ama10_core_dynamic_text_stream_state_t;

/* Cotangent transported from the next segment. The callback adds
 * d_last_core_output to the preceding segment's final core output gradient,
 * then sends the open-cell and trace cotangents through the router/trace VJP.
 * Discrete parser and byte-history fields intentionally have no cotangent. */
typedef struct {
    uint32_t schema_version;
    uint32_t payload_bytes;
    uint32_t reserved[4];
    float d_open_cell_scan_state[AMA10_CORE_WIDTH];
    float d_trace_fast[AMA10_CORE_WIDTH];
    float d_trace_slow[AMA10_CORE_WIDTH];
    float d_open_supercell_scan_state[AMA10_CORE_WIDTH];
    float d_supercell_trace_fast[AMA10_CORE_WIDTH];
    float d_supercell_trace_slow[AMA10_CORE_WIDTH];
    ama10_core_hier_memory_aux_t hierarchical_memory;
    float d_last_core_output[AMA10_CORE_WIDTH];
} ama10_core_dynamic_text_stream_aux_t;

/* Stream-specific callbacks are deliberately train-only. `read_segment`
 * deterministically re-reads source bytes from the checkpointed cursor,
 * constructs dynamic cells and core inputs, and advances only complete cells.
 * The objective callback computes assistant-masked decoder CE plus EMA
 * self-target JEPA over the stream's globally normalized pair set.
 * `backward_input` composes dynamic-cell pooling, router and fast/slow trace
 * VJPs, including all incoming recurrent cotangents. Neither callback may
 * apply an optimizer update. */
typedef struct {
    ama10_core_stream_read_segment_fn read_segment;
    ama10_core_stream_commit_segment_state_fn commit_segment_state;
    ama10_core_stream_make_gradient_fn objective_gradient;
    ama10_core_stream_backward_input_fn backward_input;
} ama10_core_dynamic_text_stream_ops_t;

typedef struct {
    const char *train_path;
    const char *seed_checkpoint;
    const char *candidate_out; /* New file only; never replaces seed. */
    int platform_idx;
    int device_idx;
    uint32_t segment_cells; /* max 4096 completed dynamic cells per BPTT segment */
    uint64_t max_cells;
    uint32_t bptt_chunk_cells;
    float learning_rate;
    float weight_decay;
    float target_ema_beta;
    float rate_distortion_lambda;
    float target_mean_span_events;
    float target_mean_supercell_span_cells; /* zero selects 64 cells */
    float jepa_variance_floor;
    float jepa_prediction_variance_weight;
    float jepa_contrastive_weight;
    float jepa_temperature;
    uint64_t stream_seed;
    uint64_t stream_epoch;
} ama10_core_dynamic_text_stream_train_config_t;

typedef struct {
    ama10_core_stream_bptt_report_t bptt;
    double text_loss;
    double rate_distortion_loss;
    double jepa_loss;
    double jepa_page_loss;
    double learned_boundary_rate;
    double forced_before_rate;
    double mean_boundary_probability;
    double probability_q10;
    double probability_q50;
    double probability_q90;
    double target_mean_span_events;
    double supercell_rate_distortion_loss;
    double supercell_learned_boundary_rate;
    double supercell_mean_boundary_probability;
    double target_mean_supercell_span_cells;
    double supercell_mean_span_cells;
    double target_learned_boundary_rate;
    double actual_mean_span_events;
    double target_supercell_boundary_rate;
    uint64_t learned_boundaries;
    uint64_t rate_eligible_positions;
    uint64_t forced_before_boundaries;
    uint64_t supercell_learned_boundaries;
    uint64_t supercell_rate_eligible_positions;
    uint64_t supercell_forced_before_boundaries;
    uint64_t supercell_pages;
    uint64_t supercell_cells;
    uint64_t assistant_targets;
    uint64_t jepa_global_pairs;
    uint64_t jepa_local_pairs;
    uint64_t jepa_page_global_pairs;
    uint64_t jepa_page_local_pairs;
    uint64_t jepa_page_horizon_pair_counts[5];
    uint32_t jepa_page_enabled;
    uint64_t jepa_horizon_pair_counts[4];
    uint64_t optimizer_step;
    uint64_t active_bytes;
} ama10_core_dynamic_text_stream_train_result_t;

typedef struct {
    ama10_core_stream_bptt_t runner;
    uint32_t initialized;
} ama10_core_dynamic_text_stream_t;

void ama10_core_dynamic_text_stream_state_reset(
    ama10_core_dynamic_text_stream_state_t *state);
int ama10_core_dynamic_text_stream_state_validate(
    const ama10_core_dynamic_text_stream_state_t *state);
void ama10_core_dynamic_text_stream_aux_reset(
    ama10_core_dynamic_text_stream_aux_t *aux);
int ama10_core_dynamic_text_stream_aux_validate(
    const ama10_core_dynamic_text_stream_aux_t *aux);

/* Builds segment-local storage containing the real global cell ordinals used
 * by ama10_core_event_adapter_forward_u64. It rejects positions at or beyond
 * the 2^24 unique-position horizon; it never truncates or wraps IDs. */
int ama10_core_dynamic_text_stream_global_positions(
    uint64_t first_cell_ordinal, uint32_t cells,
    uint64_t *out_global_position_ids);

/* Stream-safe event adapter call. Positions are derived from the segment's
 * global cell ordinal and forwarded through the uint64 API with no reduction. */
int ama10_core_dynamic_text_stream_event_forward(
    ama10_core_event_adapter_t *adapter,
    const ama10_core_device_weights_t *weights,
    ama10_core_event_kind_t kind, uint32_t cells,
    ama10_cl_mem_t input_features, ama10_cl_mem_t query_features,
    uint64_t first_global_cell_ordinal, ama10_cl_mem_t output_events);

/* Host checkpoint size is the recurrent BDH state plus the complete dynamic
 * text payload, source cursor and scalar metadata at each segment boundary.
 * It is independent of raw stream byte/token count except for checkpoint
 * count. Device activations are bounded by segment_capacity and sequence
 * BPTT's configured chunk size. */
int ama10_core_dynamic_text_stream_checkpoint_bytes(
    uint64_t max_cells, uint32_t segment_capacity, uint64_t *out_bytes);

int ama10_core_dynamic_text_stream_init(
    ama10_core_dynamic_text_stream_t *trainer,
    ama10_core_sequence_bptt_t *sequence,
    ama10_core_joint_optimizer_t *optimizer,
    uint32_t segment_capacity, uint64_t max_cells,
    uint64_t max_host_checkpoint_bytes,
    const ama10_core_dynamic_text_stream_ops_t *ops,
    void *user);
void ama10_core_dynamic_text_stream_destroy(
    ama10_core_dynamic_text_stream_t *trainer);

/* One full-context training update's forward checkpoint/reverse replay.
 * Initial and final cursor must use AMA10_CORE_TRAIN_STREAM_CURSOR_SCHEMA.
 * The caller owns the explicitly selected train file and callback user state.
 * Optimizer gradients are accumulated, but never applied here. */
int ama10_core_dynamic_text_stream_run(
    ama10_core_dynamic_text_stream_t *trainer,
    const ama10_core_stream_position_t *initial_position,
    const ama10_core_dynamic_text_stream_state_t *initial_state,
    const ama10_core_train_stream_cursor_t *initial_cursor,
    const float *initial_bdh_state, size_t state_floats,
    ama10_core_stream_position_t *out_final_position,
    ama10_core_dynamic_text_stream_state_t *out_final_state,
    ama10_core_train_stream_cursor_t *out_final_cursor,
    float *out_final_bdh_state,
    ama10_core_stream_bptt_report_t *out_report);

/* Real SFT path: deterministic train-only byte/token source, dynamic router
 * and trace, unified core BPTT, assistant-only decoder CE plus EMA self-target
 * JEPA, full router/trace/pooling VJP, one optimizer apply, then a new
 * candidate checkpoint. */
int ama10_core_dynamic_text_stream_train_once(
    const ama10_core_dynamic_text_stream_train_config_t *config,
    ama10_core_dynamic_text_stream_train_result_t *out_result);

#ifdef __cplusplus
}
#endif

#endif /* AMA10_CORE_DYNAMIC_TEXT_STREAM_H */
