#include "ama10_core_dynamic_text_stream.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

_Static_assert(sizeof(float) == 4u,
               "dynamic text stream checkpoints require FP32");
_Static_assert(sizeof(ama10_core_dynamic_text_stream_state_t) <= UINT32_MAX,
               "dynamic text state byte count must fit the schema field");
_Static_assert(sizeof(ama10_core_dynamic_text_stream_aux_t) <= UINT32_MAX,
               "dynamic text cotangent byte count must fit the schema field");

static int dynamic_text_floats_finite(const float *values, size_t count) {
    if (!values) return 0;
    for (size_t i = 0u; i < count; ++i)
        if (!isfinite(values[i])) return 0;
    return 1;
}

static int dynamic_text_bytes_zero(const void *data, size_t bytes) {
    const uint8_t *values = (const uint8_t *)data;
    if (!data) return 0;
    for (size_t i = 0u; i < bytes; ++i)
        if (values[i] != 0u) return 0;
    return 1;
}

static int dynamic_text_mul_size(size_t a, size_t b, size_t *out) {
    if (!out || (b != 0u && a > SIZE_MAX / b)) return -1;
    *out = a * b;
    return 0;
}

static uint64_t dynamic_text_segment_limit(uint64_t max_cells,
                                           uint32_t segment_capacity) {
    uint64_t cells_per_segment = segment_capacity / 8u;
    if (!cells_per_segment) cells_per_segment = 1u;
    return 1u + (max_cells - 1u) / cells_per_segment;
}

void ama10_core_dynamic_text_stream_state_reset(
    ama10_core_dynamic_text_stream_state_t *state) {
    if (!state) return;
    memset(state, 0, sizeof(*state));
    state->schema_version = AMA10_CORE_DYNAMIC_TEXT_STREAM_STATE_SCHEMA;
    state->payload_bytes = (uint32_t)sizeof(*state);
    ama10_core_dynamic_jepa_stream_state_reset(&state->target_jepa);
    ama10_core_dynamic_jepa_target_ring_reset(
        &state->target_supercell_prefix);
    ama10_core_hier_memory_state_reset(&state->hierarchical_memory, 0u, 0u);
}

int ama10_core_dynamic_text_stream_state_validate(
    const ama10_core_dynamic_text_stream_state_t *state) {
    if (!state || state->schema_version !=
            AMA10_CORE_DYNAMIC_TEXT_STREAM_STATE_SCHEMA ||
        state->payload_bytes != sizeof(*state) ||
        state->has_previous_event > 1u || state->utf8_pending_count >
            AMA10_CORE_DYNAMIC_TEXT_STREAM_UTF8_PENDING ||
        state->decoder_history_count > AMA10_CORE_DYNAMIC_TEXT_STREAM_HISTORY ||
        state->decoder_history_head >= AMA10_CORE_DYNAMIC_TEXT_STREAM_HISTORY ||
        state->last_core_output_valid > 1u ||
        state->has_pending_token > 1u || state->pending_token >= 320u ||
        state->pending_assistant_target > 1u ||
        state->pending_record_boundary > 1u ||
        state->open_supercell_assistant_target_mask > 1u ||
        state->previous_supercell_assistant_target_mask > 1u ||
        state->has_previous_supercell > 1u ||
        !dynamic_text_bytes_zero(state->reserved, sizeof(state->reserved)) ||
        !dynamic_text_bytes_zero(state->reserved_history,
                                 sizeof(state->reserved_history)) ||
        !dynamic_text_floats_finite(state->open_cell_scan_state,
                                    AMA10_CORE_WIDTH) ||
        !dynamic_text_floats_finite(state->trace_fast, AMA10_CORE_WIDTH) ||
        !dynamic_text_floats_finite(state->trace_slow, AMA10_CORE_WIDTH) ||
        !dynamic_text_floats_finite(state->open_supercell_scan_state,
                                    AMA10_CORE_WIDTH) ||
        !dynamic_text_floats_finite(state->supercell_trace_fast,
                                    AMA10_CORE_WIDTH) ||
        !dynamic_text_floats_finite(state->supercell_trace_slow,
                                    AMA10_CORE_WIDTH) ||
        !dynamic_text_floats_finite(state->target_open_supercell_scan_state,
                                    AMA10_CORE_WIDTH) ||
        !dynamic_text_floats_finite(state->target_supercell_trace_fast,
                                    AMA10_CORE_WIDTH) ||
        !dynamic_text_floats_finite(state->target_supercell_trace_slow,
                                    AMA10_CORE_WIDTH) ||
        !dynamic_text_floats_finite(state->last_core_output,
                                    AMA10_CORE_WIDTH) ||
        ama10_core_dynamic_jepa_stream_state_validate(
            &state->target_jepa) != 0 ||
        ama10_core_dynamic_jepa_target_ring_validate(
            &state->target_supercell_prefix) != 0 ||
        ama10_core_hier_memory_state_validate(
            &state->hierarchical_memory) != 0 ||
        state->hierarchical_memory.next_cell_ordinal !=
            state->next_cell_ordinal) return -1;
    for (uint32_t i = 0u; i < AMA10_CORE_DYNAMIC_TEXT_STREAM_HISTORY; ++i)
        if (state->decoder_byte_history[i] >= 320u) return -2;
    if (!state->open_event_count && state->open_byte_count) return -3;
    if (state->open_event_count &&
        state->open_first_event_ordinal > state->next_event_ordinal) return -3;
    if (state->open_supercell_cell_count &&
        state->open_supercell_first_cell_ordinal >
            state->hierarchical_memory.next_cell_ordinal) return -4;
    if (state->open_supercell_cell_count &&
        state->open_supercell_cell_count !=
            state->hierarchical_memory.next_cell_ordinal -
                state->open_supercell_first_cell_ordinal) return -4;
    if (!state->open_supercell_cell_count &&
        state->open_supercell_record_id != 0u) return -4;
    return 0;
}

void ama10_core_dynamic_text_stream_aux_reset(
    ama10_core_dynamic_text_stream_aux_t *aux) {
    if (!aux) return;
    memset(aux, 0, sizeof(*aux));
    aux->schema_version = AMA10_CORE_DYNAMIC_TEXT_STREAM_AUX_SCHEMA;
    aux->payload_bytes = (uint32_t)sizeof(*aux);
    ama10_core_hier_memory_aux_reset(&aux->hierarchical_memory);
}

int ama10_core_dynamic_text_stream_aux_validate(
    const ama10_core_dynamic_text_stream_aux_t *aux) {
    const size_t width = (size_t)AMA10_CORE_WIDTH;
    if (!aux) return -1;
    /* stream_bptt seeds the terminal cotangent as an all-zero byte payload. */
    if (dynamic_text_bytes_zero(aux, sizeof(*aux))) return 0;
    if (aux->schema_version !=
            AMA10_CORE_DYNAMIC_TEXT_STREAM_AUX_SCHEMA ||
        aux->payload_bytes != sizeof(*aux) ||
        !dynamic_text_bytes_zero(aux->reserved, sizeof(aux->reserved)) ||
        !dynamic_text_floats_finite(aux->d_open_cell_scan_state, width) ||
        !dynamic_text_floats_finite(aux->d_trace_fast, width) ||
        !dynamic_text_floats_finite(aux->d_trace_slow, width) ||
        !dynamic_text_floats_finite(aux->d_open_supercell_scan_state, width) ||
        !dynamic_text_floats_finite(aux->d_supercell_trace_fast, width) ||
        !dynamic_text_floats_finite(aux->d_supercell_trace_slow, width) ||
        ama10_core_hier_memory_aux_validate(
            &aux->hierarchical_memory) != 0 ||
        !dynamic_text_floats_finite(aux->d_last_core_output, width)) return -1;
    return 0;
}

int ama10_core_dynamic_text_stream_global_positions(
    uint64_t first_cell_ordinal, uint32_t cells,
    uint64_t *out_global_position_ids) {
    if (!cells || !out_global_position_ids ||
        first_cell_ordinal >= AMA10_CORE_DYNAMIC_TEXT_STREAM_POSITION_LIMIT ||
        (uint64_t)cells > AMA10_CORE_DYNAMIC_TEXT_STREAM_POSITION_LIMIT -
            first_cell_ordinal) return -1;
    for (uint32_t i = 0u; i < cells; ++i)
        out_global_position_ids[i] = first_cell_ordinal + (uint64_t)i;
    return 0;
}

int ama10_core_dynamic_text_stream_event_forward(
    ama10_core_event_adapter_t *adapter,
    const ama10_core_device_weights_t *weights,
    ama10_core_event_kind_t kind, uint32_t cells,
    ama10_cl_mem_t input_features, ama10_cl_mem_t query_features,
    uint64_t first_global_cell_ordinal, ama10_cl_mem_t output_events) {
    uint64_t *position_ids;
    size_t position_bytes;
    int rc;
    if (!adapter || !adapter->initialized || !weights || !cells ||
        cells > adapter->max_positions || !input_features || !query_features ||
        !output_events) return -1;
    if (dynamic_text_mul_size((size_t)cells, sizeof(*position_ids),
                              &position_bytes) != 0) return -2;
    position_ids = (uint64_t *)malloc(position_bytes);
    if (!position_ids) return -3;
    if (ama10_core_dynamic_text_stream_global_positions(
            first_global_cell_ordinal, cells, position_ids) != 0) {
        free(position_ids);
        return -4;
    }
    rc = ama10_core_event_adapter_forward_u64(adapter, weights, kind, cells,
        input_features, query_features, position_ids, output_events);
    free(position_ids);
    return rc;
}

int ama10_core_dynamic_text_stream_checkpoint_bytes(
    uint64_t max_cells, uint32_t segment_capacity, uint64_t *out_bytes) {
    ama10_core_stream_bptt_config_t config;
    if (out_bytes) *out_bytes = 0u;
    if (!out_bytes || !max_cells || !segment_capacity ||
        max_cells > AMA10_CORE_DYNAMIC_TEXT_STREAM_POSITION_LIMIT) return -1;
    memset(&config, 0, sizeof(config));
    config.segment_capacity = segment_capacity;
    config.max_cells = max_cells;
    config.max_segments = dynamic_text_segment_limit(max_cells,
                                                      segment_capacity);
    config.router_state_schema_version =
        AMA10_CORE_DYNAMIC_TEXT_STREAM_STATE_SCHEMA;
    config.callback_cursor_schema_version =
        AMA10_CORE_TRAIN_STREAM_CURSOR_SCHEMA;
    config.auxiliary_cotangent_schema_version =
        AMA10_CORE_DYNAMIC_TEXT_STREAM_AUX_SCHEMA;
    config.router_state_bytes = sizeof(ama10_core_dynamic_text_stream_state_t);
    config.callback_cursor_bytes = sizeof(ama10_core_train_stream_cursor_t);
    config.auxiliary_cotangent_bytes =
        sizeof(ama10_core_dynamic_text_stream_aux_t);
    return ama10_core_stream_bptt_checkpoint_bytes(&config, out_bytes);
}

int ama10_core_dynamic_text_stream_init(
    ama10_core_dynamic_text_stream_t *trainer,
    ama10_core_sequence_bptt_t *sequence,
    ama10_core_joint_optimizer_t *optimizer,
    uint32_t segment_capacity, uint64_t max_cells,
    uint64_t max_host_checkpoint_bytes,
    const ama10_core_dynamic_text_stream_ops_t *ops,
    void *user) {
    ama10_core_stream_bptt_config_t config;
    ama10_core_stream_bptt_ops_t runner_ops;
    int rc;
    if (!trainer || !sequence || !optimizer || !ops ||
        max_cells > AMA10_CORE_DYNAMIC_TEXT_STREAM_POSITION_LIMIT ||
        !ops->read_segment || !ops->objective_gradient ||
        !ops->backward_input) return -1;
    memset(trainer, 0, sizeof(*trainer));
    memset(&config, 0, sizeof(config));
    memset(&runner_ops, 0, sizeof(runner_ops));
    config.segment_capacity = segment_capacity;
    config.max_cells = max_cells;
    config.max_segments = dynamic_text_segment_limit(max_cells,
                                                      segment_capacity);
    config.router_state_schema_version =
        AMA10_CORE_DYNAMIC_TEXT_STREAM_STATE_SCHEMA;
    config.callback_cursor_schema_version =
        AMA10_CORE_TRAIN_STREAM_CURSOR_SCHEMA;
    config.auxiliary_cotangent_schema_version =
        AMA10_CORE_DYNAMIC_TEXT_STREAM_AUX_SCHEMA;
    config.router_state_bytes = sizeof(ama10_core_dynamic_text_stream_state_t);
    config.callback_cursor_bytes = sizeof(ama10_core_train_stream_cursor_t);
    config.auxiliary_cotangent_bytes =
        sizeof(ama10_core_dynamic_text_stream_aux_t);
    config.max_host_checkpoint_bytes = max_host_checkpoint_bytes;
    runner_ops.read_segment = ops->read_segment;
    runner_ops.commit_segment_state = ops->commit_segment_state;
    runner_ops.make_output_gradient = ops->objective_gradient;
    runner_ops.backward_input = ops->backward_input;
    rc = ama10_core_stream_bptt_init(&trainer->runner, sequence, optimizer,
                                      &config, &runner_ops, user);
    if (rc != 0) return rc;
    trainer->initialized = 1u;
    return 0;
}

void ama10_core_dynamic_text_stream_destroy(
    ama10_core_dynamic_text_stream_t *trainer) {
    if (!trainer) return;
    ama10_core_stream_bptt_destroy(&trainer->runner);
    memset(trainer, 0, sizeof(*trainer));
}

static int dynamic_text_cursor_valid(
    const ama10_core_train_stream_cursor_t *cursor) {
    if (!cursor || cursor->schema_version !=
            AMA10_CORE_TRAIN_STREAM_CURSOR_SCHEMA ||
        cursor->has_current_record > 1u ||
        cursor->record_boundary_pending > 1u || cursor->reserved != 0u ||
        !cursor->record_count || !cursor->file_bytes ||
        cursor->permutation_cursor > cursor->record_count) return 0;
    return 1;
}

static void dynamic_text_copy_position_scalars(
    ama10_core_stream_position_t *dst,
    const ama10_core_stream_position_t *src) {
    memset(dst, 0, sizeof(*dst));
    if (!src) return;
    dst->cell_ordinal = src->cell_ordinal;
    dst->byte_ordinal = src->byte_ordinal;
    dst->source_record_id = src->source_record_id;
    dst->source_byte_offset = src->source_byte_offset;
    dst->sampler_epoch = src->sampler_epoch;
    dst->sampler_position = src->sampler_position;
    memcpy(dst->rng_state, src->rng_state, sizeof(dst->rng_state));
    dst->source_split = src->source_split;
    dst->flags = src->flags;
    memcpy(dst->source_sha256, src->source_sha256,
           sizeof(dst->source_sha256));
}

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
    ama10_core_stream_bptt_report_t *out_report) {
    ama10_core_stream_position_t initial, final;
    ama10_core_dynamic_text_stream_state_t *initial_state_local = NULL;
    ama10_core_dynamic_text_stream_state_t *final_state_local = NULL;
    ama10_core_train_stream_cursor_t initial_cursor_local;
    ama10_core_train_stream_cursor_t final_cursor_local;
    int rc;
    if (out_report) memset(out_report, 0, sizeof(*out_report));
    if (!trainer || !trainer->initialized || !out_report ||
        !dynamic_text_cursor_valid(initial_cursor) ||
        (initial_state &&
            ama10_core_dynamic_text_stream_state_validate(initial_state) != 0) ||
        (initial_position &&
            initial_position->source_split != AMA10_CORE_STREAM_SOURCE_UNKNOWN &&
            initial_position->source_split != AMA10_CORE_STREAM_SOURCE_TRAIN) ||
        (!out_final_state && !out_final_cursor && !out_final_position)) return -1;
    if (initial_position && initial_position->source_split ==
            AMA10_CORE_STREAM_SOURCE_TRAIN &&
        memcmp(initial_position->source_sha256, initial_cursor->source_sha256,
               sizeof(initial_cursor->source_sha256)) != 0) return -2;

    initial_state_local = (ama10_core_dynamic_text_stream_state_t *)
        malloc(sizeof(*initial_state_local));
    final_state_local = (ama10_core_dynamic_text_stream_state_t *)
        malloc(sizeof(*final_state_local));
    if (!initial_state_local || !final_state_local) {
        free(initial_state_local);
        free(final_state_local);
        return -3;
    }
    if (initial_state) *initial_state_local = *initial_state;
    else ama10_core_dynamic_text_stream_state_reset(initial_state_local);
    *final_state_local = *initial_state_local;
    initial_cursor_local = *initial_cursor;
    final_cursor_local = initial_cursor_local;
    dynamic_text_copy_position_scalars(&initial, initial_position);
    initial.router_state = (uint8_t *)initial_state_local;
    initial.callback_cursor = (uint8_t *)&initial_cursor_local;
    if (initial.source_split == AMA10_CORE_STREAM_SOURCE_UNKNOWN) {
        initial.source_split = AMA10_CORE_STREAM_SOURCE_TRAIN;
        memcpy(initial.source_sha256, initial_cursor->source_sha256,
               sizeof(initial.source_sha256));
        initial.sampler_epoch = initial_cursor->epoch;
        initial.sampler_position = initial_cursor->permutation_cursor;
        initial.rng_state[0] = initial_cursor->rng_state;
    }
    if (initial.cell_ordinal >= AMA10_CORE_DYNAMIC_TEXT_STREAM_POSITION_LIMIT ||
        trainer->runner.config.max_cells >
            AMA10_CORE_DYNAMIC_TEXT_STREAM_POSITION_LIMIT -
            initial.cell_ordinal ||
        initial_state_local->next_cell_ordinal != initial.cell_ordinal ||
        initial_state_local->next_byte_ordinal != initial.byte_ordinal) {
        free(initial_state_local);
        free(final_state_local);
        return -2;
    }
    final = initial;
    final.router_state = (uint8_t *)final_state_local;
    final.callback_cursor = (uint8_t *)&final_cursor_local;
    rc = ama10_core_stream_bptt_run(&trainer->runner, &initial,
        initial_bdh_state, state_floats, &final, out_final_bdh_state,
        out_report);
    if (rc != 0) {
        free(initial_state_local);
        free(final_state_local);
        return rc;
    }
    if (final.source_split != AMA10_CORE_STREAM_SOURCE_TRAIN ||
        ama10_core_dynamic_text_stream_state_validate(final_state_local) != 0 ||
        final_state_local->next_cell_ordinal != final.cell_ordinal ||
        final_state_local->next_byte_ordinal != final.byte_ordinal ||
        !dynamic_text_cursor_valid(&final_cursor_local) ||
        memcmp(final.source_sha256, final_cursor_local.source_sha256,
               sizeof(final.source_sha256)) != 0) {
        free(initial_state_local);
        free(final_state_local);
        return -4;
    }
    if (out_final_state) *out_final_state = *final_state_local;
    if (out_final_cursor) *out_final_cursor = final_cursor_local;
    if (out_final_position) {
        dynamic_text_copy_position_scalars(out_final_position, &final);
        out_final_position->router_state = out_final_state ?
            (uint8_t *)out_final_state : NULL;
        out_final_position->callback_cursor = out_final_cursor ?
            (uint8_t *)out_final_cursor : NULL;
    }
    free(initial_state_local);
    free(final_state_local);
    return 0;
}
