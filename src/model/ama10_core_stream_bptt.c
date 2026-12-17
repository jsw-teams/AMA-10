#include "ama10_core_stream_bptt.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#define STREAM_WIDTH AMA10_CORE_WIDTH
#define STREAM_QUERY AMA10_CORE_QUERY

_Static_assert(sizeof(float) == 4u, "stream BPTT requires FP32 host state");

typedef struct {
    uint64_t cell_ordinal;
    uint64_t byte_ordinal;
    uint64_t source_record_id;
    uint64_t source_byte_offset;
    uint64_t sampler_epoch;
    uint64_t sampler_position;
    uint64_t rng_state[4];
    uint32_t source_split;
    uint32_t flags;
    uint8_t source_sha256[32];
} stream_checkpoint_meta_t;

typedef struct {
    stream_checkpoint_meta_t *meta;
    float *bdh_state;
    uint8_t *payload;
    uint64_t capacity;
    uint64_t count;
    size_t state_floats;
    size_t payload_bytes_per_entry;
    uint64_t allocated_bytes;
} stream_checkpoint_store_t;

static int stream_mul_size(size_t a, size_t b, size_t *out) {
    if (!out || (b && a > SIZE_MAX / b)) return -1;
    *out = a * b;
    return 0;
}

static int stream_add_u64(uint64_t a, uint64_t b, uint64_t *out) {
    if (!out || b > UINT64_MAX - a) return -1;
    *out = a + b;
    return 0;
}

static int stream_device_alloc(ama10_ocl_ctx_t *ctx, ama10_cl_mem_t *out,
                               size_t bytes) {
    if (!ctx || !ctx->initialized || !out || !bytes ||
        bytes > ctx->info.max_mem_alloc_bytes) return -1;
    *out = ama10_ocl_alloc(ctx, bytes);
    return *out ? 0 : -2;
}

static void stream_device_free(ama10_ocl_ctx_t *ctx, ama10_cl_mem_t *mem,
                               size_t bytes) {
    if (ctx && ctx->initialized && mem && *mem)
        (void)ama10_ocl_free(ctx, mem, bytes);
}

static size_t stream_payload_bytes(
    const ama10_core_stream_bptt_config_t *config) {
    if (!config || config->router_state_bytes >
            SIZE_MAX - config->callback_cursor_bytes) return 0u;
    return config->router_state_bytes + config->callback_cursor_bytes;
}

static uint64_t stream_meta_bytes(void) {
    return (uint64_t)sizeof(stream_checkpoint_meta_t);
}

static uint64_t stream_segment_capacity_count(
    const ama10_core_stream_bptt_config_t *config) {
    if (!config || !config->max_cells || !config->segment_capacity) return 0u;
    if (config->max_segments) return config->max_segments;
    return 1u + (config->max_cells - 1u) /
                    (uint64_t)config->segment_capacity;
}

static int stream_config_valid(
    const ama10_core_stream_bptt_config_t *config) {
    uint64_t state_bytes = (uint64_t)ama10_core_sequence_bptt_state_float_count() *
                           (uint64_t)sizeof(float);
    uint64_t minimum_segments;
    if (!config || !config->segment_capacity ||
        config->segment_capacity > AMA10_CORE_STREAM_BPTT_MAX_SEGMENT_CELLS ||
        !config->max_cells || !state_bytes ||
        (config->router_state_bytes &&
            !config->router_state_schema_version) ||
        (config->callback_cursor_bytes &&
            !config->callback_cursor_schema_version) ||
        (config->auxiliary_cotangent_bytes &&
            !config->auxiliary_cotangent_schema_version) ||
        config->router_state_bytes > SIZE_MAX - config->callback_cursor_bytes ||
        config->router_state_bytes + config->callback_cursor_bytes >
            SIZE_MAX - (size_t)state_bytes - sizeof(stream_checkpoint_meta_t))
        return -1;
    minimum_segments = 1u + (config->max_cells - 1u) /
                           (uint64_t)config->segment_capacity;
    if (config->max_segments && config->max_segments < minimum_segments)
        return -1;
    return 0;
}

int ama10_core_stream_bptt_checkpoint_bytes(
    const ama10_core_stream_bptt_config_t *config,
    uint64_t *out_bytes) {
    uint64_t segments, entries, state_bytes, entry_bytes, payload_bytes, total;
    if (out_bytes) *out_bytes = 0u;
    if (!out_bytes || stream_config_valid(config) != 0) return -1;
    segments = stream_segment_capacity_count(config);
    if (segments == UINT64_MAX) return -2;
    entries = segments + 1u;
    state_bytes = (uint64_t)ama10_core_sequence_bptt_state_float_count() *
                  (uint64_t)sizeof(float);
    payload_bytes = (uint64_t)config->router_state_bytes +
                    (uint64_t)config->callback_cursor_bytes;
    entry_bytes = stream_meta_bytes();
    if (entry_bytes > UINT64_MAX - state_bytes ||
        (entry_bytes += state_bytes) > UINT64_MAX - payload_bytes) return -2;
    entry_bytes += payload_bytes;
    if (entries && entry_bytes > UINT64_MAX / entries) return -2;
    total = entries * entry_bytes;
    *out_bytes = total;
    return 0;
}

static int stream_store_init(stream_checkpoint_store_t *store,
                             const ama10_core_stream_bptt_config_t *config) {
    uint64_t segments, entries, state_bytes, payload_bytes, total;
    size_t meta_alloc, state_count, state_alloc, payload_alloc;
    if (!store || stream_config_valid(config) != 0) return -1;
    memset(store, 0, sizeof(*store));
    segments = stream_segment_capacity_count(config);
    if (segments == UINT64_MAX) return -2;
    entries = segments + 1u;
    store->state_floats = ama10_core_sequence_bptt_state_float_count();
    store->payload_bytes_per_entry = stream_payload_bytes(config);
    if (!store->state_floats || entries > SIZE_MAX ||
        stream_mul_size((size_t)entries, sizeof(*store->meta),
                        &meta_alloc) != 0 ||
        stream_mul_size((size_t)entries, store->state_floats,
                        &state_count) != 0 ||
        stream_mul_size(state_count, sizeof(float), &state_alloc) != 0 ||
        stream_mul_size((size_t)entries, store->payload_bytes_per_entry,
                        &payload_alloc) != 0) return -2;
    state_bytes = (uint64_t)state_alloc;
    payload_bytes = (uint64_t)payload_alloc;
    total = (uint64_t)meta_alloc;
    if (state_bytes > UINT64_MAX - total) return -2;
    total += state_bytes;
    if (payload_bytes > UINT64_MAX - total) return -2;
    total += payload_bytes;
    if (config->max_host_checkpoint_bytes &&
        total > config->max_host_checkpoint_bytes) return -3;
    store->meta = (stream_checkpoint_meta_t *)calloc(
        (size_t)entries, sizeof(*store->meta));
    store->bdh_state = (float *)malloc(state_alloc);
    if (payload_alloc)
        store->payload = (uint8_t *)calloc(payload_alloc, 1u);
    if (!store->meta || !store->bdh_state ||
        (payload_alloc && !store->payload)) {
        free(store->meta);
        free(store->bdh_state);
        free(store->payload);
        memset(store, 0, sizeof(*store));
        return -4;
    }
    store->capacity = entries;
    store->allocated_bytes = total;
    return 0;
}

static void stream_store_destroy(stream_checkpoint_store_t *store) {
    if (!store) return;
    free(store->meta);
    free(store->bdh_state);
    free(store->payload);
    memset(store, 0, sizeof(*store));
}

static uint64_t stream_store_used_bytes(
    const stream_checkpoint_store_t *store) {
    uint64_t entry_bytes;
    if (!store || !store->count) return 0u;
    entry_bytes = stream_meta_bytes() +
        (uint64_t)store->state_floats * sizeof(float) +
        (uint64_t)store->payload_bytes_per_entry;
    return store->count * entry_bytes;
}

static float *stream_store_bdh(stream_checkpoint_store_t *store,
                               uint64_t index) {
    if (!store || index >= store->capacity) return NULL;
    return store->bdh_state + (size_t)index * store->state_floats;
}

static const float *stream_store_bdh_const(
    const stream_checkpoint_store_t *store, uint64_t index) {
    if (!store || index >= store->capacity) return NULL;
    return store->bdh_state + (size_t)index * store->state_floats;
}

static uint8_t *stream_store_payload(stream_checkpoint_store_t *store,
                                     uint64_t index) {
    if (!store || index >= store->capacity ||
        !store->payload_bytes_per_entry) return NULL;
    return store->payload + (size_t)index * store->payload_bytes_per_entry;
}

static void stream_position_from_meta(
    const stream_checkpoint_meta_t *meta,
    uint8_t *payload,
    size_t router_bytes,
    size_t cursor_bytes,
    ama10_core_stream_position_t *out) {
    memset(out, 0, sizeof(*out));
    out->cell_ordinal = meta->cell_ordinal;
    out->byte_ordinal = meta->byte_ordinal;
    out->source_record_id = meta->source_record_id;
    out->source_byte_offset = meta->source_byte_offset;
    out->sampler_epoch = meta->sampler_epoch;
    out->sampler_position = meta->sampler_position;
    memcpy(out->rng_state, meta->rng_state, sizeof(out->rng_state));
    out->source_split = meta->source_split;
    out->flags = meta->flags;
    memcpy(out->source_sha256, meta->source_sha256,
           sizeof(out->source_sha256));
    out->router_state = router_bytes ? payload : NULL;
    out->callback_cursor = cursor_bytes ? payload + router_bytes : NULL;
}

static void stream_meta_from_position(
    const ama10_core_stream_position_t *position,
    stream_checkpoint_meta_t *out) {
    memset(out, 0, sizeof(*out));
    out->cell_ordinal = position->cell_ordinal;
    out->byte_ordinal = position->byte_ordinal;
    out->source_record_id = position->source_record_id;
    out->source_byte_offset = position->source_byte_offset;
    out->sampler_epoch = position->sampler_epoch;
    out->sampler_position = position->sampler_position;
    memcpy(out->rng_state, position->rng_state, sizeof(out->rng_state));
    out->source_split = position->source_split;
    out->flags = position->flags;
    memcpy(out->source_sha256, position->source_sha256,
           sizeof(out->source_sha256));
}

static void stream_state_from_entry(
    const stream_checkpoint_store_t *store,
    const ama10_core_stream_bptt_config_t *config,
    uint64_t index,
    ama10_core_stream_position_t *out) {
    uint8_t *payload = NULL;
    if (store->payload_bytes_per_entry)
        payload = store->payload + (size_t)index *
                  store->payload_bytes_per_entry;
    stream_position_from_meta(&store->meta[index], payload,
        config->router_state_bytes, config->callback_cursor_bytes, out);
}

static int stream_position_inputs_valid(
    const ama10_core_stream_position_t *position,
    const ama10_core_stream_bptt_config_t *config) {
    if (!position || !config ||
        (config->router_state_bytes && !position->router_state) ||
        (config->callback_cursor_bytes && !position->callback_cursor))
        return 0;
    return 1;
}

static void stream_position_to_entry(
    stream_checkpoint_store_t *store,
    uint64_t index,
    const ama10_core_stream_position_t *position,
    const ama10_core_stream_bptt_config_t *config) {
    uint8_t *payload = stream_store_payload(store, index);
    stream_meta_from_position(position, &store->meta[index]);
    if (store->payload_bytes_per_entry) {
        if (config->router_state_bytes)
            memcpy(payload, position->router_state,
                   config->router_state_bytes);
        if (config->callback_cursor_bytes)
            memcpy(payload + config->router_state_bytes,
                   position->callback_cursor,
                   config->callback_cursor_bytes);
    }
}

static int stream_position_equal(
    const ama10_core_stream_position_t *a,
    const ama10_core_stream_position_t *b,
    const ama10_core_stream_bptt_config_t *config) {
    if (!a || !b || !config || a->cell_ordinal != b->cell_ordinal ||
        a->byte_ordinal != b->byte_ordinal ||
        a->source_record_id != b->source_record_id ||
        a->source_byte_offset != b->source_byte_offset ||
        a->sampler_epoch != b->sampler_epoch ||
        a->sampler_position != b->sampler_position ||
        memcmp(a->rng_state, b->rng_state, sizeof(a->rng_state)) != 0 ||
        a->source_split != b->source_split || a->flags != b->flags ||
        memcmp(a->source_sha256, b->source_sha256,
               sizeof(a->source_sha256)) != 0 ||
        !stream_position_inputs_valid(a, config) ||
        !stream_position_inputs_valid(b, config)) return 0;
    if (config->router_state_bytes &&
        memcmp(a->router_state, b->router_state,
               config->router_state_bytes) != 0) return 0;
    if (config->callback_cursor_bytes &&
        memcmp(a->callback_cursor, b->callback_cursor,
               config->callback_cursor_bytes) != 0) return 0;
    return 1;
}

static int stream_copy_position(
    ama10_core_stream_position_t *dst,
    const ama10_core_stream_position_t *src,
    const ama10_core_stream_bptt_config_t *config) {
    if (!dst || !src || !stream_position_inputs_valid(dst, config) ||
        !stream_position_inputs_valid(src, config)) return -1;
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
    if (config->router_state_bytes)
        memcpy(dst->router_state, src->router_state,
               config->router_state_bytes);
    if (config->callback_cursor_bytes)
        memcpy(dst->callback_cursor, src->callback_cursor,
               config->callback_cursor_bytes);
    return 0;
}

static int stream_position_advance_valid(
    const ama10_core_stream_position_t *before,
    const ama10_core_stream_position_t *after,
    uint32_t cells) {
    uint64_t expected_cell;
    if (!before || !after || !cells ||
        stream_add_u64(before->cell_ordinal, cells, &expected_cell) != 0 ||
        after->cell_ordinal != expected_cell ||
        after->byte_ordinal < before->byte_ordinal ||
        after->source_split != AMA10_CORE_STREAM_SOURCE_TRAIN) return -1;
    return 0;
}

static int stream_state_export_final(
    const stream_checkpoint_store_t *store,
    const ama10_core_stream_bptt_config_t *config,
    uint64_t final_index,
    const float *bdh_state,
    size_t state_floats,
    ama10_core_stream_position_t *out_position,
    float *out_bdh_state) {
    ama10_core_stream_position_t final_position;
    uint8_t *final_payload = NULL;
    if (!out_position && !out_bdh_state) return 0;
    if (out_position && !stream_position_inputs_valid(out_position, config))
        return -1;
    if (out_bdh_state && (!bdh_state || state_floats !=
            ama10_core_sequence_bptt_state_float_count())) return -1;
    if (store->payload_bytes_per_entry)
        final_payload = store->payload + (size_t)final_index *
                        store->payload_bytes_per_entry;
    stream_position_from_meta(&store->meta[final_index], final_payload,
        config->router_state_bytes, config->callback_cursor_bytes,
        &final_position);
    if (out_position && stream_copy_position(out_position, &final_position,
            config) != 0) return -2;
    if (out_bdh_state)
        memcpy(out_bdh_state, bdh_state, state_floats * sizeof(float));
    return 0;
}

int ama10_core_stream_bptt_init(
    ama10_core_stream_bptt_t *stream,
    ama10_core_sequence_bptt_t *sequence,
    ama10_core_joint_optimizer_t *optimizer,
    const ama10_core_stream_bptt_config_t *config,
    const ama10_core_stream_bptt_ops_t *ops,
    void *user) {
    size_t cells, elements;
    uint64_t bytes = 0u;
    ama10_ocl_ctx_t *ctx;
    if (!stream || !sequence || !sequence->initialized || !optimizer ||
        !optimizer->initialized || !config || !ops || !ops->read_segment ||
        !ops->make_output_gradient || !ops->backward_input ||
        stream_config_valid(config) != 0 ||
        config->segment_capacity > sequence->sequence_capacity ||
        optimizer->ctx != sequence->ctx ||
        !optimizer->weights || !optimizer->weights->bf16_weights ||
        ama10_core_stream_bptt_checkpoint_bytes(config, &bytes) != 0)
        return -1;
    memset(stream, 0, sizeof(*stream));
    ctx = sequence->ctx;
    stream->sequence = sequence;
    stream->optimizer = optimizer;
    stream->config = *config;
    stream->ops = *ops;
    stream->user = user;
    cells = (size_t)config->segment_capacity;
    if (stream_mul_size(cells, STREAM_WIDTH, &elements) != 0 ||
        stream_mul_size(elements, sizeof(float), &stream->input_bytes) != 0 ||
        stream_mul_size(cells, STREAM_QUERY, &elements) != 0 ||
        stream_mul_size(elements, sizeof(float), &stream->query_bytes) != 0)
        goto fail;
    stream->output_bytes = stream->input_bytes;
    if (stream_device_alloc(ctx, &stream->inputs, stream->input_bytes) != 0 ||
        stream_device_alloc(ctx, &stream->queries, stream->query_bytes) != 0 ||
        stream_device_alloc(ctx, &stream->outputs, stream->output_bytes) != 0 ||
        stream_device_alloc(ctx, &stream->d_outputs,
                            stream->output_bytes) != 0 ||
        stream_device_alloc(ctx, &stream->d_inputs,
                            stream->input_bytes) != 0 ||
        stream_device_alloc(ctx, &stream->d_queries,
                            stream->query_bytes) != 0) goto fail;
    stream->device_workspace_bytes = (uint64_t)stream->input_bytes * 2u +
        (uint64_t)stream->output_bytes * 2u +
        (uint64_t)stream->query_bytes * 2u;
    stream->initialized = 1;
    return 0;
fail:
    ama10_core_stream_bptt_destroy(stream);
    return -2;
}

void ama10_core_stream_bptt_destroy(ama10_core_stream_bptt_t *stream) {
    ama10_ocl_ctx_t *ctx;
    if (!stream) return;
    ctx = stream->sequence ? stream->sequence->ctx : NULL;
    if (ctx && ctx->initialized) {
        stream_device_free(ctx, &stream->inputs, stream->input_bytes);
        stream_device_free(ctx, &stream->queries, stream->query_bytes);
        stream_device_free(ctx, &stream->outputs, stream->output_bytes);
        stream_device_free(ctx, &stream->d_outputs, stream->output_bytes);
        stream_device_free(ctx, &stream->d_inputs, stream->input_bytes);
        stream_device_free(ctx, &stream->d_queries, stream->query_bytes);
    }
    memset(stream, 0, sizeof(*stream));
}

int ama10_core_stream_bptt_run(
    ama10_core_stream_bptt_t *stream,
    const ama10_core_stream_position_t *initial_position,
    const float *initial_bdh_state,
    size_t state_floats,
    ama10_core_stream_position_t *out_final_position,
    float *out_final_bdh_state,
    ama10_core_stream_bptt_report_t *out_report) {
    stream_checkpoint_store_t store;
    ama10_core_stream_position_t before, after, replay_after;
    float *scratch_bdh = NULL, *cotangent_a = NULL, *cotangent_b = NULL;
    uint8_t *scratch_payload = NULL, *auxiliary_a = NULL, *auxiliary_b = NULL;
    uint64_t state_bytes, payload_bytes, optimizer_step;
    uint64_t total_cells = 0u, total_bytes = 0u;
    double loss_sum = 0.0;
    int rc = -1;
    if (out_report) memset(out_report, 0, sizeof(*out_report));
    memset(&store, 0, sizeof(store));
    if (!stream || !stream->initialized || !out_report ||
        !stream->sequence || !stream->optimizer ||
        (initial_position && !stream_position_inputs_valid(initial_position,
            &stream->config)) ||
        ((initial_bdh_state || out_final_bdh_state) && state_floats !=
            ama10_core_sequence_bptt_state_float_count()) ||
        (!initial_bdh_state && !out_final_bdh_state && state_floats != 0u) ||
        (out_final_position && !stream_position_inputs_valid(
            out_final_position, &stream->config)) ||
        stream->optimizer->target_update_pending) return -1;
    if (ama10_core_stream_bptt_checkpoint_bytes(&stream->config,
            &state_bytes) != 0 ||
        stream_store_init(&store, &stream->config) != 0) return -2;
    state_bytes = (uint64_t)store.state_floats * sizeof(float);
    payload_bytes = (uint64_t)store.payload_bytes_per_entry;
    scratch_bdh = (float *)malloc((size_t)state_bytes);
    cotangent_a = (float *)calloc(store.state_floats, sizeof(float));
    cotangent_b = (float *)malloc((size_t)state_bytes);
    if (payload_bytes) {
        scratch_payload = (uint8_t *)calloc((size_t)payload_bytes, 1u);
        if (stream->config.auxiliary_cotangent_bytes) {
            auxiliary_a = (uint8_t *)calloc(
                stream->config.auxiliary_cotangent_bytes, 1u);
            auxiliary_b = (uint8_t *)malloc(
                stream->config.auxiliary_cotangent_bytes);
        }
    } else if (stream->config.auxiliary_cotangent_bytes) {
        auxiliary_a = (uint8_t *)calloc(
            stream->config.auxiliary_cotangent_bytes, 1u);
        auxiliary_b = (uint8_t *)malloc(
            stream->config.auxiliary_cotangent_bytes);
    }
    if (!scratch_bdh || !cotangent_a || !cotangent_b ||
        (payload_bytes && !scratch_payload) ||
        (stream->config.auxiliary_cotangent_bytes &&
            (!auxiliary_a || !auxiliary_b))) {
        rc = -3;
        goto cleanup;
    }
    if (initial_bdh_state)
        memcpy(stream_store_bdh(&store, 0u), initial_bdh_state,
               (size_t)state_bytes);
    else
        memset(stream_store_bdh(&store, 0u), 0, (size_t)state_bytes);
    memset(&store.meta[0], 0, sizeof(store.meta[0]));
    if (initial_position) {
        if (!stream_position_inputs_valid(initial_position, &stream->config)) {
            rc = -4;
            goto cleanup;
        }
        stream_position_to_entry(&store, 0u, initial_position,
                                 &stream->config);
    } else if (store.payload_bytes_per_entry) {
        memset(stream_store_payload(&store, 0u), 0,
               store.payload_bytes_per_entry);
    }
    store.count = 1u;
    store.meta[0].source_split = initial_position ?
        initial_position->source_split : AMA10_CORE_STREAM_SOURCE_UNKNOWN;
    optimizer_step = stream->optimizer->step;
    out_report->optimizer_step_before = optimizer_step;

    /* First pass: deterministic source streaming and one recurrent checkpoint
       per outer segment. No full-sequence activation or logits are retained. */
    for (;;) {
        uint64_t index = store.count - 1u;
        uint32_t cells = 0u;
        int read_rc;
        uint32_t available_cells = stream->config.segment_capacity;
        stream_state_from_entry(&store, &stream->config, index, &before);
        if (total_cells < stream->config.max_cells) {
            uint64_t remaining = stream->config.max_cells - total_cells;
            if (remaining < (uint64_t)available_cells)
                available_cells = (uint32_t)remaining;
        }
        if (payload_bytes) memset(scratch_payload, 0,
                                  (size_t)payload_bytes);
        stream_position_from_meta(&store.meta[index], scratch_payload,
            stream->config.router_state_bytes,
            stream->config.callback_cursor_bytes, &after);
        if (stream_copy_position(&after, &before, &stream->config) != 0) {
            rc = -5;
            goto cleanup;
        }
        read_rc = stream->ops.read_segment(stream->user, index, &before,
            available_cells, stream->sequence->ctx,
            stream->inputs, stream->queries, &after, &cells);
        if (read_rc == AMA10_CORE_STREAM_READ_END) {
            if (cells != 0u) { rc = -6; goto cleanup; }
            break;
        }
        if (read_rc != 0 || !cells ||
            cells > stream->config.segment_capacity ||
            stream_position_advance_valid(&before, &after, cells) != 0 ||
            cells > stream->config.max_cells - total_cells) {
            rc = -7;
            goto cleanup;
        }
        if (ama10_core_sequence_bptt_forward_stateful(stream->sequence,
                stream->optimizer->weights, cells, stream->inputs,
                stream->queries, stream->outputs,
                stream_store_bdh_const(&store, index), store.state_floats,
                scratch_bdh) != 0) {
            rc = -8;
            goto cleanup;
        }
        if (stream->ops.commit_segment_state &&
            stream->ops.commit_segment_state(stream->user, index, &before,
                cells, stream->sequence->ctx, stream->outputs, NULL,
                &after) != 0) {
            rc = -8;
            goto cleanup;
        }
        if (stream->optimizer->step != optimizer_step ||
            stream->optimizer->target_update_pending) {
            rc = -9;
            goto cleanup;
        }
        if (store.count >= store.capacity) { rc = -10; goto cleanup; }
        stream_meta_from_position(&after, &store.meta[store.count]);
        if (store.payload_bytes_per_entry)
            memcpy(stream_store_payload(&store, store.count),
                   scratch_payload, store.payload_bytes_per_entry);
        memcpy(stream_store_bdh(&store, store.count), scratch_bdh,
               (size_t)state_bytes);
        ++store.count;
        total_cells += cells;
        total_bytes = after.byte_ordinal;
        if (total_cells == stream->config.max_cells ||
            (after.flags & AMA10_CORE_STREAM_POSITION_FLAG_END_WINDOW) != 0u)
            break;
    }
    if (store.count <= 1u || !total_cells) { rc = -11; goto cleanup; }

    /* Reverse replay. The recurrent cotangent from segment i+1 seeds segment
       i's final state; each backward call returns dL/d(state before i). */
    for (uint64_t reverse = store.count - 1u; reverse > 0u; --reverse) {
        uint64_t index = reverse - 1u;
        uint64_t cell_delta;
        uint32_t cells;
        double segment_loss = 0.0;
        int read_rc;
        stream_state_from_entry(&store, &stream->config, index, &before);
        if (payload_bytes) memset(scratch_payload, 0,
                                  (size_t)payload_bytes);
        stream_position_from_meta(&store.meta[index], scratch_payload,
            stream->config.router_state_bytes,
            stream->config.callback_cursor_bytes, &replay_after);
        if (stream_copy_position(&replay_after, &before,
                &stream->config) != 0) { rc = -12; goto cleanup; }
        cells = (uint32_t)(store.meta[index + 1u].cell_ordinal -
                           store.meta[index].cell_ordinal);
        if (!cells || cells > stream->config.segment_capacity) {
            rc = -13;
            goto cleanup;
        }
        read_rc = stream->ops.read_segment(stream->user, index, &before,
            cells, stream->sequence->ctx, stream->inputs, stream->queries,
            &replay_after, &cells);
        if (read_rc != 0 || !cells ||
            stream_position_advance_valid(&before, &replay_after, cells) != 0) {
            rc = -14;
            goto cleanup;
        }
        stream_state_from_entry(&store, &stream->config, index + 1u, &after);
        if (ama10_core_sequence_bptt_forward_stateful(stream->sequence,
                stream->optimizer->weights, cells, stream->inputs,
                stream->queries, stream->outputs,
                stream_store_bdh_const(&store, index), store.state_floats,
                scratch_bdh) != 0) { rc = -16; goto cleanup; }
        if (stream->ops.commit_segment_state &&
            stream->ops.commit_segment_state(stream->user, index, &before,
                cells, stream->sequence->ctx, stream->outputs,
                &after, &replay_after) != 0) { rc = -16; goto cleanup; }
        /* The source callback reconstructs data cursor/scalars; the recurrent
           state callback reconstructs the post-core latent cache. Compare the
           complete checkpoint only after both deterministic replay stages. */
        if (!stream_position_equal(&replay_after, &after,
                &stream->config)) { rc = -15; goto cleanup; }
        if (memcmp(scratch_bdh,
                stream_store_bdh_const(&store, index + 1u),
                (size_t)state_bytes) != 0) { rc = -17; goto cleanup; }
        if (ama10_ocl_zero(stream->sequence->ctx, stream->d_outputs, 0u,
                (size_t)cells * STREAM_WIDTH * sizeof(float)) != 0 ||
            stream->ops.make_output_gradient(stream->user, index, &before,
                &after, cells, stream->sequence->ctx, stream->outputs,
                stream->d_outputs, auxiliary_a,
                stream->config.auxiliary_cotangent_bytes,
                &segment_loss) != 0 ||
            !isfinite(segment_loss)) { rc = -18; goto cleanup; }
        if (stream_add_u64(before.cell_ordinal, cells, &cell_delta) != 0 ||
            cell_delta != after.cell_ordinal) { rc = -19; goto cleanup; }
        if (ama10_core_sequence_bptt_backward_stateful(stream->sequence,
                stream->optimizer->weights, cells, stream->inputs,
                stream->queries, stream->d_outputs, stream->optimizer,
                stream->d_inputs, stream->d_queries, cotangent_a,
                store.state_floats, cotangent_b) != 0) {
            rc = -20;
            goto cleanup;
        }
        if (stream->config.auxiliary_cotangent_bytes)
            memset(auxiliary_b, 0,
                   stream->config.auxiliary_cotangent_bytes);
        if (stream->ops.backward_input(stream->user, index, &before, &after,
                cells, stream->sequence->ctx, stream->optimizer,
                stream->d_inputs, stream->d_queries, auxiliary_a,
                stream->config.auxiliary_cotangent_bytes, auxiliary_b) != 0 ||
            stream->optimizer->step != optimizer_step ||
            stream->optimizer->target_update_pending) {
            rc = -21;
            goto cleanup;
        }
        loss_sum += segment_loss;
        if (!isfinite(loss_sum)) { rc = -22; goto cleanup; }
        {
            float *swap = cotangent_a;
            cotangent_a = cotangent_b;
            cotangent_b = swap;
        }
        if (stream->config.auxiliary_cotangent_bytes) {
            uint8_t *swap = auxiliary_a;
            auxiliary_a = auxiliary_b;
            auxiliary_b = swap;
        }
    }
    if (stream->optimizer->step != optimizer_step ||
        stream->optimizer->target_update_pending) { rc = -23; goto cleanup; }
    if (stream_state_export_final(&store, &stream->config, store.count - 1u,
            stream_store_bdh_const(&store, store.count - 1u),
            store.state_floats, out_final_position, out_final_bdh_state) != 0) {
        rc = -24;
        goto cleanup;
    }
    out_report->segments = store.count - 1u;
    out_report->cells = total_cells;
    out_report->raw_bytes = initial_position ?
        total_bytes - initial_position->byte_ordinal : total_bytes;
    out_report->optimizer_step_after = stream->optimizer->step;
    out_report->host_checkpoint_bytes = stream_store_used_bytes(&store);
    out_report->device_workspace_bytes = stream->device_workspace_bytes;
    out_report->loss_sum = loss_sum;
    rc = 0;
cleanup:
    if (rc != 0) {
        out_report->segments = store.count > 0u ? store.count - 1u : 0u;
        out_report->cells = total_cells;
        out_report->raw_bytes = initial_position &&
            total_bytes >= initial_position->byte_ordinal ?
            total_bytes - initial_position->byte_ordinal : total_bytes;
        out_report->optimizer_step_after = stream->optimizer->step;
        out_report->host_checkpoint_bytes = stream_store_used_bytes(&store);
        out_report->device_workspace_bytes = stream->device_workspace_bytes;
        out_report->loss_sum = loss_sum;
    }
    free(scratch_bdh);
    free(cotangent_a);
    free(cotangent_b);
    free(scratch_payload);
    free(auxiliary_a);
    free(auxiliary_b);
    stream_store_destroy(&store);
    return rc;
}

typedef struct {
    ama10_ocl_ctx_t *ctx;
    const float *inputs;
    const float *queries;
    const float *d_outputs;
    float *stream_d_inputs;
    float *stream_d_queries;
    float future_scale;
    uint32_t commit_calls;
    uint32_t gradient_calls;
    uint32_t backward_calls;
    uint32_t sequence_length;
    size_t router_state_bytes;
} stream_parity_context_t;

static int stream_parity_read_segment(
    void *user, uint64_t segment_index,
    const ama10_core_stream_position_t *before, uint32_t max_cells,
    ama10_ocl_ctx_t *ctx, ama10_cl_mem_t inputs, ama10_cl_mem_t queries,
    ama10_core_stream_position_t *after, uint32_t *out_cells) {
    stream_parity_context_t *test = (stream_parity_context_t *)user;
    uint32_t count;
    size_t input_offset, query_offset;
    uint64_t cursor_value;
    static const uint8_t source_hash[32] = {
        0x5au, 0x34u, 0x91u, 0x18u, 0x72u, 0x4du, 0x2bu, 0x63u,
        0x44u, 0x09u, 0xa1u, 0x37u, 0xc0u, 0x2eu, 0xf5u, 0x81u,
        0x19u, 0x9du, 0x5fu, 0x33u, 0xacu, 0x10u, 0x7bu, 0xe4u,
        0x8au, 0x06u, 0x55u, 0x2fu, 0x91u, 0x64u, 0x0cu, 0x7du
    };
    (void)segment_index;
    if (out_cells) *out_cells = 0u;
    if (!test || !before || !after || !out_cells || !ctx ||
        ctx != test->ctx || !inputs || !queries || !max_cells)
        return -1;
    if (before->cell_ordinal >= test->sequence_length)
        return AMA10_CORE_STREAM_READ_END;
    count = test->sequence_length - (uint32_t)before->cell_ordinal;
    if (count > max_cells) count = max_cells;
    if (!count || before->cell_ordinal > SIZE_MAX / STREAM_WIDTH ||
        before->cell_ordinal > SIZE_MAX / STREAM_QUERY) return -2;
    input_offset = (size_t)before->cell_ordinal * STREAM_WIDTH;
    query_offset = (size_t)before->cell_ordinal * STREAM_QUERY;
    if (ama10_ocl_h2d(ctx, inputs, 0u, test->inputs + input_offset,
            (size_t)count * STREAM_WIDTH * sizeof(float)) != 0 ||
        ama10_ocl_h2d(ctx, queries, 0u, test->queries + query_offset,
            (size_t)count * STREAM_QUERY * sizeof(float)) != 0)
        return -3;
    cursor_value = before->cell_ordinal + count;
    if (after->callback_cursor)
        memcpy(after->callback_cursor, &cursor_value, sizeof(cursor_value));
    after->cell_ordinal = cursor_value;
    after->byte_ordinal = before->byte_ordinal + count;
    after->source_record_id = 0u;
    after->source_byte_offset = after->byte_ordinal;
    after->sampler_epoch = 0u;
    after->sampler_position = cursor_value;
    after->rng_state[0] = cursor_value;
    after->source_split = AMA10_CORE_STREAM_SOURCE_TRAIN;
    after->flags = 0u;
    memcpy(after->source_sha256, source_hash, sizeof(source_hash));
    *out_cells = count;
    return 0;
}

static int stream_parity_commit_segment_state(
    void *user, uint64_t segment_index,
    const ama10_core_stream_position_t *before, uint32_t cells,
    ama10_ocl_ctx_t *ctx, ama10_cl_mem_t outputs,
    const ama10_core_stream_position_t *expected_after,
    ama10_core_stream_position_t *after) {
    stream_parity_context_t *test = (stream_parity_context_t *)user;
    float last[STREAM_WIDTH];
    double sum = 0.0;
    float value;
    if (!test || !before || !cells || !ctx || ctx != test->ctx ||
        !outputs || !after || !after->router_state) return -1;
    if (expected_after && !expected_after->router_state) return -1;
    if (ama10_ocl_d2h(ctx, last, outputs,
            (size_t)(cells - 1u) * STREAM_WIDTH * sizeof(float),
            sizeof(last)) != 0) return -2;
    for (uint32_t d = 0u; d < STREAM_WIDTH; ++d) sum += last[d];
    value = (float)(sum / (double)STREAM_WIDTH);
    memcpy(after->router_state, &value, sizeof(value));
    if (expected_after && memcmp(expected_after->router_state,
            after->router_state, test->router_state_bytes) != 0) return -3;
    (void)segment_index;
    ++test->commit_calls;
    return 0;
}

static int stream_parity_make_gradient(
    void *user, uint64_t segment_index,
    const ama10_core_stream_position_t *before,
    const ama10_core_stream_position_t *after, uint32_t cells,
    ama10_ocl_ctx_t *ctx, ama10_cl_mem_t outputs,
    ama10_cl_mem_t d_outputs,
    const void *future_auxiliary_cotangent,
    size_t auxiliary_cotangent_bytes, double *out_loss_sum) {
    stream_parity_context_t *test = (stream_parity_context_t *)user;
    size_t offset, values, bytes;
    float future = 0.0f;
    float *gradient = NULL, *output = NULL;
    (void)after;
    if (out_loss_sum) *out_loss_sum = 0.0;
    if (!test || !before || !cells || !ctx || ctx != test->ctx || !outputs ||
        !d_outputs || !out_loss_sum ||
        before->cell_ordinal > SIZE_MAX / STREAM_WIDTH ||
        (auxiliary_cotangent_bytes &&
            (auxiliary_cotangent_bytes != sizeof(float) ||
             !future_auxiliary_cotangent)) ||
        stream_mul_size((size_t)cells, STREAM_WIDTH, &values) != 0 ||
        stream_mul_size(values, sizeof(float), &bytes) != 0)
        return -1;
    offset = (size_t)before->cell_ordinal * STREAM_WIDTH;
    if (auxiliary_cotangent_bytes)
        memcpy(&future, future_auxiliary_cotangent, sizeof(future));
    gradient = (float *)malloc(bytes);
    output = (float *)malloc(bytes);
    if (!gradient || !output) { free(gradient); free(output); return -3; }
    if (ama10_ocl_h2d(ctx, d_outputs, 0u, test->d_outputs + offset,
                       bytes) != 0 ||
        ama10_ocl_d2h(ctx, gradient, d_outputs, 0u, bytes) != 0 ||
        ama10_ocl_d2h(ctx, output, outputs, 0u, bytes) != 0) {
        free(gradient); free(output); return -4;
    }
    {
        size_t last = (size_t)(cells - 1u) * STREAM_WIDTH;
        for (uint32_t d = 0u; d < STREAM_WIDTH; ++d)
            gradient[last + d] += future / (float)STREAM_WIDTH;
    }
    for (size_t i = 0u; i < values; ++i)
        *out_loss_sum += (double)gradient[i] * (double)output[i];
    if (ama10_ocl_h2d(ctx, d_outputs, 0u, gradient, bytes) != 0) {
        free(gradient); free(output); return -5;
    }
    free(gradient);
    free(output);
    if (before->router_state) {
        float previous_mean = 0.0f;
        memcpy(&previous_mean, before->router_state, sizeof(previous_mean));
        *out_loss_sum += (double)test->future_scale * previous_mean;
    }
    if (!isfinite(*out_loss_sum)) return -6;
    ++test->gradient_calls;
    (void)segment_index;
    return 0;
}

static int stream_parity_backward_input(
    void *user, uint64_t segment_index,
    const ama10_core_stream_position_t *before,
    const ama10_core_stream_position_t *after, uint32_t cells,
    ama10_ocl_ctx_t *ctx, ama10_core_joint_optimizer_t *optimizer,
    ama10_cl_mem_t d_inputs, ama10_cl_mem_t d_queries,
    const void *future_auxiliary_cotangent,
    size_t auxiliary_cotangent_bytes,
    void *incoming_auxiliary_cotangent) {
    stream_parity_context_t *test = (stream_parity_context_t *)user;
    size_t input_offset, query_offset;
    (void)segment_index;
    (void)after;
    (void)optimizer;
    if (!test || !before || !ctx || ctx != test->ctx || !d_inputs ||
        !d_queries || before->cell_ordinal > SIZE_MAX / STREAM_WIDTH ||
        before->cell_ordinal > SIZE_MAX / STREAM_QUERY ||
        (auxiliary_cotangent_bytes && (!future_auxiliary_cotangent ||
                                       !incoming_auxiliary_cotangent)))
        return -1;
    input_offset = (size_t)before->cell_ordinal * STREAM_WIDTH;
    query_offset = (size_t)before->cell_ordinal * STREAM_QUERY;
    if (ama10_ocl_d2h(ctx, test->stream_d_inputs + input_offset, d_inputs,
            0u, (size_t)cells * STREAM_WIDTH * sizeof(float)) != 0 ||
        ama10_ocl_d2h(ctx, test->stream_d_queries + query_offset, d_queries,
            0u, (size_t)cells * STREAM_QUERY * sizeof(float)) != 0)
        return -2;
    if (auxiliary_cotangent_bytes) {
        float incoming;
        (void)future_auxiliary_cotangent;
        if (auxiliary_cotangent_bytes != sizeof(incoming)) return -3;
        incoming = before->cell_ordinal ? test->future_scale : 0.0f;
        memcpy(incoming_auxiliary_cotangent, &incoming, sizeof(incoming));
    }
    ++test->backward_calls;
    return 0;
}

static int stream_parity_gradient_is_zero(
    ama10_core_joint_optimizer_t *optimizer) {
    uint8_t *buffer;
    const size_t chunk_bytes = 1024u * 1024u;
    if (!optimizer || !optimizer->initialized || !optimizer->gradient ||
        optimizer->state_array_bytes > SIZE_MAX) return -1;
    for (size_t i = 0u; i < AMA10_CORE_JOINT_ACTIVE_WORDS; ++i)
        if (optimizer->active[i] != 0u) return -1;
    buffer = (uint8_t *)malloc(chunk_bytes);
    if (!buffer) return -2;
    for (size_t offset = 0u;
         offset < optimizer->state_array_bytes; offset += chunk_bytes) {
        size_t bytes = optimizer->state_array_bytes - offset;
        if (bytes > chunk_bytes) bytes = chunk_bytes;
        if (ama10_ocl_d2h(optimizer->ctx, buffer, optimizer->gradient,
                offset, bytes) != 0) {
            free(buffer);
            return -3;
        }
        for (size_t i = 0u; i < bytes; ++i) {
            if (buffer[i] != 0u) {
                free(buffer);
                return -4;
            }
        }
    }
    free(buffer);
    return 0;
}

static void stream_parity_fill(float *values, size_t count,
                               uint32_t modulus, int32_t center,
                               float scale) {
    for (size_t i = 0u; i < count; ++i) {
        int32_t v = (int32_t)((i * 37u + i / 7u + 11u) % modulus) - center;
        values[i] = (float)v * scale;
    }
}

int ama10_core_stream_bptt_segment_parity_self_test(
    ama10_core_sequence_bptt_t *sequence,
    ama10_core_joint_optimizer_t *optimizer,
    double *out_max_gradient_abs_error,
    double *out_max_input_abs_error,
    double *out_max_state_abs_error) {
    const uint32_t length = 4u;
    const uint32_t segment_length = 2u;
    const size_t state_floats =
        ama10_core_sequence_bptt_state_float_count();
    const size_t matrix_count = (size_t)length * STREAM_WIDTH;
    const size_t query_count = (size_t)length * STREAM_QUERY;
    const size_t chunk_bytes = 1024u * 1024u;
    ama10_core_stream_bptt_t stream;
    ama10_core_stream_bptt_config_t config;
    ama10_core_stream_bptt_ops_t ops;
    ama10_core_stream_bptt_report_t report;
    stream_parity_context_t test;
    ama10_core_stream_position_t initial_position, final_position;
    uint8_t initial_router[8] = {0u}, initial_cursor[8] = {0u};
    uint8_t final_router[8] = {0u}, final_cursor[8] = {0u};
    ama10_cl_mem_t inputs = NULL, queries = NULL, outputs = NULL;
    ama10_cl_mem_t d_outputs = NULL, d_inputs = NULL, d_queries = NULL;
    float *host_inputs = NULL, *host_queries = NULL, *host_d_outputs = NULL;
    float *reference_d_inputs = NULL, *reference_d_queries = NULL;
    float *stream_d_inputs = NULL, *stream_d_queries = NULL;
    float *zero_state = NULL, *reference_final_state = NULL;
    float *reference_initial_cotangent = NULL;
    float *stream_initial_cotangent = NULL, *stream_final_state = NULL;
    float *reference_gradient = NULL;
    double max_gradient = 0.0, max_input = 0.0, max_state = 0.0;
    uint64_t saved_step = 0u;
    int stream_ready = 0, gradient_touched = 0, rc = -1;

    memset(&stream, 0, sizeof(stream));
    memset(&test, 0, sizeof(test));
    memset(&config, 0, sizeof(config));
    memset(&ops, 0, sizeof(ops));
    memset(&initial_position, 0, sizeof(initial_position));
    memset(&final_position, 0, sizeof(final_position));
    if (out_max_gradient_abs_error) *out_max_gradient_abs_error = 0.0;
    if (out_max_input_abs_error) *out_max_input_abs_error = 0.0;
    if (out_max_state_abs_error) *out_max_state_abs_error = 0.0;
    if (!sequence || !sequence->initialized ||
        sequence->sequence_capacity < length || !optimizer ||
        !optimizer->initialized || optimizer->target_update_pending ||
        !optimizer->weights || !out_max_gradient_abs_error ||
        !out_max_input_abs_error || !out_max_state_abs_error ||
        optimizer->state_array_bytes > SIZE_MAX ||
        stream_parity_gradient_is_zero(optimizer) != 0) return -1;
    saved_step = optimizer->step;

    host_inputs = (float *)malloc(matrix_count * sizeof(float));
    host_queries = (float *)malloc(query_count * sizeof(float));
    host_d_outputs = (float *)malloc(matrix_count * sizeof(float));
    reference_d_inputs = (float *)malloc(matrix_count * sizeof(float));
    reference_d_queries = (float *)malloc(query_count * sizeof(float));
    stream_d_inputs = (float *)calloc(matrix_count, sizeof(float));
    stream_d_queries = (float *)calloc(query_count, sizeof(float));
    zero_state = (float *)calloc(state_floats, sizeof(float));
    reference_final_state = (float *)malloc(state_floats * sizeof(float));
    reference_initial_cotangent = (float *)malloc(state_floats * sizeof(float));
    stream_initial_cotangent = (float *)malloc(state_floats * sizeof(float));
    stream_final_state = (float *)malloc(state_floats * sizeof(float));
    reference_gradient = (float *)malloc(optimizer->state_array_bytes);
    if (!host_inputs || !host_queries || !host_d_outputs ||
        !reference_d_inputs || !reference_d_queries || !stream_d_inputs ||
        !stream_d_queries || !zero_state || !reference_final_state ||
        !reference_initial_cotangent ||
        !stream_initial_cotangent || !stream_final_state ||
        !reference_gradient) { rc = -2; goto cleanup; }
    stream_parity_fill(host_inputs, matrix_count, 101u, 50, 0.0003f);
    stream_parity_fill(host_queries, query_count, 67u, 33, 0.0007f);
    stream_parity_fill(host_d_outputs, matrix_count, 43u, 21, 0.0002f);
    test.ctx = sequence->ctx;
    test.inputs = host_inputs;
    test.queries = host_queries;
    test.d_outputs = host_d_outputs;
    test.stream_d_inputs = stream_d_inputs;
    test.stream_d_queries = stream_d_queries;
    test.future_scale = 0.37f;
    test.sequence_length = length;
    test.router_state_bytes = sizeof(initial_router);

    if (stream_device_alloc(sequence->ctx, &inputs,
            matrix_count * sizeof(float)) != 0 ||
        stream_device_alloc(sequence->ctx, &queries,
            query_count * sizeof(float)) != 0 ||
        stream_device_alloc(sequence->ctx, &outputs,
            matrix_count * sizeof(float)) != 0 ||
        stream_device_alloc(sequence->ctx, &d_outputs,
            matrix_count * sizeof(float)) != 0 ||
        stream_device_alloc(sequence->ctx, &d_inputs,
            matrix_count * sizeof(float)) != 0 ||
        stream_device_alloc(sequence->ctx, &d_queries,
            query_count * sizeof(float)) != 0 ||
        ama10_ocl_h2d(sequence->ctx, inputs, 0u, host_inputs,
            matrix_count * sizeof(float)) != 0 ||
        ama10_ocl_h2d(sequence->ctx, queries, 0u, host_queries,
            query_count * sizeof(float)) != 0 ||
        ama10_ocl_h2d(sequence->ctx, d_outputs, 0u, host_d_outputs,
            matrix_count * sizeof(float)) != 0) { rc = -3; goto cleanup; }

    if (ama10_core_sequence_bptt_forward_stateful(sequence,
            optimizer->weights, length, inputs, queries, outputs, zero_state,
            state_floats, reference_final_state) != 0) {
        rc = -4;
        goto cleanup;
    }
    /* Whole-sequence reference includes segment 2's dependence on the cached
       last latent from segment 1. Its exact cotangent is injected into the
       previous segment's final output row during segmented replay. */
    for (uint32_t d = 0u; d < STREAM_WIDTH; ++d)
        host_d_outputs[(size_t)(segment_length - 1u) * STREAM_WIDTH + d] +=
            test.future_scale / (float)STREAM_WIDTH;
    if (ama10_ocl_h2d(sequence->ctx, d_outputs, 0u, host_d_outputs,
            matrix_count * sizeof(float)) != 0) { rc = -4; goto cleanup; }
    /* Mark before entering backward: a failed replay can already have added
       some parameter slices and still needs cleanup of that partial sum. */
    gradient_touched = 1;
    if (ama10_core_sequence_bptt_backward_stateful(sequence,
            optimizer->weights, length, inputs, queries, d_outputs, optimizer,
            d_inputs, d_queries, zero_state, state_floats,
            reference_initial_cotangent) != 0 ||
        ama10_ocl_d2h(sequence->ctx, reference_d_inputs, d_inputs, 0u,
            matrix_count * sizeof(float)) != 0 ||
        ama10_ocl_d2h(sequence->ctx, reference_d_queries, d_queries, 0u,
            query_count * sizeof(float)) != 0) { rc = -4; goto cleanup; }
    for (size_t offset = 0u; offset < optimizer->state_array_bytes;
         offset += chunk_bytes) {
        size_t bytes = optimizer->state_array_bytes - offset;
        if (bytes > chunk_bytes) bytes = chunk_bytes;
        if (ama10_ocl_d2h(sequence->ctx,
                (uint8_t *)reference_gradient + offset, optimizer->gradient,
                offset, bytes) != 0) { rc = -5; goto cleanup; }
    }
    for (uint32_t d = 0u; d < STREAM_WIDTH; ++d)
        host_d_outputs[(size_t)(segment_length - 1u) * STREAM_WIDTH + d] -=
            test.future_scale / (float)STREAM_WIDTH;
    if (ama10_core_joint_optimizer_zero_grad(optimizer) != 0) {
        rc = -6;
        goto cleanup;
    }

    config.segment_capacity = segment_length;
    config.max_cells = length;
    config.router_state_schema_version = 1u;
    config.callback_cursor_schema_version = 1u;
    config.auxiliary_cotangent_schema_version = 1u;
    config.router_state_bytes = sizeof(initial_router);
    config.callback_cursor_bytes = sizeof(initial_cursor);
    config.auxiliary_cotangent_bytes = sizeof(float);
    ops.read_segment = stream_parity_read_segment;
    ops.commit_segment_state = stream_parity_commit_segment_state;
    ops.make_output_gradient = stream_parity_make_gradient;
    ops.backward_input = stream_parity_backward_input;
    if (ama10_core_stream_bptt_init(&stream, sequence, optimizer, &config,
            &ops, &test) != 0) { rc = -7; goto cleanup; }
    stream_ready = 1;
    initial_position.router_state = initial_router;
    initial_position.callback_cursor = initial_cursor;
    initial_position.source_split = AMA10_CORE_STREAM_SOURCE_UNKNOWN;
    final_position.router_state = final_router;
    final_position.callback_cursor = final_cursor;
    if (ama10_core_stream_bptt_run(&stream, &initial_position, zero_state,
            state_floats, &final_position, stream_final_state, &report) != 0 ||
        report.cells != length || report.segments != 2u ||
        test.commit_calls != 4u || test.gradient_calls != 2u ||
        test.backward_calls != 2u ||
        optimizer->step != saved_step || optimizer->target_update_pending ||
        ama10_core_sequence_bptt_cotangent_export(sequence,
            stream_initial_cotangent, state_floats) != 0) {
        rc = -8;
        goto cleanup;
    }
    gradient_touched = 1;
    for (size_t offset = 0u; offset < optimizer->state_array_bytes;
         offset += chunk_bytes) {
        size_t bytes = optimizer->state_array_bytes - offset;
        size_t n;
        if (bytes > chunk_bytes) bytes = chunk_bytes;
        n = bytes / sizeof(float);
        {
            float *current = (float *)malloc(bytes);
            if (!current || ama10_ocl_d2h(sequence->ctx, current,
                    optimizer->gradient, offset, bytes) != 0) {
                free(current);
                rc = -9;
                goto cleanup;
            }
            for (size_t i = 0u; i < n; ++i) {
                double diff = fabs((double)current[i] -
                    (double)reference_gradient[offset / sizeof(float) + i]);
                if (!isfinite(current[i]) || !isfinite(diff)) {
                    free(current);
                    rc = -10;
                    goto cleanup;
                }
                if (diff > max_gradient) max_gradient = diff;
            }
            free(current);
        }
    }
    for (size_t i = 0u; i < matrix_count; ++i) {
        double diff = fabs((double)stream_d_inputs[i] -
                           (double)reference_d_inputs[i]);
        if (!isfinite(stream_d_inputs[i]) || !isfinite(diff)) {
            rc = -11;
            goto cleanup;
        }
        if (diff > max_input) max_input = diff;
    }
    for (size_t i = 0u; i < query_count; ++i) {
        double diff = fabs((double)stream_d_queries[i] -
                           (double)reference_d_queries[i]);
        if (!isfinite(stream_d_queries[i]) || !isfinite(diff)) {
            rc = -11;
            goto cleanup;
        }
        if (diff > max_input) max_input = diff;
    }
    if (final_position.cell_ordinal != length ||
        final_position.byte_ordinal != length ||
        final_position.source_split != AMA10_CORE_STREAM_SOURCE_TRAIN) {
        rc = -12;
        goto cleanup;
    }
    {
        float router_value = 0.0f;
        uint64_t cursor_value = 0u;
        if (final_position.router_state)
            memcpy(&router_value, final_position.router_state,
                   sizeof(router_value));
        if (final_position.callback_cursor)
            memcpy(&cursor_value, final_position.callback_cursor,
                   sizeof(cursor_value));
        if (!isfinite(router_value) || cursor_value != length) {
            rc = -12;
            goto cleanup;
        }
    }
    for (size_t i = 0u; i < state_floats; ++i) {
        double diff = fabs((double)stream_initial_cotangent[i] -
                           (double)reference_initial_cotangent[i]);
        double state_diff = fabs((double)stream_final_state[i] -
                                 (double)reference_final_state[i]);
        if (!isfinite(stream_initial_cotangent[i]) || !isfinite(diff) ||
            !isfinite(stream_final_state[i])) { rc = -12; goto cleanup; }
        if (diff > max_state) max_state = diff;
        if (state_diff > max_state) max_state = state_diff;
    }
    *out_max_gradient_abs_error = max_gradient;
    *out_max_input_abs_error = max_input;
    *out_max_state_abs_error = max_state;
    if (max_gradient > 5.0e-4 || max_input > 5.0e-4 ||
        max_state > 5.0e-4) { rc = -13; goto cleanup; }
    rc = 0;
cleanup:
    if (stream_ready) ama10_core_stream_bptt_destroy(&stream);
    if (gradient_touched)
        (void)ama10_core_joint_optimizer_zero_grad(optimizer);
    stream_device_free(sequence ? sequence->ctx : NULL, &inputs,
        matrix_count * sizeof(float));
    stream_device_free(sequence ? sequence->ctx : NULL, &queries,
        query_count * sizeof(float));
    stream_device_free(sequence ? sequence->ctx : NULL, &outputs,
        matrix_count * sizeof(float));
    stream_device_free(sequence ? sequence->ctx : NULL, &d_outputs,
        matrix_count * sizeof(float));
    stream_device_free(sequence ? sequence->ctx : NULL, &d_inputs,
        matrix_count * sizeof(float));
    stream_device_free(sequence ? sequence->ctx : NULL, &d_queries,
        query_count * sizeof(float));
    free(host_inputs);
    free(host_queries);
    free(host_d_outputs);
    free(reference_d_inputs);
    free(reference_d_queries);
    free(stream_d_inputs);
    free(stream_d_queries);
    free(zero_state);
    free(reference_final_state);
    free(reference_initial_cotangent);
    free(stream_initial_cotangent);
    free(stream_final_state);
    free(reference_gradient);
    return rc;
}
