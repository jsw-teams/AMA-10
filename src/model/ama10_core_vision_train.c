#include "ama10_core_vision_train.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct ama10_core_vision_encoder {
    ama10_ocl_ctx_t *ctx; /* borrowed */
    ama10_ocl_kernels_t *gemm; /* borrowed */
    const ama10_core_device_weights_t *online_weights; /* borrowed */
    const ama10_core_device_weights_t *target_weights; /* borrowed */
    ama10_jepa_v224_sampler_t *sampler;
    ama10_jepa_v224_info_t pack_info;
    ama10_core_dynamics_t projection;
    ama10_core_model_t online_model;
    ama10_core_model_t target_model;
    uint32_t max_batch_size;
    uint64_t sampler_seed;
    uint64_t current_epoch;
    int verify_event_tape;
    double verify_max_abs_error;
    size_t context_capacity_bytes;
    size_t query_capacity_bytes;
    size_t patch_bytes;
    size_t node_bytes;
    size_t tape_hidden_row_bytes;
    size_t tape_activity_row_bytes;
    size_t tape_hidden_capacity_bytes;
    size_t tape_activity_capacity_bytes;
    size_t tape_fast_row_bytes;
    size_t tape_slow_row_bytes;
    size_t tape_hidden_event_capacity_bytes;
    size_t tape_activity_event_capacity_bytes;
    size_t tape_fast_event_capacity_bytes;
    size_t tape_slow_event_capacity_bytes;
    size_t tape_query_event_capacity_bytes;
    size_t tape_event_slots_capacity;
    ama10_cl_mem_t staged_contexts;
    ama10_cl_mem_t staged_targets;
    ama10_cl_mem_t staged_queries;
    ama10_cl_mem_t staged_hidden_tapes;
    ama10_cl_mem_t staged_activity_tapes;
    ama10_cl_mem_t event_hidden_tape;
    ama10_cl_mem_t event_activity_tape;
    ama10_cl_mem_t event_fast_tape;
    ama10_cl_mem_t event_slow_tape;
    ama10_cl_mem_t staged_event_hidden_tapes;
    ama10_cl_mem_t staged_event_activity_tapes;
    ama10_cl_mem_t staged_event_fast_tapes;
    ama10_cl_mem_t staged_event_slow_tapes;
    ama10_cl_mem_t staged_event_queries;
    ama10_cl_mem_t d_patch;
    ama10_cl_mem_t d_event;
    ama10_cl_mem_t d_state;
    ama10_cl_mem_t d_query;
    uint64_t *staged_ids;
    uint32_t *staged_event_counts;
    uint16_t *staged_visible_patch_ids;
    float *host_state;
    float *host_activity;
    float *host_event_hidden_tape;
};

static int core_vb_compare_device_f32(ama10_ocl_ctx_t *ctx,
                                     ama10_cl_mem_t a, size_t a_offset,
                                     ama10_cl_mem_t b, size_t b_offset,
                                     size_t bytes, double *max_error);

static int core_vb_has(ama10_ocl_ctx_t *ctx, ama10_cl_mem_t mem, size_t need) {
    size_t actual = 0;
    int status = 0;
    return mem && ama10_ocl_mem_size(ctx, mem, &actual, &status) == 0 &&
           status == 0 && actual >= need;
}

static int core_vb_size_mul(size_t a, size_t b, size_t *out) {
    if (!out || (b != 0u && a > SIZE_MAX / b)) return -1;
    *out = a * b;
    return 0;
}

static uint64_t core_vb_mix64(uint64_t x) {
    x ^= x >> 30;
    x *= UINT64_C(0xbf58476d1ce4e5b9);
    x ^= x >> 27;
    x *= UINT64_C(0x94d049bb133111eb);
    x ^= x >> 31;
    return x;
}

void ama10_core_vision_encoder_close(
    ama10_core_vision_encoder_t **encoder_ptr) {
    ama10_core_vision_encoder_t *encoder;
    if (!encoder_ptr || !*encoder_ptr) return;
    encoder = *encoder_ptr;
    *encoder_ptr = NULL;
    if (encoder->ctx) {
        if (encoder->staged_contexts)
            ama10_ocl_free(encoder->ctx, &encoder->staged_contexts,
                           encoder->context_capacity_bytes);
        if (encoder->staged_targets)
            ama10_ocl_free(encoder->ctx, &encoder->staged_targets,
                           encoder->context_capacity_bytes);
        if (encoder->staged_queries)
            ama10_ocl_free(encoder->ctx, &encoder->staged_queries,
                           encoder->query_capacity_bytes);
        if (encoder->staged_hidden_tapes)
            ama10_ocl_free(encoder->ctx, &encoder->staged_hidden_tapes,
                           encoder->tape_hidden_capacity_bytes);
        if (encoder->staged_activity_tapes)
            ama10_ocl_free(encoder->ctx, &encoder->staged_activity_tapes,
                           encoder->tape_activity_capacity_bytes);
        if (encoder->event_hidden_tape)
            ama10_ocl_free(encoder->ctx, &encoder->event_hidden_tape,
                           encoder->tape_hidden_row_bytes);
        if (encoder->event_activity_tape)
            ama10_ocl_free(encoder->ctx, &encoder->event_activity_tape,
                           encoder->tape_activity_row_bytes);
        if (encoder->event_fast_tape)
            ama10_ocl_free(encoder->ctx, &encoder->event_fast_tape,
                           encoder->tape_fast_row_bytes);
        if (encoder->event_slow_tape)
            ama10_ocl_free(encoder->ctx, &encoder->event_slow_tape,
                           encoder->tape_slow_row_bytes);
        if (encoder->staged_event_hidden_tapes)
            ama10_ocl_free(encoder->ctx, &encoder->staged_event_hidden_tapes,
                           encoder->tape_hidden_event_capacity_bytes);
        if (encoder->staged_event_activity_tapes)
            ama10_ocl_free(encoder->ctx, &encoder->staged_event_activity_tapes,
                           encoder->tape_activity_event_capacity_bytes);
        if (encoder->staged_event_fast_tapes)
            ama10_ocl_free(encoder->ctx, &encoder->staged_event_fast_tapes,
                           encoder->tape_fast_event_capacity_bytes);
        if (encoder->staged_event_slow_tapes)
            ama10_ocl_free(encoder->ctx, &encoder->staged_event_slow_tapes,
                           encoder->tape_slow_event_capacity_bytes);
        if (encoder->staged_event_queries)
            ama10_ocl_free(encoder->ctx, &encoder->staged_event_queries,
                           encoder->tape_query_event_capacity_bytes);
        if (encoder->d_patch)
            ama10_ocl_free(encoder->ctx, &encoder->d_patch,
                           encoder->patch_bytes);
        if (encoder->d_event)
            ama10_ocl_free(encoder->ctx, &encoder->d_event,
                           (size_t)AMA10_CORE_WIDTH * sizeof(float));
        if (encoder->d_state)
            ama10_ocl_free(encoder->ctx, &encoder->d_state,
                           (size_t)AMA10_CORE_WIDTH * sizeof(float));
        if (encoder->d_query)
            ama10_ocl_free(encoder->ctx, &encoder->d_query,
                           (size_t)AMA10_CORE_QUERY * sizeof(float));
    }
    ama10_core_model_destroy(&encoder->online_model);
    ama10_core_model_destroy(&encoder->target_model);
    ama10_core_dynamics_destroy(&encoder->projection);
    ama10_jepa_v224_close(&encoder->sampler);
    free(encoder->staged_ids);
    free(encoder->staged_event_counts);
    free(encoder->staged_visible_patch_ids);
    free(encoder->host_state);
    free(encoder->host_activity);
    free(encoder->host_event_hidden_tape);
    free(encoder);
}

int ama10_core_vision_encoder_open_dual(
    ama10_core_vision_encoder_t **out_encoder,
    ama10_ocl_ctx_t *ctx,
    ama10_ocl_kernels_t *gemm,
    const ama10_core_device_weights_t *online_weights,
    const ama10_core_device_weights_t *target_weights,
    const char *train_pack_path,
    uint64_t sampler_seed,
    uint32_t max_batch_size) {
    ama10_core_vision_encoder_t *encoder = NULL;
    size_t width_bytes = (size_t)AMA10_CORE_WIDTH * sizeof(float);
    size_t query_bytes = (size_t)AMA10_CORE_QUERY * sizeof(float);
    size_t tape_hidden_row_bytes, tape_activity_row_bytes;
    size_t tape_hidden_capacity_bytes, tape_activity_capacity_bytes;
    size_t tape_fast_row_bytes, tape_slow_row_bytes;
    size_t tape_hidden_event_capacity_bytes, tape_activity_event_capacity_bytes;
    size_t tape_fast_event_capacity_bytes, tape_slow_event_capacity_bytes;
    size_t tape_query_event_capacity_bytes, event_count_capacity;
    int rc = -1;
    if (!out_encoder) return -1;
    *out_encoder = NULL;
    if (!ctx || !ctx->initialized || !gemm || !online_weights ||
        !target_weights || !online_weights->bf16_weights ||
        !target_weights->bf16_weights || !train_pack_path ||
        ama10_core_manifest_validate(&online_weights->manifest) != 0 ||
        ama10_core_manifest_validate(&target_weights->manifest) != 0 ||
        online_weights->payload_bytes != online_weights->manifest.payload_bytes ||
        target_weights->payload_bytes != target_weights->manifest.payload_bytes ||
        online_weights->payload_bytes != target_weights->payload_bytes ||
        online_weights->payload_bytes > (uint64_t)SIZE_MAX ||
        memcmp(online_weights->manifest.table_sha256,
               target_weights->manifest.table_sha256, 32u) != 0 ||
        memcmp(online_weights->manifest.topology_sha256,
               target_weights->manifest.topology_sha256, 32u) != 0 ||
        !core_vb_has(ctx, online_weights->bf16_weights,
                     (size_t)online_weights->payload_bytes) ||
        !core_vb_has(ctx, target_weights->bf16_weights,
                     (size_t)target_weights->payload_bytes) ||
        max_batch_size < 2u ||
        core_vb_size_mul((size_t)max_batch_size, width_bytes,
                         &width_bytes) != 0 ||
        core_vb_size_mul((size_t)max_batch_size, query_bytes,
                         &query_bytes) != 0 ||
        core_vb_size_mul((size_t)AMA10_CORE_LAYERS,
            (size_t)AMA10_CORE_WIDTH * sizeof(float),
            &tape_hidden_row_bytes) != 0 ||
        core_vb_size_mul((size_t)AMA10_CORE_LAYERS,
            (size_t)AMA10_CORE_NODES * sizeof(float),
            &tape_activity_row_bytes) != 0 ||
        core_vb_size_mul((size_t)AMA10_CORE_LAYERS,
            (size_t)AMA10_CORE_EDGES * sizeof(float),
            &tape_fast_row_bytes) != 0 ||
        core_vb_size_mul((size_t)AMA10_CORE_LAYERS,
            (size_t)AMA10_CORE_EDGES * sizeof(float),
            &tape_slow_row_bytes) != 0 ||
        core_vb_size_mul((size_t)max_batch_size, tape_hidden_row_bytes,
            &tape_hidden_capacity_bytes) != 0 ||
        core_vb_size_mul((size_t)max_batch_size, tape_activity_row_bytes,
            &tape_activity_capacity_bytes) != 0 ||
        core_vb_size_mul((size_t)max_batch_size,
            (size_t)AMA10_CORE_VISION_MAX_VISIBLE_PATCHES, &event_count_capacity) != 0 ||
        core_vb_size_mul(event_count_capacity, tape_hidden_row_bytes,
            &tape_hidden_event_capacity_bytes) != 0 ||
        core_vb_size_mul(event_count_capacity, tape_activity_row_bytes,
            &tape_activity_event_capacity_bytes) != 0 ||
        core_vb_size_mul(event_count_capacity, tape_fast_row_bytes,
            &tape_fast_event_capacity_bytes) != 0 ||
        core_vb_size_mul(event_count_capacity, tape_slow_row_bytes,
            &tape_slow_event_capacity_bytes) != 0 ||
        core_vb_size_mul(event_count_capacity, query_bytes / (size_t)max_batch_size,
            &tape_query_event_capacity_bytes) != 0) return -1;
    encoder = (ama10_core_vision_encoder_t *)calloc(1u, sizeof(*encoder));
    if (!encoder) return -2;
    encoder->ctx = ctx;
    encoder->gemm = gemm;
    encoder->online_weights = online_weights;
    encoder->target_weights = target_weights;
    encoder->max_batch_size = max_batch_size;
    encoder->sampler_seed = sampler_seed;
    encoder->context_capacity_bytes = width_bytes;
    encoder->query_capacity_bytes = query_bytes;
    encoder->tape_hidden_row_bytes = tape_hidden_row_bytes;
    encoder->tape_activity_row_bytes = tape_activity_row_bytes;
    encoder->tape_hidden_capacity_bytes = tape_hidden_capacity_bytes;
    encoder->tape_activity_capacity_bytes = tape_activity_capacity_bytes;
    encoder->tape_fast_row_bytes = tape_fast_row_bytes;
    encoder->tape_slow_row_bytes = tape_slow_row_bytes;
    encoder->tape_hidden_event_capacity_bytes = tape_hidden_event_capacity_bytes;
    encoder->tape_activity_event_capacity_bytes = tape_activity_event_capacity_bytes;
    encoder->tape_fast_event_capacity_bytes = tape_fast_event_capacity_bytes;
    encoder->tape_slow_event_capacity_bytes = tape_slow_event_capacity_bytes;
    encoder->tape_query_event_capacity_bytes = tape_query_event_capacity_bytes;
    encoder->tape_event_slots_capacity = event_count_capacity;
    encoder->patch_bytes =
        (size_t)AMA10_CORE_VISION_PATCH_FLOATS * sizeof(float);
    encoder->node_bytes = (size_t)AMA10_CORE_NODES * sizeof(float);

    if (ama10_jepa_v224_open(&encoder->sampler, train_pack_path,
            sampler_seed, &encoder->pack_info) != 0 ||
        encoder->pack_info.eligible_train_count < max_batch_size ||
        ama10_jepa_v224_reset_epoch(encoder->sampler, 0u) != 0) {
        rc = -3; goto cleanup;
    }
    if (ama10_core_dynamics_init(&encoder->projection, ctx) != 0 ||
        ama10_core_model_init(&encoder->online_model, ctx, gemm, 1u) != 0 ||
        ama10_core_model_init(&encoder->target_model, ctx, gemm, 1u) != 0) {
        rc = -4; goto cleanup;
    }
    encoder->staged_contexts = ama10_ocl_alloc(ctx, width_bytes);
    encoder->staged_targets = ama10_ocl_alloc(ctx, width_bytes);
    encoder->staged_queries = ama10_ocl_alloc(ctx, query_bytes);
    encoder->staged_hidden_tapes = ama10_ocl_alloc(ctx,
        tape_hidden_capacity_bytes);
    encoder->staged_activity_tapes = ama10_ocl_alloc(ctx,
        tape_activity_capacity_bytes);
    encoder->event_hidden_tape = ama10_ocl_alloc(ctx, tape_hidden_row_bytes);
    encoder->event_activity_tape = ama10_ocl_alloc(ctx,
        tape_activity_row_bytes);
    encoder->d_patch = ama10_ocl_alloc(ctx, encoder->patch_bytes);
    encoder->d_event = ama10_ocl_alloc(ctx, (size_t)AMA10_CORE_WIDTH * sizeof(float));
    encoder->d_state = ama10_ocl_alloc(ctx, (size_t)AMA10_CORE_WIDTH * sizeof(float));
    encoder->d_query = ama10_ocl_alloc(ctx, (size_t)AMA10_CORE_QUERY * sizeof(float));
    encoder->staged_ids = (uint64_t *)calloc(max_batch_size, sizeof(uint64_t));
    encoder->host_state = (float *)malloc((size_t)AMA10_CORE_WIDTH * sizeof(float));
    encoder->host_activity = (float *)malloc((size_t)AMA10_CORE_NODES * sizeof(float));
    encoder->host_event_hidden_tape = (float *)malloc(tape_hidden_row_bytes);
    if (!encoder->staged_contexts || !encoder->staged_targets ||
        !encoder->staged_queries || !encoder->staged_hidden_tapes ||
        !encoder->staged_activity_tapes || !encoder->event_hidden_tape ||
        !encoder->event_activity_tape || !encoder->d_patch || !encoder->d_event ||
        !encoder->d_state || !encoder->d_query || !encoder->staged_ids ||
        !encoder->host_state || !encoder->host_activity ||
        !encoder->host_event_hidden_tape) {
        rc = -5; goto cleanup;
    }
    *out_encoder = encoder;
    return 0;

cleanup:
    ama10_core_vision_encoder_close(&encoder);
    return rc;
}

int ama10_core_vision_encoder_open(
    ama10_core_vision_encoder_t **out_encoder,
    ama10_ocl_ctx_t *ctx,
    ama10_ocl_kernels_t *gemm,
    const ama10_core_device_weights_t *weights,
    const char *train_pack_path,
    uint64_t sampler_seed,
    uint32_t max_batch_size) {
    return ama10_core_vision_encoder_open_dual(out_encoder, ctx, gemm,
        weights, weights, train_pack_path, sampler_seed, max_batch_size);
}

int ama10_core_vision_encoder_reset_epoch(
    ama10_core_vision_encoder_t *encoder, uint64_t epoch) {
    if (!encoder || !encoder->sampler) return -1;
    if (ama10_jepa_v224_reset_epoch(encoder->sampler, epoch) != 0) return -2;
    encoder->current_epoch = epoch;
    return 0;
}

int ama10_core_vision_encoder_get_info(
    const ama10_core_vision_encoder_t *encoder,
    ama10_jepa_v224_info_t *out_info) {
    if (!encoder || !out_info) return -1;
    *out_info = encoder->pack_info;
    return 0;
}

static int core_vb_event_tape_storage_init(
    ama10_core_vision_encoder_t *encoder) {
    ama10_ocl_ctx_t *ctx;
    if (!encoder || !(ctx = encoder->ctx) || !ctx->initialized ||
        encoder->tape_hidden_event_capacity_bytes > ctx->info.max_mem_alloc_bytes ||
        encoder->tape_activity_event_capacity_bytes > ctx->info.max_mem_alloc_bytes ||
        encoder->tape_fast_event_capacity_bytes > ctx->info.max_mem_alloc_bytes ||
        encoder->tape_slow_event_capacity_bytes > ctx->info.max_mem_alloc_bytes ||
        encoder->tape_query_event_capacity_bytes > ctx->info.max_mem_alloc_bytes)
        return -1;
    if (!encoder->event_fast_tape)
        encoder->event_fast_tape = ama10_ocl_alloc(ctx,
            encoder->tape_fast_row_bytes);
    if (!encoder->event_slow_tape)
        encoder->event_slow_tape = ama10_ocl_alloc(ctx,
            encoder->tape_slow_row_bytes);
    if (!encoder->staged_event_hidden_tapes)
        encoder->staged_event_hidden_tapes = ama10_ocl_alloc(ctx,
            encoder->tape_hidden_event_capacity_bytes);
    if (!encoder->staged_event_activity_tapes)
        encoder->staged_event_activity_tapes = ama10_ocl_alloc(ctx,
            encoder->tape_activity_event_capacity_bytes);
    if (!encoder->staged_event_fast_tapes)
        encoder->staged_event_fast_tapes = ama10_ocl_alloc(ctx,
            encoder->tape_fast_event_capacity_bytes);
    if (!encoder->staged_event_slow_tapes)
        encoder->staged_event_slow_tapes = ama10_ocl_alloc(ctx,
            encoder->tape_slow_event_capacity_bytes);
    if (!encoder->staged_event_queries)
        encoder->staged_event_queries = ama10_ocl_alloc(ctx,
            encoder->tape_query_event_capacity_bytes);
    if (!encoder->staged_event_counts)
        encoder->staged_event_counts = (uint32_t *)calloc(
            encoder->max_batch_size, sizeof(uint32_t));
    if (!encoder->staged_visible_patch_ids)
        encoder->staged_visible_patch_ids = (uint16_t *)calloc(
            encoder->tape_event_slots_capacity, sizeof(uint16_t));
    return encoder->event_fast_tape && encoder->event_slow_tape &&
        encoder->staged_event_hidden_tapes &&
        encoder->staged_event_activity_tapes && encoder->staged_event_fast_tapes &&
        encoder->staged_event_slow_tapes && encoder->staged_event_queries &&
        encoder->staged_event_counts && encoder->staged_visible_patch_ids ? 0 : -2;
}

static int core_vision_encoder_next_batch_impl(
    ama10_core_vision_encoder_t *encoder,
    uint32_t batch_size,
    ama10_cl_mem_t contexts,
    ama10_cl_mem_t targets,
    ama10_cl_mem_t queries,
    ama10_cl_mem_t context_hidden_inputs,
    ama10_cl_mem_t context_activities,
    ama10_core_vision_event_tape_t *event_tape,
    uint64_t *record_ids,
    ama10_core_vision_batch_stats_t *out_stats) {
    ama10_core_vision_batch_stats_t stats;
    ama10_jepa_v224_cursor_t cursor_before;
    ama10_core_model_t verify_model;
    ama10_cl_mem_t verify_state = NULL, verify_hidden = NULL;
    ama10_cl_mem_t verify_activity = NULL;
    float zero_query[AMA10_CORE_QUERY] = {0.0f};
    float event_query[AMA10_CORE_QUERY];
    uint64_t visible_layer_samples[AMA10_CORE_LAYERS] = {0u};
    uint64_t augmentation_seed;
    size_t context_bytes, query_bytes;
    size_t tape_hidden_bytes = 0u, tape_activity_bytes = 0u;
    size_t tape_event_slots = 0u, tape_hidden_event_bytes = 0u;
    size_t tape_activity_event_bytes = 0u, tape_fast_event_bytes = 0u;
    size_t tape_slow_event_bytes = 0u, tape_query_event_bytes = 0u;
    int capture_tapes;
    int capture_event_tapes;
    int verify_model_ready = 0;
    int rc = -1;
    capture_tapes = context_hidden_inputs != NULL || context_activities != NULL;
    capture_event_tapes = event_tape != NULL;
    memset(&verify_model, 0, sizeof(verify_model));
    if (!encoder || !encoder->ctx || !encoder->sampler ||
        batch_size < 2u || batch_size > encoder->max_batch_size ||
        !contexts || !targets || !queries || !record_ids || !out_stats ||
        ((context_hidden_inputs == NULL) != (context_activities == NULL)) ||
        (capture_event_tapes &&
            (event_tape->batch_capacity < batch_size ||
             !event_tape->hidden_inputs || !event_tape->activities ||
             !event_tape->fast_traces || !event_tape->slow_traces ||
             !event_tape->queries || !event_tape->event_counts ||
             !event_tape->visible_patch_ids ||
             (void *)event_tape->event_counts ==
                 (void *)event_tape->visible_patch_ids ||
             (void *)event_tape->event_counts == (void *)record_ids ||
             (void *)event_tape->visible_patch_ids == (void *)record_ids)) ||
        core_vb_size_mul((size_t)batch_size,
            (size_t)AMA10_CORE_WIDTH * sizeof(float), &context_bytes) != 0 ||
        core_vb_size_mul((size_t)batch_size,
            (size_t)AMA10_CORE_QUERY * sizeof(float), &query_bytes) != 0 ||
        (capture_tapes &&
            (core_vb_size_mul((size_t)batch_size,
                 encoder->tape_hidden_row_bytes, &tape_hidden_bytes) != 0 ||
             core_vb_size_mul((size_t)batch_size,
                 encoder->tape_activity_row_bytes, &tape_activity_bytes) != 0)) ||
        (capture_event_tapes &&
            (core_vb_size_mul((size_t)batch_size,
                 (size_t)AMA10_CORE_VISION_MAX_VISIBLE_PATCHES,
                 &tape_event_slots) != 0 ||
             core_vb_size_mul(tape_event_slots,
                 encoder->tape_hidden_row_bytes, &tape_hidden_event_bytes) != 0 ||
             core_vb_size_mul(tape_event_slots,
                 encoder->tape_activity_row_bytes, &tape_activity_event_bytes) != 0 ||
             core_vb_size_mul(tape_event_slots,
                 encoder->tape_fast_row_bytes, &tape_fast_event_bytes) != 0 ||
             core_vb_size_mul(tape_event_slots,
                 encoder->tape_slow_row_bytes, &tape_slow_event_bytes) != 0 ||
             core_vb_size_mul(tape_event_slots,
                 AMA10_CORE_QUERY * sizeof(float), &tape_query_event_bytes) != 0 ||
             !core_vb_has(encoder->ctx, event_tape->hidden_inputs,
                          tape_hidden_event_bytes) ||
             !core_vb_has(encoder->ctx, event_tape->activities,
                          tape_activity_event_bytes) ||
             !core_vb_has(encoder->ctx, event_tape->fast_traces,
                          tape_fast_event_bytes) ||
             !core_vb_has(encoder->ctx, event_tape->slow_traces,
                          tape_slow_event_bytes) ||
             !core_vb_has(encoder->ctx, event_tape->queries,
                          tape_query_event_bytes))) ||
        !core_vb_has(encoder->ctx, contexts, context_bytes) ||
        !core_vb_has(encoder->ctx, targets, context_bytes) ||
        !core_vb_has(encoder->ctx, queries, query_bytes) ||
        contexts == targets || contexts == queries || targets == queries ||
        (capture_tapes &&
            (!core_vb_has(encoder->ctx, context_hidden_inputs, tape_hidden_bytes) ||
             !core_vb_has(encoder->ctx, context_activities, tape_activity_bytes) ||
             context_hidden_inputs == context_activities ||
             context_hidden_inputs == contexts || context_hidden_inputs == targets ||
             context_hidden_inputs == queries || context_activities == contexts ||
             context_activities == targets || context_activities == queries)) ||
        (capture_event_tapes &&
            (event_tape->hidden_inputs == event_tape->activities ||
             event_tape->hidden_inputs == event_tape->fast_traces ||
             event_tape->hidden_inputs == event_tape->slow_traces ||
             event_tape->hidden_inputs == event_tape->queries ||
             event_tape->activities == event_tape->fast_traces ||
             event_tape->activities == event_tape->slow_traces ||
             event_tape->activities == event_tape->queries ||
             event_tape->fast_traces == event_tape->slow_traces ||
             event_tape->fast_traces == event_tape->queries ||
             event_tape->slow_traces == event_tape->queries ||
             event_tape->hidden_inputs == contexts ||
             event_tape->hidden_inputs == targets ||
             event_tape->hidden_inputs == queries ||
             event_tape->activities == contexts ||
             event_tape->activities == targets ||
             event_tape->activities == queries ||
             event_tape->fast_traces == contexts ||
             event_tape->fast_traces == targets ||
             event_tape->fast_traces == queries ||
             event_tape->slow_traces == contexts ||
             event_tape->slow_traces == targets ||
             event_tape->slow_traces == queries ||
             event_tape->queries == contexts ||
             event_tape->queries == targets ||
             (capture_tapes &&
                (event_tape->hidden_inputs == context_hidden_inputs ||
                 event_tape->hidden_inputs == context_activities ||
                 event_tape->activities == context_hidden_inputs ||
                 event_tape->activities == context_activities ||
                 event_tape->fast_traces == context_hidden_inputs ||
                 event_tape->fast_traces == context_activities ||
                 event_tape->slow_traces == context_hidden_inputs ||
                 event_tape->slow_traces == context_activities ||
                 event_tape->queries == context_hidden_inputs ||
                 event_tape->queries == context_activities)))))
        return -1;
    if (ama10_jepa_v224_get_cursor(encoder->sampler, &cursor_before) != 0 ||
        cursor_before.position > encoder->pack_info.eligible_train_count)
        return -2;
    if ((uint64_t)batch_size >
        (uint64_t)encoder->pack_info.eligible_train_count - cursor_before.position)
        return 1;
    memset(&stats, 0, sizeof(stats));
    if (capture_event_tapes) {
        size_t hidden_clear, activity_clear, fast_clear, slow_clear, query_clear;
        if (core_vb_event_tape_storage_init(encoder) != 0 ||
            core_vb_size_mul(tape_event_slots, encoder->tape_hidden_row_bytes,
                &hidden_clear) != 0 ||
            core_vb_size_mul(tape_event_slots, encoder->tape_activity_row_bytes,
                &activity_clear) != 0 ||
            core_vb_size_mul(tape_event_slots, encoder->tape_fast_row_bytes,
                &fast_clear) != 0 ||
            core_vb_size_mul(tape_event_slots, encoder->tape_slow_row_bytes,
                &slow_clear) != 0 ||
            core_vb_size_mul(tape_event_slots,
                AMA10_CORE_QUERY * sizeof(float), &query_clear) != 0 ||
            ama10_ocl_zero(encoder->ctx, encoder->staged_event_hidden_tapes,
                           0u, hidden_clear) != 0 ||
            ama10_ocl_zero(encoder->ctx, encoder->staged_event_activity_tapes,
                           0u, activity_clear) != 0 ||
            ama10_ocl_zero(encoder->ctx, encoder->staged_event_fast_tapes,
                           0u, fast_clear) != 0 ||
            ama10_ocl_zero(encoder->ctx, encoder->staged_event_slow_tapes,
                           0u, slow_clear) != 0 ||
            ama10_ocl_zero(encoder->ctx, encoder->staged_event_queries,
                           0u, query_clear) != 0) {
            rc = -2; goto rollback;
        }
        memset(encoder->staged_event_counts, 0,
               (size_t)batch_size * sizeof(uint32_t));
        memset(encoder->staged_visible_patch_ids, 0,
               tape_event_slots * sizeof(uint16_t));
        if (encoder->verify_event_tape) {
            if (ama10_core_model_init(&verify_model, encoder->ctx,
                    encoder->gemm, 1u) != 0) { rc = -2; goto rollback; }
            verify_model_ready = 1;
            verify_state = ama10_ocl_alloc(encoder->ctx,
                (size_t)AMA10_CORE_WIDTH * sizeof(float));
            verify_hidden = ama10_ocl_alloc(encoder->ctx,
                encoder->tape_hidden_row_bytes);
            verify_activity = ama10_ocl_alloc(encoder->ctx,
                encoder->tape_activity_row_bytes);
            if (!verify_state || !verify_hidden || !verify_activity) {
                rc = -2; goto rollback;
            }
            encoder->verify_max_abs_error = 0.0;
        }
    }
    augmentation_seed = core_vb_mix64(encoder->sampler_seed ^
        core_vb_mix64(encoder->current_epoch ^ UINT64_C(0x414d553556323234)));

    for (uint32_t b = 0; b < batch_size; ++b) {
        ama10_jepa_v224_pair_t pair;
        ama10_core_vision_sample_t sample;
        size_t row_offset = (size_t)b * AMA10_CORE_WIDTH * sizeof(float);
        size_t query_offset = (size_t)b * AMA10_CORE_QUERY * sizeof(float);
        size_t hidden_tape_row_offset = (size_t)b *
            encoder->tape_hidden_row_bytes;
        size_t activity_tape_row_offset = (size_t)b *
            encoder->tape_activity_row_bytes;
        memset(&pair, 0, sizeof(pair));
        if (ama10_jepa_v224_next(encoder->sampler, &pair) != 0 ||
            pair.split != AMA10_JEPA_V224_SPLIT_TRAIN ||
            ama10_core_vision_pair_from_v224(&pair, augmentation_seed,
                                              &sample) != 0) {
            rc = -3; goto rollback;
        }
        for (uint32_t prev = 0; prev < b; ++prev)
            if (encoder->staged_ids[prev] == pair.record_id) {
                rc = -4; goto rollback;
            }
        encoder->staged_ids[b] = pair.record_id;
        if (capture_event_tapes) {
            encoder->staged_event_counts[b] = sample.visible_count;
            for (uint32_t p = 0; p < sample.visible_count; ++p)
                encoder->staged_visible_patch_ids[
                    (size_t)b * AMA10_CORE_VISION_MAX_VISIBLE_PATCHES + p] =
                    sample.visible_patch_id[p];
        }
        stats.patch_events += sample.visible_count;
        if (ama10_core_model_reset(&encoder->online_model) != 0 ||
            (verify_model_ready && ama10_core_model_reset(&verify_model) != 0)) {
            rc = -5; goto rollback;
        }
        for (uint32_t p = 0; p < sample.visible_count; ++p) {
            double event_sq = 0.0;
            if (ama10_core_vision_event_query(&sample, p, event_query) != 0 ||
                ama10_ocl_h2d(encoder->ctx, encoder->d_query, 0u,
                    event_query, sizeof(event_query)) != 0 ||
                (p == 0u && ama10_ocl_h2d(encoder->ctx,
                    encoder->staged_queries, query_offset, event_query,
                    sizeof(event_query)) != 0) ||
                ama10_ocl_h2d(encoder->ctx, encoder->d_patch, 0u,
                    sample.visible_rgb[p], encoder->patch_bytes) != 0 ||
                ama10_core_project_bf16(&encoder->projection,
                    encoder->online_weights,
                    AMA10_CORE_T_IMAGE_STEM, UINT16_MAX, encoder->d_patch,
                    encoder->d_event, 1u) != 0 ||
                (verify_model_ready && ama10_core_model_forward_event_tape(
                    &verify_model, encoder->online_weights, 1u,
                    encoder->d_event, encoder->d_query, verify_state,
                    verify_hidden, verify_activity) != 0) ||
                (capture_event_tapes ?
                    ama10_core_model_forward_event_state_tape(
                        &encoder->online_model, encoder->online_weights, 1u,
                        encoder->d_event, encoder->d_query, encoder->d_state,
                        encoder->event_hidden_tape, encoder->event_activity_tape,
                        encoder->event_fast_tape, encoder->event_slow_tape) :
                    (capture_tapes ? ama10_core_model_forward_event_tape(
                        &encoder->online_model, encoder->online_weights, 1u,
                        encoder->d_event, encoder->d_query, encoder->d_state,
                        encoder->event_hidden_tape, encoder->event_activity_tape) :
                     ama10_core_model_forward_event(&encoder->online_model,
                        encoder->online_weights, 1u, encoder->d_event,
                        encoder->d_query, encoder->d_state))) != 0 ||
                ama10_ocl_d2h(encoder->ctx, encoder->host_state,
                    encoder->d_state, 0u,
                    (size_t)AMA10_CORE_WIDTH * sizeof(float)) != 0 ||
                ama10_ocl_d2h(encoder->ctx, encoder->host_event_hidden_tape,
                    encoder->event_hidden_tape,
                    0u, encoder->tape_hidden_row_bytes) != 0) {
                rc = -6; goto rollback;
            }
            if (capture_event_tapes) {
                size_t slot = (size_t)b * AMA10_CORE_VISION_MAX_VISIBLE_PATCHES + p;
                size_t hidden_offset = slot * encoder->tape_hidden_row_bytes;
                size_t activity_offset = slot * encoder->tape_activity_row_bytes;
                size_t fast_offset = slot * encoder->tape_fast_row_bytes;
                size_t slow_offset = slot * encoder->tape_slow_row_bytes;
                size_t query_offset = slot * AMA10_CORE_QUERY * sizeof(float);
                if (ama10_ocl_copy_d2d(encoder->ctx,
                        encoder->staged_event_hidden_tapes, hidden_offset,
                        encoder->event_hidden_tape, 0u,
                        encoder->tape_hidden_row_bytes) != 0 ||
                    ama10_ocl_copy_d2d(encoder->ctx,
                        encoder->staged_event_activity_tapes, activity_offset,
                        encoder->event_activity_tape, 0u,
                        encoder->tape_activity_row_bytes) != 0 ||
                    ama10_ocl_copy_d2d(encoder->ctx,
                        encoder->staged_event_fast_tapes, fast_offset,
                        encoder->event_fast_tape, 0u,
                        encoder->tape_fast_row_bytes) != 0 ||
                    ama10_ocl_copy_d2d(encoder->ctx,
                        encoder->staged_event_slow_tapes, slow_offset,
                        encoder->event_slow_tape, 0u,
                        encoder->tape_slow_row_bytes) != 0 ||
                    ama10_ocl_copy_d2d(encoder->ctx,
                        encoder->staged_event_queries, query_offset,
                        encoder->d_query, 0u,
                        AMA10_CORE_QUERY * sizeof(float)) != 0) {
                    rc = -6; goto rollback;
                }
                if (verify_model_ready) {
                    if (core_vb_compare_device_f32(encoder->ctx,
                            encoder->staged_event_hidden_tapes, hidden_offset,
                            verify_hidden, 0u,
                            encoder->tape_hidden_row_bytes,
                            &encoder->verify_max_abs_error) != 0 ||
                        core_vb_compare_device_f32(encoder->ctx,
                            encoder->staged_event_activity_tapes,
                            activity_offset, verify_activity, 0u,
                            encoder->tape_activity_row_bytes,
                            &encoder->verify_max_abs_error) != 0 ||
                        core_vb_compare_device_f32(encoder->ctx,
                            encoder->staged_event_queries, query_offset,
                            encoder->d_query, 0u,
                            AMA10_CORE_QUERY * sizeof(float),
                            &encoder->verify_max_abs_error) != 0 ||
                        core_vb_compare_device_f32(encoder->ctx,
                            encoder->d_state, 0u, verify_state, 0u,
                            (size_t)AMA10_CORE_WIDTH * sizeof(float),
                            &encoder->verify_max_abs_error) != 0) {
                        rc = -6; goto rollback;
                    }
                    for (uint32_t layer = 0u; layer < AMA10_CORE_LAYERS;
                         ++layer) {
                        if (core_vb_compare_device_f32(encoder->ctx,
                                encoder->staged_event_fast_tapes,
                                fast_offset + (size_t)layer * encoder->tape_fast_row_bytes /
                                    AMA10_CORE_LAYERS,
                                verify_model.fast[layer], 0u,
                                encoder->tape_fast_row_bytes /
                                    AMA10_CORE_LAYERS,
                                &encoder->verify_max_abs_error) != 0 ||
                            core_vb_compare_device_f32(encoder->ctx,
                                encoder->staged_event_slow_tapes,
                                slow_offset + (size_t)layer * encoder->tape_slow_row_bytes /
                                    AMA10_CORE_LAYERS,
                                verify_model.slow[layer], 0u,
                                encoder->tape_slow_row_bytes /
                                    AMA10_CORE_LAYERS,
                                &encoder->verify_max_abs_error) != 0) {
                            rc = -6; goto rollback;
                        }
                    }
                }
            }
            for (uint32_t d = 0; d < AMA10_CORE_WIDTH; ++d) {
                double value = encoder->host_state[d];
                if (!isfinite(value)) { rc = -7; goto rollback; }
                event_sq += value * value;
            }
            {
                double event_rms = sqrt(event_sq / (double)AMA10_CORE_WIDTH);
                stats.visible_event_rms_mean += event_rms;
                if (event_rms > stats.visible_event_rms_max)
                    stats.visible_event_rms_max = event_rms;
            }
            for (uint32_t l = 0; l < AMA10_CORE_LAYERS; ++l) {
                const float *layer_output = l + 1u < AMA10_CORE_LAYERS ?
                    encoder->host_event_hidden_tape +
                        (size_t)(l + 1u) * AMA10_CORE_WIDTH :
                    encoder->host_state;
                double layer_sq = 0.0;
                for (uint32_t d = 0; d < AMA10_CORE_WIDTH; ++d) {
                    double value = layer_output[d];
                    if (!isfinite(value)) { rc = -7; goto rollback; }
                    layer_sq += value * value;
                }
                {
                    double layer_rms = sqrt(layer_sq /
                                             (double)AMA10_CORE_WIDTH);
                    if (layer_rms > stats.visible_layer_rms_max[l])
                        stats.visible_layer_rms_max[l] = layer_rms;
                }
                visible_layer_samples[l]++;
            }
        }
        if ((capture_tapes &&
             (ama10_ocl_copy_d2d(encoder->ctx,
                  encoder->staged_hidden_tapes, hidden_tape_row_offset,
                  encoder->event_hidden_tape, 0u,
                  encoder->tape_hidden_row_bytes) != 0 ||
              ama10_ocl_copy_d2d(encoder->ctx,
                  encoder->staged_activity_tapes, activity_tape_row_offset,
                  encoder->event_activity_tape, 0u,
                  encoder->tape_activity_row_bytes) != 0)) ||
            ama10_ocl_copy_d2d(encoder->ctx, encoder->staged_contexts,
                row_offset, encoder->d_state, 0u,
                (size_t)AMA10_CORE_WIDTH * sizeof(float)) != 0 ||
            ama10_ocl_d2h(encoder->ctx, encoder->host_state, encoder->d_state,
                0u, (size_t)AMA10_CORE_WIDTH * sizeof(float)) != 0 ||
            ama10_ocl_d2h(encoder->ctx, encoder->host_activity,
                encoder->online_model.activity[AMA10_CORE_LAYERS - 1u], 0u,
                encoder->node_bytes) != 0) {
            rc = -8; goto rollback;
        }
        for (uint32_t d = 0; d < AMA10_CORE_WIDTH; ++d) {
            if (!isfinite(encoder->host_state[d])) { rc = -9; goto rollback; }
            stats.context_rms +=
                (double)encoder->host_state[d] * (double)encoder->host_state[d];
        }
        for (uint32_t n = 0; n < AMA10_CORE_NODES; ++n) {
            if (!isfinite(encoder->host_activity[n])) { rc = -9; goto rollback; }
            stats.context_active_fraction +=
                encoder->host_activity[n] > 0.0f ? 1.0 : 0.0;
        }

        if (ama10_core_model_reset(&encoder->target_model) != 0 ||
            ama10_ocl_h2d(encoder->ctx, encoder->d_query, 0u, zero_query,
                sizeof(zero_query)) != 0 ||
            ama10_ocl_h2d(encoder->ctx, encoder->d_patch, 0u,
                sample.target_rgb, encoder->patch_bytes) != 0 ||
            ama10_core_project_bf16(&encoder->projection,
                encoder->target_weights,
                AMA10_CORE_T_IMAGE_STEM, UINT16_MAX, encoder->d_patch,
                encoder->d_event, 1u) != 0 ||
            ama10_core_model_forward_event(&encoder->target_model,
                encoder->target_weights,
                1u, encoder->d_event, encoder->d_query, encoder->d_state) != 0 ||
            ama10_ocl_copy_d2d(encoder->ctx, encoder->staged_targets,
                row_offset, encoder->d_state, 0u,
                (size_t)AMA10_CORE_WIDTH * sizeof(float)) != 0 ||
            ama10_ocl_d2h(encoder->ctx, encoder->host_state, encoder->d_state,
                0u, (size_t)AMA10_CORE_WIDTH * sizeof(float)) != 0) {
            rc = -10; goto rollback;
        }
        for (uint32_t d = 0; d < AMA10_CORE_WIDTH; ++d) {
            if (!isfinite(encoder->host_state[d])) { rc = -11; goto rollback; }
            stats.target_rms +=
                (double)encoder->host_state[d] * (double)encoder->host_state[d];
        }
    }
    if (ama10_ocl_finish(encoder->ctx) != 0) { rc = -12; goto rollback; }
    stats.records = batch_size;
    if (stats.patch_events == 0u) { rc = -13; goto rollback; }
    stats.visible_event_rms_mean /= (double)stats.patch_events;
    for (uint32_t l = 0; l < AMA10_CORE_LAYERS; ++l)
        if (visible_layer_samples[l] != stats.patch_events) {
            rc = -14; goto rollback;
        }
    stats.context_rms = sqrt(stats.context_rms /
        ((double)batch_size * (double)AMA10_CORE_WIDTH));
    stats.target_rms = sqrt(stats.target_rms /
        ((double)batch_size * (double)AMA10_CORE_WIDTH));
    stats.context_active_fraction /=
        ((double)batch_size * (double)AMA10_CORE_NODES);
    if (ama10_ocl_copy_d2d(encoder->ctx, contexts, 0u,
            encoder->staged_contexts, 0u, context_bytes) != 0 ||
        ama10_ocl_copy_d2d(encoder->ctx, targets, 0u,
            encoder->staged_targets, 0u, context_bytes) != 0 ||
        ama10_ocl_copy_d2d(encoder->ctx, queries, 0u,
            encoder->staged_queries, 0u, query_bytes) != 0 ||
        (capture_tapes &&
            (ama10_ocl_copy_d2d(encoder->ctx, context_hidden_inputs, 0u,
                encoder->staged_hidden_tapes, 0u, tape_hidden_bytes) != 0 ||
             ama10_ocl_copy_d2d(encoder->ctx, context_activities, 0u,
                encoder->staged_activity_tapes, 0u, tape_activity_bytes) != 0)) ||
        (capture_event_tapes &&
            (ama10_ocl_copy_d2d(encoder->ctx, event_tape->hidden_inputs, 0u,
                encoder->staged_event_hidden_tapes, 0u,
                tape_hidden_event_bytes) != 0 ||
             ama10_ocl_copy_d2d(encoder->ctx, event_tape->activities, 0u,
                encoder->staged_event_activity_tapes, 0u,
                tape_activity_event_bytes) != 0 ||
             ama10_ocl_copy_d2d(encoder->ctx, event_tape->fast_traces, 0u,
                encoder->staged_event_fast_tapes, 0u,
                tape_fast_event_bytes) != 0 ||
             ama10_ocl_copy_d2d(encoder->ctx, event_tape->slow_traces, 0u,
                encoder->staged_event_slow_tapes, 0u,
                tape_slow_event_bytes) != 0 ||
             ama10_ocl_copy_d2d(encoder->ctx, event_tape->queries, 0u,
                encoder->staged_event_queries, 0u,
                tape_query_event_bytes) != 0)) ||
        ama10_ocl_finish(encoder->ctx) != 0) {
        rc = -12; goto rollback;
    }
    memcpy(record_ids, encoder->staged_ids,
           (size_t)batch_size * sizeof(uint64_t));
    if (capture_event_tapes) {
        memcpy(event_tape->event_counts, encoder->staged_event_counts,
               (size_t)batch_size * sizeof(uint32_t));
        memcpy(event_tape->visible_patch_ids, encoder->staged_visible_patch_ids,
               tape_event_slots * sizeof(uint16_t));
    }
    *out_stats = stats;
    if (verify_state) ama10_ocl_free(encoder->ctx, &verify_state,
        (size_t)AMA10_CORE_WIDTH * sizeof(float));
    if (verify_hidden) ama10_ocl_free(encoder->ctx, &verify_hidden,
        encoder->tape_hidden_row_bytes);
    if (verify_activity) ama10_ocl_free(encoder->ctx, &verify_activity,
        encoder->tape_activity_row_bytes);
    if (verify_model_ready) ama10_core_model_destroy(&verify_model);
    return 0;

rollback:
    if (ama10_jepa_v224_set_cursor(encoder->sampler, &cursor_before) != 0)
        rc = -15;
    if (verify_state) ama10_ocl_free(encoder->ctx, &verify_state,
        (size_t)AMA10_CORE_WIDTH * sizeof(float));
    if (verify_hidden) ama10_ocl_free(encoder->ctx, &verify_hidden,
        encoder->tape_hidden_row_bytes);
    if (verify_activity) ama10_ocl_free(encoder->ctx, &verify_activity,
        encoder->tape_activity_row_bytes);
    if (verify_model_ready) ama10_core_model_destroy(&verify_model);
    return rc;
}

int ama10_core_vision_encoder_next_batch(
    ama10_core_vision_encoder_t *encoder,
    uint32_t batch_size,
    ama10_cl_mem_t contexts,
    ama10_cl_mem_t targets,
    ama10_cl_mem_t queries,
    uint64_t *record_ids,
    ama10_core_vision_batch_stats_t *out_stats) {
    return core_vision_encoder_next_batch_impl(encoder, batch_size, contexts,
        targets, queries, NULL, NULL, NULL, record_ids, out_stats);
}

int ama10_core_vision_encoder_next_batch_taped(
    ama10_core_vision_encoder_t *encoder,
    uint32_t batch_size,
    ama10_cl_mem_t contexts,
    ama10_cl_mem_t targets,
    ama10_cl_mem_t queries,
    ama10_cl_mem_t context_hidden_inputs,
    ama10_cl_mem_t context_activities,
    uint64_t *record_ids,
    ama10_core_vision_batch_stats_t *out_stats) {
    if (!context_hidden_inputs || !context_activities) return -1;
    return core_vision_encoder_next_batch_impl(encoder, batch_size, contexts,
        targets, queries, context_hidden_inputs, context_activities,
        NULL, record_ids, out_stats);
}

int ama10_core_vision_encoder_next_batch_event_taped(
    ama10_core_vision_encoder_t *encoder,
    uint32_t batch_size,
    ama10_cl_mem_t contexts,
    ama10_cl_mem_t targets,
    ama10_cl_mem_t queries,
    ama10_core_vision_event_tape_t *event_tape,
    uint64_t *record_ids,
    ama10_core_vision_batch_stats_t *out_stats) {
    if (!event_tape) return -1;
    return core_vision_encoder_next_batch_impl(encoder, batch_size, contexts,
        targets, queries, NULL, NULL, event_tape, record_ids, out_stats);
}

static int core_vb_compare_device_f32(ama10_ocl_ctx_t *ctx,
                                     ama10_cl_mem_t a, size_t a_offset,
                                     ama10_cl_mem_t b, size_t b_offset,
                                     size_t bytes, double *max_error) {
    float *ha = NULL, *hb = NULL;
    int rc = -1;
    if (!ctx || !a || !b || !bytes || (bytes % sizeof(float)) != 0u ||
        !max_error) return -1;
    ha = (float *)malloc(bytes);
    hb = (float *)malloc(bytes);
    if (!ha || !hb || ama10_ocl_d2h(ctx, ha, a, a_offset, bytes) != 0 ||
        ama10_ocl_d2h(ctx, hb, b, b_offset, bytes) != 0) goto cleanup;
    for (size_t i = 0u; i < bytes / sizeof(float); ++i) {
        double error = fabs((double)ha[i] - (double)hb[i]);
        if (!isfinite(error)) goto cleanup;
        if (error > *max_error) *max_error = error;
    }
    rc = 0;
cleanup:
    free(ha); free(hb);
    return rc;
}

int ama10_core_vision_encoder_event_tape_self_test(
    ama10_ocl_ctx_t *ctx,
    ama10_ocl_kernels_t *gemm,
    const ama10_core_device_weights_t *weights,
    const char *train_pack_path,
    uint64_t sampler_seed,
    uint32_t batch_size,
    double *out_max_abs_error) {
    ama10_core_vision_encoder_t *event_encoder = NULL, *legacy_encoder = NULL;
    ama10_core_vision_event_tape_t tape;
    ama10_core_vision_batch_stats_t event_stats, legacy_stats;
    ama10_cl_mem_t contexts = NULL, targets = NULL, queries = NULL;
    ama10_cl_mem_t legacy_contexts = NULL, legacy_targets = NULL;
    ama10_cl_mem_t legacy_queries = NULL, legacy_hidden = NULL;
    ama10_cl_mem_t legacy_activities = NULL;
    uint64_t *event_ids = NULL, *legacy_ids = NULL;
    uint32_t *event_counts = NULL;
    uint16_t *patch_ids = NULL;
    size_t context_bytes, query_bytes, slots, hidden_row, activity_row;
    size_t trace_row, hidden_bytes, activity_bytes;
    size_t trace_bytes, event_query_bytes, legacy_hidden_bytes;
    size_t legacy_activity_bytes;
    size_t live_before = 0u;
    double max_error = 0.0, model_error = 0.0;
    uint64_t event_histogram[AMA10_CORE_VISION_MAX_VISIBLE_PATCHES + 1u] = {0u};
    uint64_t test_epoch = 0u;
    int exercised_multievent = 0;
    int rc = -1;
    if (!ctx || !ctx->initialized || !gemm || !weights || !train_pack_path ||
        !out_max_abs_error || batch_size < 2u) return -1;
    *out_max_abs_error = 0.0;
    memset(&tape, 0, sizeof(tape));
    memset(&event_stats, 0, sizeof(event_stats));
    memset(&legacy_stats, 0, sizeof(legacy_stats));
    live_before = ctx->live_bytes;
    if (ama10_core_model_event_state_tape_self_test(ctx, gemm, weights,
            &model_error) != 0 || model_error != 0.0 ||
        core_vb_size_mul((size_t)batch_size,
            (size_t)AMA10_CORE_WIDTH * sizeof(float), &context_bytes) != 0 ||
        core_vb_size_mul((size_t)batch_size,
            (size_t)AMA10_CORE_QUERY * sizeof(float), &query_bytes) != 0 ||
        core_vb_size_mul((size_t)batch_size,
            AMA10_CORE_VISION_MAX_VISIBLE_PATCHES, &slots) != 0 ||
        core_vb_size_mul((size_t)AMA10_CORE_LAYERS,
            (size_t)AMA10_CORE_WIDTH * sizeof(float), &hidden_row) != 0 ||
        core_vb_size_mul((size_t)AMA10_CORE_LAYERS,
            (size_t)AMA10_CORE_NODES * sizeof(float), &activity_row) != 0 ||
        core_vb_size_mul((size_t)AMA10_CORE_LAYERS,
            (size_t)AMA10_CORE_EDGES * sizeof(float), &trace_row) != 0 ||
        core_vb_size_mul(slots, hidden_row, &hidden_bytes) != 0 ||
        core_vb_size_mul(slots, activity_row, &activity_bytes) != 0 ||
        core_vb_size_mul(slots, trace_row, &trace_bytes) != 0 ||
        core_vb_size_mul(slots, AMA10_CORE_QUERY * sizeof(float),
            &event_query_bytes) != 0 ||
        core_vb_size_mul((size_t)batch_size, hidden_row,
            &legacy_hidden_bytes) != 0 ||
        core_vb_size_mul((size_t)batch_size, activity_row,
            &legacy_activity_bytes) != 0) goto cleanup;
    event_ids = (uint64_t *)calloc(batch_size, sizeof(uint64_t));
    legacy_ids = (uint64_t *)calloc(batch_size, sizeof(uint64_t));
    event_counts = (uint32_t *)calloc(batch_size, sizeof(uint32_t));
    patch_ids = (uint16_t *)calloc(slots, sizeof(uint16_t));
    if (!event_ids || !legacy_ids || !event_counts || !patch_ids ||
        ama10_core_vision_encoder_open_dual(&event_encoder, ctx, gemm,
            weights, weights, train_pack_path, sampler_seed, batch_size) != 0 ||
        ama10_core_vision_encoder_open_dual(&legacy_encoder, ctx, gemm,
            weights, weights, train_pack_path, sampler_seed, batch_size) != 0 ||
        ama10_core_vision_encoder_reset_epoch(event_encoder, 0u) != 0 ||
        ama10_core_vision_encoder_reset_epoch(legacy_encoder, 0u) != 0)
        goto cleanup;
    contexts = ama10_ocl_alloc(ctx, context_bytes);
    targets = ama10_ocl_alloc(ctx, context_bytes);
    queries = ama10_ocl_alloc(ctx, query_bytes);
    legacy_contexts = ama10_ocl_alloc(ctx, context_bytes);
    legacy_targets = ama10_ocl_alloc(ctx, context_bytes);
    legacy_queries = ama10_ocl_alloc(ctx, query_bytes);
    legacy_hidden = ama10_ocl_alloc(ctx, legacy_hidden_bytes);
    legacy_activities = ama10_ocl_alloc(ctx, legacy_activity_bytes);
    tape.batch_capacity = batch_size;
    tape.hidden_inputs = ama10_ocl_alloc(ctx, hidden_bytes);
    tape.activities = ama10_ocl_alloc(ctx, activity_bytes);
    tape.fast_traces = ama10_ocl_alloc(ctx, trace_bytes);
    tape.slow_traces = ama10_ocl_alloc(ctx, trace_bytes);
    tape.queries = ama10_ocl_alloc(ctx, event_query_bytes);
    tape.event_counts = event_counts;
    tape.visible_patch_ids = patch_ids;
    if (!contexts || !targets || !queries || !legacy_contexts ||
        !legacy_targets || !legacy_queries || !legacy_hidden ||
        !legacy_activities || !tape.hidden_inputs || !tape.activities ||
        !tape.fast_traces || !tape.slow_traces || !tape.queries) goto cleanup;
    event_encoder->verify_event_tape = 1;
    for (uint32_t attempt = 0u; attempt < 8u; ++attempt) {
        int event_rc = ama10_core_vision_encoder_next_batch_event_taped(
            event_encoder, batch_size, contexts, targets, queries, &tape,
            event_ids, &event_stats);
        int legacy_rc = ama10_core_vision_encoder_next_batch_taped(
            legacy_encoder, batch_size, legacy_contexts, legacy_targets,
            legacy_queries, legacy_hidden, legacy_activities, legacy_ids,
            &legacy_stats);
        uint64_t visible_count_sum = 0u;
        if (event_rc == 1 && legacy_rc == 1) {
            if (test_epoch == UINT64_MAX ||
                ama10_core_vision_encoder_reset_epoch(event_encoder,
                    ++test_epoch) != 0 ||
                ama10_core_vision_encoder_reset_epoch(legacy_encoder,
                    test_epoch) != 0) goto cleanup;
            continue;
        }
        if (event_rc != 0 || legacy_rc != 0 ||
            event_stats.patch_events != legacy_stats.patch_events ||
            event_encoder->verify_max_abs_error != 0.0 ||
            memcmp(event_ids, legacy_ids,
                (size_t)batch_size * sizeof(uint64_t)) != 0 ||
            core_vb_compare_device_f32(ctx, contexts, 0u, legacy_contexts,
                0u, context_bytes, &max_error) != 0 ||
            core_vb_compare_device_f32(ctx, targets, 0u, legacy_targets,
                0u, context_bytes, &max_error) != 0 ||
            core_vb_compare_device_f32(ctx, queries, 0u, legacy_queries,
                0u, query_bytes, &max_error) != 0) goto cleanup;
        for (uint32_t b = 0u; b < batch_size; ++b) {
            size_t first_slot = (size_t)b * AMA10_CORE_VISION_MAX_VISIBLE_PATCHES;
            if (event_counts[b] == 0u ||
                event_counts[b] > AMA10_CORE_VISION_MAX_VISIBLE_PATCHES)
                goto cleanup;
            size_t last_slot = first_slot + event_counts[b] - 1u;
            ++event_histogram[event_counts[b]];
            visible_count_sum += event_counts[b];
            if (event_counts[b] > 1u) exercised_multievent = 1;
            for (uint32_t p = 1u; p < event_counts[b]; ++p)
                if (patch_ids[first_slot + p] <= patch_ids[first_slot + p - 1u])
                    goto cleanup;
            if (core_vb_compare_device_f32(ctx, tape.hidden_inputs,
                    last_slot * hidden_row, legacy_hidden,
                    (size_t)b * hidden_row, hidden_row, &max_error) != 0 ||
                core_vb_compare_device_f32(ctx, tape.activities,
                    last_slot * activity_row, legacy_activities,
                    (size_t)b * activity_row, activity_row, &max_error) != 0 ||
                core_vb_compare_device_f32(ctx, tape.queries,
                    first_slot * AMA10_CORE_QUERY * sizeof(float), queries,
                    (size_t)b * AMA10_CORE_QUERY * sizeof(float),
                    AMA10_CORE_QUERY * sizeof(float), &max_error) != 0)
                goto cleanup;
        }
        if (visible_count_sum != event_stats.patch_events) goto cleanup;
        if (exercised_multievent) break;
    }
    if (!exercised_multievent || ama10_ocl_finish(ctx) != 0 || max_error != 0.0)
        goto cleanup;
    printf("[CORE-VISION-EVENT-TAPE-SELFTEST] event_counts=1:%llu,2:%llu,3:%llu,4:%llu max_abs_error=%.9g multi_event=1\n",
        (unsigned long long)event_histogram[1],
        (unsigned long long)event_histogram[2],
        (unsigned long long)event_histogram[3],
        (unsigned long long)event_histogram[4], max_error);
    *out_max_abs_error = max_error;
    rc = 0;
cleanup:
    if (contexts) ama10_ocl_free(ctx, &contexts, context_bytes);
    if (targets) ama10_ocl_free(ctx, &targets, context_bytes);
    if (queries) ama10_ocl_free(ctx, &queries, query_bytes);
    if (legacy_contexts) ama10_ocl_free(ctx, &legacy_contexts, context_bytes);
    if (legacy_targets) ama10_ocl_free(ctx, &legacy_targets, context_bytes);
    if (legacy_queries) ama10_ocl_free(ctx, &legacy_queries, query_bytes);
    if (legacy_hidden)
        ama10_ocl_free(ctx, &legacy_hidden, legacy_hidden_bytes);
    if (legacy_activities)
        ama10_ocl_free(ctx, &legacy_activities, legacy_activity_bytes);
    if (tape.hidden_inputs)
        ama10_ocl_free(ctx, &tape.hidden_inputs, hidden_bytes);
    if (tape.activities)
        ama10_ocl_free(ctx, &tape.activities, activity_bytes);
    if (tape.fast_traces) ama10_ocl_free(ctx, &tape.fast_traces, trace_bytes);
    if (tape.slow_traces) ama10_ocl_free(ctx, &tape.slow_traces, trace_bytes);
    if (tape.queries) ama10_ocl_free(ctx, &tape.queries, event_query_bytes);
    ama10_core_vision_encoder_close(&event_encoder);
    ama10_core_vision_encoder_close(&legacy_encoder);
    free(event_ids); free(legacy_ids); free(event_counts); free(patch_ids);
    if (ctx->live_bytes != live_before) return -2;
    return rc;
}

int ama10_core_vision_batch_encode(ama10_ocl_ctx_t *ctx,
                                   ama10_ocl_kernels_t *gemm,
                                   const ama10_core_device_weights_t *weights,
                                   const char *pack_path,
                                   uint64_t sampler_seed,
                                   uint64_t epoch,
                                   uint32_t batch_size,
                                   ama10_cl_mem_t contexts,
                                   ama10_cl_mem_t targets,
                                   ama10_cl_mem_t queries,
                                   uint64_t *record_ids,
                                   ama10_core_vision_batch_stats_t *out_stats) {
    ama10_core_vision_encoder_t *encoder = NULL;
    int rc;
    if (ama10_core_vision_encoder_open(&encoder, ctx, gemm, weights,
            pack_path, sampler_seed, batch_size) != 0) return -1;
    rc = ama10_core_vision_encoder_reset_epoch(encoder, epoch);
    if (rc == 0)
        rc = ama10_core_vision_encoder_next_batch(encoder, batch_size,
            contexts, targets, queries, record_ids, out_stats);
    ama10_core_vision_encoder_close(&encoder);
    return rc;
}
