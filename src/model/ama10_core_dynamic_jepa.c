#include "ama10_core_dynamic_jepa.h"

#include <limits.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#define DJ_WIDTH AMA10_CORE_WIDTH
#define DJ_MAX_BATCH AMA10_CORE_DYNAMIC_JEPA_MAX_BATCH

_Static_assert(sizeof(ama10_core_dynamic_jepa_stream_state_t) <= UINT32_MAX,
               "dynamic JEPA stream state must fit its schema byte count");

static const char dynamic_jepa_source[] =
"#define D 1024u\n"
"__kernel void dj_gather(__global const float *online,"
"__global const float *target,__global const uint *anchors,"
"__global const uint *targets,__global float *contexts,"
"__global float *targets_out,uint rows){ulong q=(ulong)get_global_id(0);"
"if(q>=(ulong)rows*D)return;uint r=(uint)(q/D),d=(uint)(q%D);"
"contexts[q]=online[(ulong)anchors[r]*D+d];"
"targets_out[q]=target[(ulong)targets[r]*D+d];}\n"
"__kernel void dj_scatter_add(__global const float *pair_grad,"
"__global const uint *offsets,__global float *context_grad,"
"uint cells){ulong q=(ulong)get_global_id(0);"
"if(q>=(ulong)cells*D)return;uint c=(uint)(q/D),d=(uint)(q%D);"
"float s=0.0f;for(uint p=offsets[c];p<offsets[c+1u];++p)"
"s+=pair_grad[(ulong)p*D+d];context_grad[q]+=s;}\n";

static int dj_mul_size(size_t a, size_t b, size_t *out) {
    if (!out || (b && a > SIZE_MAX / b)) return -1;
    *out = a * b;
    return 0;
}

static int dj_round(ama10_ocl_ctx_t *ctx, size_t count,
                    size_t *local, size_t *global) {
    size_t n;
    if (!ctx || !local || !global || !count || !ctx->info.max_wg_size)
        return -1;
    n = ctx->info.max_wg_size < 64u ? ctx->info.max_wg_size : 64u;
    while (n && (n & (n - 1u))) n &= n - 1u;
    if (!n || count > SIZE_MAX - (n - 1u)) return -1;
    *local = n;
    *global = count + ((n - (count % n)) % n);
    return 0;
}

static int dj_set_mem(ama10_cl_kernel_t kernel, uint32_t arg,
                      ama10_cl_mem_t value) {
    return ama10_ocl_set_arg(kernel, arg, sizeof(value), &value);
}

static int dj_set_u32(ama10_cl_kernel_t kernel, uint32_t arg, uint32_t value) {
    return ama10_ocl_set_arg(kernel, arg, sizeof(value), &value);
}

static int dj_buffer_has(ama10_ocl_ctx_t *ctx, ama10_cl_mem_t buffer,
                         size_t required) {
    size_t actual = 0u;
    int status = 0;
    return buffer && ama10_ocl_mem_size(ctx, buffer, &actual, &status) == 0 &&
           status == 0 && actual >= required;
}

int ama10_core_dynamic_jepa_target_forward_stateful(
    ama10_core_sequence_bptt_t *target_core,
    ama10_core_joint_optimizer_t *optimizer,
    uint32_t cells, ama10_cl_mem_t inputs, ama10_cl_mem_t queries,
    ama10_cl_mem_t out_target_latents,
    const float *initial_target_state, size_t target_state_floats,
    const float *expected_final_target_state,
    float *out_final_target_state) {
    size_t expected_floats, output_elements, output_bytes;
    uint64_t step_before;
    if (!target_core || !target_core->initialized || !optimizer ||
        !optimizer->initialized || !optimizer->weights ||
        !optimizer->target_weights ||
        optimizer->target_weights == optimizer->weights ||
        !optimizer->target_weights->bf16_weights ||
        optimizer->target_weights->bf16_weights ==
            optimizer->weights->bf16_weights || optimizer->target_update_pending ||
        target_core->ctx != optimizer->ctx || !cells ||
        cells > target_core->sequence_capacity || !inputs || !queries ||
        !out_target_latents || !initial_target_state ||
        !out_final_target_state ||
        out_final_target_state == expected_final_target_state ||
        target_state_floats != ama10_core_sequence_bptt_state_float_count() ||
        dj_mul_size(cells, DJ_WIDTH, &output_elements) != 0 ||
        dj_mul_size(output_elements, sizeof(float), &output_bytes) != 0 ||
        !dj_buffer_has(target_core->ctx, out_target_latents, output_bytes))
        return -1;
    expected_floats = ama10_core_sequence_bptt_state_float_count();
    if (!expected_floats || expected_floats != target_state_floats)
        return -2;
    for (size_t i = 0u; i < expected_floats; ++i)
        if (!isfinite(initial_target_state[i]) ||
            (expected_final_target_state &&
             !isfinite(expected_final_target_state[i]))) return -3;
    step_before = optimizer->step;
    if (ama10_core_sequence_bptt_forward_stateful(target_core,
            optimizer->target_weights, cells, inputs, queries,
            out_target_latents, initial_target_state, target_state_floats,
            out_final_target_state) != 0 ||
        optimizer->step != step_before || optimizer->target_update_pending)
        return -4;
    for (size_t i = 0u; i < expected_floats; ++i)
        if (!isfinite(out_final_target_state[i])) return -5;
    if (expected_final_target_state &&
        memcmp(expected_final_target_state, out_final_target_state,
               expected_floats * sizeof(float)) != 0) return -6;
    return 0;
}

int ama10_core_dynamic_jepa_target_prefix_capture(
    ama10_ocl_ctx_t *ctx, ama10_cl_mem_t target_latents, uint32_t cells,
    float out_prefix[AMA10_CORE_DYNAMIC_JEPA_TARGET_RING_CELLS *
                     AMA10_CORE_WIDTH],
    uint32_t *out_prefix_rows) {
    const uint32_t rows = cells < AMA10_CORE_DYNAMIC_JEPA_TARGET_RING_CELLS
        ? cells : AMA10_CORE_DYNAMIC_JEPA_TARGET_RING_CELLS;
    size_t full_bytes, prefix_bytes;
    if (out_prefix_rows) *out_prefix_rows = 0u;
    if (!ctx || !ctx->initialized || !target_latents || !cells ||
        !out_prefix || !out_prefix_rows ||
        dj_mul_size(cells, DJ_WIDTH * sizeof(float), &full_bytes) != 0 ||
        dj_mul_size(rows, DJ_WIDTH * sizeof(float), &prefix_bytes) != 0 ||
        !dj_buffer_has(ctx, target_latents, full_bytes)) return -1;
    memset(out_prefix, 0,
           (size_t)AMA10_CORE_DYNAMIC_JEPA_TARGET_RING_CELLS * DJ_WIDTH *
               sizeof(float));
    if (ama10_ocl_d2h(ctx, out_prefix, target_latents, 0u,
                      prefix_bytes) != 0) return -2;
    for (size_t i = 0u; i < prefix_bytes / sizeof(float); ++i)
        if (!isfinite(out_prefix[i])) return -3;
    *out_prefix_rows = rows;
    return 0;
}

void ama10_core_dynamic_jepa_target_ring_reset(
    ama10_core_dynamic_jepa_target_ring_t *ring) {
    if (!ring) return;
    memset(ring, 0, sizeof(*ring));
    ring->schema_version = AMA10_CORE_DYNAMIC_JEPA_TARGET_RING_SCHEMA;
    ring->payload_bytes = (uint32_t)sizeof(*ring);
}

int ama10_core_dynamic_jepa_target_ring_validate(
    const ama10_core_dynamic_jepa_target_ring_t *ring) {
    if (!ring || ring->schema_version !=
            AMA10_CORE_DYNAMIC_JEPA_TARGET_RING_SCHEMA ||
        ring->payload_bytes != sizeof(*ring) ||
        ring->rows > AMA10_CORE_DYNAMIC_JEPA_TARGET_RING_CELLS ||
        ring->reserved != 0u) return -1;
    for (uint32_t i = 0u; i < ring->rows; ++i) {
        const ama10_core_dynamic_cell_span_t *span = &ring->spans[i];
        if (!span->event_count || span->assistant_target_mask > 1u ||
            (i && (span->first_event_offset !=
                       ring->spans[i - 1u].first_event_offset +
                           ring->spans[i - 1u].event_count ||
                   span->first_byte_offset <
                       ring->spans[i - 1u].first_byte_offset))) return -2;
        if (span->first_event_offset > UINT64_MAX - span->event_count)
            return -2;
        for (uint32_t d = 0u; d < DJ_WIDTH; ++d)
            if (!isfinite(ring->latents[(size_t)i * DJ_WIDTH + d]))
                return -3;
    }
    return 0;
}

void ama10_core_dynamic_jepa_stream_state_reset(
    ama10_core_dynamic_jepa_stream_state_t *state) {
    if (!state) return;
    memset(state, 0, sizeof(*state));
    state->schema_version = AMA10_CORE_DYNAMIC_JEPA_STREAM_STATE_SCHEMA;
    state->payload_bytes = (uint32_t)sizeof(*state);
    state->bdh_state_floats = (uint32_t)
        ama10_core_sequence_bptt_state_float_count();
    ama10_core_dynamic_jepa_target_ring_reset(&state->segment_target_prefix);
}

int ama10_core_dynamic_jepa_stream_state_validate(
    const ama10_core_dynamic_jepa_stream_state_t *state) {
    const size_t state_floats = ama10_core_sequence_bptt_state_float_count();
    if (!state || state->schema_version !=
            AMA10_CORE_DYNAMIC_JEPA_STREAM_STATE_SCHEMA ||
        state->payload_bytes != sizeof(*state) || state->reserved != 0u ||
        state->bdh_state_floats != state_floats ||
        state_floats != sizeof(state->ema_target_bdh_state) / sizeof(float) ||
        ama10_core_dynamic_jepa_target_ring_validate(
            &state->segment_target_prefix) != 0) return -1;
    for (size_t i = 0u; i < state_floats; ++i)
        if (!isfinite(state->ema_target_bdh_state[i])) return -2;
    return 0;
}

int ama10_core_dynamic_jepa_target_ring_prepend(
    ama10_ocl_ctx_t *ctx, ama10_cl_mem_t current_target_latents,
    uint32_t current_cells,
    const ama10_core_dynamic_cell_span_t *current_spans,
    const uint64_t *current_record_ids,
    const ama10_core_dynamic_jepa_target_ring_t *future_ring,
    ama10_core_dynamic_jepa_target_ring_t *out_ring) {
    uint32_t current_rows, remaining, future_rows = 0u;
    size_t current_bytes, future_bytes;
    if (!ctx || !ctx->initialized || !current_target_latents ||
        !current_cells || !current_spans || !current_record_ids ||
        !out_ring || future_ring == out_ring ||
        current_spans == out_ring->spans ||
        current_record_ids == out_ring->record_ids || (future_ring &&
            ama10_core_dynamic_jepa_target_ring_validate(future_ring) != 0) ||
        dj_mul_size(current_cells, DJ_WIDTH * sizeof(float),
                    &current_bytes) != 0 ||
        !dj_buffer_has(ctx, current_target_latents, current_bytes)) return -1;
    current_rows = current_cells < AMA10_CORE_DYNAMIC_JEPA_TARGET_RING_CELLS
        ? current_cells : AMA10_CORE_DYNAMIC_JEPA_TARGET_RING_CELLS;
    remaining = AMA10_CORE_DYNAMIC_JEPA_TARGET_RING_CELLS - current_rows;
    if (future_ring) future_rows = future_ring->rows < remaining
        ? future_ring->rows : remaining;
    ama10_core_dynamic_jepa_target_ring_reset(out_ring);
    if (dj_mul_size(current_rows, DJ_WIDTH * sizeof(float),
                    &current_bytes) != 0 ||
        ama10_ocl_d2h(ctx, out_ring->latents, current_target_latents, 0u,
                      current_bytes) != 0) return -2;
    for (uint32_t i = 0u; i < current_rows; ++i) {
        if (!current_spans[i].event_count ||
            current_spans[i].assistant_target_mask > 1u) return -3;
        out_ring->spans[i] = current_spans[i];
        out_ring->record_ids[i] = current_record_ids[i];
    }
    if (future_rows) {
        if (dj_mul_size(future_rows, DJ_WIDTH * sizeof(float),
                        &future_bytes) != 0) return -4;
        memcpy(out_ring->latents + (size_t)current_rows * DJ_WIDTH,
               future_ring->latents, future_bytes);
        memcpy(out_ring->spans + current_rows, future_ring->spans,
               (size_t)future_rows * sizeof(*out_ring->spans));
        memcpy(out_ring->record_ids + current_rows, future_ring->record_ids,
               (size_t)future_rows * sizeof(*out_ring->record_ids));
    }
    out_ring->rows = current_rows + future_rows;
    return ama10_core_dynamic_jepa_target_ring_validate(out_ring);
}

int ama10_core_dynamic_jepa_target_window_metadata_compose(
    const ama10_core_dynamic_cell_span_t *current_spans,
    const uint64_t *current_record_ids, uint32_t current_cells,
    const ama10_core_dynamic_jepa_target_ring_t *future_ring,
    ama10_core_dynamic_cell_span_t *out_spans,
    uint64_t *out_record_ids, uint32_t out_window_capacity_cells,
    uint32_t *out_window_cells) {
    uint32_t future_rows = 0u, window_cells;
    if (out_window_cells) *out_window_cells = 0u;
    if (!current_spans || !current_record_ids || !current_cells ||
        !out_spans || !out_record_ids || !out_window_cells ||
        (future_ring &&
            ama10_core_dynamic_jepa_target_ring_validate(future_ring) != 0))
        return -1;
    if (future_ring) future_rows = future_ring->rows;
    if (future_rows > UINT32_MAX - current_cells) return -2;
    window_cells = current_cells + future_rows;
    if (window_cells > out_window_capacity_cells) return -3;
    memmove(out_spans, current_spans,
            (size_t)current_cells * sizeof(*out_spans));
    memmove(out_record_ids, current_record_ids,
            (size_t)current_cells * sizeof(*out_record_ids));
    if (future_rows) {
        memcpy(out_spans + current_cells, future_ring->spans,
               (size_t)future_rows * sizeof(*out_spans));
        memcpy(out_record_ids + current_cells, future_ring->record_ids,
               (size_t)future_rows * sizeof(*out_record_ids));
    }
    *out_window_cells = window_cells;
    return 0;
}

int ama10_core_dynamic_jepa_target_window_compose(
    ama10_ocl_ctx_t *ctx, ama10_cl_mem_t current_target_latents,
    uint32_t current_cells,
    const float future_prefix[AMA10_CORE_DYNAMIC_JEPA_TARGET_RING_CELLS *
                              AMA10_CORE_WIDTH],
    uint32_t future_prefix_rows, ama10_cl_mem_t out_window,
    uint32_t out_window_capacity_cells, uint32_t *out_window_cells) {
    uint32_t window_cells;
    size_t current_bytes, window_bytes, future_bytes;
    if (out_window_cells) *out_window_cells = 0u;
    if (!ctx || !ctx->initialized || !current_target_latents || !out_window ||
        !out_window_cells || !current_cells ||
        future_prefix_rows > AMA10_CORE_DYNAMIC_JEPA_TARGET_RING_CELLS ||
        (future_prefix_rows && !future_prefix) ||
        future_prefix_rows > UINT32_MAX - current_cells) return -1;
    window_cells = current_cells + future_prefix_rows;
    if (window_cells > out_window_capacity_cells ||
        dj_mul_size(current_cells, DJ_WIDTH * sizeof(float),
                    &current_bytes) != 0 ||
        dj_mul_size(window_cells, DJ_WIDTH * sizeof(float),
                    &window_bytes) != 0 ||
        dj_mul_size(future_prefix_rows, DJ_WIDTH * sizeof(float),
                    &future_bytes) != 0 ||
        !dj_buffer_has(ctx, current_target_latents, current_bytes) ||
        !dj_buffer_has(ctx, out_window, window_bytes)) return -2;
    if (current_target_latents != out_window &&
        ama10_ocl_copy_d2d(ctx, out_window, 0u, current_target_latents, 0u,
                           current_bytes) != 0) return -3;
    if (future_prefix_rows) {
        for (size_t i = 0u; i < future_bytes / sizeof(float); ++i)
            if (!isfinite(future_prefix[i])) return -4;
        if (ama10_ocl_h2d(ctx, out_window, current_bytes, future_prefix,
                          future_bytes) != 0) return -5;
    }
    *out_window_cells = window_cells;
    return 0;
}

int ama10_core_dynamic_jepa_pair_plan_build(
    const ama10_core_dynamic_cell_span_t *spans,
    const uint64_t *cell_record_ids, uint32_t window_cell_count,
    uint32_t anchor_count, const uint32_t *horizon_values,
    uint32_t horizon_count, ama10_core_dynamic_jepa_pair_plan_t *out_plan) {
    size_t pair_count = 0u, cursor = 0u, bytes;
    uint64_t expected_event = 0u;
    if (!out_plan || out_plan->anchors || out_plan->targets || !spans ||
        !cell_record_ids || !horizon_values || window_cell_count < 2u ||
        !anchor_count || anchor_count > window_cell_count ||
        horizon_count < 2u || horizon_count >
            AMA10_CORE_DYNAMIC_JEPA_MAX_HORIZONS) return -1;
    memset(out_plan, 0, sizeof(*out_plan));
    for (uint32_t h = 0u; h < horizon_count; ++h) {
        if (!horizon_values[h] ||
            (h && horizon_values[h] <= horizon_values[h - 1u])) return -2;
        out_plan->horizon_values[h] = horizon_values[h];
    }
    for (uint32_t c = 0u; c < window_cell_count; ++c) {
        if (!spans[c].event_count ||
            spans[c].assistant_target_mask > 1u ||
            (c && (spans[c].first_event_offset != expected_event ||
                   spans[c].first_byte_offset < spans[c - 1u].first_byte_offset)))
            return -3;
        if (spans[c].first_event_offset > UINT64_MAX - spans[c].event_count)
            return -3;
        expected_event = spans[c].first_event_offset + spans[c].event_count;
    }
    for (uint32_t a = 0u; a < anchor_count; ++a) {
        for (uint32_t hi = 0u; hi < horizon_count; ++hi) {
            uint32_t h = horizon_values[hi];
            uint64_t target64 = (uint64_t)a + h;
            if (target64 >= window_cell_count) continue;
            uint32_t target = (uint32_t)target64;
            if (cell_record_ids[a] != cell_record_ids[target] ||
                spans[target].assistant_target_mask == 0u) continue;
            if (pair_count >= UINT32_MAX ||
                out_plan->horizon_pair_counts[hi] == UINT32_MAX) return -4;
            ++pair_count;
            ++out_plan->horizon_pair_counts[hi];
        }
    }
    if (!pair_count || pair_count > UINT32_MAX ||
        dj_mul_size(pair_count, sizeof(uint32_t), &bytes) != 0) return -5;
    out_plan->anchors = (uint32_t *)malloc(bytes);
    out_plan->targets = (uint32_t *)malloc(bytes);
    if (!out_plan->anchors || !out_plan->targets) {
        ama10_core_dynamic_jepa_pair_plan_destroy(out_plan);
        return -6;
    }
    for (uint32_t a = 0u; a < anchor_count; ++a) {
        for (uint32_t hi = 0u; hi < horizon_count; ++hi) {
            uint32_t h = horizon_values[hi];
            uint64_t target64 = (uint64_t)a + h;
            uint32_t target;
            if (target64 >= window_cell_count) continue;
            target = (uint32_t)target64;
            if (cell_record_ids[a] != cell_record_ids[target] ||
                spans[target].assistant_target_mask == 0u) continue;
            out_plan->anchors[cursor] = a;
            out_plan->targets[cursor] = target;
            ++cursor;
        }
    }
    if (cursor != pair_count) {
        ama10_core_dynamic_jepa_pair_plan_destroy(out_plan);
        return -7;
    }
    out_plan->pair_count = (uint32_t)pair_count;
    out_plan->horizon_count = horizon_count;
    return 0;
}

void ama10_core_dynamic_jepa_pair_plan_destroy(
    ama10_core_dynamic_jepa_pair_plan_t *plan) {
    if (!plan) return;
    free(plan->anchors);
    free(plan->targets);
    memset(plan, 0, sizeof(*plan));
}

void ama10_core_dynamic_jepa_destroy(ama10_core_dynamic_jepa_t *jepa) {
    ama10_ocl_ctx_t *ctx;
    if (!jepa) return;
    ctx = jepa->ctx;
    if (ctx && ctx->initialized) {
        if (jepa->anchors_device)
            ama10_ocl_free(ctx, &jepa->anchors_device, jepa->indices_bytes);
        if (jepa->targets_device)
            ama10_ocl_free(ctx, &jepa->targets_device, jepa->indices_bytes);
        if (jepa->offsets_device)
            ama10_ocl_free(ctx, &jepa->offsets_device, jepa->offsets_bytes);
        if (jepa->paired_contexts)
            ama10_ocl_free(ctx, &jepa->paired_contexts,
                           jepa->pair_matrix_bytes);
        if (jepa->paired_targets)
            ama10_ocl_free(ctx, &jepa->paired_targets,
                           jepa->pair_matrix_bytes);
        if (jepa->paired_context_gradient)
            ama10_ocl_free(ctx, &jepa->paired_context_gradient,
                           jepa->pair_matrix_bytes);
    }
    if (jepa->gather) (void)ama10_ocl_release_kernel(jepa->gather);
    if (jepa->scatter_add)
        (void)ama10_ocl_release_kernel(jepa->scatter_add);
    if (jepa->program) (void)ama10_ocl_release_program(jepa->program);
    memset(jepa, 0, sizeof(*jepa));
}

int ama10_core_dynamic_jepa_init(
    ama10_core_dynamic_jepa_t *jepa, ama10_ocl_ctx_t *ctx,
    ama10_core_jepa_head_t *head, uint32_t max_cells) {
    size_t elements;
    if (!jepa || !ctx || !ctx->initialized || !head || !head->initialized ||
        head->ctx != ctx || !max_cells || max_cells == UINT32_MAX)
        return -1;
    memset(jepa, 0, sizeof(*jepa));
    jepa->ctx = ctx;
    jepa->head = head;
    jepa->max_cells = max_cells;
    if (dj_mul_size(DJ_MAX_BATCH, DJ_WIDTH, &elements) != 0 ||
        dj_mul_size(elements, sizeof(float), &jepa->pair_matrix_bytes) != 0 ||
        dj_mul_size(DJ_MAX_BATCH, sizeof(uint32_t), &jepa->indices_bytes) != 0 ||
        dj_mul_size((size_t)max_cells + 1u, sizeof(uint32_t),
                    &jepa->offsets_bytes) != 0 ||
        ama10_ocl_build_program(ctx, dynamic_jepa_source, NULL,
                                &jepa->program) != 0 ||
        ama10_ocl_create_kernel(jepa->program, "dj_gather",
                                &jepa->gather) != 0 ||
        ama10_ocl_create_kernel(jepa->program, "dj_scatter_add",
                                &jepa->scatter_add) != 0) goto fail;
    jepa->anchors_device = ama10_ocl_alloc(ctx, jepa->indices_bytes);
    jepa->targets_device = ama10_ocl_alloc(ctx, jepa->indices_bytes);
    jepa->offsets_device = ama10_ocl_alloc(ctx, jepa->offsets_bytes);
    jepa->paired_contexts = ama10_ocl_alloc(ctx, jepa->pair_matrix_bytes);
    jepa->paired_targets = ama10_ocl_alloc(ctx, jepa->pair_matrix_bytes);
    jepa->paired_context_gradient = ama10_ocl_alloc(ctx,
                                                     jepa->pair_matrix_bytes);
    if (!jepa->anchors_device || !jepa->targets_device ||
        !jepa->offsets_device || !jepa->paired_contexts ||
        !jepa->paired_targets || !jepa->paired_context_gradient) goto fail;
    jepa->initialized = 1;
    return 0;
fail:
    ama10_core_dynamic_jepa_destroy(jepa);
    return -2;
}

static int dj_gather_batch(ama10_core_dynamic_jepa_t *jepa,
                           ama10_cl_mem_t online, ama10_cl_mem_t target,
                           uint32_t rows, const uint32_t *anchors,
                           const uint32_t *targets) {
    size_t local, global, values;
    if (dj_mul_size(rows, DJ_WIDTH, &values) != 0 ||
        ama10_ocl_h2d(jepa->ctx, jepa->anchors_device, 0u, anchors,
            (size_t)rows * sizeof(uint32_t)) != 0 ||
        ama10_ocl_h2d(jepa->ctx, jepa->targets_device, 0u, targets,
            (size_t)rows * sizeof(uint32_t)) != 0 ||
        dj_set_mem(jepa->gather, 0u, online) != 0 ||
        dj_set_mem(jepa->gather, 1u, target) != 0 ||
        dj_set_mem(jepa->gather, 2u, jepa->anchors_device) != 0 ||
        dj_set_mem(jepa->gather, 3u, jepa->targets_device) != 0 ||
        dj_set_mem(jepa->gather, 4u, jepa->paired_contexts) != 0 ||
        dj_set_mem(jepa->gather, 5u, jepa->paired_targets) != 0 ||
        dj_set_u32(jepa->gather, 6u, rows) != 0 ||
        dj_round(jepa->ctx, values, &local, &global) != 0 ||
        ama10_ocl_launch_1d(jepa->ctx, jepa->gather, global, local) != 0)
        return -1;
    return 0;
}

int ama10_core_dynamic_jepa_compute(
    ama10_core_dynamic_jepa_t *jepa,
    const ama10_core_dynamic_cell_span_t *spans,
    const uint64_t *cell_record_ids, uint32_t window_cell_count,
    uint32_t anchor_count, uint64_t global_pair_count,
    const uint32_t *horizon_values,
    uint32_t horizon_count, ama10_cl_mem_t online_latents,
    ama10_cl_mem_t ema_target_latents, float variance_floor,
    float prediction_variance_weight, float contrastive_weight,
    float temperature, ama10_core_joint_optimizer_t *optimizer,
    ama10_cl_mem_t d_online_context,
    ama10_core_dynamic_jepa_report_t *out_report) {
    ama10_core_dynamic_jepa_pair_plan_t plan;
    uint32_t *offsets = NULL;
    size_t window_elements, window_bytes, anchor_elements, anchor_bytes;
    uint32_t batch_count, batch_limit, base, remainder, first = 0u;
    int rc = -1;
    if (out_report) memset(out_report, 0, sizeof(*out_report));
    memset(&plan, 0, sizeof(plan));
    if (!jepa || !jepa->initialized || !out_report || !optimizer ||
        !optimizer->initialized || !jepa->head ||
        !online_latents || !ema_target_latents || !d_online_context ||
        window_cell_count < 2u || window_cell_count > jepa->max_cells ||
        !anchor_count || anchor_count > window_cell_count ||
        !global_pair_count ||
        online_latents == ema_target_latents ||
        online_latents == d_online_context ||
        ema_target_latents == d_online_context ||
        !isfinite(variance_floor) || variance_floor < 0.0f ||
        !isfinite(prediction_variance_weight) ||
        prediction_variance_weight < 0.0f ||
        !isfinite(contrastive_weight) || contrastive_weight < 0.0f ||
        !isfinite(temperature) || temperature <= 0.0f ||
        dj_mul_size(window_cell_count, DJ_WIDTH, &window_elements) != 0 ||
        dj_mul_size(window_elements, sizeof(float), &window_bytes) != 0 ||
        dj_mul_size(anchor_count, DJ_WIDTH, &anchor_elements) != 0 ||
        dj_mul_size(anchor_elements, sizeof(float), &anchor_bytes) != 0 ||
        !dj_buffer_has(jepa->ctx, online_latents, anchor_bytes) ||
        !dj_buffer_has(jepa->ctx, ema_target_latents, window_bytes) ||
        !dj_buffer_has(jepa->ctx, d_online_context, anchor_bytes) ||
        ama10_core_dynamic_jepa_pair_plan_build(spans, cell_record_ids,
            window_cell_count, anchor_count, horizon_values, horizon_count,
            &plan) != 0) goto cleanup;
    if ((uint64_t)plan.pair_count > global_pair_count) goto cleanup;
    batch_limit = jepa->head->max_rows < DJ_MAX_BATCH
        ? jepa->head->max_rows : DJ_MAX_BATCH;
    if (batch_limit < 2u) goto cleanup;
    offsets = (uint32_t *)calloc((size_t)anchor_count + 1u, sizeof(uint32_t));
    if (!offsets || ama10_ocl_zero(jepa->ctx, d_online_context, 0u,
                                    anchor_bytes) != 0) goto cleanup;
    batch_count = plan.pair_count / batch_limit +
        (plan.pair_count % batch_limit != 0u ? 1u : 0u);
    if (!batch_count) goto cleanup;
    base = plan.pair_count / batch_count;
    remainder = plan.pair_count % batch_count;
    if (!base) goto cleanup;
    for (uint32_t b = 0u; b < batch_count; ++b) {
        uint32_t pair_rows = base + (b < remainder ? 1u : 0u);
        uint32_t rows = pair_rows == 1u ? 2u : pair_rows;
        uint32_t next = first + pair_rows;
        uint32_t host_anchors[DJ_MAX_BATCH];
        uint32_t host_targets[DJ_MAX_BATCH];
        uint32_t prefix = 0u;
        double objective_weight = (double)pair_rows /
                                  (double)global_pair_count;
        float batch_loss = 0.0f;
        float batch_variance_floor = pair_rows == 1u ? 0.0f : variance_floor;
        float batch_prediction_variance_weight = pair_rows == 1u ? 0.0f :
                                                   prediction_variance_weight;
        float batch_contrastive_weight = pair_rows == 1u ? 0.0f :
                                           contrastive_weight;
        size_t local, global, scatter_elements;
        for (uint32_t p = first; p < next; ++p) {
            host_anchors[p - first] = plan.anchors[p];
            host_targets[p - first] = plan.targets[p];
            ++offsets[plan.anchors[p] + 1u];
        }
        if (pair_rows == 1u) {
            host_anchors[1] = host_anchors[0];
            host_targets[1] = host_targets[0];
            ++offsets[host_anchors[0] + 1u];
        }
        for (uint32_t c = 1u; c <= anchor_count; ++c) {
            uint32_t count = offsets[c];
            if (count > UINT32_MAX - prefix) goto cleanup;
            prefix += count;
            offsets[c] = prefix;
        }
        if (prefix != rows ||
            ama10_ocl_h2d(jepa->ctx, jepa->offsets_device, 0u, offsets,
                ((size_t)anchor_count + 1u) * sizeof(uint32_t)) != 0 ||
            dj_gather_batch(jepa, online_latents, ema_target_latents, rows,
                            host_anchors, host_targets) != 0 ||
            ama10_core_jepa_head_compute_weighted(jepa->head,
                optimizer->weights, jepa->paired_contexts,
                jepa->paired_targets, rows, batch_variance_floor,
                batch_prediction_variance_weight, batch_contrastive_weight,
                temperature,
                (float)objective_weight, optimizer,
                jepa->paired_context_gradient, &batch_loss) != 0 ||
            !isfinite(batch_loss) ||
            dj_set_mem(jepa->scatter_add, 0u,
                       jepa->paired_context_gradient) != 0 ||
            dj_set_mem(jepa->scatter_add, 1u, jepa->offsets_device) != 0 ||
            dj_set_mem(jepa->scatter_add, 2u, d_online_context) != 0 ||
            dj_set_u32(jepa->scatter_add, 3u, anchor_count) != 0 ||
            dj_mul_size(anchor_count, DJ_WIDTH, &scatter_elements) != 0 ||
            dj_round(jepa->ctx, scatter_elements, &local, &global) != 0 ||
            ama10_ocl_launch_1d(jepa->ctx, jepa->scatter_add, global,
                                local) != 0) goto cleanup;
        out_report->loss += batch_loss * (float)objective_weight;
        first = next;
        memset(offsets, 0, ((size_t)anchor_count + 1u) * sizeof(uint32_t));
    }
    if (ama10_ocl_finish(jepa->ctx) != 0 || first != plan.pair_count ||
        !isfinite(out_report->loss)) goto cleanup;
    out_report->cells = anchor_count;
    out_report->pairs = plan.pair_count;
    out_report->batches = batch_count;
    out_report->horizon_count = plan.horizon_count;
    memcpy(out_report->horizon_pair_counts, plan.horizon_pair_counts,
           sizeof(out_report->horizon_pair_counts));
    rc = 0;
cleanup:
    free(offsets);
    ama10_core_dynamic_jepa_pair_plan_destroy(&plan);
    return rc;
}
