#include "ama10_core_multitask_trainer.h"

#include <math.h>
#include <stdio.h>
#include <string.h>

#define CORE_MT_WIDTH AMA10_CORE_WIDTH
#define CORE_MT_QUERY AMA10_CORE_QUERY
#define CORE_MT_JEPA_MAX_ROWS 256u

static const char core_mt_jepa_source[] =
"__kernel void core_mt_jepa_gather(__global const float *online,"
" __global const float *target, __global const uint *context_index,"
" __global const uint *target_index, uint rows, uint width,"
" __global float *contexts, __global float *targets) {"
" size_t i=get_global_id(0); size_t count=(size_t)rows*(size_t)width;"
" if(i<count){uint r=(uint)(i/(size_t)width); uint d=(uint)(i%(size_t)width);"
" contexts[i]=online[(size_t)context_index[r]*(size_t)width+d];"
" targets[i]=target[(size_t)target_index[r]*(size_t)width+d];}}\n"
"__kernel void core_mt_jepa_group_add(__global float *d_outputs,"
" __global const float *d_context, __global const uint *group_ids,"
" __global const uint *unique_contexts, uint rows, uint unique_count,"
" uint width) { size_t i=get_global_id(0);"
" size_t count=(size_t)unique_count*(size_t)width; if(i<count){"
" uint group=(uint)(i/(size_t)width); uint d=(uint)(i%(size_t)width);"
" float sum=0.0f; for(uint r=0u;r<rows;++r)"
" if(group_ids[r]==group) sum+=d_context[(size_t)r*(size_t)width+d];"
" d_outputs[(size_t)unique_contexts[group]*(size_t)width+d]+=sum;}}\n"
"__kernel void core_mt_validate_target(__global const float *target,"
" __global int *status, ulong count) { ulong i=get_global_id(0);"
" if(i<count&&!isfinite(target[i]))"
" atomic_or((volatile __global int*)status,1); }\n";

static int mt_mul_size(size_t a, size_t b, size_t *out) {
    if (!out || (b != 0u && a > SIZE_MAX / b)) return -1;
    *out = a * b;
    return 0;
}

static int mt_allocate(ama10_core_multitask_trainer_t *t,
                       ama10_cl_mem_t *out, size_t bytes) {
    if (!t || !t->ctx || !out || !bytes ||
        bytes > t->ctx->info.max_mem_alloc_bytes) return -1;
    *out = ama10_ocl_alloc(t->ctx, bytes);
    return *out ? 0 : -2;
}

static int mt_buffer_has(ama10_ocl_ctx_t *ctx, ama10_cl_mem_t mem,
                         size_t need) {
    size_t actual = 0u;
    int status = 0;
    return ctx && mem && need &&
        ama10_ocl_mem_size(ctx, mem, &actual, &status) == 0 &&
        status == 0 && actual >= need;
}

static int mt_sequence_alias(const ama10_core_sequence_bptt_t *b,
                             ama10_cl_mem_t mem) {
    if (!b || !mem) return 0;
    if (mem == b->chunk_hidden || mem == b->chunk_activity ||
        mem == b->chunk_fast || mem == b->chunk_slow ||
        mem == b->stage_hidden || mem == b->stage_activity ||
        mem == b->stage_fast || mem == b->stage_slow ||
        mem == b->boundary_activity || mem == b->boundary_fast ||
        mem == b->boundary_slow || mem == b->event_input ||
        mem == b->event_query || mem == b->event_output ||
        mem == b->hidden || mem == b->activity ||
        mem == b->previous_activity || mem == b->fast_input ||
        mem == b->slow_input || mem == b->projection ||
        mem == b->d_projection || mem == b->projection_hidden_gradient ||
        mem == b->direct_activity || mem == b->d_query ||
        mem == b->d_fast || mem == b->d_slow || mem == b->d_activity ||
        mem == b->hidden_gradient[0] || mem == b->hidden_gradient[1] ||
        mem == b->query_gradient_accum[0] ||
        mem == b->query_gradient_accum[1] ||
        mem == b->residual_hidden_gradient ||
        mem == b->model.hidden_scratch[0] ||
        mem == b->model.hidden_scratch[1]) return 1;
    for (uint32_t l = 0u; l < AMA10_CORE_LAYERS; ++l)
        if (mem == b->model.activity[l] || mem == b->model.activity_next[l] ||
            mem == b->model.fast[l] || mem == b->model.fast_next[l] ||
            mem == b->model.slow[l] || mem == b->model.slow_next[l] ||
            mem == b->carry_activity[l] || mem == b->carry_fast[l] ||
            mem == b->carry_slow[l] ||
            b->synaptic_params_by_layer[l].edge_base == mem ||
            b->synaptic_params_by_layer[l].edge_fast_gain == mem ||
            b->synaptic_params_by_layer[l].edge_slow_gain == mem ||
            b->synaptic_params_by_layer[l].edge_query == mem ||
            b->synaptic_params_by_layer[l].time_constants == mem ||
            b->synaptic_params_by_layer[l].threshold == mem) return 1;
    for (uint32_t i = 0u; i < AMA10_CORE_LAYER_TENSORS; ++i)
        if (mem == b->parameter_gradient[i]) return 1;
    return 0;
}

static int mt_model_alias(const ama10_core_model_t *m,
                          ama10_cl_mem_t mem) {
    if (!m || !mem) return 0;
    if (mem == m->hidden_scratch[0] || mem == m->hidden_scratch[1]) return 1;
    for (uint32_t l = 0u; l < AMA10_CORE_LAYERS; ++l)
        if (mem == m->activity[l] || mem == m->activity_next[l] ||
            mem == m->fast[l] || mem == m->fast_next[l] ||
            mem == m->slow[l] || mem == m->slow_next[l]) return 1;
    return 0;
}

static int mt_jepa_alias(const ama10_core_multitask_trainer_t *t,
                         ama10_cl_mem_t mem) {
    if (!t || !mem) return 0;
    return mem == t->outputs || mem == t->d_inputs || mem == t->d_queries ||
        mem == t->target_hidden || mem == t->target_event_input ||
        mem == t->target_event_query || mem == t->target_event_output ||
        mem == t->jepa_context_rows || mem == t->jepa_target_rows ||
        mem == t->jepa_d_context_rows || mem == t->jepa_context_indices ||
        mem == t->jepa_target_indices || mem == t->jepa_context_group_ids ||
        mem == t->jepa_unique_context_indices ||
        mem == t->jepa_head.prediction || mem == t->jepa_head.d_prediction ||
        mem == t->jepa_head.validation_status ||
        mem == t->jepa_head.objective.prediction_terms ||
        mem == t->jepa_head.objective.variance_terms ||
        mem == t->jepa_head.objective.contrastive_terms ||
        mt_model_alias(&t->target_model, mem) ||
        mt_sequence_alias(&t->sequence, mem) ||
        mem == t->optimizer->master || mem == t->optimizer->moment1 ||
        mem == t->optimizer->moment2 || mem == t->optimizer->gradient ||
        mem == t->optimizer->target_master ||
        mem == t->optimizer->weights->bf16_weights ||
        mem == t->optimizer->target_weights->bf16_weights;
}

static void mt_reset_window_metrics(ama10_core_multitask_trainer_t *t) {
    t->completed_microbatches = 0u;
    t->task_slots_used = 0u;
    memset(t->task_metrics, 0, sizeof(t->task_metrics));
    t->weighted_loss_numerator = 0.0;
    t->metric_weight = 0.0;
    t->pending_sequence_length = 0u;
    t->pending_task_slot = 0u;
    t->pending_inputs = NULL;
    t->pending_queries = NULL;
    t->pending_d_outputs = NULL;
    t->target_cache_valid = 0;
    t->target_cache_generation = 0u;
    t->target_cache_length = 0u;
    t->target_cache_inputs = NULL;
    t->target_cache_queries = NULL;
    t->target_cache_weights = NULL;
    t->pending_jepa_used = 0;
    t->poisoned = 0;
}

static void mt_make_report(const ama10_core_multitask_trainer_t *t,
                           ama10_core_multitask_report_t *out) {
    if (!t || !out) return;
    memset(out, 0, sizeof(*out));
    out->optimizer_step_before = t->pending_optimizer_step;
    out->optimizer_step_after = t->optimizer->step;
    out->expected_microbatches = t->expected_microbatches;
    out->completed_microbatches = t->completed_microbatches;
    out->task_slots_used = t->task_slots_used;
    memcpy(out->task, t->task_metrics, sizeof(out->task));
    out->weighted_loss_numerator = t->weighted_loss_numerator;
    out->metric_weight = t->metric_weight;
}

static int mt_finish_target(ama10_core_multitask_trainer_t *t) {
    int rc;
    if (!t || !t->initialized || t->state != AMA10_CORE_MT_TARGET_PENDING ||
        !t->optimizer->target_update_pending) return -1;
    rc = ama10_core_joint_optimizer_update_target_ema(
        t->optimizer, t->pending_target_beta);
    if (rc != 0) return rc;
    t->state = AMA10_CORE_MT_READY;
    t->expected_microbatches = 0u;
    t->pending_sequence_length = 0u;
    t->pending_inputs = NULL;
    t->pending_queries = NULL;
    t->pending_d_outputs = NULL;
    t->target_cache_valid = 0;
    t->target_cache_generation = 0u;
    t->target_cache_length = 0u;
    t->target_cache_inputs = NULL;
    t->target_cache_queries = NULL;
    t->target_cache_weights = NULL;
    t->pending_jepa_used = 0;
    t->pending_target_beta = 0.0f;
    return 0;
}

int ama10_core_multitask_trainer_init(
    ama10_core_multitask_trainer_t *t,
    ama10_ocl_ctx_t *ctx,
    ama10_ocl_kernels_t *gemm,
    ama10_core_joint_optimizer_t *optimizer,
    uint32_t sequence_capacity,
    uint32_t chunk_size) {
    size_t input_elements, query_elements, index_bytes;
    if (!t || !ctx || !ctx->initialized || !gemm || !optimizer ||
        !optimizer->initialized || optimizer->ctx != ctx ||
        !optimizer->weights || !optimizer->target_weights ||
        optimizer->target_update_pending || !sequence_capacity || !chunk_size ||
        chunk_size > sequence_capacity ||
        optimizer->weights->payload_bytes != AMA10_CORE_WEIGHT_BYTES ||
        optimizer->target_weights->payload_bytes != AMA10_CORE_WEIGHT_BYTES ||
        optimizer->weights->bf16_weights ==
            optimizer->target_weights->bf16_weights ||
        memcmp(optimizer->weights->manifest.table_sha256,
               optimizer->target_weights->manifest.table_sha256, 32u) != 0)
        return -1;
    memset(t, 0, sizeof(*t));
    t->ctx = ctx;
    t->gemm = gemm;
    t->optimizer = optimizer;
    t->weights = optimizer->weights;
    t->sequence_capacity = sequence_capacity;
    if (mt_mul_size((size_t)sequence_capacity, (size_t)CORE_MT_WIDTH,
                    &input_elements) != 0 ||
        mt_mul_size(input_elements, sizeof(float),
                    &t->output_capacity_bytes) != 0 ||
        mt_mul_size((size_t)sequence_capacity, (size_t)CORE_MT_QUERY,
                    &query_elements) != 0 ||
        mt_mul_size(query_elements, sizeof(float),
                    &t->query_capacity_bytes) != 0 ||
        mt_mul_size((size_t)CORE_MT_JEPA_MAX_ROWS, (size_t)CORE_MT_WIDTH,
                    &input_elements) != 0 ||
        mt_mul_size(input_elements, sizeof(float), &t->jepa_rows_bytes) != 0 ||
        mt_mul_size((size_t)CORE_MT_JEPA_MAX_ROWS, sizeof(uint32_t),
                    &index_bytes) != 0)
        goto fail;
    t->jepa_index_bytes = index_bytes;
    if (
        ama10_core_sequence_bptt_init(&t->sequence, ctx, gemm,
                                      sequence_capacity, chunk_size) != 0 ||
        ama10_core_model_init(&t->target_model, ctx, gemm, 1u) != 0)
        goto fail;
    t->target_model_ready = 1;
    if (ama10_core_jepa_head_init(&t->jepa_head, ctx, gemm,
                                  CORE_MT_JEPA_MAX_ROWS) != 0)
        goto fail;
    t->jepa_head_ready = 1;
    if (ama10_ocl_build_program(ctx, core_mt_jepa_source, NULL,
                                &t->jepa_program) != 0 ||
        ama10_ocl_create_kernel(t->jepa_program, "core_mt_jepa_gather",
                                &t->jepa_gather) != 0 ||
        ama10_ocl_create_kernel(t->jepa_program, "core_mt_jepa_group_add",
                                &t->jepa_scatter_add) != 0 ||
        ama10_ocl_create_kernel(t->jepa_program, "core_mt_validate_target",
                                &t->jepa_validate_target) != 0)
        goto fail;
    t->jepa_program_ready = 1;
    if (mt_allocate(t, &t->outputs, t->output_capacity_bytes) != 0 ||
        mt_allocate(t, &t->d_inputs, t->output_capacity_bytes) != 0 ||
        mt_allocate(t, &t->d_queries, t->query_capacity_bytes) != 0 ||
        mt_allocate(t, &t->target_hidden, t->output_capacity_bytes) != 0 ||
        mt_allocate(t, &t->target_event_input,
                    (size_t)CORE_MT_WIDTH * sizeof(float)) != 0 ||
        mt_allocate(t, &t->target_event_query,
                    (size_t)CORE_MT_QUERY * sizeof(float)) != 0 ||
        mt_allocate(t, &t->target_event_output,
                    (size_t)CORE_MT_WIDTH * sizeof(float)) != 0 ||
        mt_allocate(t, &t->jepa_context_rows, t->jepa_rows_bytes) != 0 ||
        mt_allocate(t, &t->jepa_target_rows, t->jepa_rows_bytes) != 0 ||
        mt_allocate(t, &t->jepa_d_context_rows, t->jepa_rows_bytes) != 0 ||
        mt_allocate(t, &t->jepa_context_indices, t->jepa_index_bytes) != 0 ||
        mt_allocate(t, &t->jepa_target_indices, t->jepa_index_bytes) != 0 ||
        mt_allocate(t, &t->jepa_context_group_ids, t->jepa_index_bytes) != 0 ||
        mt_allocate(t, &t->jepa_unique_context_indices,
                    t->jepa_index_bytes) != 0)
        goto fail;
    memcpy(t->weights_table_sha256, t->weights->manifest.table_sha256, 32u);
    t->state = AMA10_CORE_MT_READY;
    t->initialized = 1;
    return 0;
fail:
    ama10_core_multitask_trainer_destroy(t);
    return -2;
}

void ama10_core_multitask_trainer_destroy(
    ama10_core_multitask_trainer_t *t) {
    if (!t) return;
    /* Preserve beta and ownership state until the target side is made
       consistent with an already-applied online update. */
    if (t->initialized && t->optimizer &&
        (t->state == AMA10_CORE_MT_TARGET_PENDING ||
         t->optimizer->target_update_pending)) return;
    if (t->initialized && t->optimizer && !t->optimizer->target_update_pending &&
        t->state != AMA10_CORE_MT_FAILED_UNCERTAIN &&
        t->state != AMA10_CORE_MT_READY)
        (void)ama10_core_multitask_trainer_abort(t);
    if (t->ctx && t->ctx->initialized) {
        if (t->outputs) (void)ama10_ocl_free(t->ctx, &t->outputs,
                                              t->output_capacity_bytes);
        if (t->d_inputs) (void)ama10_ocl_free(t->ctx, &t->d_inputs,
                                               t->output_capacity_bytes);
        if (t->d_queries) (void)ama10_ocl_free(t->ctx, &t->d_queries,
                                                t->query_capacity_bytes);
        if (t->target_hidden) (void)ama10_ocl_free(t->ctx, &t->target_hidden,
                                                    t->output_capacity_bytes);
        if (t->target_event_input) (void)ama10_ocl_free(t->ctx,
                &t->target_event_input, (size_t)CORE_MT_WIDTH * sizeof(float));
        if (t->target_event_query) (void)ama10_ocl_free(t->ctx,
                &t->target_event_query, (size_t)CORE_MT_QUERY * sizeof(float));
        if (t->target_event_output) (void)ama10_ocl_free(t->ctx,
                &t->target_event_output, (size_t)CORE_MT_WIDTH * sizeof(float));
        if (t->jepa_context_rows) (void)ama10_ocl_free(t->ctx,
                &t->jepa_context_rows, t->jepa_rows_bytes);
        if (t->jepa_target_rows) (void)ama10_ocl_free(t->ctx,
                &t->jepa_target_rows, t->jepa_rows_bytes);
        if (t->jepa_d_context_rows) (void)ama10_ocl_free(t->ctx,
                &t->jepa_d_context_rows, t->jepa_rows_bytes);
        if (t->jepa_context_indices) (void)ama10_ocl_free(t->ctx,
                &t->jepa_context_indices, t->jepa_index_bytes);
        if (t->jepa_target_indices) (void)ama10_ocl_free(t->ctx,
                &t->jepa_target_indices, t->jepa_index_bytes);
        if (t->jepa_context_group_ids) (void)ama10_ocl_free(t->ctx,
                &t->jepa_context_group_ids, t->jepa_index_bytes);
        if (t->jepa_unique_context_indices) (void)ama10_ocl_free(t->ctx,
                &t->jepa_unique_context_indices, t->jepa_index_bytes);
    }
    if (t->jepa_gather) ama10_ocl_release_kernel(t->jepa_gather);
    if (t->jepa_scatter_add) ama10_ocl_release_kernel(t->jepa_scatter_add);
    if (t->jepa_validate_target)
        ama10_ocl_release_kernel(t->jepa_validate_target);
    if (t->jepa_program) ama10_ocl_release_program(t->jepa_program);
    ama10_core_jepa_head_destroy(&t->jepa_head);
    ama10_core_model_destroy(&t->target_model);
    ama10_core_sequence_bptt_destroy(&t->sequence);
    memset(t, 0, sizeof(*t));
}

int ama10_core_multitask_trainer_begin(
    ama10_core_multitask_trainer_t *t,
    uint32_t expected_microbatches) {
    if (!t || !t->initialized || t->state != AMA10_CORE_MT_READY ||
        !expected_microbatches || t->optimizer->target_update_pending ||
        t->weights != t->optimizer->weights ||
        memcmp(t->weights_table_sha256,
               t->weights->manifest.table_sha256, 32u) != 0 ||
        ama10_core_joint_optimizer_zero_grad(t->optimizer) != 0)
        return -1;
    mt_reset_window_metrics(t);
    t->expected_microbatches = expected_microbatches;
    t->pending_optimizer_step = t->optimizer->step;
    t->state = AMA10_CORE_MT_ACCUMULATING;
    return 0;
}

int ama10_core_multitask_trainer_forward(
    ama10_core_multitask_trainer_t *t,
    uint32_t task_slot,
    uint32_t sequence_length,
    ama10_cl_mem_t inputs,
    ama10_cl_mem_t queries,
    ama10_cl_mem_t *out_hidden) {
    if (out_hidden) *out_hidden = NULL;
    if (!t || !t->initialized || !out_hidden ||
        t->state != AMA10_CORE_MT_ACCUMULATING || t->poisoned ||
        task_slot >= AMA10_CORE_MT_JEPA_METRIC_SLOT ||
        t->completed_microbatches >= t->expected_microbatches ||
        !sequence_length || sequence_length > t->sequence_capacity ||
        !inputs || !queries || t->optimizer->step != t->pending_optimizer_step ||
        t->optimizer->target_update_pending ||
        t->forward_generation == UINT64_MAX ||
        t->weights != t->optimizer->weights ||
        t->optimizer->target_weights->bf16_weights ==
            t->weights->bf16_weights ||
        memcmp(t->weights_table_sha256,
               t->optimizer->target_weights->manifest.table_sha256, 32u) != 0 ||
        memcmp(t->weights_table_sha256,
               t->weights->manifest.table_sha256, 32u) != 0) return -1;
    {
        int forward_rc = ama10_core_sequence_bptt_forward(&t->sequence,
            t->weights, sequence_length, inputs, queries, t->outputs);
        if (forward_rc != 0) {
            fprintf(stderr, "[CORE-MULTITASK-STEP-DETAIL] substage=sequence-forward code=%d sequence=%u capacity=%u\n",
                forward_rc, (unsigned)sequence_length,
                (unsigned)t->sequence_capacity);
            return -2;
        }
    }
    ++t->forward_generation;
    t->target_cache_valid = 0;
    t->target_cache_generation = 0u;
    t->target_cache_length = 0u;
    t->target_cache_inputs = NULL;
    t->target_cache_queries = NULL;
    t->target_cache_weights = NULL;
    t->pending_jepa_used = 0;
    t->pending_d_outputs = NULL;
    t->pending_sequence_length = sequence_length;
    t->pending_task_slot = task_slot;
    t->pending_inputs = inputs;
    t->pending_queries = queries;
    t->state = AMA10_CORE_MT_FORWARD_PENDING;
    *out_hidden = t->outputs;
    return 0;
}

static int mt_target_encode_pending(ama10_core_multitask_trainer_t *t,
                                   ama10_cl_mem_t target_inputs) {
    const size_t input_row_bytes = (size_t)CORE_MT_WIDTH * sizeof(float);
    const size_t query_row_bytes = (size_t)CORE_MT_QUERY * sizeof(float);
    const size_t total_input_bytes =
        (size_t)t->pending_sequence_length * input_row_bytes;
    const size_t total_query_bytes =
        (size_t)t->pending_sequence_length * query_row_bytes;
    uint64_t hidden_count = (uint64_t)t->pending_sequence_length *
                            (uint64_t)CORE_MT_WIDTH;
    size_t validate_local, validate_global;
    int32_t invalid = 0;
    ama10_core_device_weights_t *target_weights;
    if (!t || !t->target_model_ready || !t->pending_sequence_length ||
        t->state != AMA10_CORE_MT_FORWARD_PENDING ||
        t->optimizer->step != t->pending_optimizer_step ||
        t->optimizer->target_update_pending) return -1;
    target_weights = t->optimizer->target_weights;
    if (!target_weights || target_weights == t->weights ||
        target_weights->bf16_weights == t->weights->bf16_weights ||
        target_weights->payload_bytes != AMA10_CORE_WEIGHT_BYTES ||
        memcmp(target_weights->manifest.table_sha256,
               t->weights_table_sha256, 32u) != 0 ||
        !target_inputs ||
        !mt_buffer_has(t->ctx, target_inputs, total_input_bytes) ||
        !mt_buffer_has(t->ctx, t->pending_queries, total_query_bytes))
        return -2;
    if (t->target_cache_valid) {
        return t->target_cache_generation == t->forward_generation &&
               t->target_cache_length == t->pending_sequence_length &&
               t->target_cache_inputs == target_inputs &&
               t->target_cache_queries == t->pending_queries &&
               t->target_cache_weights == target_weights ? 0 : -3;
    }
    if (ama10_core_model_reset(&t->target_model) != 0) return -4;
    for (uint32_t event = 0u; event < t->pending_sequence_length; ++event) {
        size_t input_offset = (size_t)event * input_row_bytes;
        size_t query_offset = (size_t)event * query_row_bytes;
        size_t output_offset = input_offset;
        if (ama10_ocl_copy_d2d(t->ctx, t->target_event_input, 0u,
                target_inputs, input_offset, input_row_bytes) != 0 ||
            ama10_ocl_copy_d2d(t->ctx, t->target_event_query, 0u,
                t->pending_queries, query_offset, query_row_bytes) != 0 ||
            ama10_core_model_forward_event(&t->target_model, target_weights,
                1u, t->target_event_input, t->target_event_query,
                t->target_event_output) != 0 ||
            ama10_ocl_copy_d2d(t->ctx, t->target_hidden, output_offset,
                t->target_event_output, 0u, input_row_bytes) != 0) return -5;
    }
    if (!t->jepa_head.validation_status ||
        ama10_ocl_zero(t->ctx, t->jepa_head.validation_status, 0u,
            t->jepa_head.validation_status_bytes) != 0 ||
        !t->ctx->info.max_wg_size) return -6;
    validate_local = t->ctx->info.max_wg_size < 128u ?
        t->ctx->info.max_wg_size : 128u;
    while (validate_local &&
           (validate_local & (validate_local - 1u)) != 0u)
        validate_local &= validate_local - 1u;
    if (!validate_local || hidden_count > SIZE_MAX - (validate_local - 1u))
        return -6;
    validate_global = ((size_t)hidden_count + validate_local - 1u) /
                      validate_local * validate_local;
    if (ama10_ocl_set_arg(t->jepa_validate_target, 0u,
            sizeof(t->target_hidden), &t->target_hidden) != 0 ||
        ama10_ocl_set_arg(t->jepa_validate_target, 1u,
            sizeof(t->jepa_head.validation_status),
            &t->jepa_head.validation_status) != 0 ||
        ama10_ocl_set_arg(t->jepa_validate_target, 2u,
            sizeof(hidden_count), &hidden_count) != 0 ||
        ama10_ocl_launch_1d(t->ctx, t->jepa_validate_target,
            validate_global, validate_local) != 0 ||
        ama10_ocl_finish_status(t->ctx, NULL) != 0 ||
        ama10_ocl_d2h(t->ctx, &invalid, t->jepa_head.validation_status,
            0u, sizeof(invalid)) != 0 || invalid != 0) return -6;
    t->target_cache_generation = t->forward_generation;
    t->target_cache_length = t->pending_sequence_length;
    t->target_cache_inputs = target_inputs;
    t->target_cache_queries = t->pending_queries;
    t->target_cache_weights = target_weights;
    t->target_cache_valid = 1;
    return 0;
}

int ama10_core_multitask_trainer_jepa_with_target_inputs(
    ama10_core_multitask_trainer_t *t,
    ama10_cl_mem_t d_outputs,
    ama10_cl_mem_t target_inputs,
    const uint32_t *context_indices,
    const uint32_t *target_indices,
    uint32_t rows,
    float variance_floor,
    float prediction_variance_weight,
    float contrastive_weight,
    float temperature,
    float objective_weight,
    float *out_loss) {
    uint32_t group_ids[CORE_MT_JEPA_MAX_ROWS];
    uint32_t unique_contexts[CORE_MT_JEPA_MAX_ROWS];
    uint32_t unique_count = 0u;
    uint32_t width = CORE_MT_WIDTH;
    size_t local, global, count, matrix_bytes;
    uint32_t rows_arg;
    uint32_t unique_arg;
    float loss = 0.0f;
    int rc;

    if (out_loss) *out_loss = 0.0f;
    if (!t || !t->initialized || !out_loss || !d_outputs || !target_inputs ||
        !context_indices || !target_indices || rows < 2u ||
        rows > CORE_MT_JEPA_MAX_ROWS || t->state != AMA10_CORE_MT_FORWARD_PENDING ||
        t->poisoned || t->pending_jepa_used ||
        t->optimizer->step != t->pending_optimizer_step ||
        t->optimizer->target_update_pending || !isfinite(objective_weight) ||
        objective_weight <= 0.0f || !isfinite(variance_floor) ||
        variance_floor < 0.0f || !isfinite(prediction_variance_weight) ||
        prediction_variance_weight < 0.0f || !isfinite(contrastive_weight) ||
        contrastive_weight < 0.0f || !isfinite(temperature) || temperature <= 0.0f)
        return -1;
    if (mt_mul_size((size_t)rows, (size_t)CORE_MT_WIDTH, &count) != 0 ||
        mt_mul_size(count, sizeof(float), &matrix_bytes) != 0 ||
        !mt_buffer_has(t->ctx, d_outputs,
            (size_t)t->pending_sequence_length * CORE_MT_WIDTH * sizeof(float)) ||
        mt_jepa_alias(t, d_outputs) || d_outputs == t->pending_inputs ||
        d_outputs == t->pending_queries || d_outputs == target_inputs ||
        d_outputs == t->weights->bf16_weights ||
        d_outputs == t->optimizer->target_weights->bf16_weights ||
        !t->pending_inputs || !t->pending_queries ||
        !mt_buffer_has(t->ctx, target_inputs,
            (size_t)t->pending_sequence_length * CORE_MT_WIDTH * sizeof(float)) ||
        !mt_buffer_has(t->ctx, t->outputs,
            (size_t)t->pending_sequence_length * CORE_MT_WIDTH * sizeof(float)) ||
        !mt_buffer_has(t->ctx, t->target_hidden,
            (size_t)t->pending_sequence_length * CORE_MT_WIDTH * sizeof(float)) ||
        !mt_buffer_has(t->ctx, t->jepa_context_rows, matrix_bytes) ||
        !mt_buffer_has(t->ctx, t->jepa_target_rows, matrix_bytes) ||
        !mt_buffer_has(t->ctx, t->jepa_d_context_rows, matrix_bytes) ||
        !mt_buffer_has(t->ctx, t->jepa_context_indices,
            (size_t)rows * sizeof(uint32_t)) ||
        !mt_buffer_has(t->ctx, t->jepa_target_indices,
            (size_t)rows * sizeof(uint32_t)) ||
        !mt_buffer_has(t->ctx, t->jepa_context_group_ids,
            (size_t)rows * sizeof(uint32_t)) ||
        !mt_buffer_has(t->ctx, t->jepa_unique_context_indices,
            (size_t)rows * sizeof(uint32_t))) return -2;
    for (uint32_t r = 0u; r < rows; ++r) {
        uint32_t group = 0u;
        if (context_indices[r] >= t->pending_sequence_length ||
            target_indices[r] >= t->pending_sequence_length) return -3;
        while (group < unique_count &&
               unique_contexts[group] != context_indices[r]) ++group;
        if (group == unique_count) unique_contexts[unique_count++] = context_indices[r];
        group_ids[r] = group;
    }
    if (mt_target_encode_pending(t, target_inputs) != 0) {
        t->poisoned = 1;
        return -4;
    }
    if (ama10_ocl_h2d(t->ctx, t->jepa_context_indices, 0u,
            context_indices, (size_t)rows * sizeof(uint32_t)) != 0 ||
        ama10_ocl_h2d(t->ctx, t->jepa_target_indices, 0u,
            target_indices, (size_t)rows * sizeof(uint32_t)) != 0 ||
        ama10_ocl_h2d(t->ctx, t->jepa_context_group_ids, 0u,
            group_ids, (size_t)rows * sizeof(uint32_t)) != 0 ||
        ama10_ocl_h2d(t->ctx, t->jepa_unique_context_indices, 0u,
            unique_contexts, (size_t)unique_count * sizeof(uint32_t)) != 0) {
        t->poisoned = 1;
        return -5;
    }
    rows_arg = rows;
    if (ama10_ocl_set_arg(t->jepa_gather, 0u, sizeof(t->outputs),
            &t->outputs) != 0 ||
        ama10_ocl_set_arg(t->jepa_gather, 1u, sizeof(t->target_hidden),
            &t->target_hidden) != 0 ||
        ama10_ocl_set_arg(t->jepa_gather, 2u,
            sizeof(t->jepa_context_indices), &t->jepa_context_indices) != 0 ||
        ama10_ocl_set_arg(t->jepa_gather, 3u,
            sizeof(t->jepa_target_indices), &t->jepa_target_indices) != 0 ||
        ama10_ocl_set_arg(t->jepa_gather, 4u, sizeof(rows_arg), &rows_arg) != 0 ||
        ama10_ocl_set_arg(t->jepa_gather, 5u, sizeof(width), &width) != 0 ||
        ama10_ocl_set_arg(t->jepa_gather, 6u,
            sizeof(t->jepa_context_rows), &t->jepa_context_rows) != 0 ||
        ama10_ocl_set_arg(t->jepa_gather, 7u,
            sizeof(t->jepa_target_rows), &t->jepa_target_rows) != 0 ||
        !t->ctx->info.max_wg_size) {
        t->poisoned = 1;
        return -6;
    }
    local = t->ctx->info.max_wg_size < 128u ?
        t->ctx->info.max_wg_size : 128u;
    while (local && (local & (local - 1u)) != 0u) local &= local - 1u;
    if (!local || count > SIZE_MAX - (local - 1u)) {
        t->poisoned = 1;
        return -6;
    }
    global = ((count + local - 1u) / local) * local;
    if (ama10_ocl_launch_1d(t->ctx, t->jepa_gather, global, local) != 0) {
        t->poisoned = 1;
        return -6;
    }
    rc = ama10_core_jepa_head_compute_weighted(&t->jepa_head, t->weights,
        t->jepa_context_rows, t->jepa_target_rows, rows, variance_floor,
        prediction_variance_weight, contrastive_weight, temperature,
        objective_weight, t->optimizer, t->jepa_d_context_rows, &loss);
    if (rc != 0) {
        t->poisoned = 1;
        return -7 + rc;
    }
    unique_arg = unique_count;
    if (ama10_ocl_set_arg(t->jepa_scatter_add, 0u, sizeof(d_outputs),
            &d_outputs) != 0 ||
        ama10_ocl_set_arg(t->jepa_scatter_add, 1u,
            sizeof(t->jepa_d_context_rows), &t->jepa_d_context_rows) != 0 ||
        ama10_ocl_set_arg(t->jepa_scatter_add, 2u,
            sizeof(t->jepa_context_group_ids), &t->jepa_context_group_ids) != 0 ||
        ama10_ocl_set_arg(t->jepa_scatter_add, 3u,
            sizeof(t->jepa_unique_context_indices),
            &t->jepa_unique_context_indices) != 0 ||
        ama10_ocl_set_arg(t->jepa_scatter_add, 4u, sizeof(rows_arg),
            &rows_arg) != 0 ||
        ama10_ocl_set_arg(t->jepa_scatter_add, 5u, sizeof(unique_arg),
            &unique_arg) != 0 ||
        ama10_ocl_set_arg(t->jepa_scatter_add, 6u, sizeof(width), &width) != 0) {
        t->poisoned = 1;
        return -11;
    }
    count = (size_t)unique_count * (size_t)width;
    global = ((count + local - 1u) / local) * local;
    if (ama10_ocl_launch_1d(t->ctx, t->jepa_scatter_add, global, local) != 0 ||
        ama10_ocl_finish_status(t->ctx, NULL) != 0 || !isfinite(loss)) {
        t->poisoned = 1;
        return -12;
    }
    t->pending_d_outputs = d_outputs;
    t->pending_jepa_used = 1;
    if (t->task_metrics[AMA10_CORE_MT_JEPA_METRIC_SLOT].microbatches == 0u)
        ++t->task_slots_used;
    t->task_metrics[AMA10_CORE_MT_JEPA_METRIC_SLOT].loss_numerator +=
        (double)loss * (double)rows;
    t->task_metrics[AMA10_CORE_MT_JEPA_METRIC_SLOT].normalization_units +=
        (double)rows;
    ++t->task_metrics[AMA10_CORE_MT_JEPA_METRIC_SLOT].microbatches;
    t->weighted_loss_numerator += (double)loss * (double)rows *
                                  (double)objective_weight;
    t->metric_weight += (double)rows * (double)objective_weight;
    if (!isfinite(t->weighted_loss_numerator) || !isfinite(t->metric_weight)) {
        t->poisoned = 1;
        return -13;
    }
    *out_loss = loss;
    return 0;
}

int ama10_core_multitask_trainer_jepa(
    ama10_core_multitask_trainer_t *t,
    ama10_cl_mem_t d_outputs,
    const uint32_t *context_indices,
    const uint32_t *target_indices,
    uint32_t rows,
    float variance_floor,
    float prediction_variance_weight,
    float contrastive_weight,
    float temperature,
    float objective_weight,
    float *out_loss) {
    if (!t) {
        if (out_loss) *out_loss = 0.0f;
        return -1;
    }
    return ama10_core_multitask_trainer_jepa_with_target_inputs(t, d_outputs,
        t->pending_inputs, context_indices, target_indices, rows,
        variance_floor, prediction_variance_weight, contrastive_weight,
        temperature, objective_weight, out_loss);
}

int ama10_core_multitask_trainer_jepa_scatter_self_test(
    ama10_core_multitask_trainer_t *t,
    float *out_loss,
    double *out_max_scatter_error) {
    const uint32_t rows = 2u;
    const size_t width = (size_t)CORE_MT_WIDTH;
    const size_t count = (size_t)rows * (size_t)CORE_MT_WIDTH;
    const size_t input_bytes = count * sizeof(float);
    const size_t query_bytes = (size_t)rows * CORE_MT_QUERY * sizeof(float);
    float host_inputs[2u * CORE_MT_WIDTH];
    float host_queries[2u * CORE_MT_QUERY];
    float host_d_outputs[2u * CORE_MT_WIDTH];
    float host_actual[2u * CORE_MT_WIDTH];
    float host_expected[2u * CORE_MT_WIDTH];
    float host_d_context[2u * CORE_MT_WIDTH];
    float host_target[2u * CORE_MT_WIDTH];
    float duplicate_loss = 0.0f;
    const uint32_t context_indices[2] = {0u, 0u};
    const uint32_t target_indices[2] = {0u, 1u};
    ama10_cl_mem_t inputs = NULL, queries = NULL, d_outputs = NULL;
    ama10_cl_mem_t hidden = NULL, d_inputs = NULL, d_queries = NULL;
    double max_error = 0.0;
    uint64_t step_before;
    int began = 0, rc = -1;

    if (out_loss) *out_loss = 0.0f;
    if (out_max_scatter_error) *out_max_scatter_error = 0.0;
    if (!t || !t->initialized || !out_loss || !out_max_scatter_error ||
        t->state != AMA10_CORE_MT_READY || t->sequence_capacity < rows ||
        !ama10_core_multitask_trainer_checkpoint_boundary_safe(t)) return -1;
    for (size_t i = 0u; i < count; ++i) {
        host_inputs[i] = 0.0015f * (float)((int)(i % 31u) - 15);
        host_d_outputs[i] = 0.0007f * (float)((int)(i % 19u) - 9);
        host_expected[i] = host_d_outputs[i];
    }
    for (size_t i = 0u; i < (size_t)rows * CORE_MT_QUERY; ++i)
        host_queries[i] = 0.0005f * (float)((int)(i % 11u) - 5);
    inputs = ama10_ocl_alloc(t->ctx, input_bytes);
    queries = ama10_ocl_alloc(t->ctx, query_bytes);
    d_outputs = ama10_ocl_alloc(t->ctx, input_bytes);
    if (!inputs || !queries || !d_outputs ||
        ama10_ocl_h2d(t->ctx, inputs, 0u, host_inputs, input_bytes) != 0 ||
        ama10_ocl_h2d(t->ctx, queries, 0u, host_queries, query_bytes) != 0 ||
        ama10_ocl_h2d(t->ctx, d_outputs, 0u, host_d_outputs, input_bytes) != 0)
        goto cleanup;
    step_before = t->optimizer->step;
    if (ama10_core_multitask_trainer_begin(t, 1u) != 0) goto cleanup;
    began = 1;
    if (ama10_core_multitask_trainer_forward(t, 0u, rows, inputs, queries,
            &hidden) != 0 || !hidden) goto cleanup;
    if (ama10_core_multitask_trainer_jepa(t, d_outputs, context_indices,
            target_indices, rows, 0.01f, 0.1f, 0.1f, 0.5f, 0.5f,
            out_loss) != 0) goto cleanup;
    if (ama10_core_multitask_trainer_jepa(t, d_outputs, context_indices,
            target_indices, rows, 0.01f, 0.1f, 0.1f, 0.5f, 0.5f,
            &duplicate_loss) != -1) goto cleanup;
    if (ama10_ocl_d2h(t->ctx, host_d_context, t->jepa_d_context_rows, 0u,
            input_bytes) != 0 ||
        ama10_ocl_d2h(t->ctx, host_target, t->target_hidden, 0u,
            input_bytes) != 0 ||
        ama10_ocl_d2h(t->ctx, host_actual, d_outputs, 0u, input_bytes) != 0)
        goto cleanup;
    for (size_t i = 0u; i < count; ++i) {
        if (!isfinite(host_d_context[i]) || !isfinite(host_target[i]) ||
            !isfinite(host_actual[i])) goto cleanup;
    }
    for (size_t d = 0u; d < width; ++d)
        host_expected[d] += host_d_context[d] +
                            host_d_context[width + d];
    for (size_t i = 0u; i < count; ++i) {
        double error = fabs((double)host_actual[i] - (double)host_expected[i]);
        if (error > max_error) max_error = error;
    }
    if (max_error > 2.0e-5) goto cleanup;
    if (ama10_core_multitask_trainer_backward(t, d_outputs, 0.0, 1u, 1.0,
            &d_inputs, &d_queries) != 0 || !d_inputs || !d_queries ||
        ama10_core_multitask_trainer_abort(t) != 0) goto cleanup;
    began = 0;
    if (t->optimizer->step != step_before ||
        t->optimizer->target_update_pending ||
        !ama10_core_multitask_trainer_checkpoint_boundary_safe(t)) goto cleanup;
    *out_max_scatter_error = max_error;
    rc = 0;

cleanup:
    if (began && t->initialized &&
        (t->state == AMA10_CORE_MT_ACCUMULATING ||
         t->state == AMA10_CORE_MT_FORWARD_PENDING))
        (void)ama10_core_multitask_trainer_abort(t);
    if (inputs) ama10_ocl_free(t->ctx, &inputs, input_bytes);
    if (queries) ama10_ocl_free(t->ctx, &queries, query_bytes);
    if (d_outputs) ama10_ocl_free(t->ctx, &d_outputs, input_bytes);
    return rc;
}

int ama10_core_multitask_trainer_backward(
    ama10_core_multitask_trainer_t *t,
    ama10_cl_mem_t d_outputs,
    double mean_loss,
    uint64_t normalization_units,
    double objective_weight,
    ama10_cl_mem_t *out_d_inputs,
    ama10_cl_mem_t *out_d_queries) {
    double next_loss, next_weight;
    uint32_t task_slot, sequence_length;
    if (out_d_inputs) *out_d_inputs = NULL;
    if (out_d_queries) *out_d_queries = NULL;
    if (!t || !t->initialized || !out_d_inputs || !out_d_queries ||
        t->state != AMA10_CORE_MT_FORWARD_PENDING || !d_outputs ||
        t->poisoned || (t->pending_jepa_used &&
                        d_outputs != t->pending_d_outputs) ||
        !isfinite(mean_loss) || !normalization_units ||
        !isfinite(objective_weight) || objective_weight <= 0.0 ||
        t->optimizer->step != t->pending_optimizer_step ||
        t->optimizer->target_update_pending) return -1;
    task_slot = t->pending_task_slot;
    sequence_length = t->pending_sequence_length;
    if (ama10_core_sequence_bptt_backward(&t->sequence, t->weights,
            sequence_length, t->pending_inputs, t->pending_queries,
            d_outputs, t->optimizer, t->d_inputs, t->d_queries) != 0) {
        t->poisoned = 1;
        t->state = AMA10_CORE_MT_ACCUMULATING;
        return -3;
    }
    next_loss = t->weighted_loss_numerator +
                mean_loss * (double)normalization_units * objective_weight;
    next_weight = t->metric_weight +
                  (double)normalization_units * objective_weight;
    if (!isfinite(next_loss) || !isfinite(next_weight)) {
        t->poisoned = 1;
        t->state = AMA10_CORE_MT_ACCUMULATING;
        return -4;
    }
    if (t->task_metrics[task_slot].microbatches == 0u)
        ++t->task_slots_used;
    t->task_metrics[task_slot].loss_numerator +=
        mean_loss * (double)normalization_units;
    t->task_metrics[task_slot].normalization_units +=
        (double)normalization_units;
    ++t->task_metrics[task_slot].microbatches;
    t->weighted_loss_numerator = next_loss;
    t->metric_weight = next_weight;
    ++t->completed_microbatches;
    t->pending_sequence_length = 0u;
    t->pending_inputs = NULL;
    t->pending_queries = NULL;
    t->pending_d_outputs = NULL;
    t->target_cache_valid = 0;
    t->target_cache_generation = 0u;
    t->target_cache_length = 0u;
    t->target_cache_inputs = NULL;
    t->target_cache_queries = NULL;
    t->target_cache_weights = NULL;
    t->pending_jepa_used = 0;
    t->state = AMA10_CORE_MT_ACCUMULATING;
    *out_d_inputs = t->d_inputs;
    *out_d_queries = t->d_queries;
    return 0;
}

ama10_core_joint_optimizer_t *ama10_core_multitask_trainer_optimizer(
    ama10_core_multitask_trainer_t *t) {
    if (!t || !t->initialized ||
        (t->state != AMA10_CORE_MT_ACCUMULATING &&
         t->state != AMA10_CORE_MT_FORWARD_PENDING) || t->poisoned ||
        t->optimizer->step != t->pending_optimizer_step ||
        t->optimizer->target_update_pending) return NULL;
    return t->optimizer;
}

int ama10_core_multitask_trainer_commit(
    ama10_core_multitask_trainer_t *t,
    float learning_rate,
    float weight_decay,
    float target_beta,
    ama10_core_multitask_report_t *out_report) {
    int active = 0;
    uint64_t before;
    if (!t || !t->initialized || !out_report ||
        t->state != AMA10_CORE_MT_ACCUMULATING || t->poisoned ||
        t->completed_microbatches != t->expected_microbatches ||
        t->expected_microbatches == 0u || t->optimizer->target_update_pending ||
        t->optimizer->step != t->pending_optimizer_step ||
        !isfinite(learning_rate) || learning_rate <= 0.0f ||
        !isfinite(weight_decay) || weight_decay < 0.0f ||
        !isfinite(target_beta) || target_beta < 0.0f || target_beta > 1.0f)
        return -1;
    for (size_t i = 0u; i < t->optimizer->tensor_count; ++i)
        if ((t->optimizer->active[i / 64u] &
             (UINT64_C(1) << (i % 64u))) != 0u) {
            active = 1;
            break;
        }
    if (!active) return -2;
    before = t->optimizer->step;
    if (ama10_core_joint_optimizer_apply(t->optimizer, learning_rate,
                                         weight_decay) != 0) {
        t->state = AMA10_CORE_MT_FAILED_UNCERTAIN;
        return -3;
    }
    if (t->optimizer->step != before + 1u ||
        !t->optimizer->target_update_pending) {
        t->state = AMA10_CORE_MT_FAILED_UNCERTAIN;
        return -4;
    }
    t->pending_target_beta = target_beta;
    t->state = AMA10_CORE_MT_TARGET_PENDING;
    mt_make_report(t, out_report);
    if (mt_finish_target(t) != 0) return 1;
    return 0;
}

int ama10_core_multitask_trainer_retry_target(
    ama10_core_multitask_trainer_t *t) {
    return mt_finish_target(t);
}

int ama10_core_multitask_trainer_abort(
    ama10_core_multitask_trainer_t *t) {
    if (!t || !t->initialized ||
        (t->state != AMA10_CORE_MT_ACCUMULATING &&
         t->state != AMA10_CORE_MT_FORWARD_PENDING) ||
        t->optimizer->target_update_pending ||
        t->optimizer->step != t->pending_optimizer_step) return -1;
    t->sequence.forward_ready = 0;
    if (ama10_core_joint_optimizer_zero_grad(t->optimizer) != 0) return -2;
    mt_reset_window_metrics(t);
    t->expected_microbatches = 0u;
    t->state = AMA10_CORE_MT_READY;
    return 0;
}

int ama10_core_multitask_trainer_checkpoint_boundary_safe(
    const ama10_core_multitask_trainer_t *t) {
    return t && t->initialized && t->state == AMA10_CORE_MT_READY &&
           !t->optimizer->target_update_pending &&
           t->weights == t->optimizer->weights &&
           memcmp(t->weights_table_sha256,
                  t->weights->manifest.table_sha256, 32u) == 0;
}

int ama10_core_multitask_trainer_window_self_test(
    ama10_core_multitask_trainer_t *t,
    ama10_core_multitask_report_t *out_report) {
    const size_t input_bytes = (size_t)CORE_MT_WIDTH * sizeof(float);
    const size_t query_bytes = (size_t)CORE_MT_QUERY * sizeof(float);
    float host_input[CORE_MT_WIDTH];
    float host_query[CORE_MT_QUERY];
    float host_d_a[CORE_MT_WIDTH];
    float host_d_b[CORE_MT_WIDTH];
    ama10_cl_mem_t inputs = NULL, queries = NULL, d_a = NULL, d_b = NULL;
    ama10_cl_mem_t hidden = NULL, d_inputs = NULL, d_queries = NULL;
    ama10_core_multitask_report_t report;
    uint64_t step_before;
    int rc = -1, began = 0;

    if (out_report) memset(out_report, 0, sizeof(*out_report));
    if (!t || !t->initialized || !out_report ||
        t->state != AMA10_CORE_MT_READY || t->sequence_capacity < 1u ||
        !ama10_core_multitask_trainer_checkpoint_boundary_safe(t)) return -1;
    for (uint32_t i = 0u; i < CORE_MT_WIDTH; ++i) {
        host_input[i] = 0.002f * (float)((int)(i % 17u) - 8);
        host_d_a[i] = 0.005f * (float)((int)(i % 11u) - 5);
        host_d_b[i] = 0.0035f * (float)((int)(i % 13u) - 6);
    }
    for (uint32_t i = 0u; i < CORE_MT_QUERY; ++i)
        host_query[i] = 0.001f * (float)((int)(i % 7u) - 3);
    inputs = ama10_ocl_alloc(t->ctx, input_bytes);
    queries = ama10_ocl_alloc(t->ctx, query_bytes);
    d_a = ama10_ocl_alloc(t->ctx, input_bytes);
    d_b = ama10_ocl_alloc(t->ctx, input_bytes);
    if (!inputs || !queries || !d_a || !d_b ||
        ama10_ocl_h2d(t->ctx, inputs, 0u, host_input, input_bytes) != 0 ||
        ama10_ocl_h2d(t->ctx, queries, 0u, host_query, query_bytes) != 0 ||
        ama10_ocl_h2d(t->ctx, d_a, 0u, host_d_a, input_bytes) != 0 ||
        ama10_ocl_h2d(t->ctx, d_b, 0u, host_d_b, input_bytes) != 0)
        goto cleanup;

    step_before = t->optimizer->step;
    if (ama10_core_multitask_trainer_begin(t, 2u) != 0) goto cleanup;
    began = 1;
    if (ama10_core_multitask_trainer_forward(t, 0u, 1u, inputs, queries,
            &hidden) != 0 || !hidden ||
        ama10_core_multitask_trainer_backward(t, d_a, 0.5, 4u, 0.5,
            &d_inputs, &d_queries) != 0 || !d_inputs || !d_queries ||
        ama10_core_multitask_trainer_commit(t, 1.0e-4f, 0.0f, 0.99f,
                                             &report) != -1 ||
        t->optimizer->step != step_before ||
        t->completed_microbatches != 1u ||
        ama10_core_multitask_trainer_forward(t, 1u, 1u, inputs, queries,
            &hidden) != 0 ||
        ama10_core_multitask_trainer_backward(t, d_b, 1.5, 8u, 0.25,
            &d_inputs, &d_queries) != 0) goto cleanup;
    rc = ama10_core_multitask_trainer_commit(t, 1.0e-4f, 0.0f, 0.99f,
                                              &report);
    if (rc == 1) rc = ama10_core_multitask_trainer_retry_target(t);
    if (rc != 0 || t->state != AMA10_CORE_MT_READY ||
        t->optimizer->step != step_before + 1u ||
        t->optimizer->target_update_pending ||
        report.optimizer_step_before != step_before ||
        report.optimizer_step_after != step_before + 1u ||
        report.expected_microbatches != 2u ||
        report.completed_microbatches != 2u || report.task_slots_used != 2u ||
        report.task[0].microbatches != 1u ||
        report.task[1].microbatches != 1u ||
        fabs(report.weighted_loss_numerator - 4.0) > 1.0e-9 ||
        fabs(report.metric_weight - 4.0) > 1.0e-9 ||
        !ama10_core_multitask_trainer_checkpoint_boundary_safe(t)) {
        rc = -4;
        goto cleanup;
    }
    *out_report = report;
    rc = 0;

cleanup:
    if (began && t->initialized &&
        (t->state == AMA10_CORE_MT_ACCUMULATING ||
         t->state == AMA10_CORE_MT_FORWARD_PENDING))
        (void)ama10_core_multitask_trainer_abort(t);
    if (inputs) (void)ama10_ocl_free(t->ctx, &inputs, input_bytes);
    if (queries) (void)ama10_ocl_free(t->ctx, &queries, query_bytes);
    if (d_a) (void)ama10_ocl_free(t->ctx, &d_a, input_bytes);
    if (d_b) (void)ama10_ocl_free(t->ctx, &d_b, input_bytes);
    return rc;
}
