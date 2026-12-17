#include "ama10_core_event_bptt.h"

#include <limits.h>
#include <string.h>

#define CORE_EB_WIDTH AMA10_CORE_WIDTH
#define CORE_EB_NODES AMA10_CORE_NODES
#define CORE_EB_EDGES AMA10_CORE_EDGES
#define CORE_EB_QUERY AMA10_CORE_QUERY
#define CORE_EB_EVENTS AMA10_CORE_VISION_MAX_VISIBLE_PATCHES

static const char core_event_bptt_source[] =
"#define EB_W 1024u\n#define EB_N 1024u\n#define EB_E 8192u\n#define EB_Q 32u\n#define EB_P 4u\n#define EB_L 16u\n"
"__kernel void eb_gather(__global const float *hidden_tape,__global const float *activity_tape,__global const float *fast_tape,__global const float *slow_tape,__global const float *query_tape,__global float *hidden,__global float *activity,__global float *previous_activity,__global float *fast_input,__global float *slow_input,__global float *query,uint sample,uint event,uint layer){ulong i=get_global_id(0);ulong hbase=(((ulong)sample*EB_P+event)*EB_L+layer)*EB_W;if(i<EB_W){hidden[i]=hidden_tape[hbase+i];activity[i]=activity_tape[hbase+i];if(event)previous_activity[i]=activity_tape[(((ulong)sample*EB_P+event-1u)*EB_L+layer)*EB_N+i];else previous_activity[i]=0.0f;}if(i<EB_E){if(event){ulong ebase=(((ulong)sample*EB_P+event-1u)*EB_L+layer)*EB_E;fast_input[i]=fast_tape[ebase+i];slow_input[i]=slow_tape[ebase+i];}else{fast_input[i]=0.0f;slow_input[i]=0.0f;}}if(i<EB_Q)query[i]=query_tape[((ulong)sample*EB_P+event)*EB_Q+i];}\n"
"__kernel void eb_add(__global const float *a,__global const float *b,__global float *out,uint count){uint i=(uint)get_global_id(0);if(i<count)out[i]=a[i]+b[i];}\n";

static int eb_local(ama10_ocl_ctx_t *ctx, size_t *local) {
    if (!ctx || !local || !ctx->info.max_wg_size) return -1;
    *local = ctx->info.max_wg_size < 64u ? ctx->info.max_wg_size : 64u;
    while (*local && ((*local & (*local - 1u)) != 0u))
        *local &= *local - 1u;
    return *local ? 0 : -1;
}

static int eb_has(ama10_ocl_ctx_t *ctx, ama10_cl_mem_t mem, size_t bytes) {
    size_t actual = 0u;
    int status = 0;
    return mem && ama10_ocl_mem_size(ctx, mem, &actual, &status) == 0 &&
           status == 0 && actual >= bytes;
}

static int eb_mul_size(size_t a, size_t c, size_t *out) {
    if (!out || (c && a > SIZE_MAX / c)) return -1;
    *out = a * c;
    return 0;
}

static int eb_alloc(ama10_core_event_bptt_t *b, ama10_cl_mem_t *mem,
                    size_t bytes) {
    if (!b || !mem || !bytes || bytes > b->ctx->info.max_mem_alloc_bytes)
        return -1;
    *mem = ama10_ocl_alloc(b->ctx, bytes);
    return *mem ? 0 : -2;
}

static void eb_free(ama10_core_event_bptt_t *b, ama10_cl_mem_t *mem,
                    size_t bytes) {
    if (b && b->ctx && b->ctx->initialized && mem && *mem)
        (void)ama10_ocl_free(b->ctx, mem, bytes);
}

int ama10_core_event_bptt_init(ama10_core_event_bptt_t *b,
                               ama10_ocl_ctx_t *ctx,
                               ama10_ocl_kernels_t *gemm) {
    size_t local;
    if (!b || !ctx || !ctx->initialized || !gemm) return -1;
    memset(b, 0, sizeof(*b));
    b->ctx = ctx;
    b->gemm = gemm;
    b->width_bytes = (size_t)CORE_EB_WIDTH * sizeof(float);
    b->node_bytes = (size_t)CORE_EB_NODES * sizeof(float);
    b->edge_bytes = (size_t)CORE_EB_EDGES * sizeof(float);
    b->query_bytes = (size_t)CORE_EB_QUERY * sizeof(float);
    if (ama10_core_residual_vjp_init(&b->residual_vjp, ctx, gemm, 1u) != 0)
        goto fail;
    b->residual_ready = 1;
    if (ama10_core_input_projection_vjp_init(&b->input_vjp, ctx, gemm, 1u) != 0)
        goto fail;
    b->input_ready = 1;
    if (ama10_core_synaptic_vjp_init(&b->synaptic_vjp, ctx, 1u) != 0)
        goto fail;
    b->synaptic_ready = 1;
    if (ama10_ocl_build_program(ctx, core_event_bptt_source, NULL,
                                &b->program) != 0 ||
        ama10_ocl_create_kernel(b->program, "eb_gather", &b->gather) != 0 ||
        ama10_ocl_create_kernel(b->program, "eb_add", &b->add) != 0 ||
        eb_local(ctx, &local) != 0) goto fail;
    if (eb_alloc(b, &b->hidden, b->width_bytes) != 0 ||
        eb_alloc(b, &b->activity, b->node_bytes) != 0 ||
        eb_alloc(b, &b->query, b->query_bytes) != 0 ||
        eb_alloc(b, &b->previous_activity, b->node_bytes) != 0 ||
        eb_alloc(b, &b->fast_input, b->edge_bytes) != 0 ||
        eb_alloc(b, &b->slow_input, b->edge_bytes) != 0 ||
        eb_alloc(b, &b->projection, b->node_bytes) != 0 ||
        eb_alloc(b, &b->d_projection, b->node_bytes) != 0 ||
        eb_alloc(b, &b->direct_activity, b->node_bytes) != 0 ||
        eb_alloc(b, &b->d_query, b->query_bytes) != 0 ||
        eb_alloc(b, &b->d_previous_activity, b->node_bytes) != 0 ||
        eb_alloc(b, &b->d_fast, b->edge_bytes) != 0 ||
        eb_alloc(b, &b->d_slow, b->edge_bytes) != 0 ||
        eb_alloc(b, &b->d_activity, b->node_bytes) != 0 ||
        eb_alloc(b, &b->residual_hidden_gradient, b->width_bytes) != 0 ||
        eb_alloc(b, &b->hidden_gradient[0], b->width_bytes) != 0 ||
        eb_alloc(b, &b->hidden_gradient[1], b->width_bytes) != 0)
        goto fail;
    for (uint32_t l = 0u; l < AMA10_CORE_LAYERS; ++l)
        if (eb_alloc(b, &b->carry_activity[l], b->node_bytes) != 0 ||
            eb_alloc(b, &b->carry_fast[l], b->edge_bytes) != 0 ||
            eb_alloc(b, &b->carry_slow[l], b->edge_bytes) != 0)
            goto fail;
    if (eb_alloc(b, &b->synaptic_params.edge_base, b->edge_bytes) != 0 ||
        eb_alloc(b, &b->synaptic_params.edge_fast_gain, b->edge_bytes) != 0 ||
        eb_alloc(b, &b->synaptic_params.edge_slow_gain, b->edge_bytes) != 0 ||
        eb_alloc(b, &b->synaptic_params.edge_query,
                 (size_t)CORE_EB_EDGES * CORE_EB_QUERY * sizeof(float)) != 0 ||
        eb_alloc(b, &b->synaptic_params.time_constants,
                 (size_t)2u * CORE_EB_NODES * sizeof(float)) != 0 ||
        eb_alloc(b, &b->synaptic_params.threshold, b->node_bytes) != 0)
        goto fail;
    b->synaptic_inputs.z = b->projection;
    b->synaptic_inputs.query = b->query;
    b->synaptic_inputs.previous_activity = b->previous_activity;
    b->synaptic_inputs.fast = b->fast_input;
    b->synaptic_inputs.slow = b->slow_input;
    b->synaptic_inputs.d_activity = b->direct_activity;
    b->synaptic_inputs.d_next_fast = b->carry_fast[0];
    b->synaptic_inputs.d_next_slow = b->carry_slow[0];
    b->synaptic_outputs.d_z = b->d_projection;
    b->synaptic_outputs.d_query = b->d_query;
    b->synaptic_outputs.d_previous_activity = b->d_previous_activity;
    b->synaptic_outputs.d_fast = b->d_fast;
    b->synaptic_outputs.d_slow = b->d_slow;
    b->synaptic_outputs.d_activity = b->d_activity;
    b->initialized = 1;
    return 0;

fail:
    ama10_core_event_bptt_destroy(b);
    return -2;
}

void ama10_core_event_bptt_destroy(ama10_core_event_bptt_t *b) {
    if (!b) return;
    if (b->ctx && b->ctx->initialized) {
        if (b->synaptic_ready) ama10_core_synaptic_vjp_destroy(&b->synaptic_vjp);
        if (b->input_ready) ama10_core_input_projection_vjp_destroy(&b->input_vjp);
        if (b->residual_ready) ama10_core_residual_vjp_destroy(&b->residual_vjp);
        if (b->gather) ama10_ocl_release_kernel(b->gather);
        if (b->add) ama10_ocl_release_kernel(b->add);
        if (b->program) ama10_ocl_release_program(b->program);
        eb_free(b, &b->hidden, b->width_bytes);
        eb_free(b, &b->activity, b->node_bytes);
        eb_free(b, &b->query, b->query_bytes);
        eb_free(b, &b->previous_activity, b->node_bytes);
        eb_free(b, &b->fast_input, b->edge_bytes);
        eb_free(b, &b->slow_input, b->edge_bytes);
        eb_free(b, &b->projection, b->node_bytes);
        eb_free(b, &b->d_projection, b->node_bytes);
        eb_free(b, &b->direct_activity, b->node_bytes);
        eb_free(b, &b->d_query, b->query_bytes);
        eb_free(b, &b->d_previous_activity, b->node_bytes);
        eb_free(b, &b->d_fast, b->edge_bytes);
        eb_free(b, &b->d_slow, b->edge_bytes);
        eb_free(b, &b->d_activity, b->node_bytes);
        eb_free(b, &b->residual_hidden_gradient, b->width_bytes);
        eb_free(b, &b->hidden_gradient[0], b->width_bytes);
        eb_free(b, &b->hidden_gradient[1], b->width_bytes);
        for (uint32_t l = 0u; l < AMA10_CORE_LAYERS; ++l) {
            eb_free(b, &b->carry_activity[l], b->node_bytes);
            eb_free(b, &b->carry_fast[l], b->edge_bytes);
            eb_free(b, &b->carry_slow[l], b->edge_bytes);
        }
        eb_free(b, &b->synaptic_params.edge_base, b->edge_bytes);
        eb_free(b, &b->synaptic_params.edge_fast_gain, b->edge_bytes);
        eb_free(b, &b->synaptic_params.edge_slow_gain, b->edge_bytes);
        eb_free(b, &b->synaptic_params.edge_query,
            (size_t)CORE_EB_EDGES * CORE_EB_QUERY * sizeof(float));
        eb_free(b, &b->synaptic_params.time_constants,
            (size_t)2u * CORE_EB_NODES * sizeof(float));
        eb_free(b, &b->synaptic_params.threshold, b->node_bytes);
    }
    memset(b, 0, sizeof(*b));
}

static int eb_set_mem_arg(ama10_cl_kernel_t kernel, uint32_t index,
                          ama10_cl_mem_t mem) {
    return ama10_ocl_set_arg(kernel, index, sizeof(mem), &mem);
}

int ama10_core_event_bptt_run(
    ama10_core_event_bptt_t *b,
    const ama10_core_device_weights_t *weights,
    const ama10_core_vision_event_tape_t *tape,
    uint32_t batch,
    ama10_cl_mem_t d_context,
    ama10_core_branch_optimizer_t *optimizer) {
    ama10_core_residual_vjp_grads_t *residual_grads;
    ama10_core_input_projection_vjp_grads_t *projection_grads;
    ama10_core_branch_optimizer_synaptic_grads_t *synaptic_grads;
    size_t local, hidden_tape_bytes, activity_tape_bytes, trace_tape_bytes;
    size_t query_tape_bytes, batch_context_bytes;
    size_t event_slots, layer_slots;
    uint32_t output_slot = 0u;
    if (!b || !b->initialized || !b->ctx || !b->ctx->initialized ||
        !b->gemm || !weights || !tape || !optimizer ||
        optimizer->ctx != b->ctx || optimizer->weights == NULL ||
        optimizer->weights->bf16_weights != weights->bf16_weights ||
        !weights->bf16_weights || !batch || batch > tape->batch_capacity ||
        !tape->event_counts || !d_context ||
        batch > optimizer->batch_capacity ||
        batch > 64u ||
        eb_local(b->ctx, &local) != 0) return -1;
    if (eb_mul_size(batch, CORE_EB_EVENTS, &event_slots) != 0 ||
        eb_mul_size(event_slots, AMA10_CORE_LAYERS, &layer_slots) != 0 ||
        eb_mul_size(layer_slots, b->width_bytes, &hidden_tape_bytes) != 0 ||
        eb_mul_size(layer_slots, b->node_bytes, &activity_tape_bytes) != 0 ||
        eb_mul_size(layer_slots, b->edge_bytes, &trace_tape_bytes) != 0 ||
        eb_mul_size(event_slots, b->query_bytes, &query_tape_bytes) != 0 ||
        eb_mul_size(batch, b->width_bytes, &batch_context_bytes) != 0)
        return -1;
    if (!eb_has(b->ctx, tape->hidden_inputs, hidden_tape_bytes) ||
        !eb_has(b->ctx, tape->activities, activity_tape_bytes) ||
        !eb_has(b->ctx, tape->fast_traces, trace_tape_bytes) ||
        !eb_has(b->ctx, tape->slow_traces, trace_tape_bytes) ||
        !eb_has(b->ctx, tape->queries, query_tape_bytes) ||
        !eb_has(b->ctx, d_context, batch_context_bytes) ||
        (size_t)optimizer->batch_capacity < 1u ||
        ama10_core_manifest_validate(&weights->manifest) != 0 ||
        !optimizer->initialized || !optimizer->weights->manifest.tensor_count)
        return -2;
    residual_grads = ama10_core_branch_optimizer_gradients(optimizer);
    projection_grads = ama10_core_branch_optimizer_input_projection_gradients(
        optimizer);
    synaptic_grads = ama10_core_branch_optimizer_synaptic_gradients(optimizer);
    if (!residual_grads || !projection_grads || !synaptic_grads) return -3;
    b->synaptic_outputs.d_edge_base = synaptic_grads->edge_base;
    b->synaptic_outputs.d_edge_fast_gain = synaptic_grads->edge_fast_gain;
    b->synaptic_outputs.d_edge_slow_gain = synaptic_grads->edge_slow_gain;
    b->synaptic_outputs.d_edge_query = synaptic_grads->edge_query;
    b->synaptic_outputs.d_time_constants = synaptic_grads->time_constants;
    b->synaptic_outputs.d_threshold = synaptic_grads->threshold;

    for (uint32_t sample = 0u; sample < batch; ++sample) {
        uint32_t event_count = tape->event_counts[sample];
        if (!event_count || event_count > CORE_EB_EVENTS) return -4;
        for (uint32_t l = 0u; l < AMA10_CORE_LAYERS; ++l)
            if (ama10_ocl_zero(b->ctx, b->carry_activity[l], 0u,
                               b->node_bytes) != 0 ||
                ama10_ocl_zero(b->ctx, b->carry_fast[l], 0u,
                               b->edge_bytes) != 0 ||
                ama10_ocl_zero(b->ctx, b->carry_slow[l], 0u,
                               b->edge_bytes) != 0) return -5;
        for (uint32_t ev_reverse = 0u; ev_reverse < event_count; ++ev_reverse) {
            uint32_t event = event_count - 1u - ev_reverse;
            uint32_t upstream_slot;
            if (event == event_count - 1u) {
                if (ama10_ocl_copy_d2d(b->ctx, b->hidden_gradient[0], 0u,
                        d_context, (size_t)sample * b->width_bytes,
                        b->width_bytes) != 0) return -6;
                output_slot = 0u;
            } else {
                if (ama10_ocl_zero(b->ctx, b->hidden_gradient[0], 0u,
                                   b->width_bytes) != 0) return -6;
                output_slot = 0u;
            }
            upstream_slot = output_slot;
            for (uint32_t layer_reverse = 0u;
                 layer_reverse < AMA10_CORE_LAYERS; ++layer_reverse) {
                uint32_t layer = AMA10_CORE_LAYERS - 1u - layer_reverse;
                ama10_cl_mem_t next_hidden = b->hidden_gradient[1u-output_slot];
                ama10_core_input_projection_vjp_grads_t *pg = projection_grads;
                size_t gather_global = CORE_EB_EDGES;
                if (eb_set_mem_arg(b->gather, 0u, tape->hidden_inputs) != 0 ||
                    eb_set_mem_arg(b->gather, 1u, tape->activities) != 0 ||
                    eb_set_mem_arg(b->gather, 2u, tape->fast_traces) != 0 ||
                    eb_set_mem_arg(b->gather, 3u, tape->slow_traces) != 0 ||
                    eb_set_mem_arg(b->gather, 4u, tape->queries) != 0 ||
                    eb_set_mem_arg(b->gather, 5u, b->hidden) != 0 ||
                    eb_set_mem_arg(b->gather, 6u, b->activity) != 0 ||
                    eb_set_mem_arg(b->gather, 7u, b->previous_activity) != 0 ||
                    eb_set_mem_arg(b->gather, 8u, b->fast_input) != 0 ||
                    eb_set_mem_arg(b->gather, 9u, b->slow_input) != 0 ||
                    eb_set_mem_arg(b->gather, 10u, b->query) != 0 ||
                    ama10_ocl_set_arg(b->gather, 11u, sizeof(sample), &sample) != 0 ||
                    ama10_ocl_set_arg(b->gather, 12u, sizeof(event), &event) != 0 ||
                    ama10_ocl_set_arg(b->gather, 13u, sizeof(layer), &layer) != 0 ||
                    ama10_ocl_launch_1d(b->ctx, b->gather, gather_global, local) != 0)
                    return -7;
                if (ama10_core_residual_vjp_compute(&b->residual_vjp,
                        weights, layer, 1u, b->hidden, b->activity,
                        b->hidden_gradient[upstream_slot], residual_grads) != 0 ||
                    ama10_ocl_set_arg(b->add, 0u,
                        sizeof(residual_grads->activity),
                        &residual_grads->activity) != 0 ||
                    ama10_ocl_set_arg(b->add, 1u,
                        sizeof(b->carry_activity[layer]),
                        &b->carry_activity[layer]) != 0 ||
                    ama10_ocl_set_arg(b->add, 2u, sizeof(b->direct_activity),
                        &b->direct_activity) != 0 ||
                    ama10_ocl_set_arg(b->add, 3u, sizeof(uint32_t),
                        &(uint32_t){CORE_EB_NODES}) != 0 ||
                    ama10_ocl_launch_1d(b->ctx, b->add,
                        CORE_EB_NODES, local) != 0 ||
                    ama10_core_input_projection_vjp_forward(&b->input_vjp,
                        weights, layer, 1u, b->hidden, b->projection) != 0 ||
                    ama10_core_synaptic_vjp_load_params(&b->synaptic_vjp,
                        weights, layer, &b->synaptic_params) != 0)
                    return -8;
                b->synaptic_inputs.d_next_fast = b->carry_fast[layer];
                b->synaptic_inputs.d_next_slow = b->carry_slow[layer];
                if (ama10_core_synaptic_vjp_compute(&b->synaptic_vjp, 1u,
                        &b->synaptic_params, &b->synaptic_inputs,
                        &b->synaptic_outputs) != 0 ||
                    ama10_core_input_projection_vjp_compute(&b->input_vjp,
                        weights, layer, 1u, b->hidden, b->d_projection,
                        pg) != 0 ||
                    ama10_ocl_set_arg(b->add, 0u,
                        sizeof(residual_grads->hidden_in),
                        &residual_grads->hidden_in) != 0 ||
                    ama10_ocl_set_arg(b->add, 1u, sizeof(pg->hidden),
                        &pg->hidden) != 0 ||
                    ama10_ocl_set_arg(b->add, 2u, sizeof(next_hidden),
                        &next_hidden) != 0 ||
                    ama10_ocl_set_arg(b->add, 3u, sizeof(uint32_t),
                        &(uint32_t){CORE_EB_WIDTH}) != 0 ||
                    ama10_ocl_launch_1d(b->ctx, b->add,
                        CORE_EB_WIDTH, local) != 0 ||
                    ama10_ocl_copy_d2d(b->ctx, b->carry_activity[layer], 0u,
                        b->d_previous_activity, 0u, b->node_bytes) != 0 ||
                    ama10_ocl_copy_d2d(b->ctx, b->carry_fast[layer], 0u,
                        b->d_fast, 0u, b->edge_bytes) != 0 ||
                    ama10_ocl_copy_d2d(b->ctx, b->carry_slow[layer], 0u,
                        b->d_slow, 0u, b->edge_bytes) != 0)
                    return -9;
                if ((event == event_count - 1u &&
                     ama10_core_branch_optimizer_store_layer_gradient(
                         optimizer, layer) != 0) ||
                    ama10_core_branch_optimizer_store_input_projection_layer_gradient(
                        optimizer, layer) != 0 ||
                    ama10_core_branch_optimizer_store_synaptic_layer_gradient(
                        optimizer, layer) != 0) return -10;
                output_slot = 1u - output_slot;
                upstream_slot = output_slot;
            }
        }
    }
    return 0;
}
