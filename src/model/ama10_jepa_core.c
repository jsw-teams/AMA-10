#include "ama10_jepa_core.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static size_t jepa_state_edges(const ama10_jepa_core_t *core) {
    return (size_t)core->layer_count * (size_t)core->batch_capacity * AMA10_SYN_EDGES;
}

static size_t jepa_state_nodes(const ama10_jepa_core_t *core) {
    return (size_t)core->layer_count * (size_t)core->batch_capacity * AMA10_SYN_NODES;
}

static size_t jepa_layer_edges(const ama10_jepa_core_t *core) {
    return (size_t)core->layer_count * AMA10_SYN_EDGES;
}

static size_t jepa_layer_nodes(const ama10_jepa_core_t *core) {
    return (size_t)core->layer_count * AMA10_SYN_NODES;
}

static size_t jepa_layer_activity_elems(const ama10_jepa_core_t *core) {
    return (size_t)core->layer_count * (size_t)core->batch_capacity *
           (size_t)core->token_capacity * AMA10_SYN_NODES;
}

static size_t jepa_bptt_checkpoint_capacity(const ama10_jepa_core_t *core) {
    return ((size_t)core->token_capacity + AMA10_JEPA_BPTT_CHECKPOINT_TOKENS - 1u) /
           AMA10_JEPA_BPTT_CHECKPOINT_TOKENS;
}

static int jepa_build_outgoing_csr(const ama10_synaptic_graph_t *graph,
                                   int32_t **out_offsets, int32_t **out_edges) {
    int32_t *offsets = NULL, *edges = NULL, *next = NULL;
    if (!graph || !out_offsets || !out_edges) return -1;
    *out_offsets = NULL;
    *out_edges = NULL;
    offsets = (int32_t *)calloc((size_t)graph->node_count + 1u, sizeof(*offsets));
    edges = (int32_t *)malloc((size_t)graph->edge_count * sizeof(*edges));
    next = (int32_t *)malloc((size_t)graph->node_count * sizeof(*next));
    if (!offsets || !edges || !next) goto fail;
    for (int e = 0; e < graph->edge_count; ++e) {
        int32_t s = graph->source[e];
        if (s < 0 || s >= graph->node_count) goto fail;
        offsets[s + 1]++;
    }
    for (int n = 0; n < graph->node_count; ++n) offsets[n + 1] += offsets[n];
    memcpy(next, offsets, (size_t)graph->node_count * sizeof(*next));
    for (int e = 0; e < graph->edge_count; ++e) {
        int32_t s = graph->source[e];
        edges[next[s]++] = e;
    }
    free(next);
    *out_offsets = offsets;
    *out_edges = edges;
    return 0;
fail:
    free(offsets); free(edges); free(next);
    return -2;
}

int ama10_jepa_core_init(ama10_jepa_core_t *core, ama10_ocl_ctx_t *ctx,
                         const ama10_synaptic_graph_t *graph,
                         int batch_capacity, int token_capacity, int hidden_size,
                         int layer_count) {
    if (!core || !ctx || !ctx->initialized || !graph ||
        graph->node_count != AMA10_SYN_NODES || graph->edge_count != AMA10_SYN_EDGES ||
        !graph->source || !graph->target || !graph->incoming_offsets || !graph->incoming_edges ||
        batch_capacity <= 0 || token_capacity <= 0 || hidden_size <= 0 || layer_count <= 0) return -1;
    memset(core, 0, sizeof(*core));
    core->batch_capacity = batch_capacity;
    core->token_capacity = token_capacity;
    core->hidden_size = hidden_size;
    core->layer_count = layer_count;

    size_t bt = (size_t)batch_capacity * (size_t)token_capacity;
    size_t checkpoint_cap = ((size_t)token_capacity + AMA10_JEPA_BPTT_CHECKPOINT_TOKENS - 1u) /
                            AMA10_JEPA_BPTT_CHECKPOINT_TOKENS;
    if (bt > SIZE_MAX / AMA10_SYN_NODES / sizeof(float) ||
        (size_t)layer_count > SIZE_MAX / (size_t)batch_capacity / AMA10_SYN_EDGES / sizeof(float) ||
        (size_t)layer_count > SIZE_MAX / (size_t)batch_capacity / AMA10_SYN_NODES / sizeof(float) ||
        (size_t)layer_count > SIZE_MAX / bt / AMA10_SYN_NODES / sizeof(float) ||
        (size_t)layer_count > SIZE_MAX / AMA10_SYN_EDGES / sizeof(float) ||
        (size_t)layer_count > SIZE_MAX / AMA10_SYN_NODES / sizeof(float) ||
        checkpoint_cap > SIZE_MAX / (size_t)batch_capacity / AMA10_SYN_EDGES / sizeof(float) ||
        (size_t)batch_capacity > SIZE_MAX / AMA10_JEPA_BPTT_CHECKPOINT_TOKENS /
                                 AMA10_SYN_EDGES / sizeof(float)) return -2;
    size_t edges = (size_t)AMA10_SYN_EDGES, nodes = (size_t)AMA10_SYN_NODES;
    size_t cells = (size_t)AMA10_SYN_NEURONS;
    int32_t *host_out_offsets = NULL, *host_out_edges = NULL;
    core->source = ama10_ocl_alloc(ctx, edges * sizeof(int32_t));
    core->target = ama10_ocl_alloc(ctx, edges * sizeof(int32_t));
    core->incoming_offsets = ama10_ocl_alloc(ctx, (nodes + 1) * sizeof(int32_t));
    core->incoming_edges = ama10_ocl_alloc(ctx, edges * sizeof(int32_t));
    core->outgoing_offsets = ama10_ocl_alloc(ctx, (nodes + 1) * sizeof(int32_t));
    core->outgoing_edges = ama10_ocl_alloc(ctx, edges * sizeof(int32_t));
    core->projection = ama10_ocl_alloc(ctx, bt * cells * sizeof(float));
    core->activity = ama10_ocl_alloc(ctx, bt * nodes * sizeof(float));
    core->state_fast = ama10_ocl_alloc(ctx, jepa_state_edges(core) * sizeof(float));
    core->state_slow = ama10_ocl_alloc(ctx, jepa_state_edges(core) * sizeof(float));
    core->previous_activity = ama10_ocl_alloc(ctx, jepa_state_nodes(core) * sizeof(float));
    core->state_start_fast = ama10_ocl_alloc(ctx, jepa_state_edges(core) * sizeof(float));
    core->state_start_slow = ama10_ocl_alloc(ctx, jepa_state_edges(core) * sizeof(float));
    core->previous_start_activity = ama10_ocl_alloc(ctx, jepa_state_nodes(core) * sizeof(float));
    core->bptt_checkpoint_fast = ama10_ocl_alloc(ctx, (size_t)batch_capacity * checkpoint_cap * edges * sizeof(float));
    core->bptt_checkpoint_slow = ama10_ocl_alloc(ctx, (size_t)batch_capacity * checkpoint_cap * edges * sizeof(float));
    core->bptt_chunk_fast = ama10_ocl_alloc(ctx, (size_t)batch_capacity * AMA10_JEPA_BPTT_CHECKPOINT_TOKENS * edges * sizeof(float));
    core->bptt_chunk_slow = ama10_ocl_alloc(ctx, (size_t)batch_capacity * AMA10_JEPA_BPTT_CHECKPOINT_TOKENS * edges * sizeof(float));
    core->bptt_cotangent_fast = ama10_ocl_alloc(ctx, (size_t)batch_capacity * edges * sizeof(float));
    core->bptt_cotangent_slow = ama10_ocl_alloc(ctx, (size_t)batch_capacity * edges * sizeof(float));
    core->bptt_terminal_previous_activity = ama10_ocl_alloc(ctx, (size_t)batch_capacity * nodes * sizeof(float));
    core->initial_gradient_fast = ama10_ocl_alloc(ctx, jepa_state_edges(core) * sizeof(float));
    core->initial_gradient_slow = ama10_ocl_alloc(ctx, jepa_state_edges(core) * sizeof(float));
    core->initial_gradient_previous_activity = ama10_ocl_alloc(ctx, jepa_state_nodes(core) * sizeof(float));
    core->d_activity = ama10_ocl_alloc(ctx, bt * nodes * sizeof(float));
    core->gate_fast_grad_batch = ama10_ocl_alloc(ctx, (size_t)batch_capacity * edges * sizeof(float));
    core->gate_slow_grad_batch = ama10_ocl_alloc(ctx, (size_t)batch_capacity * edges * sizeof(float));
    core->threshold_grad_batch = ama10_ocl_alloc(ctx, (size_t)batch_capacity * nodes * sizeof(float));
    core->d_pre_nodes = ama10_ocl_alloc(ctx, bt * nodes * sizeof(float));
    core->gate_fast_raw = ama10_ocl_alloc(ctx, jepa_layer_edges(core) * sizeof(float));
    core->gate_slow_raw = ama10_ocl_alloc(ctx, jepa_layer_edges(core) * sizeof(float));
    core->threshold = ama10_ocl_alloc(ctx, jepa_layer_nodes(core) * sizeof(float));
    if (!core->source || !core->target || !core->incoming_offsets || !core->incoming_edges ||
        !core->outgoing_offsets || !core->outgoing_edges ||
        !core->projection || !core->activity || !core->state_fast || !core->state_slow ||
        !core->previous_activity || !core->state_start_fast || !core->state_start_slow ||
        !core->previous_start_activity || !core->d_activity || !core->gate_fast_grad_batch ||
        !core->bptt_checkpoint_fast || !core->bptt_checkpoint_slow ||
        !core->bptt_chunk_fast || !core->bptt_chunk_slow ||
        !core->bptt_cotangent_fast || !core->bptt_cotangent_slow ||
        !core->bptt_terminal_previous_activity ||
        !core->initial_gradient_fast || !core->initial_gradient_slow ||
        !core->initial_gradient_previous_activity ||
        !core->gate_slow_grad_batch || !core->threshold_grad_batch || !core->d_pre_nodes || !core->gate_fast_raw ||
        !core->gate_slow_raw || !core->threshold) {
        ama10_jepa_core_destroy(core, ctx);
        return -3;
    }

    size_t layer_edges = jepa_layer_edges(core), layer_nodes = jepa_layer_nodes(core);
    float *gf = (float *)calloc(layer_edges, sizeof(float));
    float *gs = (float *)calloc(layer_edges, sizeof(float));
    float *th = (float *)calloc(layer_nodes, sizeof(float));
    if (!gf || !gs || !th) {
        free(gf); free(gs); free(th);
        ama10_jepa_core_destroy(core, ctx);
        return -4;
    }
    if (jepa_build_outgoing_csr(graph, &host_out_offsets, &host_out_edges) != 0) {
        free(gf); free(gs); free(th);
        ama10_jepa_core_destroy(core, ctx);
        return -4;
    }
    /* Zero raw logits initialize sigmoid gates to exactly 0.5 for every layer. */
    int rc = ama10_ocl_h2d(ctx, core->source, 0, graph->source, edges * sizeof(int32_t)) |
             ama10_ocl_h2d(ctx, core->target, 0, graph->target, edges * sizeof(int32_t)) |
             ama10_ocl_h2d(ctx, core->incoming_offsets, 0, graph->incoming_offsets, (nodes + 1) * sizeof(int32_t)) |
             ama10_ocl_h2d(ctx, core->incoming_edges, 0, graph->incoming_edges, edges * sizeof(int32_t)) |
             ama10_ocl_h2d(ctx, core->outgoing_offsets, 0, host_out_offsets, (nodes + 1) * sizeof(int32_t)) |
             ama10_ocl_h2d(ctx, core->outgoing_edges, 0, host_out_edges, edges * sizeof(int32_t)) |
             ama10_ocl_h2d(ctx, core->gate_fast_raw, 0, gf, layer_edges * sizeof(float)) |
             ama10_ocl_h2d(ctx, core->gate_slow_raw, 0, gs, layer_edges * sizeof(float)) |
             ama10_ocl_h2d(ctx, core->threshold, 0, th, layer_nodes * sizeof(float));
    free(gf); free(gs); free(th);
    free(host_out_offsets); free(host_out_edges);
    if (rc != 0 || ama10_jepa_core_reset(core, ctx, batch_capacity) != 0) {
        ama10_jepa_core_destroy(core, ctx);
        return -5;
    }
    core->initialized = 1;
    return 0;
}

void ama10_jepa_core_destroy(ama10_jepa_core_t *core, ama10_ocl_ctx_t *ctx) {
    if (!core) return;
    if (ctx) {
        ama10_ocl_free(ctx, &core->source, (size_t)AMA10_SYN_EDGES * sizeof(int32_t));
        ama10_ocl_free(ctx, &core->target, (size_t)AMA10_SYN_EDGES * sizeof(int32_t));
        ama10_ocl_free(ctx, &core->incoming_offsets, ((size_t)AMA10_SYN_NODES + 1) * sizeof(int32_t));
        ama10_ocl_free(ctx, &core->incoming_edges, (size_t)AMA10_SYN_EDGES * sizeof(int32_t));
        ama10_ocl_free(ctx, &core->outgoing_offsets, ((size_t)AMA10_SYN_NODES + 1) * sizeof(int32_t));
        ama10_ocl_free(ctx, &core->outgoing_edges, (size_t)AMA10_SYN_EDGES * sizeof(int32_t));
        ama10_ocl_free(ctx, &core->projection, (size_t)core->batch_capacity * (size_t)core->token_capacity * AMA10_SYN_NEURONS * sizeof(float));
        ama10_ocl_free(ctx, &core->activity, (size_t)core->batch_capacity * (size_t)core->token_capacity * AMA10_SYN_NODES * sizeof(float));
        ama10_ocl_free(ctx, &core->training_activity_cache, jepa_layer_activity_elems(core) * sizeof(float));
        ama10_ocl_free(ctx, &core->state_fast, jepa_state_edges(core) * sizeof(float));
        ama10_ocl_free(ctx, &core->state_slow, jepa_state_edges(core) * sizeof(float));
        ama10_ocl_free(ctx, &core->previous_activity, jepa_state_nodes(core) * sizeof(float));
        ama10_ocl_free(ctx, &core->state_start_fast, jepa_state_edges(core) * sizeof(float));
        ama10_ocl_free(ctx, &core->state_start_slow, jepa_state_edges(core) * sizeof(float));
        ama10_ocl_free(ctx, &core->previous_start_activity, jepa_state_nodes(core) * sizeof(float));
        ama10_ocl_free(ctx, &core->bptt_checkpoint_fast, (size_t)core->batch_capacity * jepa_bptt_checkpoint_capacity(core) * AMA10_SYN_EDGES * sizeof(float));
        ama10_ocl_free(ctx, &core->bptt_checkpoint_slow, (size_t)core->batch_capacity * jepa_bptt_checkpoint_capacity(core) * AMA10_SYN_EDGES * sizeof(float));
        ama10_ocl_free(ctx, &core->bptt_chunk_fast, (size_t)core->batch_capacity * AMA10_JEPA_BPTT_CHECKPOINT_TOKENS * AMA10_SYN_EDGES * sizeof(float));
        ama10_ocl_free(ctx, &core->bptt_chunk_slow, (size_t)core->batch_capacity * AMA10_JEPA_BPTT_CHECKPOINT_TOKENS * AMA10_SYN_EDGES * sizeof(float));
        ama10_ocl_free(ctx, &core->bptt_cotangent_fast, (size_t)core->batch_capacity * AMA10_SYN_EDGES * sizeof(float));
        ama10_ocl_free(ctx, &core->bptt_cotangent_slow, (size_t)core->batch_capacity * AMA10_SYN_EDGES * sizeof(float));
        ama10_ocl_free(ctx, &core->bptt_terminal_previous_activity, (size_t)core->batch_capacity * AMA10_SYN_NODES * sizeof(float));
        ama10_ocl_free(ctx, &core->initial_gradient_fast, jepa_state_edges(core) * sizeof(float));
        ama10_ocl_free(ctx, &core->initial_gradient_slow, jepa_state_edges(core) * sizeof(float));
        ama10_ocl_free(ctx, &core->initial_gradient_previous_activity, jepa_state_nodes(core) * sizeof(float));
        ama10_ocl_free(ctx, &core->d_activity, (size_t)core->batch_capacity * (size_t)core->token_capacity * AMA10_SYN_NODES * sizeof(float));
        ama10_ocl_free(ctx, &core->gate_fast_grad_batch, (size_t)core->batch_capacity * AMA10_SYN_EDGES * sizeof(float));
        ama10_ocl_free(ctx, &core->gate_slow_grad_batch, (size_t)core->batch_capacity * AMA10_SYN_EDGES * sizeof(float));
        ama10_ocl_free(ctx, &core->threshold_grad_batch, (size_t)core->batch_capacity * AMA10_SYN_NODES * sizeof(float));
        ama10_ocl_free(ctx, &core->d_pre_nodes, (size_t)core->batch_capacity * (size_t)core->token_capacity * AMA10_SYN_NODES * sizeof(float));
        ama10_ocl_free(ctx, &core->gate_fast_raw, jepa_layer_edges(core) * sizeof(float));
        ama10_ocl_free(ctx, &core->gate_slow_raw, jepa_layer_edges(core) * sizeof(float));
        ama10_ocl_free(ctx, &core->threshold, jepa_layer_nodes(core) * sizeof(float));
    }
    memset(core, 0, sizeof(*core));
}

int ama10_jepa_core_reset(ama10_jepa_core_t *core, ama10_ocl_ctx_t *ctx, int batch_size) {
    if (!core || !ctx || !ctx->initialized || batch_size <= 0 || batch_size > core->batch_capacity) return -1;
    size_t be = (size_t)batch_size * AMA10_SYN_EDGES * sizeof(float);
    size_t bn = (size_t)batch_size * AMA10_SYN_NODES * sizeof(float);
    for (int l = 0; l < core->layer_count; ++l) {
        size_t eo = (size_t)l * (size_t)core->batch_capacity * AMA10_SYN_EDGES * sizeof(float);
        size_t no = (size_t)l * (size_t)core->batch_capacity * AMA10_SYN_NODES * sizeof(float);
        if (ama10_ocl_zero(ctx, core->state_fast, eo, be) != 0 ||
            ama10_ocl_zero(ctx, core->state_slow, eo, be) != 0 ||
            ama10_ocl_zero(ctx, core->previous_activity, no, bn) != 0) return -2;
    }
    return 0;
}

int ama10_jepa_core_enable_training_cache(ama10_jepa_core_t *core, ama10_ocl_ctx_t *ctx, int enable) {
    if (!core || !core->initialized || !ctx || !ctx->initialized) return -1;
    if (enable) {
        if (!core->training_activity_cache) {
            core->training_activity_cache = ama10_ocl_alloc(ctx, jepa_layer_activity_elems(core) * sizeof(float));
            if (!core->training_activity_cache) return -2;
        }
        core->training_cache_enabled = 1;
    } else {
        if (core->training_activity_cache)
            ama10_ocl_free(ctx, &core->training_activity_cache, jepa_layer_activity_elems(core) * sizeof(float));
        core->training_cache_enabled = 0;
    }
    return 0;
}

int ama10_jepa_core_save_state(ama10_jepa_core_t *core, ama10_ocl_ctx_t *ctx,
                               int batch_size, float *out_fast, float *out_slow,
                               float *out_previous_activity) {
    if (!core || !ctx || !ctx->initialized || batch_size <= 0 || batch_size > core->batch_capacity ||
        !out_fast || !out_slow || !out_previous_activity) return -1;
    size_t eb = (size_t)batch_size * AMA10_SYN_EDGES * sizeof(float);
    size_t nb = (size_t)batch_size * AMA10_SYN_NODES * sizeof(float);
    for (int l = 0; l < core->layer_count; ++l) {
        size_t device_eo = (size_t)l * (size_t)core->batch_capacity * AMA10_SYN_EDGES * sizeof(float);
        size_t device_no = (size_t)l * (size_t)core->batch_capacity * AMA10_SYN_NODES * sizeof(float);
        size_t host_eo = (size_t)l * (size_t)batch_size * AMA10_SYN_EDGES;
        size_t host_no = (size_t)l * (size_t)batch_size * AMA10_SYN_NODES;
        if (ama10_ocl_d2h(ctx, out_fast + host_eo, core->state_fast, device_eo, eb) != 0 ||
            ama10_ocl_d2h(ctx, out_slow + host_eo, core->state_slow, device_eo, eb) != 0 ||
            ama10_ocl_d2h(ctx, out_previous_activity + host_no, core->previous_activity, device_no, nb) != 0) return -2;
    }
    return 0;
}

int ama10_jepa_core_save_initial_gradients(ama10_jepa_core_t *core, ama10_ocl_ctx_t *ctx,
                                           int layer_index, int batch_size,
                                           float *out_fast, float *out_slow,
                                           float *out_previous_activity) {
    if (!core || !core->initialized || !ctx || !ctx->initialized ||
        layer_index < 0 || layer_index >= core->layer_count || batch_size <= 0 ||
        batch_size > core->batch_capacity || !out_fast || !out_slow ||
        !out_previous_activity) return -1;
    size_t edge_bytes = (size_t)batch_size * AMA10_SYN_EDGES * sizeof(float);
    size_t node_bytes = (size_t)batch_size * AMA10_SYN_NODES * sizeof(float);
    size_t edge_offset = (size_t)layer_index * (size_t)core->batch_capacity * AMA10_SYN_EDGES * sizeof(float);
    size_t node_offset = (size_t)layer_index * (size_t)core->batch_capacity * AMA10_SYN_NODES * sizeof(float);
    if (ama10_ocl_d2h(ctx, out_fast, core->initial_gradient_fast, edge_offset, edge_bytes) != 0 ||
        ama10_ocl_d2h(ctx, out_slow, core->initial_gradient_slow, edge_offset, edge_bytes) != 0 ||
        ama10_ocl_d2h(ctx, out_previous_activity, core->initial_gradient_previous_activity,
                      node_offset, node_bytes) != 0) return -2;
    return 0;
}

int ama10_jepa_core_restore_state(ama10_jepa_core_t *core, ama10_ocl_ctx_t *ctx,
                                  int batch_size, const float *fast, const float *slow,
                                  const float *previous_activity) {
    if (!core || !ctx || !ctx->initialized || batch_size <= 0 || batch_size > core->batch_capacity ||
        !fast || !slow || !previous_activity) return -1;
    size_t eb = (size_t)batch_size * AMA10_SYN_EDGES * sizeof(float);
    size_t nb = (size_t)batch_size * AMA10_SYN_NODES * sizeof(float);
    for (int l = 0; l < core->layer_count; ++l) {
        size_t device_eo = (size_t)l * (size_t)core->batch_capacity * AMA10_SYN_EDGES * sizeof(float);
        size_t device_no = (size_t)l * (size_t)core->batch_capacity * AMA10_SYN_NODES * sizeof(float);
        size_t host_eo = (size_t)l * (size_t)batch_size * AMA10_SYN_EDGES;
        size_t host_no = (size_t)l * (size_t)batch_size * AMA10_SYN_NODES;
        if (ama10_ocl_h2d(ctx, core->state_fast, device_eo, fast + host_eo, eb) != 0 ||
            ama10_ocl_h2d(ctx, core->state_slow, device_eo, slow + host_eo, eb) != 0 ||
            ama10_ocl_h2d(ctx, core->previous_activity, device_no, previous_activity + host_no, nb) != 0) return -2;
    }
    return 0;
}

static int jepa_context_forward_impl(ama10_jepa_core_t *core, ama10_ocl_ctx_t *ctx,
                                     ama10_ocl_kernels_t *kernels,
                                     ama10_cl_mem_t input, ama10_cl_mem_t wx, ama10_cl_mem_t wo,
                                     ama10_cl_mem_t output, int batch_size, int token_count,
                                     int layer_index, int reset_state, int weights_f32) {
    if (!core || !core->initialized || !ctx || !ctx->initialized || !kernels ||
        !input || !wx || !wo || !output || batch_size <= 0 || batch_size > core->batch_capacity ||
        token_count <= 0 || token_count > core->token_capacity || layer_index < 0 || layer_index >= core->layer_count) return -1;
    if (reset_state && ama10_jepa_core_reset(core, ctx, batch_size) != 0) return -2;
    int bt = batch_size * token_count, T = token_count;
    size_t state_edge_offset = (size_t)layer_index * (size_t)core->batch_capacity * AMA10_SYN_EDGES * sizeof(float);
    size_t state_node_offset = (size_t)layer_index * (size_t)core->batch_capacity * AMA10_SYN_NODES * sizeof(float);
    size_t edge_batch_bytes = (size_t)batch_size * AMA10_SYN_EDGES * sizeof(float);
    size_t node_batch_bytes = (size_t)batch_size * AMA10_SYN_NODES * sizeof(float);
    uint64_t activity_base = 0;
    if (ama10_ocl_copy_d2d(ctx, core->state_start_fast, state_edge_offset, core->state_fast,
                           state_edge_offset, edge_batch_bytes) != 0 ||
        ama10_ocl_copy_d2d(ctx, core->state_start_slow, state_edge_offset, core->state_slow,
                           state_edge_offset, edge_batch_bytes) != 0 ||
        ama10_ocl_copy_d2d(ctx, core->previous_start_activity, state_node_offset,
                           core->previous_activity, state_node_offset, node_batch_bytes) != 0) return -3;
    int gemm_rc = weights_f32 ?
        ama10_ocl_sgemm(ctx, kernels, 0, 1, bt, AMA10_SYN_NEURONS, core->hidden_size,
                        1.0f, input, 0, core->hidden_size, wx, 0, core->hidden_size,
                        0.0f, core->projection, 0, AMA10_SYN_NEURONS) :
        ama10_ocl_bgemm_f32_bf16(ctx, kernels, 0, 1, bt, AMA10_SYN_NEURONS, core->hidden_size,
                                 1.0f, input, 0, core->hidden_size, wx, 0, core->hidden_size,
                                 0.0f, core->projection, 0, AMA10_SYN_NEURONS);
    if (gemm_rc != 0) return -4;
    int state_edge_base = layer_index * core->batch_capacity * AMA10_SYN_EDGES;
    int state_node_base = layer_index * core->batch_capacity * AMA10_SYN_NODES;
    int parameter_edge_base = layer_index * AMA10_SYN_EDGES;
    int parameter_node_base = layer_index * AMA10_SYN_NODES;
    ama10_cl_kernel_t k = kernels->k_jepa_context_seq;
#define JARG(i, sz, ptr) do { if (ama10_ocl_set_arg(k, (i), (sz), (ptr)) != 0) return -4; } while (0)
    JARG(0, sizeof(core->projection), &core->projection);
    JARG(1, sizeof(core->source), &core->source);
    JARG(2, sizeof(core->target), &core->target);
    JARG(3, sizeof(core->incoming_edges), &core->incoming_edges);
    JARG(4, sizeof(core->incoming_offsets), &core->incoming_offsets);
    JARG(5, sizeof(core->gate_fast_raw), &core->gate_fast_raw);
    JARG(6, sizeof(core->gate_slow_raw), &core->gate_slow_raw);
    JARG(7, sizeof(core->threshold), &core->threshold);
    JARG(8, sizeof(core->state_fast), &core->state_fast);
    JARG(9, sizeof(core->state_slow), &core->state_slow);
    JARG(10, sizeof(core->previous_activity), &core->previous_activity);
    JARG(11, sizeof(core->activity), &core->activity);
    JARG(12, sizeof(T), &T);
    JARG(13, sizeof(state_edge_base), &state_edge_base);
    JARG(14, sizeof(state_node_base), &state_node_base);
    JARG(15, sizeof(parameter_edge_base), &parameter_edge_base);
    JARG(16, sizeof(parameter_node_base), &parameter_node_base);
    JARG(17, sizeof(activity_base), &activity_base);
#undef JARG
    if (ama10_ocl_launch_1d(ctx, k, (size_t)batch_size * 64U, 64U) != 0) return -5;
    if (core->training_cache_enabled) {
        size_t cache_base = (size_t)layer_index * (size_t)core->batch_capacity *
                            (size_t)core->token_capacity * AMA10_SYN_NODES * sizeof(float);
        size_t cache_count = (size_t)batch_size * (size_t)token_count * AMA10_SYN_NODES;
        if (ama10_ocl_copy_d2d(ctx, core->training_activity_cache, cache_base,
                               core->activity, 0, cache_count * sizeof(float)) != 0) return -6;
    }
    return weights_f32 ?
        ama10_ocl_sgemm(ctx, kernels, 0, 1, bt, core->hidden_size, AMA10_SYN_NODES,
                        1.0f, core->activity, 0, AMA10_SYN_NODES, wo, 0, AMA10_SYN_NODES,
                        0.0f, output, 0, core->hidden_size) :
        ama10_ocl_bgemm_f32_bf16(ctx, kernels, 0, 1, bt, core->hidden_size, AMA10_SYN_NODES,
                                 1.0f, core->activity, 0, AMA10_SYN_NODES, wo, 0, AMA10_SYN_NODES,
                                 0.0f, output, 0, core->hidden_size);
}

int ama10_jepa_context_forward(ama10_jepa_core_t *core, ama10_ocl_ctx_t *ctx,
                               ama10_ocl_kernels_t *kernels,
                               ama10_cl_mem_t input, ama10_cl_mem_t wx, ama10_cl_mem_t wo,
                               ama10_cl_mem_t output, int batch_size, int token_count,
                               int layer_index, int reset_state) {
    return jepa_context_forward_impl(core, ctx, kernels, input, wx, wo, output,
                                     batch_size, token_count, layer_index, reset_state, 0);
}

int ama10_jepa_context_forward_f32(ama10_jepa_core_t *core, ama10_ocl_ctx_t *ctx,
                                   ama10_ocl_kernels_t *kernels,
                                   ama10_cl_mem_t input, ama10_cl_mem_t wx, ama10_cl_mem_t wo,
                                   ama10_cl_mem_t output, int batch_size, int token_count,
                                   int layer_index, int reset_state) {
    return jepa_context_forward_impl(core, ctx, kernels, input, wx, wo, output,
                                     batch_size, token_count, layer_index, reset_state, 1);
}

#if 0 /* superseded by the checkpointed exact reverse recurrence below */
static int jepa_context_backward_impl(ama10_jepa_core_t *core, ama10_ocl_ctx_t *ctx,
                                      ama10_ocl_kernels_t *kernels,
                                      ama10_cl_mem_t input, ama10_cl_mem_t wx, ama10_cl_mem_t wo,
                                      ama10_cl_mem_t d_output, ama10_cl_mem_t d_input,
                                      ama10_cl_mem_t d_wx, ama10_cl_mem_t d_wo,
                                      ama10_cl_mem_t d_gate_fast_raw, ama10_cl_mem_t d_gate_slow_raw,
                                      ama10_cl_mem_t d_threshold,
                                      int batch_size, int token_count, int layer_index,
                                      int accumulate_parameter_grads, int weights_f32) {
    if (!core || !core->initialized || !core->training_cache_enabled || !core->training_activity_cache ||
        !ctx || !ctx->initialized || !kernels || !input || !wx || !wo || !d_output || !d_input ||
        !d_wx || !d_wo || !d_gate_fast_raw || !d_gate_slow_raw || !d_threshold ||
        batch_size <= 0 || batch_size > core->batch_capacity || token_count <= 0 ||
        token_count > core->token_capacity || layer_index < 0 || layer_index >= core->layer_count) return -1;
    int bt = batch_size * token_count;
    uint64_t activity_base = (uint64_t)layer_index * (uint64_t)core->batch_capacity *
                             (uint64_t)core->token_capacity * AMA10_SYN_NODES;
    int state_edge_base = layer_index * core->batch_capacity * AMA10_SYN_EDGES;
    int state_node_base = layer_index * core->batch_capacity * AMA10_SYN_NODES;
    int parameter_edge_base = layer_index * AMA10_SYN_EDGES;
    int B = batch_size, T = token_count;
    int accumulate = accumulate_parameter_grads != 0;

    /* Readout adjoint: dA = dY * Wo, where Wo is BF16 [D,828]. */
    int gemm_rc = weights_f32 ?
        ama10_ocl_sgemm(ctx, kernels, 0, 0, bt, AMA10_SYN_NODES, core->hidden_size,
                        1.0f, d_output, 0, core->hidden_size, wo, 0, AMA10_SYN_NODES,
                        0.0f, core->d_activity, 0, AMA10_SYN_NODES) :
        ama10_ocl_bgemm_f32_bf16(ctx, kernels, 0, 0, bt, AMA10_SYN_NODES, core->hidden_size,
                                 1.0f, d_output, 0, core->hidden_size, wo, 0, AMA10_SYN_NODES,
                                 0.0f, core->d_activity, 0, AMA10_SYN_NODES);
    if (gemm_rc != 0) return -2;

    ama10_cl_kernel_t kc = kernels->k_jepa_context_bwd_nodes;
#define JBC(i, sz, ptr) do { if (ama10_ocl_set_arg(kc, (i), (sz), (ptr)) != 0) return -3; } while (0)
    JBC(0, sizeof(core->d_activity), &core->d_activity);
    JBC(1, sizeof(core->training_activity_cache), &core->training_activity_cache);
    JBC(2, sizeof(core->d_pre_nodes), &core->d_pre_nodes);
    JBC(3, sizeof(core->projection), &core->projection);
    JBC(4, sizeof(core->threshold_grad_batch), &core->threshold_grad_batch);
    JBC(5, sizeof(activity_base), &activity_base);
    JBC(6, sizeof(T), &T);
    JBC(7, sizeof(B), &B);
#undef JBC
    if (ama10_ocl_launch_1d(ctx, kc, ((size_t)batch_size * AMA10_SYN_NODES + 63U) / 64U * 64U, 64U) != 0) return -4;

    ama10_cl_kernel_t kg = kernels->k_jepa_context_bwd_gates;
#define JBG(i, sz, ptr) do { if (ama10_ocl_set_arg(kg, (i), (sz), (ptr)) != 0) return -5; } while (0)
    JBG(0, sizeof(core->source), &core->source);
    JBG(1, sizeof(core->target), &core->target);
    JBG(2, sizeof(core->training_activity_cache), &core->training_activity_cache);
    JBG(3, sizeof(core->d_pre_nodes), &core->d_pre_nodes);
    JBG(4, sizeof(core->gate_fast_raw), &core->gate_fast_raw);
    JBG(5, sizeof(core->gate_slow_raw), &core->gate_slow_raw);
    JBG(6, sizeof(core->state_start_fast), &core->state_start_fast);
    JBG(7, sizeof(core->state_start_slow), &core->state_start_slow);
    JBG(8, sizeof(core->previous_start_activity), &core->previous_start_activity);
    JBG(9, sizeof(core->gate_fast_grad_batch), &core->gate_fast_grad_batch);
    JBG(10, sizeof(core->gate_slow_grad_batch), &core->gate_slow_grad_batch);
    JBG(11, sizeof(activity_base), &activity_base);
    JBG(12, sizeof(T), &T);
    JBG(13, sizeof(B), &B);
    JBG(14, sizeof(state_edge_base), &state_edge_base);
    JBG(15, sizeof(state_node_base), &state_node_base);
    JBG(16, sizeof(parameter_edge_base), &parameter_edge_base);
#undef JBG
    if (ama10_ocl_launch_1d(ctx, kg, ((size_t)batch_size * AMA10_SYN_EDGES + 63U) / 64U * 64U, 64U) != 0) return -6;

    ama10_cl_kernel_t kr = kernels->k_jepa_reduce_batch;
    int nodes = AMA10_SYN_NODES, edges = AMA10_SYN_EDGES;
#define JBR(i, sz, ptr) do { if (ama10_ocl_set_arg(kr, (i), (sz), (ptr)) != 0) return -7; } while (0)
    JBR(0, sizeof(core->threshold_grad_batch), &core->threshold_grad_batch);
    JBR(1, sizeof(d_threshold), &d_threshold);
    JBR(2, sizeof(B), &B);
    JBR(3, sizeof(nodes), &nodes);
    JBR(4, sizeof(accumulate), &accumulate);
#undef JBR
    if (ama10_ocl_launch_1d(ctx, kr, ((size_t)nodes + 63U) / 64U * 64U, 64U) != 0) return -8;
#define JBR(i, sz, ptr) do { if (ama10_ocl_set_arg(kr, (i), (sz), (ptr)) != 0) return -9; } while (0)
    JBR(0, sizeof(core->gate_fast_grad_batch), &core->gate_fast_grad_batch);
    JBR(1, sizeof(d_gate_fast_raw), &d_gate_fast_raw);
    JBR(2, sizeof(B), &B);
    JBR(3, sizeof(edges), &edges);
    JBR(4, sizeof(accumulate), &accumulate);
#undef JBR
    if (ama10_ocl_launch_1d(ctx, kr, ((size_t)edges + 63U) / 64U * 64U, 64U) != 0) return -10;
#define JBR(i, sz, ptr) do { if (ama10_ocl_set_arg(kr, (i), (sz), (ptr)) != 0) return -11; } while (0)
    JBR(0, sizeof(core->gate_slow_grad_batch), &core->gate_slow_grad_batch);
    JBR(1, sizeof(d_gate_slow_raw), &d_gate_slow_raw);
    JBR(2, sizeof(B), &B);
    JBR(3, sizeof(edges), &edges);
    JBR(4, sizeof(accumulate), &accumulate);
#undef JBR
    if (ama10_ocl_launch_1d(ctx, kr, ((size_t)edges + 63U) / 64U * 64U, 64U) != 0) return -12;

    /* Decoder/readout matrix and cell projection gradients; state recurrence is detached. */
    float beta = accumulate ? 1.0f : 0.0f;
    if (ama10_ocl_sgemm(ctx, kernels, 1, 0, core->hidden_size, AMA10_SYN_NODES, bt,
                        1.0f, d_output, 0, core->hidden_size,
                        core->training_activity_cache, (size_t)activity_base, AMA10_SYN_NODES,
                        beta, d_wo, 0, AMA10_SYN_NODES) != 0) return -13;
    if (ama10_ocl_sgemm(ctx, kernels, 1, 0, AMA10_SYN_NEURONS, core->hidden_size, bt,
                        1.0f, core->projection, 0, AMA10_SYN_NEURONS,
                        input, 0, core->hidden_size, beta, d_wx, 0, core->hidden_size) != 0) return -14;
    gemm_rc = weights_f32 ?
        ama10_ocl_sgemm(ctx, kernels, 0, 0, bt, core->hidden_size, AMA10_SYN_NEURONS,
                        1.0f, core->projection, 0, AMA10_SYN_NEURONS,
                        wx, 0, core->hidden_size, 0.0f, d_input, 0, core->hidden_size) :
        ama10_ocl_bgemm_f32_bf16(ctx, kernels, 0, 0, bt, core->hidden_size, AMA10_SYN_NEURONS,
                                 1.0f, core->projection, 0, AMA10_SYN_NEURONS,
                                 wx, 0, core->hidden_size, 0.0f, d_input, 0, core->hidden_size);
    if (gemm_rc != 0) return -15;
    return 0;
}
#endif

/*
 * Forward state equations at token t:
 *   a_t = Phi(x_t Wx + R(s_t, a_{t-1}) - theta)
 *   p_t[e] = a_t[src[e]] a_t[dst[e]]
 *   sF_{t+1}=.90 sF_t + .10 p_t; sS_{t+1}=.99 sS_t + .01 p_t.
 * Reverse VJP for carry (lambdaF,lambdaS) = dL/ds_{t+1}:
 *   dPair[e] = .10 lambdaF[e] + .01 lambdaS[e]
 *   dA_t += J_pair(a_t)^T dPair
 *   dU_t = J_Phi(a_t)^T dA_t
 *   lambdaF_t = .90 lambdaF + dU_t[dst] * a_{t-1}[src] * gateF
 *   lambdaS_t = .99 lambdaS + dU_t[dst] * a_{t-1}[src] * gateS
 *   dA_{t-1}[src] += dU_t[dst] * (gateF*sF_t + gateS*sS_t).
 * Gate-logit and threshold cotangents are accumulated from the same dU_t.
 * State snapshots are checkpointed every 32 tokens and replayed within each
 * reverse chunk; the cotangent carry is continuous across those chunk borders.
 */
static int jepa_context_backward_exact_impl(ama10_jepa_core_t *core, ama10_ocl_ctx_t *ctx,
                                            ama10_ocl_kernels_t *kernels,
                                            ama10_cl_mem_t input, ama10_cl_mem_t wx, ama10_cl_mem_t wo,
                                            ama10_cl_mem_t d_output, ama10_cl_mem_t d_input,
                                            ama10_cl_mem_t d_wx, ama10_cl_mem_t d_wo,
                                            ama10_cl_mem_t d_gate_fast_raw, ama10_cl_mem_t d_gate_slow_raw,
                                            ama10_cl_mem_t d_threshold,
                                            ama10_cl_mem_t terminal_d_fast, ama10_cl_mem_t terminal_d_slow,
                                            ama10_cl_mem_t terminal_d_previous_activity,
                                            int batch_size, int token_count, int layer_index,
                                            int accumulate_parameter_grads, int weights_f32) {
    if (!core || !core->initialized || !core->training_cache_enabled || !core->training_activity_cache ||
        !ctx || !ctx->initialized || !kernels || !input || !wx || !wo || !d_output || !d_input ||
        !d_wx || !d_wo || !d_gate_fast_raw || !d_gate_slow_raw || !d_threshold ||
        batch_size <= 0 || batch_size > core->batch_capacity || token_count <= 0 ||
        token_count > core->token_capacity || layer_index < 0 || layer_index >= core->layer_count) return -1;
    int bt = batch_size * token_count;
    int B = batch_size, T = token_count;
    int state_edge_base = layer_index * core->batch_capacity * AMA10_SYN_EDGES;
    int state_node_base = layer_index * core->batch_capacity * AMA10_SYN_NODES;
    int parameter_edge_base = layer_index * AMA10_SYN_EDGES;
    int checkpoint_capacity = (int)jepa_bptt_checkpoint_capacity(core);
    int accumulate = accumulate_parameter_grads != 0;
    size_t activity_base = (size_t)layer_index * (size_t)core->batch_capacity *
                           (size_t)core->token_capacity * AMA10_SYN_NODES;
    size_t edge_grad_batch_bytes = (size_t)batch_size * AMA10_SYN_EDGES * sizeof(float);
    size_t node_grad_batch_bytes = (size_t)batch_size * AMA10_SYN_NODES * sizeof(float);
    size_t cotangent_bytes = (size_t)batch_size * AMA10_SYN_EDGES * sizeof(float);
    if ((terminal_d_fast == NULL) != (terminal_d_slow == NULL)) return -2;
    if (terminal_d_fast || terminal_d_slow || terminal_d_previous_activity) {
        ama10_cl_mem_t check_mem[3] = {terminal_d_fast, terminal_d_slow, terminal_d_previous_activity};
        size_t check_bytes[3] = {cotangent_bytes, cotangent_bytes, node_grad_batch_bytes};
        for (int i = 0; i < 3; ++i) if (check_mem[i]) {
            size_t actual = 0;
            int mem_status = 0;
            if (ama10_ocl_mem_size(ctx, check_mem[i], &actual, &mem_status) != 0 ||
                mem_status != 0 || actual < check_bytes[i]) return -2;
        }
    }

    /* dA_t starts with the readout cotangent for every token. */
    int gemm_rc = weights_f32 ?
        ama10_ocl_sgemm(ctx, kernels, 0, 0, bt, AMA10_SYN_NODES, core->hidden_size,
                        1.0f, d_output, 0, core->hidden_size, wo, 0, AMA10_SYN_NODES,
                        0.0f, core->d_activity, 0, AMA10_SYN_NODES) :
        ama10_ocl_bgemm_f32_bf16(ctx, kernels, 0, 0, bt, AMA10_SYN_NODES, core->hidden_size,
                                 1.0f, d_output, 0, core->hidden_size, wo, 0, AMA10_SYN_NODES,
                                 0.0f, core->d_activity, 0, AMA10_SYN_NODES);
    if (gemm_rc != 0) return -2;
    if (ama10_ocl_zero(ctx, core->gate_fast_grad_batch, 0, edge_grad_batch_bytes) != 0 ||
        ama10_ocl_zero(ctx, core->gate_slow_grad_batch, 0, edge_grad_batch_bytes) != 0 ||
        ama10_ocl_zero(ctx, core->threshold_grad_batch, 0, node_grad_batch_bytes) != 0 ||
        ama10_ocl_zero(ctx, core->bptt_terminal_previous_activity, 0, node_grad_batch_bytes) != 0) return -3;
    if (terminal_d_fast) {
        if (ama10_ocl_copy_d2d(ctx, core->bptt_cotangent_fast, 0, terminal_d_fast, 0, cotangent_bytes) != 0 ||
            ama10_ocl_copy_d2d(ctx, core->bptt_cotangent_slow, 0, terminal_d_slow, 0, cotangent_bytes) != 0) return -3;
    } else if (ama10_ocl_zero(ctx, core->bptt_cotangent_fast, 0, cotangent_bytes) != 0 ||
               ama10_ocl_zero(ctx, core->bptt_cotangent_slow, 0, cotangent_bytes) != 0) return -3;
    if (terminal_d_previous_activity &&
        ama10_ocl_copy_d2d(ctx, core->bptt_terminal_previous_activity, 0,
                           terminal_d_previous_activity, 0, node_grad_batch_bytes) != 0) return -3;

    /* Exact forward replay writes one state checkpoint at each chunk boundary. */
    {
        ama10_cl_kernel_t k = kernels->k_jepa_bptt_checkpoint;
#define JBCP(i, v) do { if (ama10_ocl_set_arg(k, (i), sizeof(v), &(v)) != 0) return -4; } while (0)
        JBCP(0, core->source); JBCP(1, core->target); JBCP(2, core->training_activity_cache);
        JBCP(3, core->state_start_fast); JBCP(4, core->state_start_slow);
        JBCP(5, core->bptt_checkpoint_fast); JBCP(6, core->bptt_checkpoint_slow);
        JBCP(7, activity_base); JBCP(8, T); JBCP(9, checkpoint_capacity);
        JBCP(10, state_edge_base); JBCP(11, B);
#undef JBCP
        if (ama10_ocl_launch_1d(ctx, k, (size_t)batch_size * AMA10_SYN_EDGES, 64U) != 0) return -5;
    }

    /* Reverse whole chunks. State replay scratch is only B*32*E per trace. */
    for (int chunk_end = token_count; chunk_end > 0;) {
        int start = ((chunk_end - 1) / AMA10_JEPA_BPTT_CHECKPOINT_TOKENS) *
                    AMA10_JEPA_BPTT_CHECKPOINT_TOKENS;
        int len = chunk_end - start;
        int local_t;
        {
            ama10_cl_kernel_t k = kernels->k_jepa_bptt_replay_chunk;
#define JBRP(i, v) do { if (ama10_ocl_set_arg(k, (i), sizeof(v), &(v)) != 0) return -6; } while (0)
            JBRP(0, core->source); JBRP(1, core->target); JBRP(2, core->training_activity_cache);
            JBRP(3, core->bptt_checkpoint_fast); JBRP(4, core->bptt_checkpoint_slow);
            JBRP(5, core->bptt_chunk_fast); JBRP(6, core->bptt_chunk_slow);
            JBRP(7, activity_base); JBRP(8, T); JBRP(9, start); JBRP(10, len);
            JBRP(11, checkpoint_capacity); JBRP(12, state_edge_base); JBRP(13, B);
#undef JBRP
            if (ama10_ocl_launch_1d(ctx, k, (size_t)batch_size * AMA10_SYN_EDGES, 64U) != 0) return -7;
        }
        for (local_t = len - 1; local_t >= 0; --local_t) {
            int t = start + local_t;
            /* Add the trace-update pair VJP to dA_t, gathered without atomics. */
            {
                ama10_cl_kernel_t k = kernels->k_jepa_bptt_pair_adjoint;
#define JP(i, v) do { if (ama10_ocl_set_arg(k, (i), sizeof(v), &(v)) != 0) return -8; } while (0)
                JP(0, core->source); JP(1, core->target); JP(2, core->incoming_offsets);
                JP(3, core->incoming_edges); JP(4, core->outgoing_offsets); JP(5, core->outgoing_edges);
                JP(6, core->training_activity_cache); JP(7, core->d_activity);
                JP(8, core->bptt_cotangent_fast); JP(9, core->bptt_cotangent_slow);
                JP(10, core->bptt_terminal_previous_activity);
                JP(11, activity_base); JP(12, T); JP(13, t); JP(14, B);
#undef JP
                if (ama10_ocl_launch_1d(ctx, k, (size_t)batch_size * AMA10_SYN_NODES, 64U) != 0) return -9;
            }
            /* Same-token pooling/activation VJP: dU_t and cell projection derivative. */
            {
                ama10_cl_kernel_t k = kernels->k_jepa_bptt_node_vjp;
#define JN(i, v) do { if (ama10_ocl_set_arg(k, (i), sizeof(v), &(v)) != 0) return -10; } while (0)
                JN(0, core->d_activity); JN(1, core->training_activity_cache);
                JN(2, core->d_pre_nodes); JN(3, core->projection);
                JN(4, core->threshold_grad_batch); JN(5, activity_base);
                JN(6, T); JN(7, t); JN(8, B);
#undef JN
                if (ama10_ocl_launch_1d(ctx, k, (size_t)batch_size * AMA10_SYN_NODES, 64U) != 0) return -11;
            }
            /* Recurrent message dA_{t-1} and explicit initial-activity boundary. */
            {
                ama10_cl_kernel_t k = kernels->k_jepa_bptt_previous_vjp;
                int layer_batch_base = layer_index * core->batch_capacity * AMA10_SYN_NODES;
#define JPREV(i, v) do { if (ama10_ocl_set_arg(k, (i), sizeof(v), &(v)) != 0) return -12; } while (0)
                JPREV(0, core->source); JPREV(1, core->target); JPREV(2, core->outgoing_offsets);
                JPREV(3, core->outgoing_edges); JPREV(4, core->d_pre_nodes);
                JPREV(5, core->training_activity_cache); JPREV(6, core->gate_fast_raw);
                JPREV(7, core->gate_slow_raw); JPREV(8, core->bptt_chunk_fast);
                JPREV(9, core->bptt_chunk_slow); JPREV(10, core->previous_start_activity);
                JPREV(11, core->d_activity); JPREV(12, core->initial_gradient_previous_activity);
                JPREV(13, activity_base); JPREV(14, T); JPREV(15, t); JPREV(16, local_t);
                JPREV(17, state_node_base); JPREV(18, parameter_edge_base); JPREV(19, layer_batch_base);
                JPREV(20, B);
#undef JPREV
                if (ama10_ocl_launch_1d(ctx, k, (size_t)batch_size * AMA10_SYN_NODES, 64U) != 0) return -13;
            }
            /* State/logit VJP. The per-edge carry remains continuous across chunks. */
            {
                ama10_cl_kernel_t k = kernels->k_jepa_bptt_edge_vjp;
#define JE(i, v) do { if (ama10_ocl_set_arg(k, (i), sizeof(v), &(v)) != 0) return -14; } while (0)
                JE(0, core->source); JE(1, core->target); JE(2, core->d_pre_nodes);
                JE(3, core->training_activity_cache); JE(4, core->gate_fast_raw);
                JE(5, core->gate_slow_raw); JE(6, core->bptt_chunk_fast); JE(7, core->bptt_chunk_slow);
                JE(8, core->previous_start_activity); JE(9, core->bptt_cotangent_fast);
                JE(10, core->bptt_cotangent_slow); JE(11, core->gate_fast_grad_batch);
                JE(12, core->gate_slow_grad_batch); JE(13, activity_base); JE(14, T);
                JE(15, t); JE(16, local_t); JE(17, state_edge_base); JE(18, state_node_base);
                JE(19, parameter_edge_base); JE(20, B);
#undef JE
                if (ama10_ocl_launch_1d(ctx, k, (size_t)batch_size * AMA10_SYN_EDGES, 64U) != 0) return -15;
            }
        }
        chunk_end = start;
    }
    /* Expose d(sF_0), d(sS_0): callers may connect these to the preceding chunk. */
    {
        size_t dst_edge_offset = (size_t)layer_index * (size_t)core->batch_capacity * AMA10_SYN_EDGES * sizeof(float);
        size_t src_bytes = (size_t)batch_size * AMA10_SYN_EDGES * sizeof(float);
        if (ama10_ocl_copy_d2d(ctx, core->initial_gradient_fast, dst_edge_offset,
                               core->bptt_cotangent_fast, 0, src_bytes) != 0 ||
            ama10_ocl_copy_d2d(ctx, core->initial_gradient_slow, dst_edge_offset,
                               core->bptt_cotangent_slow, 0, src_bytes) != 0) return -16;
        /* t=0's initial activity derivative was written by the final reverse kernel. */
    }

    /* Reduce batch accumulators into layer parameter gradients. */
    {
        ama10_cl_kernel_t k = kernels->k_jepa_reduce_batch;
        int nodes = AMA10_SYN_NODES, edges = AMA10_SYN_EDGES;
        int accumulate_here = accumulate;
#define JR(i, v) do { if (ama10_ocl_set_arg(k, (i), sizeof(v), &(v)) != 0) return -18; } while (0)
        JR(0, core->threshold_grad_batch); JR(1, d_threshold); JR(2, B); JR(3, nodes); JR(4, accumulate_here);
#undef JR
        if (ama10_ocl_launch_1d(ctx, k, (size_t)nodes, 64U) != 0) return -19;
#define JR(i, v) do { if (ama10_ocl_set_arg(k, (i), sizeof(v), &(v)) != 0) return -20; } while (0)
        JR(0, core->gate_fast_grad_batch); JR(1, d_gate_fast_raw); JR(2, B); JR(3, edges); JR(4, accumulate_here);
#undef JR
        if (ama10_ocl_launch_1d(ctx, k, (size_t)edges, 64U) != 0) return -21;
#define JR(i, v) do { if (ama10_ocl_set_arg(k, (i), sizeof(v), &(v)) != 0) return -22; } while (0)
        JR(0, core->gate_slow_grad_batch); JR(1, d_gate_slow_raw); JR(2, B); JR(3, edges); JR(4, accumulate_here);
#undef JR
        if (ama10_ocl_launch_1d(ctx, k, (size_t)edges, 64U) != 0) return -23;
    }

    /* Readout, projection, and encoder gradients use all time rows. */
    {
        float beta = accumulate ? 1.0f : 0.0f;
        if (ama10_ocl_sgemm(ctx, kernels, 1, 0, core->hidden_size, AMA10_SYN_NODES, bt,
                            1.0f, d_output, 0, core->hidden_size,
                            core->training_activity_cache, activity_base, AMA10_SYN_NODES,
                            beta, d_wo, 0, AMA10_SYN_NODES) != 0) return -24;
        if (ama10_ocl_sgemm(ctx, kernels, 1, 0, AMA10_SYN_NEURONS, core->hidden_size, bt,
                            1.0f, core->projection, 0, AMA10_SYN_NEURONS,
                            input, 0, core->hidden_size, beta, d_wx, 0, core->hidden_size) != 0) return -25;
        gemm_rc = weights_f32 ?
            ama10_ocl_sgemm(ctx, kernels, 0, 0, bt, core->hidden_size, AMA10_SYN_NEURONS,
                            1.0f, core->projection, 0, AMA10_SYN_NEURONS,
                            wx, 0, core->hidden_size, 0.0f, d_input, 0, core->hidden_size) :
            ama10_ocl_bgemm_f32_bf16(ctx, kernels, 0, 0, bt, core->hidden_size, AMA10_SYN_NEURONS,
                                     1.0f, core->projection, 0, AMA10_SYN_NEURONS,
                                     wx, 0, core->hidden_size, 0.0f, d_input, 0, core->hidden_size);
        if (gemm_rc != 0) return -26;
    }
    return 0;
}

int ama10_jepa_context_backward(ama10_jepa_core_t *core, ama10_ocl_ctx_t *ctx,
                                ama10_ocl_kernels_t *kernels,
                                ama10_cl_mem_t input, ama10_cl_mem_t wx, ama10_cl_mem_t wo,
                                ama10_cl_mem_t d_output, ama10_cl_mem_t d_input,
                                ama10_cl_mem_t d_wx, ama10_cl_mem_t d_wo,
                                ama10_cl_mem_t d_gate_fast_raw, ama10_cl_mem_t d_gate_slow_raw,
                                ama10_cl_mem_t d_threshold,
                                int batch_size, int token_count, int layer_index,
                                int accumulate_parameter_grads) {
    return jepa_context_backward_exact_impl(core, ctx, kernels, input, wx, wo, d_output, d_input,
                                            d_wx, d_wo, d_gate_fast_raw, d_gate_slow_raw, d_threshold,
                                            NULL, NULL, NULL,
                                            batch_size, token_count, layer_index, accumulate_parameter_grads, 0);
}

int ama10_jepa_context_backward_f32(ama10_jepa_core_t *core, ama10_ocl_ctx_t *ctx,
                                    ama10_ocl_kernels_t *kernels,
                                    ama10_cl_mem_t input, ama10_cl_mem_t wx, ama10_cl_mem_t wo,
                                    ama10_cl_mem_t d_output, ama10_cl_mem_t d_input,
                                    ama10_cl_mem_t d_wx, ama10_cl_mem_t d_wo,
                                    ama10_cl_mem_t d_gate_fast_raw, ama10_cl_mem_t d_gate_slow_raw,
                                    ama10_cl_mem_t d_threshold,
                                    int batch_size, int token_count, int layer_index,
                                    int accumulate_parameter_grads) {
    return jepa_context_backward_exact_impl(core, ctx, kernels, input, wx, wo, d_output, d_input,
                                            d_wx, d_wo, d_gate_fast_raw, d_gate_slow_raw, d_threshold,
                                            NULL, NULL, NULL,
                                            batch_size, token_count, layer_index, accumulate_parameter_grads, 1);
}

int ama10_jepa_context_backward_terminal(ama10_jepa_core_t *core, ama10_ocl_ctx_t *ctx,
                                         ama10_ocl_kernels_t *kernels,
                                         ama10_cl_mem_t input, ama10_cl_mem_t wx, ama10_cl_mem_t wo,
                                         ama10_cl_mem_t d_output, ama10_cl_mem_t d_input,
                                         ama10_cl_mem_t d_wx, ama10_cl_mem_t d_wo,
                                         ama10_cl_mem_t d_gate_fast_raw, ama10_cl_mem_t d_gate_slow_raw,
                                         ama10_cl_mem_t d_threshold,
                                         ama10_cl_mem_t terminal_d_fast, ama10_cl_mem_t terminal_d_slow,
                                         ama10_cl_mem_t terminal_d_previous_activity,
                                         int batch_size, int token_count, int layer_index,
                                         int accumulate_parameter_grads) {
    return jepa_context_backward_exact_impl(core, ctx, kernels, input, wx, wo, d_output, d_input,
                                            d_wx, d_wo, d_gate_fast_raw, d_gate_slow_raw, d_threshold,
                                            terminal_d_fast, terminal_d_slow,
                                            terminal_d_previous_activity,
                                            batch_size, token_count, layer_index,
                                            accumulate_parameter_grads, 0);
}

int ama10_jepa_context_backward_terminal_f32(ama10_jepa_core_t *core, ama10_ocl_ctx_t *ctx,
                                              ama10_ocl_kernels_t *kernels,
                                              ama10_cl_mem_t input, ama10_cl_mem_t wx_f32, ama10_cl_mem_t wo_f32,
                                              ama10_cl_mem_t d_output, ama10_cl_mem_t d_input,
                                              ama10_cl_mem_t d_wx, ama10_cl_mem_t d_wo,
                                              ama10_cl_mem_t d_gate_fast_raw, ama10_cl_mem_t d_gate_slow_raw,
                                              ama10_cl_mem_t d_threshold,
                                              ama10_cl_mem_t terminal_d_fast, ama10_cl_mem_t terminal_d_slow,
                                              ama10_cl_mem_t terminal_d_previous_activity,
                                              int batch_size, int token_count, int layer_index,
                                              int accumulate_parameter_grads) {
    return jepa_context_backward_exact_impl(core, ctx, kernels, input, wx_f32, wo_f32, d_output, d_input,
                                            d_wx, d_wo, d_gate_fast_raw, d_gate_slow_raw, d_threshold,
                                            terminal_d_fast, terminal_d_slow,
                                            terminal_d_previous_activity,
                                            batch_size, token_count, layer_index,
                                            accumulate_parameter_grads, 1);
}

static uint16_t jepa_test_f32_to_bf16(float x) {
    union { float f; uint32_t u; } v;
    v.f = x;
    v.u += 0x7fffu + ((v.u >> 16) & 1u);
    return (uint16_t)(v.u >> 16);
}

static int jepa_fd_eval(ama10_jepa_core_t *core, ama10_ocl_ctx_t *ctx,
                        ama10_ocl_kernels_t *kernels, ama10_cl_mem_t d_input,
                        ama10_cl_mem_t d_wx, ama10_cl_mem_t d_wo, ama10_cl_mem_t d_output,
                        const float *input, const float *wx, const float *wo,
                        const float *gate_raw, const float *gate_slow_raw,
                        const float *threshold,
                        const float *fast, const float *slow,
                        const float *previous, const float *host_doutput,
                        int token_count, float *host_y, double *out_loss) {
    int rc;
    /* Every finite-difference point starts from an explicit host baseline.
       Updating host arrays alone is insufficient because OpenCL buffers keep
       their previous perturbations. */
    if (ama10_ocl_h2d(ctx, d_input, 0, input,
                      (size_t)token_count * AMA10_JEPA_CELL_NODES * sizeof(float)) != 0 ||
        ama10_ocl_h2d(ctx, d_wx, 0, wx,
                      (size_t)AMA10_JEPA_CELL_NODES * AMA10_JEPA_CELL_NODES * sizeof(float)) != 0 ||
        ama10_ocl_h2d(ctx, d_wo, 0, wo,
                      (size_t)AMA10_JEPA_CELL_NODES * AMA10_JEPA_GRAPH_NODES * sizeof(float)) != 0 ||
        ama10_ocl_h2d(ctx, core->gate_fast_raw, 0, gate_raw,
                      (size_t)core->layer_count * AMA10_JEPA_GRAPH_EDGES * sizeof(float)) != 0 ||
        ama10_ocl_h2d(ctx, core->gate_slow_raw, 0, gate_slow_raw,
                      (size_t)core->layer_count * AMA10_JEPA_GRAPH_EDGES * sizeof(float)) != 0 ||
        ama10_ocl_h2d(ctx, core->threshold, 0, threshold,
                      (size_t)core->layer_count * AMA10_JEPA_GRAPH_NODES * sizeof(float)) != 0 ||
        ama10_ocl_h2d(ctx, d_output, 0, host_doutput,
                      (size_t)token_count * AMA10_JEPA_CELL_NODES * sizeof(float)) != 0) return -1;
    rc = ama10_jepa_core_reset(core, ctx, 1);
    if (rc != 0) { fprintf(stderr, "[JEPA-BWD-FD] core reset rc=%d\n", rc); return -1; }
    rc = ama10_jepa_core_restore_state(core, ctx, 1, fast, slow, previous);
    if (rc != 0) { fprintf(stderr, "[JEPA-BWD-FD] restore state rc=%d\n", rc); return -1; }
    rc = ama10_jepa_context_forward_f32(core, ctx, kernels, d_input, d_wx, d_wo, d_output,
                                        1, token_count, 7, 0);
    if (rc != 0) { fprintf(stderr, "[JEPA-BWD-FD] context forward rc=%d\n", rc); return -1; }
    rc = ama10_ocl_d2h(ctx, host_y, d_output, 0,
                       (size_t)token_count * AMA10_JEPA_CELL_NODES * sizeof(float));
    if (rc != 0) { fprintf(stderr, "[JEPA-BWD-FD] output download rc=%d\n", rc); return -1; }
    *out_loss = 0.0;
    for (size_t i = 0; i < (size_t)token_count * AMA10_JEPA_CELL_NODES; ++i)
        *out_loss += (double)host_y[i] * (double)host_doutput[i];
    return 0;
}

static int jepa_terminal_fd_eval(ama10_jepa_core_t *core, ama10_ocl_ctx_t *ctx,
                                 ama10_ocl_kernels_t *kernels, ama10_cl_mem_t d_input,
                                 ama10_cl_mem_t d_wx, ama10_cl_mem_t d_wo, ama10_cl_mem_t d_output,
                                 const float *input, const float *wx, const float *wo,
                                 const float *gate_raw, const float *gate_slow_raw,
                                 const float *threshold,
                                 const float *fast, const float *slow, const float *previous,
                                 const float *terminal_fast, const float *terminal_slow,
                                 const float *terminal_previous, int token_count, int layer_index,
                                 float *final_fast, float *final_slow, float *final_previous,
                                 double *out_loss) {
    size_t edge_offset = (size_t)layer_index * (size_t)core->batch_capacity *
                         AMA10_SYN_EDGES * sizeof(float);
    size_t node_offset = (size_t)layer_index * (size_t)core->batch_capacity *
                         AMA10_SYN_NODES * sizeof(float);
    if (ama10_ocl_h2d(ctx, d_input, 0, input,
                      (size_t)token_count * AMA10_JEPA_CELL_NODES * sizeof(float)) != 0 ||
        ama10_ocl_h2d(ctx, d_wx, 0, wx,
                      (size_t)AMA10_JEPA_CELL_NODES * AMA10_JEPA_CELL_NODES * sizeof(float)) != 0 ||
        ama10_ocl_h2d(ctx, d_wo, 0, wo,
                      (size_t)AMA10_JEPA_CELL_NODES * AMA10_JEPA_GRAPH_NODES * sizeof(float)) != 0 ||
        ama10_ocl_h2d(ctx, core->gate_fast_raw, 0, gate_raw,
                      (size_t)core->layer_count * AMA10_JEPA_GRAPH_EDGES * sizeof(float)) != 0 ||
        ama10_ocl_h2d(ctx, core->gate_slow_raw, 0, gate_slow_raw,
                      (size_t)core->layer_count * AMA10_JEPA_GRAPH_EDGES * sizeof(float)) != 0 ||
        ama10_ocl_h2d(ctx, core->threshold, 0, threshold,
                      (size_t)core->layer_count * AMA10_JEPA_GRAPH_NODES * sizeof(float)) != 0 ||
        ama10_jepa_core_reset(core, ctx, 1) != 0 ||
        ama10_jepa_core_restore_state(core, ctx, 1, fast, slow, previous) != 0 ||
        ama10_jepa_context_forward_f32(core, ctx, kernels, d_input, d_wx, d_wo, d_output,
                                       1, token_count, layer_index, 0) != 0 ||
        ama10_ocl_d2h(ctx, final_fast, core->state_fast, edge_offset,
                      AMA10_SYN_EDGES * sizeof(float)) != 0 ||
        ama10_ocl_d2h(ctx, final_slow, core->state_slow, edge_offset,
                      AMA10_SYN_EDGES * sizeof(float)) != 0 ||
        ama10_ocl_d2h(ctx, final_previous, core->previous_activity, node_offset,
                      AMA10_SYN_NODES * sizeof(float)) != 0) return -1;
    double loss = 0.0;
    for (int e = 0; e < AMA10_SYN_EDGES; ++e)
        loss += (double)terminal_fast[e] * final_fast[e] +
                (double)terminal_slow[e] * final_slow[e];
    for (int n = 0; n < AMA10_SYN_NODES; ++n)
        loss += (double)terminal_previous[n] * final_previous[n];
    *out_loss = loss;
    return 0;
}

static int jepa_fd_check_activation_mask(ama10_jepa_core_t *core, ama10_ocl_ctx_t *ctx,
                                         int layer_index, int token_count,
                                         const unsigned char *baseline_mask,
                                         float *activity_scratch) {
    size_t count = (size_t)token_count * AMA10_JEPA_GRAPH_NODES;
    size_t cache_base = (size_t)layer_index * (size_t)core->batch_capacity *
                        (size_t)core->token_capacity * AMA10_JEPA_GRAPH_NODES * sizeof(float);
    if (ama10_ocl_d2h(ctx, activity_scratch, core->training_activity_cache,
                      cache_base, count * sizeof(float)) != 0) return -1;
    for (size_t i = 0; i < count; ++i) {
        unsigned char active = activity_scratch[i] > 0.0f ? 1U : 0U;
        if (active != baseline_mask[i]) {
            fprintf(stderr, "[JEPA-T35-TERM-SLOW-INPUT-MASK] activation branch changed row=%zu node=%zu baseline=%u perturbed=%u\n",
                    i / AMA10_JEPA_GRAPH_NODES, i % AMA10_JEPA_GRAPH_NODES,
                    (unsigned)baseline_mask[i], (unsigned)active);
            return -2;
        }
    }
    return 0;
}

int ama10_jepa_core_backward_self_test(ama10_ocl_ctx_t *ctx, ama10_ocl_kernels_t *kernels,
                                       double *out_max_relative_error,
                                       double *out_max_absolute_error) {
    enum { D = AMA10_JEPA_CELL_NODES, N = AMA10_JEPA_GRAPH_NODES, T = 35,
           E = AMA10_JEPA_GRAPH_EDGES, L = 16, TEST_LAYER = 7,
           TARGET_CIRCUIT = AMA10_JEPA_CELL_NODES + 48 + 1 };
    ama10_synaptic_graph_t graph;
    ama10_jepa_core_t core;
    ama10_cl_mem_t d_input = NULL, d_wx = NULL, d_wo = NULL, d_output = NULL;
    ama10_cl_mem_t d_doutput = NULL, d_dinput = NULL, d_dwx = NULL, d_dwo = NULL;
    ama10_cl_mem_t d_dgate_fast = NULL, d_dgate_slow = NULL, d_dthreshold = NULL;
    ama10_cl_mem_t d_terminal_fast = NULL, d_terminal_slow = NULL, d_terminal_previous = NULL;
    float *input = NULL, *wx = NULL, *wo = NULL, *doutput = NULL, *host_y = NULL;
    float *fast = NULL, *slow = NULL, *previous = NULL, *gate_raw = NULL, *gate_slow_raw = NULL, *threshold = NULL;
    float *initial_gradient_fast = NULL, *initial_gradient_slow = NULL, *initial_gradient_previous = NULL;
    float *terminal_fast = NULL, *terminal_slow = NULL, *terminal_previous = NULL;
    float *final_fast = NULL, *final_slow = NULL, *final_previous = NULL;
    unsigned char *branch_activation_mask = NULL;
    float *branch_activity_probe = NULL;
    double rel_max = 0.0, abs_max = 0.0;
    int relay = -1, status = -1;
    int old_force_portable = 0, restore_force_portable = 0;
    memset(&graph, 0, sizeof(graph));
    memset(&core, 0, sizeof(core));
    if (out_max_relative_error) *out_max_relative_error = INFINITY;
    if (out_max_absolute_error) *out_max_absolute_error = INFINITY;
    if (!ctx || !ctx->initialized || !kernels || !kernels->k_jepa_context_bwd_nodes ||
        !kernels->k_jepa_context_bwd_gates || !kernels->k_jepa_reduce_batch) return -1;
    if (ama10_synaptic_graph_build(&graph) != 0) return -2;
    for (int e = 0; e < E; ++e)
        if (graph.source[e] == AMA10_JEPA_CELL_NODES + AMA10_SYN_MICRO_HUBS &&
            graph.target[e] == TARGET_CIRCUIT) { relay = e; break; }
    if (relay < 0) goto cleanup;

    input = (float *)malloc((size_t)T * D * sizeof(float));
    wx = (float *)calloc((size_t)D * D, sizeof(float));
    wo = (float *)calloc((size_t)D * N, sizeof(float));
    doutput = (float *)calloc((size_t)T * D, sizeof(float));
    host_y = (float *)malloc((size_t)T * D * sizeof(float));
    fast = (float *)calloc((size_t)L * E, sizeof(float));
    slow = (float *)calloc((size_t)L * E, sizeof(float));
    previous = (float *)calloc((size_t)L * N, sizeof(float));
    gate_raw = (float *)calloc((size_t)L * E, sizeof(float));
    gate_slow_raw = (float *)calloc((size_t)L * E, sizeof(float));
    threshold = (float *)calloc((size_t)L * N, sizeof(float));
    initial_gradient_fast = (float *)malloc((size_t)E * sizeof(float));
    initial_gradient_slow = (float *)malloc((size_t)E * sizeof(float));
    initial_gradient_previous = (float *)malloc((size_t)N * sizeof(float));
    terminal_fast = (float *)calloc((size_t)E, sizeof(float));
    terminal_slow = (float *)calloc((size_t)E, sizeof(float));
    terminal_previous = (float *)calloc((size_t)N, sizeof(float));
    final_fast = (float *)malloc((size_t)E * sizeof(float));
    final_slow = (float *)malloc((size_t)E * sizeof(float));
    final_previous = (float *)malloc((size_t)N * sizeof(float));
    branch_activation_mask = (unsigned char *)malloc((size_t)T * N);
    branch_activity_probe = (float *)malloc((size_t)T * N * sizeof(float));
    if (!input || !wx || !wo || !doutput || !host_y || !fast || !slow || !previous || !gate_raw || !gate_slow_raw || !threshold) goto cleanup;
    if (!initial_gradient_fast || !initial_gradient_slow || !initial_gradient_previous ||
        !terminal_fast || !terminal_slow || !terminal_previous ||
        !final_fast || !final_slow || !final_previous ||
        !branch_activation_mask || !branch_activity_probe) goto cleanup;
    for (int t = 0; t < T; ++t) for (int d = 0; d < D; ++d) {
        input[(size_t)t * D + d] = 0.35f + 0.10f * sinf((float)(d + 1 + t) * 0.023f);
        wx[(size_t)d * D + d] = 0.5f;
    }
    wo[TARGET_CIRCUIT] = 1.0f; /* row zero reads the circuit relay target */
    doutput[0] = 0.25f;
    if (T > 34) {
        doutput[(size_t)31 * D] = 0.125f;
        doutput[(size_t)32 * D] = 0.250f;
        doutput[(size_t)33 * D] = 0.500f;
        doutput[(size_t)34 * D] = 1.000f;
    }
    else if (T > 1) doutput[D] = 0.50f;
    fast[(size_t)TEST_LAYER * E + (size_t)relay] = 0.60f;
    slow[(size_t)TEST_LAYER * E + (size_t)relay] = 0.40f;
    previous[(size_t)TEST_LAYER * N + AMA10_JEPA_CELL_NODES + AMA10_SYN_MICRO_HUBS] = 1.0f;
    terminal_fast[relay] = 0.7f;
    terminal_slow[relay] = -0.35f;
    terminal_previous[AMA10_JEPA_CELL_NODES + AMA10_SYN_MICRO_HUBS] = 0.25f;
    if (ama10_jepa_core_init(&core, ctx, &graph, 1, T, D, L) != 0 ||
        ama10_jepa_core_enable_training_cache(&core, ctx, 1) != 0) goto cleanup;

#define JFD_ALLOC(dst, count, type) do { dst = ama10_ocl_alloc(ctx, (size_t)(count) * sizeof(type)); if (!(dst)) goto cleanup; } while (0)
    JFD_ALLOC(d_input, (size_t)T * D, float); JFD_ALLOC(d_wx, (size_t)D * D, float);
    JFD_ALLOC(d_wo, (size_t)D * N, float); JFD_ALLOC(d_output, (size_t)T * D, float);
    JFD_ALLOC(d_doutput, (size_t)T * D, float); JFD_ALLOC(d_dinput, (size_t)T * D, float);
    JFD_ALLOC(d_dwx, (size_t)D * D, float); JFD_ALLOC(d_dwo, (size_t)D * N, float);
    JFD_ALLOC(d_dgate_fast, E, float); JFD_ALLOC(d_dgate_slow, E, float);
    JFD_ALLOC(d_dthreshold, N, float);
    JFD_ALLOC(d_terminal_fast, E, float); JFD_ALLOC(d_terminal_slow, E, float);
    JFD_ALLOC(d_terminal_previous, N, float);
#undef JFD_ALLOC
    if (ama10_ocl_h2d(ctx, d_input, 0, input, (size_t)T * D * sizeof(float)) != 0 ||
        ama10_ocl_h2d(ctx, d_wx, 0, wx, (size_t)D * D * sizeof(float)) != 0 ||
        ama10_ocl_h2d(ctx, d_wo, 0, wo, (size_t)D * N * sizeof(float)) != 0 ||
        ama10_ocl_h2d(ctx, d_doutput, 0, doutput, (size_t)T * D * sizeof(float)) != 0 ||
        ama10_ocl_h2d(ctx, core.gate_fast_raw, 0, gate_raw, (size_t)L * E * sizeof(float)) != 0 ||
        ama10_ocl_h2d(ctx, core.gate_slow_raw, 0, gate_slow_raw, (size_t)L * E * sizeof(float)) != 0 ||
        ama10_ocl_h2d(ctx, core.threshold, 0, threshold, (size_t)L * N * sizeof(float)) != 0 ||
        ama10_ocl_h2d(ctx, d_terminal_fast, 0, terminal_fast, (size_t)E * sizeof(float)) != 0 ||
        ama10_ocl_h2d(ctx, d_terminal_slow, 0, terminal_slow, (size_t)E * sizeof(float)) != 0 ||
        ama10_ocl_h2d(ctx, d_terminal_previous, 0, terminal_previous, (size_t)N * sizeof(float)) != 0) goto cleanup;

    old_force_portable = kernels->force_portable_gemm;
    kernels->force_portable_gemm = 1;
    restore_force_portable = 1;
    {
        double loss = 0.0;
        int forward_rc = jepa_fd_eval(&core, ctx, kernels, d_input, d_wx, d_wo, d_output, input, wx, wo, gate_raw, gate_slow_raw, threshold, fast, slow, previous, doutput, T, host_y, &loss);
        int backward_rc = forward_rc == 0 && fabs(loss) >= 1.0e-4f ?
            ama10_jepa_context_backward_f32(&core, ctx, kernels, d_input, d_wx, d_wo,
                                            d_doutput, d_dinput, d_dwx, d_dwo,
                                            d_dgate_fast, d_dgate_slow, d_dthreshold,
                                            1, T, TEST_LAYER, 0) : -100;
        if (forward_rc != 0 || fabs(loss) < 1.0e-4f || backward_rc != 0) {
            fprintf(stderr, "[JEPA-BWD-SELF-TEST] setup failed forward=%d backward=%d loss=%.7g\n",
                    forward_rc, backward_rc, loss);
            goto cleanup;
        }
    }
    if (ama10_jepa_core_save_initial_gradients(&core, ctx, TEST_LAYER, 1,
            initial_gradient_fast, initial_gradient_slow,
            initial_gradient_previous) != 0) goto cleanup;

    {
        const float eps = 1.0e-3f;
        const size_t wx_index = (size_t)64 * D + 64; /* cell 64 contributes to circuit hub 817 */
        const int initial_source = AMA10_JEPA_CELL_NODES + AMA10_SYN_MICRO_HUBS;
        const size_t initial_edge_off = (size_t)TEST_LAYER * E + (size_t)relay;
        const size_t initial_source_off = (size_t)TEST_LAYER * N + (size_t)initial_source;
        float analytic[7], numeric[7];
        double plus, minus;
        if (ama10_ocl_d2h(ctx, &analytic[0], d_dwx, wx_index * sizeof(float), sizeof(float)) != 0 ||
            ama10_ocl_d2h(ctx, &analytic[1], d_dwo, (size_t)TARGET_CIRCUIT * sizeof(float), sizeof(float)) != 0 ||
            ama10_ocl_d2h(ctx, &analytic[2], d_dgate_fast, (size_t)relay * sizeof(float), sizeof(float)) != 0 ||
            ama10_ocl_d2h(ctx, &analytic[3], d_dthreshold, (size_t)TARGET_CIRCUIT * sizeof(float), sizeof(float)) != 0) goto cleanup;
        analytic[4] = initial_gradient_fast[relay];
        analytic[5] = initial_gradient_slow[relay];
        analytic[6] = initial_gradient_previous[initial_source];

        wx[wx_index] = 0.5f + eps;
        if (ama10_ocl_h2d(ctx, d_wx, 0, wx, (size_t)D * D * sizeof(float)) != 0 ||
            jepa_fd_eval(&core, ctx, kernels, d_input, d_wx, d_wo, d_output, input, wx, wo, gate_raw, gate_slow_raw, threshold, fast, slow, previous, doutput, T, host_y, &plus) != 0) goto cleanup;
        wx[wx_index] = 0.5f - eps;
        if (ama10_ocl_h2d(ctx, d_wx, 0, wx, (size_t)D * D * sizeof(float)) != 0 ||
            jepa_fd_eval(&core, ctx, kernels, d_input, d_wx, d_wo, d_output, input, wx, wo, gate_raw, gate_slow_raw, threshold, fast, slow, previous, doutput, T, host_y, &minus) != 0) goto cleanup;
        numeric[0] = (plus - minus) / (2.0f * eps); wx[wx_index] = 0.5f;

        wo[TARGET_CIRCUIT] = 1.0f + eps;
        if (ama10_ocl_h2d(ctx, d_wo, 0, wo, (size_t)D * N * sizeof(float)) != 0 ||
            jepa_fd_eval(&core, ctx, kernels, d_input, d_wx, d_wo, d_output, input, wx, wo, gate_raw, gate_slow_raw, threshold, fast, slow, previous, doutput, T, host_y, &plus) != 0) goto cleanup;
        wo[TARGET_CIRCUIT] = 1.0f - eps;
        if (ama10_ocl_h2d(ctx, d_wo, 0, wo, (size_t)D * N * sizeof(float)) != 0 ||
            jepa_fd_eval(&core, ctx, kernels, d_input, d_wx, d_wo, d_output, input, wx, wo, gate_raw, gate_slow_raw, threshold, fast, slow, previous, doutput, T, host_y, &minus) != 0) goto cleanup;
        numeric[1] = (plus - minus) / (2.0f * eps); wo[TARGET_CIRCUIT] = 1.0f;

        size_t gate_off = (size_t)TEST_LAYER * E + (size_t)relay;
        float gate_y0_plus = 0.0f;
        gate_raw[gate_off] = eps;
        if (ama10_ocl_h2d(ctx, core.gate_fast_raw, 0, gate_raw, (size_t)L * E * sizeof(float)) != 0 ||
            jepa_fd_eval(&core, ctx, kernels, d_input, d_wx, d_wo, d_output, input, wx, wo, gate_raw, gate_slow_raw, threshold, fast, slow, previous, doutput, T, host_y, &plus) != 0) goto cleanup;
        gate_y0_plus = host_y[0];
        gate_raw[gate_off] = -eps;
        if (ama10_ocl_h2d(ctx, core.gate_fast_raw, 0, gate_raw, (size_t)L * E * sizeof(float)) != 0 ||
            jepa_fd_eval(&core, ctx, kernels, d_input, d_wx, d_wo, d_output, input, wx, wo, gate_raw, gate_slow_raw, threshold, fast, slow, previous, doutput, T, host_y, &minus) != 0) goto cleanup;
        numeric[2] = (plus - minus) / (2.0f * eps); gate_raw[gate_off] = 0.0f;
        fprintf(stderr, "[JEPA-BWD-FD-DIAG] gate plus=% .12e minus=% .12e diff=% .12e y0+=%.12e y0-=%.12e\n",
                plus, minus, plus-minus, gate_y0_plus, host_y[0]);

        size_t threshold_off = (size_t)TEST_LAYER * N + (size_t)TARGET_CIRCUIT;
        threshold[threshold_off] = eps;
        if (ama10_ocl_h2d(ctx, core.threshold, 0, threshold, (size_t)L * N * sizeof(float)) != 0 ||
            jepa_fd_eval(&core, ctx, kernels, d_input, d_wx, d_wo, d_output, input, wx, wo, gate_raw, gate_slow_raw, threshold, fast, slow, previous, doutput, T, host_y, &plus) != 0) goto cleanup;
        threshold[threshold_off] = -eps;
        if (ama10_ocl_h2d(ctx, core.threshold, 0, threshold, (size_t)L * N * sizeof(float)) != 0 ||
            jepa_fd_eval(&core, ctx, kernels, d_input, d_wx, d_wo, d_output, input, wx, wo, gate_raw, gate_slow_raw, threshold, fast, slow, previous, doutput, T, host_y, &minus) != 0) goto cleanup;
        numeric[3] = (plus - minus) / (2.0f * eps); threshold[threshold_off] = 0.0f;

        fast[initial_edge_off] += eps;
        if (jepa_fd_eval(&core, ctx, kernels, d_input, d_wx, d_wo, d_output, input, wx, wo, gate_raw, gate_slow_raw, threshold, fast, slow, previous, doutput, T, host_y, &plus) != 0) goto cleanup;
        fast[initial_edge_off] -= 2.0f * eps;
        if (jepa_fd_eval(&core, ctx, kernels, d_input, d_wx, d_wo, d_output, input, wx, wo, gate_raw, gate_slow_raw, threshold, fast, slow, previous, doutput, T, host_y, &minus) != 0) goto cleanup;
        numeric[4] = (plus - minus) / (2.0f * eps); fast[initial_edge_off] += eps;

        slow[initial_edge_off] += eps;
        if (jepa_fd_eval(&core, ctx, kernels, d_input, d_wx, d_wo, d_output, input, wx, wo, gate_raw, gate_slow_raw, threshold, fast, slow, previous, doutput, T, host_y, &plus) != 0) goto cleanup;
        slow[initial_edge_off] -= 2.0f * eps;
        if (jepa_fd_eval(&core, ctx, kernels, d_input, d_wx, d_wo, d_output, input, wx, wo, gate_raw, gate_slow_raw, threshold, fast, slow, previous, doutput, T, host_y, &minus) != 0) goto cleanup;
        numeric[5] = (plus - minus) / (2.0f * eps); slow[initial_edge_off] += eps;

        previous[initial_source_off] += eps;
        if (jepa_fd_eval(&core, ctx, kernels, d_input, d_wx, d_wo, d_output, input, wx, wo, gate_raw, gate_slow_raw, threshold, fast, slow, previous, doutput, T, host_y, &plus) != 0) goto cleanup;
        previous[initial_source_off] -= 2.0f * eps;
        if (jepa_fd_eval(&core, ctx, kernels, d_input, d_wx, d_wo, d_output, input, wx, wo, gate_raw, gate_slow_raw, threshold, fast, slow, previous, doutput, T, host_y, &minus) != 0) goto cleanup;
        numeric[6] = (plus - minus) / (2.0f * eps); previous[initial_source_off] += eps;

        for (int i = 0; i < 7; ++i) {
            double ae = fabs((double)analytic[i] - (double)numeric[i]);
            double re = ae / fmax(1.0e-5, fmax(fabs((double)analytic[i]), fabs((double)numeric[i])));
            if (fabs((double)analytic[i]) < 1.0e-6 || fabs((double)numeric[i]) < 1.0e-6) {
                fprintf(stderr, "[JEPA-BWD-FD] degenerate component %d analytic=% .7e numeric=% .7e\n",
                        i, analytic[i], numeric[i]);
                goto cleanup;
            }
            if (ae > abs_max) abs_max = ae;
            if (re > rel_max) rel_max = re;
            printf("  [JEPA-BWD-FD] %s analytic=% .7e finite_diff=% .7e abs=%.3e rel=%.3e\n",
                   i == 0 ? "Wx[64,64]" : i == 1 ? "Wo[0,relay]" : i == 2 ? "gate_fast[relay]" :
                   i == 3 ? "threshold[relay]" : i == 4 ? "initial_fast[relay]" :
                   i == 5 ? "initial_slow[relay]" : "initial_previous[source]",
                   analytic[i], numeric[i], ae, re);
        }
    }
    {
        const float eps = 5.0e-2f;
        const int initial_source = AMA10_JEPA_CELL_NODES + AMA10_SYN_MICRO_HUBS;
        const size_t initial_edge_off = (size_t)TEST_LAYER * E + (size_t)relay;
        const size_t initial_source_off = (size_t)TEST_LAYER * N + (size_t)initial_source;
        const size_t input_index = 0u;
        float analytic[5], numeric[5];
        double plus, minus;
        terminal_fast[relay] = 70.0f;
        terminal_slow[relay] = -35.0f;
        terminal_previous[initial_source] = 25.0f;
        if (ama10_ocl_h2d(ctx, d_terminal_fast, 0, terminal_fast, (size_t)E * sizeof(float)) != 0 ||
            ama10_ocl_h2d(ctx, d_terminal_slow, 0, terminal_slow, (size_t)E * sizeof(float)) != 0 ||
            ama10_ocl_h2d(ctx, d_terminal_previous, 0, terminal_previous, (size_t)N * sizeof(float)) != 0)
            goto cleanup;
        if (ama10_ocl_zero(ctx, d_doutput, 0, (size_t)T * D * sizeof(float)) != 0 ||
            ama10_jepa_core_reset(&core, ctx, 1) != 0 ||
            ama10_jepa_core_restore_state(&core, ctx, 1, fast, slow, previous) != 0 ||
            ama10_jepa_context_forward_f32(&core, ctx, kernels, d_input, d_wx, d_wo, d_output,
                                           1, T, TEST_LAYER, 0) != 0 ||
            ama10_jepa_context_backward_terminal_f32(&core, ctx, kernels,
                d_input, d_wx, d_wo, d_doutput, d_dinput, d_dwx, d_dwo,
                d_dgate_fast, d_dgate_slow, d_dthreshold,
                d_terminal_fast, d_terminal_slow, d_terminal_previous,
                1, T, TEST_LAYER, 0) != 0 ||
            ama10_jepa_core_save_initial_gradients(&core, ctx, TEST_LAYER, 1,
                initial_gradient_fast, initial_gradient_slow,
                initial_gradient_previous) != 0 ||
            ama10_ocl_d2h(ctx, &analytic[0], d_dgate_fast,
                          (size_t)relay * sizeof(float), sizeof(float)) != 0 ||
            ama10_ocl_d2h(ctx, &analytic[4], d_dinput, input_index * sizeof(float), sizeof(float)) != 0)
            goto cleanup;
        analytic[1] = initial_gradient_fast[relay];
        analytic[2] = initial_gradient_slow[relay];
        analytic[3] = initial_gradient_previous[initial_source];

        gate_raw[initial_edge_off] += eps;
        if (ama10_ocl_h2d(ctx, core.gate_fast_raw, 0, gate_raw, (size_t)L * E * sizeof(float)) != 0 ||
            jepa_terminal_fd_eval(&core, ctx, kernels, d_input, d_wx, d_wo, d_output,
                input, wx, wo, gate_raw, gate_slow_raw, threshold,
                fast, slow, previous, terminal_fast, terminal_slow, terminal_previous,
                T, TEST_LAYER, final_fast, final_slow, final_previous, &plus) != 0) goto cleanup;
        gate_raw[initial_edge_off] -= 2.0f * eps;
        if (ama10_ocl_h2d(ctx, core.gate_fast_raw, 0, gate_raw, (size_t)L * E * sizeof(float)) != 0 ||
            jepa_terminal_fd_eval(&core, ctx, kernels, d_input, d_wx, d_wo, d_output,
                input, wx, wo, gate_raw, gate_slow_raw, threshold,
                fast, slow, previous, terminal_fast, terminal_slow, terminal_previous,
                T, TEST_LAYER, final_fast, final_slow, final_previous, &minus) != 0) goto cleanup;
        numeric[0] = (plus - minus) / (2.0f * eps); gate_raw[initial_edge_off] += eps;
        if (ama10_ocl_h2d(ctx, core.gate_fast_raw, 0, gate_raw, (size_t)L * E * sizeof(float)) != 0) goto cleanup;

        fast[initial_edge_off] += eps;
        if (jepa_terminal_fd_eval(&core, ctx, kernels, d_input, d_wx, d_wo, d_output,
                input, wx, wo, gate_raw, gate_slow_raw, threshold,
                fast, slow, previous, terminal_fast, terminal_slow, terminal_previous,
                T, TEST_LAYER, final_fast, final_slow, final_previous, &plus) != 0) goto cleanup;
        fast[initial_edge_off] -= 2.0f * eps;
        if (jepa_terminal_fd_eval(&core, ctx, kernels, d_input, d_wx, d_wo, d_output,
                input, wx, wo, gate_raw, gate_slow_raw, threshold,
                fast, slow, previous, terminal_fast, terminal_slow, terminal_previous,
                T, TEST_LAYER, final_fast, final_slow, final_previous, &minus) != 0) goto cleanup;
        numeric[1] = (plus - minus) / (2.0f * eps); fast[initial_edge_off] += eps;

        slow[initial_edge_off] += eps;
        if (jepa_terminal_fd_eval(&core, ctx, kernels, d_input, d_wx, d_wo, d_output,
                input, wx, wo, gate_raw, gate_slow_raw, threshold,
                fast, slow, previous, terminal_fast, terminal_slow, terminal_previous,
                T, TEST_LAYER, final_fast, final_slow, final_previous, &plus) != 0) goto cleanup;
        slow[initial_edge_off] -= 2.0f * eps;
        if (jepa_terminal_fd_eval(&core, ctx, kernels, d_input, d_wx, d_wo, d_output,
                input, wx, wo, gate_raw, gate_slow_raw, threshold,
                fast, slow, previous, terminal_fast, terminal_slow, terminal_previous,
                T, TEST_LAYER, final_fast, final_slow, final_previous, &minus) != 0) goto cleanup;
        numeric[2] = (plus - minus) / (2.0f * eps); slow[initial_edge_off] += eps;

        previous[initial_source_off] += eps;
        if (jepa_terminal_fd_eval(&core, ctx, kernels, d_input, d_wx, d_wo, d_output,
                input, wx, wo, gate_raw, gate_slow_raw, threshold,
                fast, slow, previous, terminal_fast, terminal_slow, terminal_previous,
                T, TEST_LAYER, final_fast, final_slow, final_previous, &plus) != 0) goto cleanup;
        previous[initial_source_off] -= 2.0f * eps;
        if (jepa_terminal_fd_eval(&core, ctx, kernels, d_input, d_wx, d_wo, d_output,
                input, wx, wo, gate_raw, gate_slow_raw, threshold,
                fast, slow, previous, terminal_fast, terminal_slow, terminal_previous,
                T, TEST_LAYER, final_fast, final_slow, final_previous, &minus) != 0) goto cleanup;
        numeric[3] = (plus - minus) / (2.0f * eps); previous[initial_source_off] += eps;

        input[input_index] += eps;
        if (ama10_ocl_h2d(ctx, d_input, 0, input, (size_t)T * D * sizeof(float)) != 0 ||
            jepa_terminal_fd_eval(&core, ctx, kernels, d_input, d_wx, d_wo, d_output,
                input, wx, wo, gate_raw, gate_slow_raw, threshold,
                fast, slow, previous, terminal_fast, terminal_slow, terminal_previous,
                T, TEST_LAYER, final_fast, final_slow, final_previous, &plus) != 0) goto cleanup;
        input[input_index] -= 2.0f * eps;
        if (ama10_ocl_h2d(ctx, d_input, 0, input, (size_t)T * D * sizeof(float)) != 0 ||
            jepa_terminal_fd_eval(&core, ctx, kernels, d_input, d_wx, d_wo, d_output,
                input, wx, wo, gate_raw, gate_slow_raw, threshold,
                fast, slow, previous, terminal_fast, terminal_slow, terminal_previous,
                T, TEST_LAYER, final_fast, final_slow, final_previous, &minus) != 0) goto cleanup;
        numeric[4] = (plus - minus) / (2.0f * eps); input[input_index] += eps;
        if (ama10_ocl_h2d(ctx, d_input, 0, input, (size_t)T * D * sizeof(float)) != 0) goto cleanup;

        for (int i = 0; i < 5; ++i) {
            double ae = fabs((double)analytic[i] - (double)numeric[i]);
            double re = ae / fmax(1.0e-5, fmax(fabs((double)analytic[i]), fabs((double)numeric[i])));
            if (fabs((double)analytic[i]) < 1.0e-6 && fabs((double)numeric[i]) < 1.0e-6) continue;
            if (fabs((double)analytic[i]) < 1.0e-6 || fabs((double)numeric[i]) < 1.0e-6) {
                fprintf(stderr, "[JEPA-TERM-BPTT-FD] degenerate component %d analytic=% .7e numeric=% .7e\n",
                        i, analytic[i], numeric[i]);
                goto cleanup;
            }
            if (ae > abs_max) abs_max = ae;
            if (re > rel_max) rel_max = re;
            printf("  [JEPA-TERM-BPTT-FD] %s analytic=% .7e finite_diff=% .7e abs=%.3e rel=%.3e\n",
                   i == 0 ? "gate_fast[relay]" : i == 1 ? "initial_fast[relay]" :
                   i == 2 ? "initial_slow[relay]" : i == 3 ? "initial_previous[source]" : "input[t0,0]",
                   analytic[i], numeric[i], ae, re);
        }
    }
    /* Exercise each terminal-state cotangent independently across both replay
       chunks. Each branch checks its matching initial-state gradient plus the
       input gradient induced by the entire T=35 recurrence. */
    {
        const float eps = 1.0e-2f;
        const int initial_source = AMA10_JEPA_CELL_NODES + AMA10_SYN_MICRO_HUBS;
        const size_t initial_edge_off = (size_t)TEST_LAYER * E + (size_t)relay;
        const size_t initial_source_off = (size_t)TEST_LAYER * N + (size_t)initial_source;
        for (int branch = 0; branch < 3; ++branch) {
            float analytic_state, analytic_input;
            double plus, minus, numeric_state, numeric_input;
            memset(terminal_fast, 0, (size_t)E * sizeof(float));
            memset(terminal_slow, 0, (size_t)E * sizeof(float));
            memset(terminal_previous, 0, (size_t)N * sizeof(float));
            if (branch == 0) terminal_fast[relay] = 70.0f;
            else if (branch == 1) terminal_slow[relay] = -35.0f;
            else terminal_previous[initial_source] = 25.0f;
            if (ama10_ocl_h2d(ctx, d_terminal_fast, 0, terminal_fast, (size_t)E * sizeof(float)) != 0 ||
                ama10_ocl_h2d(ctx, d_terminal_slow, 0, terminal_slow, (size_t)E * sizeof(float)) != 0 ||
                ama10_ocl_h2d(ctx, d_terminal_previous, 0, terminal_previous, (size_t)N * sizeof(float)) != 0 ||
                ama10_ocl_zero(ctx, d_doutput, 0, (size_t)T * D * sizeof(float)) != 0 ||
                ama10_jepa_core_reset(&core, ctx, 1) != 0 ||
                ama10_jepa_core_restore_state(&core, ctx, 1, fast, slow, previous) != 0 ||
                ama10_jepa_context_forward_f32(&core, ctx, kernels, d_input, d_wx, d_wo, d_output,
                                               1, T, TEST_LAYER, 0) != 0 ||
                ama10_jepa_context_backward_terminal_f32(&core, ctx, kernels,
                    d_input, d_wx, d_wo, d_doutput, d_dinput, d_dwx, d_dwo,
                    d_dgate_fast, d_dgate_slow, d_dthreshold,
                    d_terminal_fast, d_terminal_slow, d_terminal_previous,
                    1, T, TEST_LAYER, 0) != 0 ||
                ama10_jepa_core_save_initial_gradients(&core, ctx, TEST_LAYER, 1,
                    initial_gradient_fast, initial_gradient_slow,
                    initial_gradient_previous) != 0 ||
                ama10_ocl_d2h(ctx, &analytic_input, d_dinput, 0, sizeof(float)) != 0) goto cleanup;
            analytic_state = branch == 0 ? initial_gradient_fast[relay] :
                             branch == 1 ? initial_gradient_slow[relay] :
                                           initial_gradient_previous[initial_source];
            if (branch == 1) {
                size_t cache_base = (size_t)TEST_LAYER * (size_t)core.batch_capacity *
                                    (size_t)core.token_capacity * N * sizeof(float);
                size_t count = (size_t)T * N;
                size_t active_count = 0;
                if (ama10_ocl_d2h(ctx, branch_activity_probe, core.training_activity_cache,
                                  cache_base, count * sizeof(float)) != 0) goto cleanup;
                for (size_t i = 0; i < count; ++i) {
                    branch_activation_mask[i] = branch_activity_probe[i] > 0.0f ? 1U : 0U;
                    active_count += branch_activation_mask[i] != 0U;
                }
                printf("  [JEPA-T35-TERM-SLOW-INPUT-MASK] baseline active=%zu/%zu\n",
                       active_count, count);
            }

            if (branch == 0) fast[initial_edge_off] += eps;
            else if (branch == 1) slow[initial_edge_off] += eps;
            else previous[initial_source_off] += eps;
            if (jepa_terminal_fd_eval(&core, ctx, kernels, d_input, d_wx, d_wo, d_output,
                    input, wx, wo, gate_raw, gate_slow_raw, threshold,
                    fast, slow, previous, terminal_fast, terminal_slow, terminal_previous,
                    T, TEST_LAYER, final_fast, final_slow, final_previous, &plus) != 0)
                goto cleanup;
            if (branch == 0) fast[initial_edge_off] -= 2.0f * eps;
            else if (branch == 1) slow[initial_edge_off] -= 2.0f * eps;
            else previous[initial_source_off] -= 2.0f * eps;
            if (jepa_terminal_fd_eval(&core, ctx, kernels, d_input, d_wx, d_wo, d_output,
                    input, wx, wo, gate_raw, gate_slow_raw, threshold,
                    fast, slow, previous, terminal_fast, terminal_slow, terminal_previous,
                    T, TEST_LAYER, final_fast, final_slow, final_previous, &minus) != 0)
                goto cleanup;
            if (branch == 0) fast[initial_edge_off] += eps;
            else if (branch == 1) slow[initial_edge_off] += eps;
            else previous[initial_source_off] += eps;
            numeric_state = (plus - minus) / (2.0 * (double)eps);
            if (branch == 1) {
                static const float input_eps[] = { 1.0e-1f, 5.0e-2f, 2.0e-2f, 1.0e-2f };
                for (size_t ei = 0; ei < sizeof(input_eps) / sizeof(input_eps[0]); ++ei) {
                    float ieps = input_eps[ei];
                    input[0] += ieps;
                    if (jepa_terminal_fd_eval(&core, ctx, kernels, d_input, d_wx, d_wo, d_output,
                            input, wx, wo, gate_raw, gate_slow_raw, threshold,
                            fast, slow, previous, terminal_fast, terminal_slow, terminal_previous,
                            T, TEST_LAYER, final_fast, final_slow, final_previous, &plus) != 0 ||
                        jepa_fd_check_activation_mask(&core, ctx, TEST_LAYER, T,
                            branch_activation_mask, branch_activity_probe) != 0)
                        goto cleanup;
                    input[0] -= 2.0f * ieps;
                    if (jepa_terminal_fd_eval(&core, ctx, kernels, d_input, d_wx, d_wo, d_output,
                            input, wx, wo, gate_raw, gate_slow_raw, threshold,
                            fast, slow, previous, terminal_fast, terminal_slow, terminal_previous,
                            T, TEST_LAYER, final_fast, final_slow, final_previous, &minus) != 0 ||
                        jepa_fd_check_activation_mask(&core, ctx, TEST_LAYER, T,
                            branch_activation_mask, branch_activity_probe) != 0)
                        goto cleanup;
                    input[0] += ieps;
                    {
                        double estimate = (plus - minus) / (2.0 * (double)ieps);
                        double abs_error = fabs((double)analytic_input - estimate);
                        double rel_error = abs_error / fmax(1.0e-6,
                            fmax(fabs((double)analytic_input), fabs(estimate)));
                        double scaled_error = abs_error / (1.0 + fabs((double)analytic_input));
                        printf("  [JEPA-T35-TERM-SLOW-INPUT-LADDER] eps=%.2e analytic=% .8e finite_diff=% .8e abs=%.3e scaled=%.3e rel=%.3e\n",
                               ieps, analytic_input, estimate, abs_error, scaled_error, rel_error);
                        if (ieps == 5.0e-2f) numeric_input = estimate;
                    }
                }
            } else {
                input[0] += eps;
                if (jepa_terminal_fd_eval(&core, ctx, kernels, d_input, d_wx, d_wo, d_output,
                        input, wx, wo, gate_raw, gate_slow_raw, threshold,
                        fast, slow, previous, terminal_fast, terminal_slow, terminal_previous,
                        T, TEST_LAYER, final_fast, final_slow, final_previous, &plus) != 0)
                    goto cleanup;
                input[0] -= 2.0f * eps;
                if (jepa_terminal_fd_eval(&core, ctx, kernels, d_input, d_wx, d_wo, d_output,
                        input, wx, wo, gate_raw, gate_slow_raw, threshold,
                        fast, slow, previous, terminal_fast, terminal_slow, terminal_previous,
                        T, TEST_LAYER, final_fast, final_slow, final_previous, &minus) != 0)
                    goto cleanup;
                input[0] += eps;
                numeric_input = (plus - minus) / (2.0 * (double)eps);
            }
            {
                double state_ae = fabs((double)analytic_state - numeric_state);
                double state_re = state_ae / fmax(1.0e-6,
                    fmax(fabs((double)analytic_state), fabs(numeric_state)));
                double input_ae = fabs((double)analytic_input - numeric_input);
                double input_re = input_ae / fmax(1.0e-6,
                    fmax(fabs((double)analytic_input), fabs(numeric_input)));
                double branch_re = fmax(state_re, input_re);
                if (!isfinite(numeric_state) || !isfinite(numeric_input) ||
                    fabs((double)analytic_state) < 1.0e-6 || fabs(numeric_state) < 1.0e-6 ||
                    fabs((double)analytic_input) < 1.0e-6 || fabs(numeric_input) < 1.0e-6)
                    goto cleanup;
                if (state_ae > abs_max) abs_max = state_ae;
                if (input_ae > abs_max) abs_max = input_ae;
                if (branch_re > rel_max) rel_max = branch_re;
                printf("  [JEPA-T35-TERM-%s-FD] initial analytic=% .8e finite_diff=% .8e rel=%.3e; input analytic=% .8e finite_diff=% .8e rel=%.3e\n",
                       branch == 0 ? "FAST" : branch == 1 ? "SLOW" : "PREVIOUS",
                       analytic_state, numeric_state, state_re,
                       analytic_input, numeric_input, input_re);
            }
        }
    }
    /* A terminal previous-activity cotangent has a direct temporal path even
       for a two-token trace. Measure it at three centered-difference scales;
       this branch is isolated from terminal fast/slow trace cotangents. */
    {
        static const float eps_values[] = { 1.0e-2f, 3.0e-3f, 1.0e-3f };
        const int short_T = 2;
        const int initial_source = AMA10_JEPA_CELL_NODES + AMA10_SYN_MICRO_HUBS;
        const size_t initial_source_off = (size_t)TEST_LAYER * N + (size_t)initial_source;
        float analytic;
        double plus, minus;
        memset(doutput, 0, (size_t)T * D * sizeof(float));
        memset(terminal_fast, 0, (size_t)E * sizeof(float));
        memset(terminal_slow, 0, (size_t)E * sizeof(float));
        memset(terminal_previous, 0, (size_t)N * sizeof(float));
        terminal_previous[initial_source] = 25.0f;
        if (ama10_ocl_h2d(ctx, d_terminal_fast, 0, terminal_fast, (size_t)E * sizeof(float)) != 0 ||
            ama10_ocl_h2d(ctx, d_terminal_slow, 0, terminal_slow, (size_t)E * sizeof(float)) != 0 ||
            ama10_ocl_h2d(ctx, d_terminal_previous, 0, terminal_previous, (size_t)N * sizeof(float)) != 0 ||
            ama10_ocl_h2d(ctx, d_doutput, 0, doutput, (size_t)T * D * sizeof(float)) != 0 ||
            ama10_jepa_core_reset(&core, ctx, 1) != 0 ||
            ama10_jepa_core_restore_state(&core, ctx, 1, fast, slow, previous) != 0 ||
            ama10_jepa_context_forward_f32(&core, ctx, kernels, d_input, d_wx, d_wo, d_output,
                                           1, short_T, TEST_LAYER, 0) != 0 ||
            ama10_jepa_context_backward_terminal_f32(&core, ctx, kernels,
                d_input, d_wx, d_wo, d_doutput, d_dinput, d_dwx, d_dwo,
                d_dgate_fast, d_dgate_slow, d_dthreshold,
                d_terminal_fast, d_terminal_slow, d_terminal_previous,
                1, short_T, TEST_LAYER, 0) != 0 ||
            ama10_jepa_core_save_initial_gradients(&core, ctx, TEST_LAYER, 1,
                initial_gradient_fast, initial_gradient_slow,
                initial_gradient_previous) != 0) goto cleanup;
        analytic = initial_gradient_previous[initial_source];
        for (size_t ei = 0; ei < sizeof(eps_values) / sizeof(eps_values[0]); ++ei) {
            float eps = eps_values[ei];
            previous[initial_source_off] += eps;
            if (jepa_terminal_fd_eval(&core, ctx, kernels, d_input, d_wx, d_wo, d_output,
                    input, wx, wo, gate_raw, gate_slow_raw, threshold,
                    fast, slow, previous, terminal_fast, terminal_slow, terminal_previous,
                    short_T, TEST_LAYER, final_fast, final_slow, final_previous, &plus) != 0)
                goto cleanup;
            previous[initial_source_off] -= 2.0f * eps;
            if (jepa_terminal_fd_eval(&core, ctx, kernels, d_input, d_wx, d_wo, d_output,
                    input, wx, wo, gate_raw, gate_slow_raw, threshold,
                    fast, slow, previous, terminal_fast, terminal_slow, terminal_previous,
                    short_T, TEST_LAYER, final_fast, final_slow, final_previous, &minus) != 0)
                goto cleanup;
            previous[initial_source_off] += eps;
            {
                double numeric = ((double)plus - (double)minus) / (2.0 * (double)eps);
                double ae = fabs((double)analytic - numeric);
                double re = ae / fmax(1.0e-6, fmax(fabs((double)analytic), fabs(numeric)));
                if (!isfinite(numeric) || fabs((double)analytic) < 1.0e-6 ||
                    fabs(numeric) < 1.0e-6) goto cleanup;
                if (ae > abs_max) abs_max = ae;
                if (re > rel_max) rel_max = re;
                printf("  [JEPA-T2-TERM-PREV-FD] eps=%.1e analytic=% .8e finite_diff=% .8e abs=%.3e rel=%.3e\n",
                       eps, analytic, numeric, ae, re);
            }
        }
    }
    if (out_max_relative_error) *out_max_relative_error = rel_max;
    if (out_max_absolute_error) *out_max_absolute_error = abs_max;
    status = rel_max <= 2.0e-2 ? 0 : -3;

cleanup:
    if (restore_force_portable) kernels->force_portable_gemm = old_force_portable;
    if (d_input) ama10_ocl_free(ctx, &d_input, (size_t)T * D * sizeof(float));
    if (d_wx) ama10_ocl_free(ctx, &d_wx, (size_t)D * D * sizeof(float));
    if (d_wo) ama10_ocl_free(ctx, &d_wo, (size_t)D * N * sizeof(float));
    if (d_output) ama10_ocl_free(ctx, &d_output, (size_t)T * D * sizeof(float));
    if (d_doutput) ama10_ocl_free(ctx, &d_doutput, (size_t)T * D * sizeof(float));
    if (d_dinput) ama10_ocl_free(ctx, &d_dinput, (size_t)T * D * sizeof(float));
    if (d_dwx) ama10_ocl_free(ctx, &d_dwx, (size_t)D * D * sizeof(float));
    if (d_dwo) ama10_ocl_free(ctx, &d_dwo, (size_t)D * N * sizeof(float));
    if (d_dgate_fast) ama10_ocl_free(ctx, &d_dgate_fast, E * sizeof(float));
    if (d_dgate_slow) ama10_ocl_free(ctx, &d_dgate_slow, E * sizeof(float));
    if (d_dthreshold) ama10_ocl_free(ctx, &d_dthreshold, N * sizeof(float));
    if (d_terminal_fast) ama10_ocl_free(ctx, &d_terminal_fast, E * sizeof(float));
    if (d_terminal_slow) ama10_ocl_free(ctx, &d_terminal_slow, E * sizeof(float));
    if (d_terminal_previous) ama10_ocl_free(ctx, &d_terminal_previous, N * sizeof(float));
    ama10_jepa_core_destroy(&core, ctx);
    ama10_synaptic_graph_destroy(&graph);
    free(input); free(wx); free(wo); free(doutput); free(host_y);
    free(fast); free(slow); free(previous); free(gate_raw); free(gate_slow_raw); free(threshold);
    free(initial_gradient_fast); free(initial_gradient_slow); free(initial_gradient_previous);
    free(terminal_fast); free(terminal_slow); free(terminal_previous);
    free(final_fast); free(final_slow); free(final_previous);
    free(branch_activation_mask); free(branch_activity_probe);
    return status;
}

int ama10_jepa_core_sequence_self_test(ama10_ocl_ctx_t *ctx, ama10_ocl_kernels_t *kernels,
                                       double *out_output_max_error,
                                       double *out_state_max_error,
                                       double *out_hub_min_sensitivity) {
    enum { D = AMA10_JEPA_CELL_NODES, T = 4, HALF = 2, L = 16, TEST_LAYER = 7 };
    ama10_synaptic_graph_t graph;
    ama10_jepa_core_t core;
    ama10_cl_mem_t d_input = NULL, d_chunk0 = NULL, d_chunk1 = NULL;
    ama10_cl_mem_t d_wx = NULL, d_wo = NULL, d_out_full = NULL, d_out_chunk = NULL;
    float *input = NULL, *out_full = NULL, *out_chunk = NULL;
    uint16_t *wx = NULL, *wo = NULL;
    float *full_fast = NULL, *full_slow = NULL, *full_prev = NULL;
    float *part_fast = NULL, *part_slow = NULL, *part_prev = NULL;
    size_t state_elems = (size_t)L * AMA10_SYN_EDGES;
    size_t state_nelems = (size_t)L * AMA10_SYN_NODES;
    double output_err = 0.0, state_err = 0.0;
    double hub_min_sensitivity = INFINITY;
    int status = -1;
    memset(&graph, 0, sizeof(graph));
    memset(&core, 0, sizeof(core));
    if (out_output_max_error) *out_output_max_error = INFINITY;
    if (out_state_max_error) *out_state_max_error = INFINITY;
    if (out_hub_min_sensitivity) *out_hub_min_sensitivity = INFINITY;
    if (!ctx || !ctx->initialized || !kernels || !kernels->k_jepa_context_seq) return -1;
    if (ama10_synaptic_graph_build(&graph) != 0) return -2;

    input = (float *)malloc((size_t)T * D * sizeof(float));
    out_full = (float *)malloc((size_t)T * D * sizeof(float));
    out_chunk = (float *)malloc((size_t)HALF * D * sizeof(float));
    wx = (uint16_t *)calloc((size_t)D * D, sizeof(uint16_t));
    wo = (uint16_t *)calloc((size_t)D * AMA10_SYN_NODES, sizeof(uint16_t));
    full_fast = (float *)malloc(state_elems * sizeof(float));
    full_slow = (float *)malloc(state_elems * sizeof(float));
    full_prev = (float *)malloc(state_nelems * sizeof(float));
    part_fast = (float *)malloc(state_elems * sizeof(float));
    part_slow = (float *)malloc(state_elems * sizeof(float));
    part_prev = (float *)malloc(state_nelems * sizeof(float));
    if (!input || !out_full || !out_chunk || !wx || !wo || !full_fast || !full_slow ||
        !full_prev || !part_fast || !part_slow || !part_prev) goto cleanup;

    for (int t = 0; t < T; ++t) for (int d = 0; d < D; ++d)
        input[(size_t)t * D + d] = 0.30f + 0.10f * sinf((float)(t + 1) * (float)(d + 1) * 0.017f);
    for (int d = 0; d < D; ++d) {
        wx[(size_t)d * D + d] = jepa_test_f32_to_bf16(0.5f);
        wo[(size_t)d * AMA10_SYN_NODES + d] = jepa_test_f32_to_bf16(1.0f);
    }
    if (ama10_jepa_core_init(&core, ctx, &graph, 1, T, D, L) != 0) goto cleanup;

#define JEPA_TEST_ALLOC(dst, bytes) do { dst = ama10_ocl_alloc(ctx, (bytes)); if (!(dst)) goto cleanup; } while (0)
    JEPA_TEST_ALLOC(d_input, (size_t)T * D * sizeof(float));
    JEPA_TEST_ALLOC(d_chunk0, (size_t)HALF * D * sizeof(float));
    JEPA_TEST_ALLOC(d_chunk1, (size_t)HALF * D * sizeof(float));
    JEPA_TEST_ALLOC(d_wx, (size_t)D * D * sizeof(uint16_t));
    JEPA_TEST_ALLOC(d_wo, (size_t)D * AMA10_SYN_NODES * sizeof(uint16_t));
    JEPA_TEST_ALLOC(d_out_full, (size_t)T * D * sizeof(float));
    JEPA_TEST_ALLOC(d_out_chunk, (size_t)HALF * D * sizeof(float));
#undef JEPA_TEST_ALLOC
    if (ama10_ocl_h2d(ctx, d_input, 0, input, (size_t)T * D * sizeof(float)) != 0 ||
        ama10_ocl_h2d(ctx, d_wx, 0, wx, (size_t)D * D * sizeof(uint16_t)) != 0 ||
        ama10_ocl_h2d(ctx, d_wo, 0, wo, (size_t)D * AMA10_SYN_NODES * sizeof(uint16_t)) != 0 ||
        ama10_ocl_copy_d2d(ctx, d_chunk0, 0, d_input, 0, (size_t)HALF * D * sizeof(float)) != 0 ||
        ama10_ocl_copy_d2d(ctx, d_chunk1, 0, d_input, (size_t)HALF * D * sizeof(float),
                           (size_t)HALF * D * sizeof(float)) != 0) goto cleanup;

    {
        int old_force_portable = kernels->force_portable_gemm;
        kernels->force_portable_gemm = 1;
        if (ama10_jepa_context_forward(&core, ctx, kernels, d_input, d_wx, d_wo, d_out_full,
                                       1, T, TEST_LAYER, 1) != 0 ||
            ama10_jepa_core_save_state(&core, ctx, 1, full_fast, full_slow, full_prev) != 0 ||
            ama10_ocl_d2h(ctx, out_full, d_out_full, 0, (size_t)T * D * sizeof(float)) != 0) {
            kernels->force_portable_gemm = old_force_portable;
            goto cleanup;
        }
        if (ama10_jepa_context_forward(&core, ctx, kernels, d_chunk0, d_wx, d_wo, d_out_chunk,
                                       1, HALF, TEST_LAYER, 1) != 0 ||
            ama10_ocl_d2h(ctx, out_chunk, d_out_chunk, 0, (size_t)HALF * D * sizeof(float)) != 0) {
            kernels->force_portable_gemm = old_force_portable;
            goto cleanup;
        }
        for (size_t i = 0; i < (size_t)HALF * D; ++i) {
            double d = fabs((double)out_full[i] - (double)out_chunk[i]);
            if (d > output_err) output_err = d;
        }
        if (ama10_jepa_core_save_state(&core, ctx, 1, part_fast, part_slow, part_prev) != 0 ||
            ama10_jepa_core_reset(&core, ctx, 1) != 0 ||
            ama10_jepa_core_restore_state(&core, ctx, 1, part_fast, part_slow, part_prev) != 0 ||
            ama10_jepa_context_forward(&core, ctx, kernels, d_chunk1, d_wx, d_wo, d_out_chunk,
                                       1, HALF, TEST_LAYER, 0) != 0 ||
            ama10_ocl_d2h(ctx, out_chunk, d_out_chunk, 0, (size_t)HALF * D * sizeof(float)) != 0 ||
            ama10_jepa_core_save_state(&core, ctx, 1, part_fast, part_slow, part_prev) != 0) {
            kernels->force_portable_gemm = old_force_portable;
            goto cleanup;
        }
        kernels->force_portable_gemm = old_force_portable;
    }
    for (size_t i = 0; i < (size_t)HALF * D; ++i) {
        double d1 = fabs((double)out_full[(size_t)HALF * D + i] - (double)out_chunk[i]);
        if (d1 > output_err) output_err = d1;
    }
    for (size_t i = 0; i < state_elems; ++i) {
        double df = fabs((double)full_fast[i] - (double)part_fast[i]);
        double ds = fabs((double)full_slow[i] - (double)part_slow[i]);
        if (df > state_err) state_err = df;
        if (ds > state_err) state_err = ds;
    }
    for (size_t i = 0; i < state_nelems; ++i) {
        double d = fabs((double)full_prev[i] - (double)part_prev[i]);
        if (d > state_err) state_err = d;
    }

    /* Verify cell->microhub, microhub->circuit, and circuit relay paths in the real kernel. */
    {
        int edge_ids[3] = {-1, -1, -1};
        int edge_source[3] = {0, AMA10_SYN_NEURONS, AMA10_SYN_NEURONS + AMA10_SYN_MICRO_HUBS};
        int edge_target[3] = {AMA10_SYN_NEURONS, AMA10_SYN_NEURONS + AMA10_SYN_MICRO_HUBS,
                              AMA10_SYN_NEURONS + AMA10_SYN_MICRO_HUBS + 1};
        memset(input, 0, (size_t)T * D * sizeof(float));
        memset(wx, 0, (size_t)D * D * sizeof(uint16_t));
        if (ama10_ocl_h2d(ctx, d_input, 0, input, (size_t)T * D * sizeof(float)) != 0 ||
            ama10_ocl_h2d(ctx, d_wx, 0, wx, (size_t)D * D * sizeof(uint16_t)) != 0) goto cleanup;
        for (int k = 0; k < 3; ++k) {
            for (int e = 0; e < AMA10_SYN_EDGES; ++e)
                if (graph.source[e] == edge_source[k] && graph.target[e] == edge_target[k]) { edge_ids[k] = e; break; }
            if (edge_ids[k] < 0) goto cleanup;
        }
        hub_min_sensitivity = INFINITY;
        for (int k = 0; k < 3; ++k) {
            memset(wo, 0, (size_t)D * AMA10_SYN_NODES * sizeof(uint16_t));
            wo[edge_target[k]] = jepa_test_f32_to_bf16(1.0f); /* output row 0 reads the selected hub */
            if (ama10_ocl_h2d(ctx, d_wo, 0, wo, (size_t)D * AMA10_SYN_NODES * sizeof(uint16_t)) != 0) goto cleanup;
            memset(full_fast, 0, state_elems * sizeof(float));
            memset(full_slow, 0, state_elems * sizeof(float));
            memset(full_prev, 0, state_nelems * sizeof(float));
            size_t eoff = (size_t)TEST_LAYER * AMA10_SYN_EDGES + (size_t)edge_ids[k];
            size_t noff = (size_t)TEST_LAYER * AMA10_SYN_NODES + (size_t)edge_source[k];
            full_fast[eoff] = 0.60f;
            full_slow[eoff] = 0.40f;
            full_prev[noff] = 1.0f;
            if (ama10_jepa_core_reset(&core, ctx, 1) != 0 ||
                ama10_jepa_core_restore_state(&core, ctx, 1, full_fast, full_slow, full_prev) != 0 ||
                ama10_jepa_context_forward(&core, ctx, kernels, d_input, d_wx, d_wo, d_out_chunk,
                                           1, 1, TEST_LAYER, 0) != 0 ||
                ama10_ocl_d2h(ctx, out_chunk, d_out_chunk, 0, (size_t)D * sizeof(float)) != 0) goto cleanup;
            double recurrent_output = out_chunk[0];
            if (ama10_jepa_context_forward(&core, ctx, kernels, d_input, d_wx, d_wo, d_out_chunk,
                                           1, 1, TEST_LAYER, 1) != 0 ||
                ama10_ocl_d2h(ctx, out_full, d_out_chunk, 0, (size_t)D * sizeof(float)) != 0) goto cleanup;
            double sensitivity = fabs(recurrent_output - (double)out_full[0]);
            if (sensitivity < hub_min_sensitivity) hub_min_sensitivity = sensitivity;
        }
    }
    if (out_output_max_error) *out_output_max_error = output_err;
    if (out_state_max_error) *out_state_max_error = state_err;
    if (out_hub_min_sensitivity) *out_hub_min_sensitivity = hub_min_sensitivity;
    status = (output_err <= 2.0e-5 && state_err <= 2.0e-6 && hub_min_sensitivity > 1.0e-3) ? 0 : -3;

cleanup:
    if (d_input) ama10_ocl_free(ctx, &d_input, (size_t)T * D * sizeof(float));
    if (d_chunk0) ama10_ocl_free(ctx, &d_chunk0, (size_t)HALF * D * sizeof(float));
    if (d_chunk1) ama10_ocl_free(ctx, &d_chunk1, (size_t)HALF * D * sizeof(float));
    if (d_wx) ama10_ocl_free(ctx, &d_wx, (size_t)D * D * sizeof(uint16_t));
    if (d_wo) ama10_ocl_free(ctx, &d_wo, (size_t)D * AMA10_SYN_NODES * sizeof(uint16_t));
    if (d_out_full) ama10_ocl_free(ctx, &d_out_full, (size_t)T * D * sizeof(float));
    if (d_out_chunk) ama10_ocl_free(ctx, &d_out_chunk, (size_t)HALF * D * sizeof(float));
    ama10_jepa_core_destroy(&core, ctx);
    ama10_synaptic_graph_destroy(&graph);
    free(input); free(out_full); free(out_chunk); free(wx); free(wo);
    free(full_fast); free(full_slow); free(full_prev); free(part_fast); free(part_slow); free(part_prev);
    return status;
}
