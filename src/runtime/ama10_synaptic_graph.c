#include "ama10_synaptic_graph.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

static int add_edge(ama10_synaptic_graph_t *graph, int *cursor, int source, int target) {
    if (*cursor >= AMA10_SYN_EDGES || source < 0 || source >= AMA10_SYN_NODES ||
        target < 0 || target >= AMA10_SYN_NODES) return -1;
    graph->source[*cursor] = (int32_t)source;
    graph->target[*cursor] = (int32_t)target;
    (*cursor)++;
    return 0;
}

int ama10_synaptic_graph_build(ama10_synaptic_graph_t *graph) {
    static const int offsets[4] = {1, 3, 13, 15};
    int cursor = 0;
    if (!graph) return -1;
    memset(graph, 0, sizeof(*graph));
    graph->source = (int32_t *)malloc((size_t)AMA10_SYN_EDGES * sizeof(int32_t));
    graph->target = (int32_t *)malloc((size_t)AMA10_SYN_EDGES * sizeof(int32_t));
    graph->incoming_offsets = (int32_t *)calloc((size_t)AMA10_SYN_NODES + 1, sizeof(int32_t));
    graph->incoming_edges = (int32_t *)malloc((size_t)AMA10_SYN_EDGES * sizeof(int32_t));
    if (!graph->source || !graph->target || !graph->incoming_offsets || !graph->incoming_edges) {
        ama10_synaptic_graph_destroy(graph);
        return -2;
    }

    for (int c = 0; c < AMA10_SYN_CIRCUITS; ++c) {
        for (int m = 0; m < AMA10_SYN_MICRO_PER_CIRCUIT; ++m) {
            int micro_hub = AMA10_SYN_NEURONS + c * AMA10_SYN_MICRO_PER_CIRCUIT + m;
            int circuit_hub = AMA10_SYN_NEURONS + AMA10_SYN_MICRO_HUBS + c;
            for (int i = 0; i < AMA10_SYN_NEURONS_PER_MICRO; ++i) {
                int neuron = c * 64 + m * 16 + i;
                for (int k = 0; k < 4; ++k) {
                    int neighbor = c * 64 + m * 16 + ((i + offsets[k]) % 16);
                    if (add_edge(graph, &cursor, neuron, neighbor) != 0) goto invalid;
                }
                if (add_edge(graph, &cursor, neuron, micro_hub) != 0 ||
                    add_edge(graph, &cursor, micro_hub, neuron) != 0) goto invalid;
            }
            if (add_edge(graph, &cursor, micro_hub, circuit_hub) != 0 ||
                add_edge(graph, &cursor, circuit_hub, micro_hub) != 0) goto invalid;
        }
    }
    for (int c = 0; c < AMA10_SYN_CIRCUITS; ++c) {
        int source_hub = AMA10_SYN_NEURONS + AMA10_SYN_MICRO_HUBS + c;
        for (int target_circuit = 0; target_circuit < AMA10_SYN_CIRCUITS; ++target_circuit) {
            if (target_circuit == c) continue;
            int target_hub = AMA10_SYN_NEURONS + AMA10_SYN_MICRO_HUBS + target_circuit;
            if (add_edge(graph, &cursor, source_hub, target_hub) != 0) goto invalid;
        }
    }
    if (cursor != AMA10_SYN_EDGES) goto invalid;

    for (int e = 0; e < cursor; ++e) graph->incoming_offsets[graph->target[e] + 1]++;
    for (int n = 0; n < AMA10_SYN_NODES; ++n)
        graph->incoming_offsets[n + 1] += graph->incoming_offsets[n];
    {
        int32_t *next = (int32_t *)malloc((size_t)AMA10_SYN_NODES * sizeof(int32_t));
        if (!next) {
            ama10_synaptic_graph_destroy(graph);
            return -2;
        }
        memcpy(next, graph->incoming_offsets, (size_t)AMA10_SYN_NODES * sizeof(int32_t));
        for (int e = 0; e < cursor; ++e) {
            int target = graph->target[e];
            graph->incoming_edges[next[target]++] = (int32_t)e;
        }
        free(next);
    }
    graph->edge_count = cursor;
    graph->node_count = AMA10_SYN_NODES;
    return 0;

invalid:
    ama10_synaptic_graph_destroy(graph);
    return -3;
}

void ama10_synaptic_graph_destroy(ama10_synaptic_graph_t *graph) {
    if (!graph) return;
    free(graph->source);
    free(graph->target);
    free(graph->incoming_offsets);
    free(graph->incoming_edges);
    memset(graph, 0, sizeof(*graph));
}

static void reference_step(
    const ama10_synaptic_graph_t *graph,
    const float *activity,
    const float *residual,
    float *fast,
    float *slow,
    float rho_fast,
    float rho_slow,
    float mix,
    float *readout) {
    for (int e = 0; e < graph->edge_count; ++e) {
        float pair = activity[graph->source[e]] * residual[graph->target[e]];
        fast[e] = rho_fast * fast[e] + (1.0f - rho_fast) * pair;
        slow[e] = rho_slow * slow[e] + (1.0f - rho_slow) * pair;
    }
    for (int node = 0; node < graph->node_count; ++node) {
        float sum = 0.0f;
        for (int p = graph->incoming_offsets[node]; p < graph->incoming_offsets[node + 1]; ++p) {
            int e = graph->incoming_edges[p];
            float trace = mix * fast[e] + (1.0f - mix) * slow[e];
            sum += trace * activity[graph->source[e]];
        }
        readout[node] = sum;
    }
}

int ama10_synaptic_graph_self_test(
    ama10_ocl_ctx_t *ctx,
    ama10_ocl_kernels_t *kernels,
    double *out_trace_max_error,
    double *out_readout_max_error) {
    ama10_synaptic_graph_t graph;
    ama10_cl_mem_t d_source = NULL, d_target = NULL, d_incoming = NULL, d_offsets = NULL;
    ama10_cl_mem_t d_activity = NULL, d_residual = NULL, d_fast = NULL, d_slow = NULL, d_readout = NULL;
    float *activity = NULL, *residual = NULL, *fast = NULL, *slow = NULL, *readout = NULL;
    float *gpu_fast = NULL, *gpu_slow = NULL, *gpu_readout = NULL;
    const float rho_fast = 0.93f, rho_slow = 0.99125f, mix = 0.37f;
    double trace_err = 0.0, readout_err = 0.0;
    int status = -1;
    if (out_trace_max_error) *out_trace_max_error = INFINITY;
    if (out_readout_max_error) *out_readout_max_error = INFINITY;
    if (!ctx || !kernels || !kernels->k_synaptic_trace_update || !kernels->k_synaptic_graph_readout) return -1;
    if (ama10_synaptic_graph_build(&graph) != 0) return -2;

    activity = (float *)malloc((size_t)AMA10_SYN_NODES * sizeof(float));
    residual = (float *)malloc((size_t)AMA10_SYN_NODES * sizeof(float));
    fast = (float *)malloc((size_t)AMA10_SYN_EDGES * sizeof(float));
    slow = (float *)malloc((size_t)AMA10_SYN_EDGES * sizeof(float));
    readout = (float *)malloc((size_t)AMA10_SYN_NODES * sizeof(float));
    gpu_fast = (float *)malloc((size_t)AMA10_SYN_EDGES * sizeof(float));
    gpu_slow = (float *)malloc((size_t)AMA10_SYN_EDGES * sizeof(float));
    gpu_readout = (float *)malloc((size_t)AMA10_SYN_NODES * sizeof(float));
    if (!activity || !residual || !fast || !slow || !readout || !gpu_fast || !gpu_slow || !gpu_readout) goto cleanup;

    for (int n = 0; n < AMA10_SYN_NODES; ++n) {
        activity[n] = 0.75f * sinf((float)(n + 1) * 0.013f);
        residual[n] = 0.70f * cosf((float)(n + 3) * 0.017f);
    }
    for (int e = 0; e < AMA10_SYN_EDGES; ++e) {
        fast[e] = 0.40f * sinf((float)(e + 7) * 0.011f);
        slow[e] = 0.35f * cosf((float)(e + 5) * 0.019f);
    }
    memcpy(gpu_fast, fast, (size_t)AMA10_SYN_EDGES * sizeof(float));
    memcpy(gpu_slow, slow, (size_t)AMA10_SYN_EDGES * sizeof(float));
    reference_step(&graph, activity, residual, fast, slow, rho_fast, rho_slow, mix, readout);

#define ALLOC_GPU(name, count, type) do { name = ama10_ocl_alloc(ctx, (size_t)(count) * sizeof(type)); if (!(name)) goto cleanup; } while (0)
    ALLOC_GPU(d_source, AMA10_SYN_EDGES, int32_t);
    ALLOC_GPU(d_target, AMA10_SYN_EDGES, int32_t);
    ALLOC_GPU(d_incoming, AMA10_SYN_EDGES, int32_t);
    ALLOC_GPU(d_offsets, AMA10_SYN_NODES + 1, int32_t);
    ALLOC_GPU(d_activity, AMA10_SYN_NODES, float);
    ALLOC_GPU(d_residual, AMA10_SYN_NODES, float);
    ALLOC_GPU(d_fast, AMA10_SYN_EDGES, float);
    ALLOC_GPU(d_slow, AMA10_SYN_EDGES, float);
    ALLOC_GPU(d_readout, AMA10_SYN_NODES, float);
#undef ALLOC_GPU
    if (ama10_ocl_h2d(ctx, d_source, 0, graph.source, (size_t)AMA10_SYN_EDGES * sizeof(int32_t)) != 0 ||
        ama10_ocl_h2d(ctx, d_target, 0, graph.target, (size_t)AMA10_SYN_EDGES * sizeof(int32_t)) != 0 ||
        ama10_ocl_h2d(ctx, d_incoming, 0, graph.incoming_edges, (size_t)AMA10_SYN_EDGES * sizeof(int32_t)) != 0 ||
        ama10_ocl_h2d(ctx, d_offsets, 0, graph.incoming_offsets, ((size_t)AMA10_SYN_NODES + 1) * sizeof(int32_t)) != 0 ||
        ama10_ocl_h2d(ctx, d_activity, 0, activity, (size_t)AMA10_SYN_NODES * sizeof(float)) != 0 ||
        ama10_ocl_h2d(ctx, d_residual, 0, residual, (size_t)AMA10_SYN_NODES * sizeof(float)) != 0 ||
        ama10_ocl_h2d(ctx, d_fast, 0, gpu_fast, (size_t)AMA10_SYN_EDGES * sizeof(float)) != 0 ||
        ama10_ocl_h2d(ctx, d_slow, 0, gpu_slow, (size_t)AMA10_SYN_EDGES * sizeof(float)) != 0) goto cleanup;

    {
        int edge_count = AMA10_SYN_EDGES;
        ama10_cl_kernel_t k = kernels->k_synaptic_trace_update;
        if (ama10_ocl_set_arg(k, 0, sizeof(d_source), &d_source) != 0 ||
            ama10_ocl_set_arg(k, 1, sizeof(d_target), &d_target) != 0 ||
            ama10_ocl_set_arg(k, 2, sizeof(d_activity), &d_activity) != 0 ||
            ama10_ocl_set_arg(k, 3, sizeof(d_residual), &d_residual) != 0 ||
            ama10_ocl_set_arg(k, 4, sizeof(d_fast), &d_fast) != 0 ||
            ama10_ocl_set_arg(k, 5, sizeof(d_slow), &d_slow) != 0 ||
            ama10_ocl_set_arg(k, 6, sizeof(edge_count), &edge_count) != 0 ||
            ama10_ocl_set_arg(k, 7, sizeof(rho_fast), &rho_fast) != 0 ||
            ama10_ocl_set_arg(k, 8, sizeof(rho_slow), &rho_slow) != 0 ||
            ama10_ocl_launch_1d(ctx, k, 4864, 64) != 0) goto cleanup;
    }
    {
        int node_count = AMA10_SYN_NODES;
        ama10_cl_kernel_t k = kernels->k_synaptic_graph_readout;
        if (ama10_ocl_set_arg(k, 0, sizeof(d_source), &d_source) != 0 ||
            ama10_ocl_set_arg(k, 1, sizeof(d_incoming), &d_incoming) != 0 ||
            ama10_ocl_set_arg(k, 2, sizeof(d_offsets), &d_offsets) != 0 ||
            ama10_ocl_set_arg(k, 3, sizeof(d_fast), &d_fast) != 0 ||
            ama10_ocl_set_arg(k, 4, sizeof(d_slow), &d_slow) != 0 ||
            ama10_ocl_set_arg(k, 5, sizeof(d_activity), &d_activity) != 0 ||
            ama10_ocl_set_arg(k, 6, sizeof(d_readout), &d_readout) != 0 ||
            ama10_ocl_set_arg(k, 7, sizeof(node_count), &node_count) != 0 ||
            ama10_ocl_set_arg(k, 8, sizeof(mix), &mix) != 0 ||
            ama10_ocl_launch_1d(ctx, k, 832, 64) != 0) goto cleanup;
    }
    if (ama10_ocl_d2h(ctx, gpu_fast, d_fast, 0, (size_t)AMA10_SYN_EDGES * sizeof(float)) != 0 ||
        ama10_ocl_d2h(ctx, gpu_slow, d_slow, 0, (size_t)AMA10_SYN_EDGES * sizeof(float)) != 0 ||
        ama10_ocl_d2h(ctx, gpu_readout, d_readout, 0, (size_t)AMA10_SYN_NODES * sizeof(float)) != 0) goto cleanup;

    for (int e = 0; e < AMA10_SYN_EDGES; ++e) {
        double df = fabs((double)gpu_fast[e] - (double)fast[e]);
        double ds = fabs((double)gpu_slow[e] - (double)slow[e]);
        if (df > trace_err) trace_err = df;
        if (ds > trace_err) trace_err = ds;
    }
    for (int n = 0; n < AMA10_SYN_NODES; ++n) {
        double d = fabs((double)gpu_readout[n] - (double)readout[n]);
        if (d > readout_err) readout_err = d;
    }
    if (out_trace_max_error) *out_trace_max_error = trace_err;
    if (out_readout_max_error) *out_readout_max_error = readout_err;
    status = (trace_err <= 2e-6 && readout_err <= 2e-5) ? 0 : -3;

cleanup:
    if (d_source) ama10_ocl_free(ctx, &d_source, (size_t)AMA10_SYN_EDGES * sizeof(int32_t));
    if (d_target) ama10_ocl_free(ctx, &d_target, (size_t)AMA10_SYN_EDGES * sizeof(int32_t));
    if (d_incoming) ama10_ocl_free(ctx, &d_incoming, (size_t)AMA10_SYN_EDGES * sizeof(int32_t));
    if (d_offsets) ama10_ocl_free(ctx, &d_offsets, ((size_t)AMA10_SYN_NODES + 1) * sizeof(int32_t));
    if (d_activity) ama10_ocl_free(ctx, &d_activity, (size_t)AMA10_SYN_NODES * sizeof(float));
    if (d_residual) ama10_ocl_free(ctx, &d_residual, (size_t)AMA10_SYN_NODES * sizeof(float));
    if (d_fast) ama10_ocl_free(ctx, &d_fast, (size_t)AMA10_SYN_EDGES * sizeof(float));
    if (d_slow) ama10_ocl_free(ctx, &d_slow, (size_t)AMA10_SYN_EDGES * sizeof(float));
    if (d_readout) ama10_ocl_free(ctx, &d_readout, (size_t)AMA10_SYN_NODES * sizeof(float));
    free(activity); free(residual); free(fast); free(slow); free(readout);
    free(gpu_fast); free(gpu_slow); free(gpu_readout);
    ama10_synaptic_graph_destroy(&graph);
    return status;
}
