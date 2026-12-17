#include "ama10_core_model.h"

#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int core_model_size_ok(size_t count, size_t elem, size_t *out) {
    if (!out || (elem != 0u && count > SIZE_MAX / elem)) return -1;
    *out = count * elem;
    return 0;
}

static int core_model_has(ama10_ocl_ctx_t *ctx, ama10_cl_mem_t mem, size_t need) {
    size_t actual = 0;
    int status = 0;
    return mem && ama10_ocl_mem_size(ctx, mem, &actual, &status) == 0 &&
           status == 0 && actual >= need;
}

static int core_model_probe_states(ama10_core_model_t *m,
                                  double *out_activity_rms,
                                  double *out_activity_max,
                                  double *out_trace_max,
                                  double *out_active_fraction) {
    float *nodes = NULL, *edges_fast = NULL, *edges_slow = NULL;
    double ss = 0.0, max_a = 0.0, max_t = 0.0;
    uint64_t active = 0, total = (uint64_t)AMA10_CORE_LAYERS * AMA10_CORE_NODES;
    int rc = -1;
    if (!m || !m->ctx || !out_activity_rms || !out_activity_max ||
        !out_trace_max || !out_active_fraction) return -1;
    nodes = (float *)malloc((size_t)AMA10_CORE_NODES * sizeof(float));
    edges_fast = (float *)malloc((size_t)AMA10_CORE_EDGES * sizeof(float));
    edges_slow = (float *)malloc((size_t)AMA10_CORE_EDGES * sizeof(float));
    if (!nodes || !edges_fast || !edges_slow) goto cleanup;
    for (uint32_t l = 0; l < AMA10_CORE_LAYERS; ++l) {
        if (ama10_ocl_d2h(m->ctx, nodes, m->activity[l], 0,
                          (size_t)AMA10_CORE_NODES * sizeof(float)) != 0 ||
            ama10_ocl_d2h(m->ctx, edges_fast, m->fast[l], 0,
                          (size_t)AMA10_CORE_EDGES * sizeof(float)) != 0 ||
            ama10_ocl_d2h(m->ctx, edges_slow, m->slow[l], 0,
                          (size_t)AMA10_CORE_EDGES * sizeof(float)) != 0) goto cleanup;
        for (uint32_t i = 0; i < AMA10_CORE_NODES; ++i) {
            double a = nodes[i];
            if (!isfinite(a) || a < -1.0e-5 || a > 1.00001) goto cleanup;
            ss += a * a;
            if (a > max_a) max_a = a;
            active += (uint64_t)(a > 1.0e-7);
        }
        for (uint32_t e = 0; e < AMA10_CORE_EDGES; ++e) {
            double f = edges_fast[e], s = edges_slow[e];
            if (!isfinite(f) || !isfinite(s) || fabs(f) > 2.0001 || fabs(s) > 2.0001)
                goto cleanup;
            if (fabs(f) > max_t) max_t = fabs(f);
            if (fabs(s) > max_t) max_t = fabs(s);
        }
    }
    *out_activity_rms = sqrt(ss / (double)total);
    *out_activity_max = max_a;
    *out_trace_max = max_t;
    *out_active_fraction = (double)active / (double)total;
    rc = 0;
cleanup:
    free(nodes); free(edges_fast); free(edges_slow);
    return rc;
}

int ama10_core_model_init(ama10_core_model_t *m, ama10_ocl_ctx_t *ctx,
                          ama10_ocl_kernels_t *gemm, uint32_t batch_capacity) {
    size_t width_count, node_count, edge_count, sequence_values;
    if (!m || !ctx || !ctx->initialized || !gemm || batch_capacity == 0u ||
        batch_capacity > (uint32_t)INT_MAX) return -1;
    memset(m, 0, sizeof(*m));
    if (core_model_size_ok(batch_capacity, AMA10_CORE_WIDTH, &width_count) != 0 ||
        core_model_size_ok(width_count, sizeof(float), &m->hidden_bytes) != 0 ||
        core_model_size_ok(AMA10_CORE_CAUSAL_SEQUENCE_MAX,
                           AMA10_CORE_WIDTH,
                           &sequence_values) != 0 ||
        core_model_size_ok(batch_capacity, AMA10_CORE_NODES, &node_count) != 0 ||
        core_model_size_ok(node_count, sizeof(float), &m->node_bytes) != 0 ||
        core_model_size_ok(batch_capacity, AMA10_CORE_EDGES, &edge_count) != 0 ||
        core_model_size_ok(edge_count, sizeof(float), &m->edge_bytes) != 0) return -2;
    if (m->hidden_bytes > ctx->info.max_mem_alloc_bytes ||
        m->node_bytes > ctx->info.max_mem_alloc_bytes ||
        m->edge_bytes > ctx->info.max_mem_alloc_bytes) return -2;
    m->ctx = ctx;
    m->batch_capacity = batch_capacity;
    if (ama10_core_layer_init(&m->layer, ctx, gemm) != 0) {
        ama10_core_model_destroy(m);
        return -3;
    }
    m->hidden_scratch[0] = ama10_ocl_alloc(ctx, m->hidden_bytes);
    m->hidden_scratch[1] = ama10_ocl_alloc(ctx, m->hidden_bytes);
    m->sequence_hidden[0] = ama10_ocl_alloc(ctx,
        sequence_values * sizeof(float));
    m->sequence_hidden[1] = ama10_ocl_alloc(ctx,
        sequence_values * sizeof(float));
    if (!m->hidden_scratch[0] || !m->hidden_scratch[1] ||
        !m->sequence_hidden[0] || !m->sequence_hidden[1]) {
        ama10_core_model_destroy(m);
        return -4;
    }
    for (uint32_t l = 0; l < AMA10_CORE_LAYERS; ++l) {
        m->activity[l] = ama10_ocl_alloc(ctx, m->node_bytes);
        m->activity_next[l] = ama10_ocl_alloc(ctx, m->node_bytes);
        m->fast[l] = ama10_ocl_alloc(ctx, m->edge_bytes);
        m->fast_next[l] = ama10_ocl_alloc(ctx, m->edge_bytes);
        m->slow[l] = ama10_ocl_alloc(ctx, m->edge_bytes);
        m->slow_next[l] = ama10_ocl_alloc(ctx, m->edge_bytes);
        if (!m->activity[l] || !m->activity_next[l] || !m->fast[l] ||
            !m->fast_next[l] || !m->slow[l] || !m->slow_next[l]) {
            ama10_core_model_destroy(m);
            return -4;
        }
    }
    m->initialized = 1;
    if (ama10_core_model_reset(m) != 0) {
        ama10_core_model_destroy(m);
        return -5;
    }
    return 0;
}

void ama10_core_model_destroy(ama10_core_model_t *m) {
    if (!m) return;
    if (m->ctx) {
        for (uint32_t l = 0; l < AMA10_CORE_LAYERS; ++l) {
            if (m->activity[l]) ama10_ocl_free(m->ctx, &m->activity[l], m->node_bytes);
            if (m->activity_next[l]) ama10_ocl_free(m->ctx, &m->activity_next[l], m->node_bytes);
            if (m->fast[l]) ama10_ocl_free(m->ctx, &m->fast[l], m->edge_bytes);
            if (m->fast_next[l]) ama10_ocl_free(m->ctx, &m->fast_next[l], m->edge_bytes);
            if (m->slow[l]) ama10_ocl_free(m->ctx, &m->slow[l], m->edge_bytes);
            if (m->slow_next[l]) ama10_ocl_free(m->ctx, &m->slow_next[l], m->edge_bytes);
        }
        if (m->hidden_scratch[0])
            ama10_ocl_free(m->ctx, &m->hidden_scratch[0], m->hidden_bytes);
        if (m->hidden_scratch[1])
            ama10_ocl_free(m->ctx, &m->hidden_scratch[1], m->hidden_bytes);
        size_t sequence_bytes =
            (size_t)AMA10_CORE_CAUSAL_SEQUENCE_MAX *
            AMA10_CORE_WIDTH * sizeof(float);
        if (m->sequence_hidden[0])
            ama10_ocl_free(m->ctx, &m->sequence_hidden[0], sequence_bytes);
        if (m->sequence_hidden[1])
            ama10_ocl_free(m->ctx, &m->sequence_hidden[1], sequence_bytes);
    }
    ama10_core_layer_destroy(&m->layer);
    memset(m, 0, sizeof(*m));
}

int ama10_core_model_reset(ama10_core_model_t *m) {
    if (!m || !m->ctx || !m->layer.initialized) return -1;
    if (ama10_ocl_zero(m->ctx, m->hidden_scratch[0], 0, m->hidden_bytes) != 0 ||
        ama10_ocl_zero(m->ctx, m->hidden_scratch[1], 0, m->hidden_bytes) != 0 ||
        ama10_ocl_zero(m->ctx, m->sequence_hidden[0], 0,
            (size_t)AMA10_CORE_CAUSAL_SEQUENCE_MAX * AMA10_CORE_WIDTH *
                sizeof(float)) != 0 ||
        ama10_ocl_zero(m->ctx, m->sequence_hidden[1], 0,
            (size_t)AMA10_CORE_CAUSAL_SEQUENCE_MAX * AMA10_CORE_WIDTH *
                sizeof(float)) != 0)
        return -2;
    for (uint32_t l = 0; l < AMA10_CORE_LAYERS; ++l) {
        if (ama10_ocl_zero(m->ctx, m->activity[l], 0, m->node_bytes) != 0 ||
            ama10_ocl_zero(m->ctx, m->activity_next[l], 0, m->node_bytes) != 0 ||
            ama10_ocl_zero(m->ctx, m->fast[l], 0, m->edge_bytes) != 0 ||
            ama10_ocl_zero(m->ctx, m->fast_next[l], 0, m->edge_bytes) != 0 ||
            ama10_ocl_zero(m->ctx, m->slow[l], 0, m->edge_bytes) != 0 ||
             ama10_ocl_zero(m->ctx, m->slow_next[l], 0, m->edge_bytes) != 0)
            return -3;
    }
    return 0;
}

static int core_model_forward_event_impl(ama10_core_model_t *m,
                                         const ama10_core_device_weights_t *weights,
                                         uint32_t batch_size,
                                         ama10_cl_mem_t input_event,
                                         ama10_cl_mem_t query,
                                         ama10_cl_mem_t output_state,
                                         double layer_output_rms[AMA10_CORE_LAYERS],
                                         ama10_cl_mem_t layer_hidden_inputs,
                                         ama10_cl_mem_t layer_activities,
                                         ama10_cl_mem_t layer_fast_traces,
                                         ama10_cl_mem_t layer_slow_traces) {
    ama10_cl_mem_t current_hidden, output_hidden;
    float *probe_host = NULL;
    size_t input_bytes, query_bytes, event_activity_bytes;
    size_t hidden_tape_bytes = 0u, activity_tape_bytes = 0u;
    size_t trace_tape_bytes = 0u;
    if (!m || !m->initialized || !weights || batch_size == 0u ||
        batch_size > m->batch_capacity || !input_event || !query || !output_state ||
        core_model_size_ok(batch_size, AMA10_CORE_WIDTH * sizeof(float), &input_bytes) != 0 ||
        core_model_size_ok(batch_size, AMA10_CORE_NODES, &event_activity_bytes) != 0 ||
        core_model_size_ok(event_activity_bytes, sizeof(float), &event_activity_bytes) != 0 ||
        core_model_size_ok(batch_size, AMA10_CORE_QUERY * sizeof(float), &query_bytes) != 0 ||
        !core_model_has(m->ctx, input_event, input_bytes) ||
        !core_model_has(m->ctx, query, query_bytes) ||
        !core_model_has(m->ctx, output_state, input_bytes) ||
        output_state == m->hidden_scratch[0] || output_state == m->hidden_scratch[1]) return -1;
    if ((layer_hidden_inputs == NULL) != (layer_activities == NULL) ||
        ((layer_fast_traces == NULL) != (layer_slow_traces == NULL)) ||
        (layer_fast_traces && !layer_hidden_inputs)) return -1;
    if (layer_hidden_inputs) {
        if (core_model_size_ok(AMA10_CORE_LAYERS, input_bytes,
                               &hidden_tape_bytes) != 0 ||
            core_model_size_ok(AMA10_CORE_LAYERS, event_activity_bytes,
                               &activity_tape_bytes) != 0 ||
            !core_model_has(m->ctx, layer_hidden_inputs, hidden_tape_bytes) ||
            !core_model_has(m->ctx, layer_activities, activity_tape_bytes) ||
            layer_hidden_inputs == layer_activities ||
            layer_hidden_inputs == input_event || layer_hidden_inputs == query ||
            layer_hidden_inputs == output_state || layer_activities == input_event ||
            layer_activities == query || layer_activities == output_state ||
            layer_hidden_inputs == m->hidden_scratch[0] ||
            layer_hidden_inputs == m->hidden_scratch[1] ||
            layer_activities == m->hidden_scratch[0] ||
            layer_activities == m->hidden_scratch[1]) return -1;
        for (uint32_t l = 0; l < AMA10_CORE_LAYERS; ++l) {
            if (layer_hidden_inputs == m->activity[l] ||
                layer_hidden_inputs == m->activity_next[l] ||
                layer_hidden_inputs == m->fast[l] ||
                layer_hidden_inputs == m->fast_next[l] ||
                layer_hidden_inputs == m->slow[l] ||
                layer_hidden_inputs == m->slow_next[l] ||
                layer_activities == m->activity[l] ||
                layer_activities == m->activity_next[l] ||
                layer_activities == m->fast[l] ||
                layer_activities == m->fast_next[l] ||
                layer_activities == m->slow[l] ||
                layer_activities == m->slow_next[l]) return -1;
        }
        if (layer_fast_traces &&
            (core_model_size_ok(AMA10_CORE_LAYERS, m->edge_bytes,
                                &trace_tape_bytes) != 0 ||
             !core_model_has(m->ctx, layer_fast_traces, trace_tape_bytes) ||
             !core_model_has(m->ctx, layer_slow_traces, trace_tape_bytes) ||
             layer_fast_traces == layer_slow_traces ||
             layer_fast_traces == layer_hidden_inputs ||
             layer_fast_traces == layer_activities ||
             layer_slow_traces == layer_hidden_inputs ||
             layer_slow_traces == layer_activities ||
             layer_fast_traces == input_event || layer_fast_traces == query ||
             layer_fast_traces == output_state ||
             layer_slow_traces == input_event || layer_slow_traces == query ||
             layer_slow_traces == output_state ||
             layer_fast_traces == m->hidden_scratch[0] ||
             layer_fast_traces == m->hidden_scratch[1] ||
             layer_slow_traces == m->hidden_scratch[0] ||
             layer_slow_traces == m->hidden_scratch[1])) return -1;
        if (layer_fast_traces &&
            (layer_fast_traces == layer_hidden_inputs ||
             layer_fast_traces == layer_activities ||
             layer_slow_traces == layer_hidden_inputs ||
             layer_slow_traces == layer_activities)) return -1;
        for (uint32_t l = 0; layer_fast_traces && l < AMA10_CORE_LAYERS; ++l) {
            if (layer_fast_traces == m->activity[l] ||
                layer_fast_traces == m->activity_next[l] ||
                layer_fast_traces == m->fast[l] ||
                layer_fast_traces == m->fast_next[l] ||
                layer_fast_traces == m->slow[l] ||
                layer_fast_traces == m->slow_next[l] ||
                layer_slow_traces == m->activity[l] ||
                layer_slow_traces == m->activity_next[l] ||
                layer_slow_traces == m->fast[l] ||
                layer_slow_traces == m->fast_next[l] ||
                layer_slow_traces == m->slow[l] ||
                layer_slow_traces == m->slow_next[l]) return -1;
        }
    }
    if (layer_output_rms) {
        probe_host = (float *)malloc(input_bytes);
        if (!probe_host) return -1;
    }
    current_hidden = input_event;
    for (uint32_t l = 0; l < AMA10_CORE_LAYERS; ++l) {
        output_hidden = m->hidden_scratch[l & 1u];
        if (layer_hidden_inputs && ama10_ocl_copy_d2d(m->ctx,
                layer_hidden_inputs, (size_t)l * input_bytes,
                current_hidden, 0u, input_bytes) != 0) {
            free(probe_host); return -2;
        }
        if (ama10_core_layer_forward(&m->layer, weights, l, batch_size,
                current_hidden, query, m->activity[l], m->fast[l], m->slow[l],
                output_hidden, m->activity_next[l], m->fast_next[l],
                m->slow_next[l]) != 0) { free(probe_host); return -2; }
        if (layer_activities && ama10_ocl_copy_d2d(m->ctx,
                layer_activities, (size_t)l * event_activity_bytes,
                m->activity_next[l], 0u, event_activity_bytes) != 0) {
            free(probe_host); return -2;
        }
        if (layer_fast_traces &&
            (ama10_ocl_copy_d2d(m->ctx, layer_fast_traces,
                 (size_t)l * m->edge_bytes, m->fast_next[l], 0u,
                 m->edge_bytes) != 0 ||
             ama10_ocl_copy_d2d(m->ctx, layer_slow_traces,
                 (size_t)l * m->edge_bytes, m->slow_next[l], 0u,
                 m->edge_bytes) != 0)) {
            free(probe_host); return -2;
        }
        if (probe_host) {
            double sum = 0.0;
            if (ama10_ocl_finish(m->ctx) != 0 ||
                ama10_ocl_d2h(m->ctx, probe_host, output_hidden, 0, input_bytes) != 0) {
                free(probe_host); return -3;
            }
            for (size_t i = 0; i < input_bytes / sizeof(float); ++i) {
                double value = probe_host[i];
                if (!isfinite(value)) { free(probe_host); return -3; }
                sum += value * value;
            }
            layer_output_rms[l] = sqrt(sum / (double)(input_bytes / sizeof(float)));
        }
        current_hidden = output_hidden;
    }
    if (output_state != current_hidden &&
        ama10_ocl_copy_d2d(m->ctx, output_state, 0, current_hidden, 0, input_bytes) != 0) {
        free(probe_host); return -4;
    }
    for (uint32_t l = 0; l < AMA10_CORE_LAYERS; ++l) {
        ama10_cl_mem_t swap = m->activity[l];
        m->activity[l] = m->activity_next[l];
        m->activity_next[l] = swap;
        swap = m->fast[l]; m->fast[l] = m->fast_next[l]; m->fast_next[l] = swap;
        swap = m->slow[l]; m->slow[l] = m->slow_next[l]; m->slow_next[l] = swap;
    }
    free(probe_host);
    return 0;
}

int ama10_core_model_forward_event(ama10_core_model_t *m,
                                   const ama10_core_device_weights_t *weights,
                                   uint32_t batch_size,
                                   ama10_cl_mem_t input_event,
                                   ama10_cl_mem_t query,
                                   ama10_cl_mem_t output_state) {
    return core_model_forward_event_impl(m, weights, batch_size, input_event,
                                         query, output_state, NULL, NULL, NULL,
                                         NULL, NULL);
}

int ama10_core_model_forward_event_sequence(
    ama10_core_model_t *m,
    const ama10_core_device_weights_t *weights,
    uint32_t sequence_count,
    ama10_cl_mem_t input_sequence,
    ama10_cl_mem_t query_sequence,
    ama10_cl_mem_t output_sequence) {
    ama10_cl_mem_t current, next;
    size_t sequence_bytes;
    if (!m || !m->initialized || !weights || !sequence_count ||
        sequence_count > AMA10_CORE_CAUSAL_SEQUENCE_MAX || !input_sequence ||
        !query_sequence || !output_sequence ||
        input_sequence == output_sequence ||
        core_model_size_ok(sequence_count,
            AMA10_CORE_WIDTH * sizeof(float), &sequence_bytes) != 0 ||
        !core_model_has(m->ctx, input_sequence, sequence_bytes) ||
        !core_model_has(m->ctx, output_sequence, sequence_bytes) ||
        !core_model_has(m->ctx, query_sequence,
            (size_t)sequence_count * AMA10_CORE_QUERY * sizeof(float)) ||
        input_sequence == m->sequence_hidden[0] ||
        input_sequence == m->sequence_hidden[1] ||
        output_sequence == m->sequence_hidden[0] ||
        output_sequence == m->sequence_hidden[1] ||
        query_sequence == m->sequence_hidden[0] ||
        query_sequence == m->sequence_hidden[1]) return -1;
    current = input_sequence;
    for (uint32_t l = 0u; l < AMA10_CORE_LAYERS; ++l) {
        next = m->sequence_hidden[l & 1u];
        if (next == current) return -2;
        if (ama10_core_layer_forward_sequence(&m->layer, weights, l,
                sequence_count, current, query_sequence, next,
                m->activity[l], m->fast[l], m->slow[l]) != 0) return -3;
        current = next;
    }
    if (current != output_sequence &&
        ama10_ocl_copy_d2d(m->ctx, output_sequence, 0u, current, 0u,
                           sequence_bytes) != 0) return -4;
    return 0;
}

static int core_model_compare_error(const float *a, const float *b,
                                   size_t count, double *sum_sq,
                                   uint64_t *values, double *max_abs) {
    if (!a || !b || !sum_sq || !values || !max_abs ||
        count > UINT64_MAX - *values) return -1;
    for (size_t i = 0u; i < count; ++i) {
        double delta;
        if (!isfinite(a[i]) || !isfinite(b[i])) return -1;
        delta = fabs((double)a[i] - (double)b[i]);
        if (delta > *max_abs) *max_abs = delta;
        *sum_sq += delta * delta;
    }
    *values += count;
    return 0;
}

int ama10_core_model_sequence_parity_self_test(
    ama10_ocl_ctx_t *ctx,
    ama10_ocl_kernels_t *gemm,
    const ama10_core_device_weights_t *weights,
    ama10_cl_mem_t real_input_sequence,
    ama10_cl_mem_t real_query_sequence,
    double *out_max_abs,
    double *out_rms_error) {
    ama10_core_model_t reference, scan;
    ama10_cl_mem_t step_input = NULL, step_query = NULL, step_output = NULL;
    ama10_cl_mem_t scan_output = NULL;
    float *reference_host = NULL, *scan_host = NULL;
    float *state_a = NULL, *state_b = NULL;
    const uint32_t lengths[3] = { 1u, 16u, 128u };
    size_t single_hidden_bytes = AMA10_CORE_WIDTH * sizeof(float);
    size_t single_query_bytes = AMA10_CORE_QUERY * sizeof(float);
    size_t sequence_hidden_bytes =
        (size_t)AMA10_CORE_CAUSAL_SEQUENCE_MAX * single_hidden_bytes;
    size_t sequence_query_bytes =
        (size_t)AMA10_CORE_CAUSAL_SEQUENCE_MAX * single_query_bytes;
    size_t node_bytes = AMA10_CORE_NODES * sizeof(float);
    size_t edge_bytes = AMA10_CORE_EDGES * sizeof(float);
    double max_abs = 0.0, sum_sq = 0.0;
    uint64_t compared = 0u;
    int reference_ready = 0, scan_ready = 0, rc = -1;
    if (out_max_abs) *out_max_abs = 0.0;
    if (out_rms_error) *out_rms_error = 0.0;
    memset(&reference, 0, sizeof(reference));
    memset(&scan, 0, sizeof(scan));
    if (!ctx || !ctx->initialized || !gemm || !weights ||
        !weights->bf16_weights || !real_input_sequence ||
        !real_query_sequence || !out_max_abs || !out_rms_error ||
        !core_model_has(ctx, real_input_sequence, sequence_hidden_bytes) ||
        !core_model_has(ctx, real_query_sequence, sequence_query_bytes))
        return -1;
    if (ama10_core_model_init(&reference, ctx, gemm, 1u) != 0) goto cleanup;
    reference_ready = 1;
    if (ama10_core_model_init(&scan, ctx, gemm, 1u) != 0) goto cleanup;
    scan_ready = 1;
    step_input = ama10_ocl_alloc(ctx, single_hidden_bytes);
    step_query = ama10_ocl_alloc(ctx, single_query_bytes);
    step_output = ama10_ocl_alloc(ctx, single_hidden_bytes);
    scan_output = ama10_ocl_alloc(ctx, sequence_hidden_bytes);
    reference_host = (float *)malloc(sequence_hidden_bytes);
    scan_host = (float *)malloc(sequence_hidden_bytes);
    state_a = (float *)malloc(edge_bytes > node_bytes ? edge_bytes : node_bytes);
    state_b = (float *)malloc(edge_bytes > node_bytes ? edge_bytes : node_bytes);
    if (!step_input || !step_query || !step_output || !scan_output ||
        !reference_host || !scan_host || !state_a || !state_b) goto cleanup;

    for (uint32_t li = 0u; li < 3u; ++li) {
        uint32_t n = lengths[li];
        if (ama10_core_model_reset(&reference) != 0 ||
            ama10_core_model_reset(&scan) != 0) goto cleanup;
        for (uint32_t t = 0u; t < n; ++t) {
            size_t hidden_offset = (size_t)t * single_hidden_bytes;
            size_t query_offset = (size_t)t * single_query_bytes;
            if (ama10_ocl_copy_d2d(ctx, step_input, 0u,
                    real_input_sequence, hidden_offset,
                    single_hidden_bytes) != 0 ||
                ama10_ocl_copy_d2d(ctx, step_query, 0u,
                    real_query_sequence, query_offset,
                    single_query_bytes) != 0 ||
                ama10_core_model_forward_event(&reference, weights, 1u,
                    step_input, step_query, step_output) != 0 ||
                ama10_ocl_d2h(ctx,
                    reference_host + (size_t)t * AMA10_CORE_WIDTH,
                    step_output, 0u, single_hidden_bytes) != 0) goto cleanup;
        }
        if (ama10_core_model_forward_event_sequence(&scan, weights, n,
                real_input_sequence, real_query_sequence, scan_output) != 0 ||
            ama10_ocl_d2h(ctx, scan_host, scan_output, 0u,
                (size_t)n * single_hidden_bytes) != 0 ||
            core_model_compare_error(reference_host, scan_host,
                (size_t)n * AMA10_CORE_WIDTH, &sum_sq, &compared,
                &max_abs) != 0) goto cleanup;

        for (uint32_t l = 0u; l < AMA10_CORE_LAYERS; ++l) {
            if (ama10_ocl_d2h(ctx, state_a, reference.activity[l], 0u,
                    node_bytes) != 0 ||
                ama10_ocl_d2h(ctx, state_b, scan.activity[l], 0u,
                    node_bytes) != 0 ||
                core_model_compare_error(state_a, state_b,
                    AMA10_CORE_NODES, &sum_sq, &compared, &max_abs) != 0 ||
                ama10_ocl_d2h(ctx, state_a, reference.fast[l], 0u,
                    edge_bytes) != 0 ||
                ama10_ocl_d2h(ctx, state_b, scan.fast[l], 0u,
                    edge_bytes) != 0 ||
                core_model_compare_error(state_a, state_b,
                    AMA10_CORE_EDGES, &sum_sq, &compared, &max_abs) != 0 ||
                ama10_ocl_d2h(ctx, state_a, reference.slow[l], 0u,
                    edge_bytes) != 0 ||
                ama10_ocl_d2h(ctx, state_b, scan.slow[l], 0u,
                    edge_bytes) != 0 ||
                core_model_compare_error(state_a, state_b,
                    AMA10_CORE_EDGES, &sum_sq, &compared, &max_abs) != 0)
                goto cleanup;
        }
    }
    if (!compared || !isfinite(sum_sq) || !isfinite(max_abs)) goto cleanup;
    *out_max_abs = max_abs;
    *out_rms_error = sqrt(sum_sq / (double)compared);
    rc = 0;
cleanup:
    free(reference_host);
    free(scan_host);
    free(state_a);
    free(state_b);
    if (step_input) ama10_ocl_free(ctx, &step_input, single_hidden_bytes);
    if (step_query) ama10_ocl_free(ctx, &step_query, single_query_bytes);
    if (step_output) ama10_ocl_free(ctx, &step_output, single_hidden_bytes);
    if (scan_output) ama10_ocl_free(ctx, &scan_output, sequence_hidden_bytes);
    if (scan_ready) ama10_core_model_destroy(&scan);
    if (reference_ready) ama10_core_model_destroy(&reference);
    return rc;
}

int ama10_core_model_forward_event_tape(
    ama10_core_model_t *m,
    const ama10_core_device_weights_t *weights,
    uint32_t batch_size,
    ama10_cl_mem_t input_event,
    ama10_cl_mem_t query,
    ama10_cl_mem_t output_state,
    ama10_cl_mem_t layer_hidden_inputs,
    ama10_cl_mem_t layer_activities) {
    if (!layer_hidden_inputs || !layer_activities) return -1;
    return core_model_forward_event_impl(m, weights, batch_size, input_event,
        query, output_state, NULL, layer_hidden_inputs, layer_activities,
        NULL, NULL);
}

int ama10_core_model_forward_event_state_tape(
    ama10_core_model_t *m,
    const ama10_core_device_weights_t *weights,
    uint32_t batch_size,
    ama10_cl_mem_t input_event,
    ama10_cl_mem_t query,
    ama10_cl_mem_t output_state,
    ama10_cl_mem_t layer_hidden_inputs,
    ama10_cl_mem_t layer_activities,
    ama10_cl_mem_t layer_fast_traces,
    ama10_cl_mem_t layer_slow_traces) {
    if (!layer_hidden_inputs || !layer_activities || !layer_fast_traces ||
        !layer_slow_traces) return -1;
    return core_model_forward_event_impl(m, weights, batch_size, input_event,
        query, output_state, NULL, layer_hidden_inputs, layer_activities,
        layer_fast_traces, layer_slow_traces);
}

int ama10_core_model_forward_event_probe(ama10_core_model_t *m,
                                         const ama10_core_device_weights_t *weights,
                                         uint32_t batch_size,
                                         ama10_cl_mem_t input_event,
                                         ama10_cl_mem_t query,
                                         ama10_cl_mem_t output_state,
                                         double layer_output_rms[AMA10_CORE_LAYERS]) {
    if (!layer_output_rms) return -1;
    return core_model_forward_event_impl(m, weights, batch_size, input_event,
        query, output_state, layer_output_rms, NULL, NULL, NULL, NULL);
}

int ama10_core_model_stack_self_test(ama10_ocl_ctx_t *ctx,
                                     ama10_ocl_kernels_t *gemm,
                                     const char *checkpoint,
                                     double *out_hidden_rms,
                                     double *out_event_delta_rms,
                                     uint64_t *out_peak_extra_bytes) {
    ama10_core_device_weights_t weights;
    ama10_core_model_t model;
    ama10_cl_mem_t input = NULL, query = NULL, output = NULL;
    ama10_cl_mem_t layer_hidden_inputs = NULL, layer_activities = NULL;
    float *host_layer_hidden_inputs = NULL, *host_layer_activities = NULL;
    float *host_last_activity = NULL;
    float host_input[AMA10_CORE_WIDTH], host_query[AMA10_CORE_QUERY];
    float output_a[AMA10_CORE_WIDTH], output_b[AMA10_CORE_WIDTH], output_repeat[AMA10_CORE_WIDTH];
    double rms = 0.0, delta_rms = 0.0, repeat_max = 0.0;
    double event1_act_rms = 0.0, event2_act_rms = 0.0;
    double event1_act_max = 0.0, event2_act_max = 0.0;
    double event1_trace_max = 0.0, event2_trace_max = 0.0;
    double event1_active_fraction = 0.0, event2_active_fraction = 0.0;
    double layer_rms[AMA10_CORE_LAYERS];
    double event1_layer_rms[AMA10_CORE_LAYERS], event2_layer_rms[AMA10_CORE_LAYERS];
    double input_rms = 0.0;
    double output_bound_max = 0.0;
    double tape_input_error = 0.0, tape_activity_error = 0.0;
    size_t hidden_tape_bytes = (size_t)AMA10_CORE_LAYERS *
        AMA10_CORE_WIDTH * sizeof(float);
    size_t activity_tape_bytes = (size_t)AMA10_CORE_LAYERS *
        AMA10_CORE_NODES * sizeof(float);
    uint64_t live_before, peak_before;
    int rc = -1;
    memset(&weights, 0, sizeof(weights)); memset(&model, 0, sizeof(model));
    if (!ctx || !ctx->initialized || !gemm || !checkpoint || !out_hidden_rms ||
        !out_event_delta_rms || !out_peak_extra_bytes) return -1;
    live_before = ctx->live_bytes;
    if (ama10_core_checkpoint_load_device(ctx, checkpoint, &weights) != 0) goto cleanup;
    peak_before = ctx->peak_bytes;
    if (ama10_core_model_init(&model, ctx, gemm, 1u) != 0) goto cleanup;
    input = ama10_ocl_alloc(ctx, sizeof(host_input));
    query = ama10_ocl_alloc(ctx, sizeof(host_query));
    output = ama10_ocl_alloc(ctx, sizeof(output_a));
    layer_hidden_inputs = ama10_ocl_alloc(ctx, hidden_tape_bytes);
    layer_activities = ama10_ocl_alloc(ctx, activity_tape_bytes);
    host_layer_hidden_inputs = (float *)malloc(hidden_tape_bytes);
    host_layer_activities = (float *)malloc(activity_tape_bytes);
    host_last_activity = (float *)malloc((size_t)AMA10_CORE_NODES * sizeof(float));
    if (!input || !query || !output || !layer_hidden_inputs || !layer_activities ||
        !host_layer_hidden_inputs || !host_layer_activities || !host_last_activity)
        goto cleanup;
    for (size_t i = 0; i < AMA10_CORE_WIDTH; ++i)
        host_input[i] = 0.07f * sinf((float)(i + 1u) * 0.017f);
    for (size_t i = 0; i < AMA10_CORE_WIDTH; ++i)
        input_rms += (double)host_input[i] * (double)host_input[i];
    input_rms = sqrt(input_rms / (double)AMA10_CORE_WIDTH);
    for (size_t i = 0; i < AMA10_CORE_QUERY; ++i)
        host_query[i] = 0.11f * cosf((float)(i + 3u) * 0.071f);
    if (ama10_ocl_h2d(ctx, input, 0, host_input, sizeof(host_input)) != 0 ||
        ama10_ocl_h2d(ctx, query, 0, host_query, sizeof(host_query)) != 0) goto cleanup;
    if (ama10_core_model_forward_event_probe(&model, &weights, 1u, input, query,
            output, layer_rms) != 0 || ama10_ocl_finish(ctx) != 0 ||
        core_model_probe_states(&model, &event1_act_rms, &event1_act_max,
            &event1_trace_max, &event1_active_fraction) != 0 ||
        ama10_ocl_d2h(ctx, output_a, output, 0, sizeof(output_a)) != 0) goto cleanup;
    memcpy(event1_layer_rms, layer_rms, sizeof(event1_layer_rms));
    if (ama10_core_model_forward_event_probe(&model, &weights, 1u, input, query,
            output, layer_rms) != 0 || ama10_ocl_finish(ctx) != 0 ||
        core_model_probe_states(&model, &event2_act_rms, &event2_act_max,
            &event2_trace_max, &event2_active_fraction) != 0 ||
        ama10_ocl_d2h(ctx, output_b, output, 0, sizeof(output_b)) != 0) goto cleanup;
    memcpy(event2_layer_rms, layer_rms, sizeof(event2_layer_rms));
    if (ama10_core_model_reset(&model) != 0 ||
        ama10_core_model_forward_event_tape(&model, &weights, 1u, input, query,
            output, layer_hidden_inputs, layer_activities) != 0 ||
        ama10_ocl_finish(ctx) != 0 ||
        ama10_ocl_d2h(ctx, output_repeat, output, 0, sizeof(output_repeat)) != 0 ||
        ama10_ocl_d2h(ctx, host_layer_hidden_inputs, layer_hidden_inputs, 0,
            hidden_tape_bytes) != 0 ||
        ama10_ocl_d2h(ctx, host_layer_activities, layer_activities, 0,
            activity_tape_bytes) != 0 ||
        ama10_ocl_d2h(ctx, host_last_activity,
            model.activity[AMA10_CORE_LAYERS - 1u], 0,
            (size_t)AMA10_CORE_NODES * sizeof(float)) != 0) goto cleanup;
    for (size_t i = 0; i < AMA10_CORE_WIDTH; ++i) {
        double e0 = fabs((double)host_layer_hidden_inputs[i] - (double)host_input[i]);
        if (!isfinite(host_layer_hidden_inputs[i]) || !isfinite(output_repeat[i]))
            goto cleanup;
        if (e0 > tape_input_error) tape_input_error = e0;
    }
    for (size_t i = 0; i < hidden_tape_bytes / sizeof(float); ++i)
        if (!isfinite(host_layer_hidden_inputs[i])) goto cleanup;
    for (size_t i = 0; i < activity_tape_bytes / sizeof(float); ++i)
        if (!isfinite(host_layer_activities[i])) goto cleanup;
    for (size_t i = 0; i < AMA10_CORE_NODES; ++i) {
        size_t last = (size_t)(AMA10_CORE_LAYERS - 1u) * AMA10_CORE_NODES + i;
        double e = fabs((double)host_layer_activities[last] -
                        (double)host_last_activity[i]);
        if (!isfinite(host_layer_activities[last]) || !isfinite(host_last_activity[i]))
            goto cleanup;
        if (e > tape_activity_error) tape_activity_error = e;
    }
    for (size_t i = 0; i < AMA10_CORE_WIDTH; ++i) {
        double a = output_a[i], db = (double)output_b[i] - (double)output_a[i];
        double er = fabs((double)output_repeat[i] - (double)output_a[i]);
        if (!isfinite(output_a[i]) || !isfinite(output_b[i]) ||
            !isfinite(output_repeat[i])) goto cleanup;
        rms += a * a; delta_rms += db * db;
        if (er > repeat_max) repeat_max = er;
        {
            double da = fabs((double)output_a[i] - (double)host_input[i]);
            double dbound = fabs((double)output_b[i] - (double)host_input[i]);
            if (da > output_bound_max) output_bound_max = da;
            if (dbound > output_bound_max) output_bound_max = dbound;
        }
    }
    rms = sqrt(rms / (double)AMA10_CORE_WIDTH);
    delta_rms = sqrt(delta_rms / (double)AMA10_CORE_WIDTH);
    for (uint32_t l = 0; l < AMA10_CORE_LAYERS; ++l) {
        double bound = input_rms + (double)(l + 1u) / 16.0 + 1.0e-3;
        if (!isfinite(event1_layer_rms[l]) || !isfinite(event2_layer_rms[l]) ||
            event1_layer_rms[l] > bound || event2_layer_rms[l] > bound) goto cleanup;
    }
    if (repeat_max > 2e-5 || rms == 0.0 || !isfinite(rms) || !isfinite(delta_rms) ||
        tape_input_error > 1e-7 || tape_activity_error > 1e-7 ||
        output_bound_max > 1.0001 || event1_act_max > 1.00001 ||
        event2_act_max > 1.00001 || event1_trace_max > 2.0001 ||
        event2_trace_max > 2.0001 || !isfinite(event1_act_rms) ||
        !isfinite(event2_act_rms)) goto cleanup;
    *out_hidden_rms = rms;
    *out_event_delta_rms = delta_rms;
    *out_peak_extra_bytes = ctx->peak_bytes >= peak_before ? ctx->peak_bytes - peak_before : 0u;
    printf("[CORE-STACK-BOUNDS] events=2 layers=%u hidden_delta_max=%.6g activity_rms=%.6g/%.6g "
           "activity_max=%.6g/%.6g active=%.6g/%.6g trace_abs_max=%.6g/%.6g "
           "tape_first_input/activity_max=%.3g/%.3g "
           "layer15_rms=%.6g/%.6g\n",
           (unsigned)AMA10_CORE_LAYERS, output_bound_max,
           event1_act_rms, event2_act_rms, event1_act_max, event2_act_max,
           event1_active_fraction, event2_active_fraction,
           event1_trace_max, event2_trace_max, tape_input_error,
           tape_activity_error,
           event1_layer_rms[AMA10_CORE_LAYERS - 1u],
           event2_layer_rms[AMA10_CORE_LAYERS - 1u]);
    printf("[CORE-STACK-LAYERS] event1/event2 RMS:");
    for (uint32_t l = 0; l < AMA10_CORE_LAYERS; ++l)
        printf(" %.4g/%.4g", event1_layer_rms[l], event2_layer_rms[l]);
    printf("\n");
    rc = 0;
cleanup:
    if (input) ama10_ocl_free(ctx, &input, sizeof(host_input));
    if (query) ama10_ocl_free(ctx, &query, sizeof(host_query));
    if (output) ama10_ocl_free(ctx, &output, sizeof(output_a));
    if (layer_hidden_inputs)
        ama10_ocl_free(ctx, &layer_hidden_inputs, hidden_tape_bytes);
    if (layer_activities)
        ama10_ocl_free(ctx, &layer_activities, activity_tape_bytes);
    free(host_layer_hidden_inputs);
    free(host_layer_activities);
    free(host_last_activity);
    ama10_core_model_destroy(&model);
    ama10_core_device_weights_release(ctx, &weights);
    if (ctx->live_bytes != live_before) return -2;
    return rc;
}

int ama10_core_model_event_state_tape_self_test(
    ama10_ocl_ctx_t *ctx, ama10_ocl_kernels_t *gemm,
    const ama10_core_device_weights_t *weights,
    double *out_max_abs_error) {
    ama10_core_model_t legacy, full;
    ama10_cl_mem_t input = NULL, query = NULL, legacy_output = NULL;
    ama10_cl_mem_t full_output = NULL, legacy_hidden = NULL;
    ama10_cl_mem_t legacy_activity = NULL, full_hidden = NULL;
    ama10_cl_mem_t full_activity = NULL, full_fast = NULL, full_slow = NULL;
    float *host_a = NULL, *host_b = NULL;
    float host_input[AMA10_CORE_WIDTH];
    float host_query[AMA10_CORE_QUERY];
    size_t hidden_bytes = (size_t)AMA10_CORE_WIDTH * sizeof(float);
    size_t query_bytes = (size_t)AMA10_CORE_QUERY * sizeof(float);
    size_t hidden_tape_bytes = (size_t)AMA10_CORE_LAYERS * hidden_bytes;
    size_t activity_tape_bytes = (size_t)AMA10_CORE_LAYERS *
        (size_t)AMA10_CORE_NODES * sizeof(float);
    size_t trace_row_bytes = (size_t)AMA10_CORE_EDGES * sizeof(float);
    size_t trace_tape_bytes = (size_t)AMA10_CORE_LAYERS * trace_row_bytes;
    size_t compare_bytes = trace_tape_bytes > hidden_tape_bytes ?
        trace_tape_bytes : hidden_tape_bytes;
    double max_error = 0.0;
    int legacy_ready = 0, full_ready = 0, rc = -1;
    enum { CORE_MODEL_STATE_TAPE_TEST_EVENTS = 4u };
    if (!ctx || !ctx->initialized || !gemm || !weights ||
        !weights->bf16_weights || weights->payload_bytes != AMA10_CORE_WEIGHT_BYTES ||
        !out_max_abs_error) return -1;
    *out_max_abs_error = 0.0;
    memset(&legacy, 0, sizeof(legacy));
    memset(&full, 0, sizeof(full));
    host_a = (float *)malloc(compare_bytes);
    host_b = (float *)malloc(compare_bytes);
    if (!host_a || !host_b ||
        ama10_core_model_init(&legacy, ctx, gemm, 1u) != 0) goto cleanup;
    legacy_ready = 1;
    if (ama10_core_model_init(&full, ctx, gemm, 1u) != 0) goto cleanup;
    full_ready = 1;
    input = ama10_ocl_alloc(ctx, hidden_bytes);
    query = ama10_ocl_alloc(ctx, query_bytes);
    legacy_output = ama10_ocl_alloc(ctx, hidden_bytes);
    full_output = ama10_ocl_alloc(ctx, hidden_bytes);
    legacy_hidden = ama10_ocl_alloc(ctx, hidden_tape_bytes);
    legacy_activity = ama10_ocl_alloc(ctx, activity_tape_bytes);
    full_hidden = ama10_ocl_alloc(ctx, hidden_tape_bytes);
    full_activity = ama10_ocl_alloc(ctx, activity_tape_bytes);
    full_fast = ama10_ocl_alloc(ctx, trace_tape_bytes);
    full_slow = ama10_ocl_alloc(ctx, trace_tape_bytes);
    if (!input || !query || !legacy_output || !full_output || !legacy_hidden ||
        !legacy_activity || !full_hidden || !full_activity || !full_fast ||
        !full_slow) goto cleanup;
    for (uint32_t event = 0u; event < CORE_MODEL_STATE_TAPE_TEST_EVENTS;
         ++event) {
        for (uint32_t d = 0u; d < AMA10_CORE_WIDTH; ++d) {
            double x = (double)(d + 1u) * 0.013 + (double)event * 0.19;
            host_input[d] = (float)(0.25 * sin(x) + 0.125 * cos(0.37 * x));
        }
        for (uint32_t q = 0u; q < AMA10_CORE_QUERY; ++q)
            host_query[q] = (float)(0.01 * (double)(q + 1u) +
                                     0.03 * (double)event);
        if (ama10_ocl_h2d(ctx, input, 0u, host_input, hidden_bytes) != 0 ||
            ama10_ocl_h2d(ctx, query, 0u, host_query, query_bytes) != 0 ||
            ama10_core_model_forward_event_tape(&legacy, weights, 1u, input,
                query, legacy_output, legacy_hidden, legacy_activity) != 0 ||
            ama10_core_model_forward_event_state_tape(&full, weights, 1u, input,
                query, full_output, full_hidden, full_activity, full_fast,
                full_slow) != 0) goto cleanup;

#define CORE_TAPE_COMPARE(dev_a, off_a, dev_b, off_b, nbytes) do { \
        if (ama10_ocl_d2h(ctx, host_a, (dev_a), (off_a), (nbytes)) != 0 || \
            ama10_ocl_d2h(ctx, host_b, (dev_b), (off_b), (nbytes)) != 0) \
            goto cleanup; \
        for (size_t ci = 0u; ci < (nbytes) / sizeof(float); ++ci) { \
            double ce = fabs((double)host_a[ci] - (double)host_b[ci]); \
            if (!isfinite(ce)) goto cleanup; \
            if (ce > max_error) max_error = ce; \
        } \
    } while (0)
        CORE_TAPE_COMPARE(full_hidden, 0u, legacy_hidden, 0u,
                          hidden_tape_bytes);
        CORE_TAPE_COMPARE(full_activity, 0u, legacy_activity, 0u,
                          activity_tape_bytes);
        CORE_TAPE_COMPARE(full_output, 0u, legacy_output, 0u, hidden_bytes);
        for (uint32_t l = 0u; l < AMA10_CORE_LAYERS; ++l) {
            CORE_TAPE_COMPARE(full_fast, (size_t)l * trace_row_bytes,
                legacy.fast[l], 0u, trace_row_bytes);
            CORE_TAPE_COMPARE(full_slow, (size_t)l * trace_row_bytes,
                legacy.slow[l], 0u, trace_row_bytes);
        }
#undef CORE_TAPE_COMPARE
    }
    *out_max_abs_error = max_error;
    rc = max_error == 0.0 ? 0 : -2;
cleanup:
    if (input) ama10_ocl_free(ctx, &input, hidden_bytes);
    if (query) ama10_ocl_free(ctx, &query, query_bytes);
    if (legacy_output) ama10_ocl_free(ctx, &legacy_output, hidden_bytes);
    if (full_output) ama10_ocl_free(ctx, &full_output, hidden_bytes);
    if (legacy_hidden) ama10_ocl_free(ctx, &legacy_hidden, hidden_tape_bytes);
    if (legacy_activity)
        ama10_ocl_free(ctx, &legacy_activity, activity_tape_bytes);
    if (full_hidden) ama10_ocl_free(ctx, &full_hidden, hidden_tape_bytes);
    if (full_activity) ama10_ocl_free(ctx, &full_activity, activity_tape_bytes);
    if (full_fast) ama10_ocl_free(ctx, &full_fast, trace_tape_bytes);
    if (full_slow) ama10_ocl_free(ctx, &full_slow, trace_tape_bytes);
    if (legacy_ready) ama10_core_model_destroy(&legacy);
    if (full_ready) ama10_core_model_destroy(&full);
    free(host_a); free(host_b);
    return rc;
}
