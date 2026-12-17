#include "ama10_core_dynamic_text_step.h"

#include "ama10_core.h"
#include "ama10_core_candidate.h"
#include "ama10_core_dynamic_cells.h"
#include "ama10_core_dynamic_decoder.h"
#include "ama10_core_dynamic_params.h"
#include "ama10_core_event_adapter.h"
#include "ama10_core_joint_optimizer.h"
#include "ama10_core_predictive_trace.h"
#include "ama10_core_sequence_bptt.h"
#include "ama10_core_token_objective.h"
#include "ama10_core_train_stream_data.h"
#include "ama10_ocl_kernels.h"
#include "ama10_typed_sft.h"

#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define DT_WIDTH AMA10_CORE_WIDTH
#define DT_QUERY AMA10_CORE_QUERY
#define DT_HISTORY AMA10_CORE_DD_HISTORY

static const char dt_device_source[] =
"__kernel void dt_context_gather(__global const float *core,"
"__global const uint *event_cell,__global float *context,uint events,uint width){"
"ulong q=(ulong)get_global_id(0);if(q>=(ulong)events*width)return;"
"uint t=(uint)(q/width),d=(uint)(q%width),c=event_cell[t];"
"context[q]=c==0xffffffffu?0.0f:core[(ulong)c*width+d];}\n"
"__kernel void dt_context_reduce(__global const float *dcontext,"
"__global const uint *starts,__global const uint *counts,"
"__global float *dcore,uint cells,uint events,uint width){"
"ulong q=(ulong)get_global_id(0);if(q>=(ulong)cells*width)return;"
"uint c=(uint)(q/width),d=(uint)(q%width),s=starts[c],n=counts[c];"
"float z=0.0f;for(uint i=0;i<n;i++)z+=dcontext[(ulong)(s+i)*width+d];"
"dcore[q]=z;}\n"
"__kernel void dt_add(__global const float *a,__global const float *b,"
"__global float *out,ulong n){ulong i=(ulong)get_global_id(0);"
"if(i<n)out[i]=a[i]+b[i];}\n";

static int dt_mul_size(size_t a, size_t b, size_t *out) {
    if (!out || (a && b > SIZE_MAX / a)) return -1;
    *out = a * b;
    return 0;
}

static int dt_local_size(const ama10_ocl_ctx_t *ctx, size_t *out) {
    size_t n;
    if (!ctx || !out || !ctx->info.max_wg_size) return -1;
    n = ctx->info.max_wg_size < 256u ? ctx->info.max_wg_size : 256u;
    while (n && (n & (n - 1u)) != 0u) n &= n - 1u;
    if (!n) return -1;
    *out = n;
    return 0;
}

static int dt_launch(ama10_ocl_ctx_t *ctx, ama10_cl_kernel_t kernel,
                     size_t count) {
    size_t local, global;
    if (!ctx || !kernel || !count || dt_local_size(ctx, &local) != 0 ||
        count > SIZE_MAX - (local - 1u)) return -1;
    global = ((count + local - 1u) / local) * local;
    return ama10_ocl_launch_1d(ctx, kernel, global, local);
}

static int dt_set_mem(ama10_cl_kernel_t kernel, uint32_t index,
                      ama10_cl_mem_t memory) {
    return memory ? ama10_ocl_set_arg(kernel, index, sizeof(memory),
                                      &memory) : -1;
}

static int dt_candidate_is_new(const char *path) {
    FILE *file;
    if (!path || !path[0]) return -1;
    errno = 0;
    file = fopen(path, "rb");
    if (file) {
        (void)fclose(file);
        return 1;
    }
    return errno == ENOENT ? 0 : -1;
}

static void dt_make_protocol_metadata(
    const ama10_core_train_stream_segment_t *segment,
    uint32_t event_count, uint32_t *roles, uint32_t *modalities,
    uint8_t *byte_values, uint8_t *byte_present) {
    uint32_t role = 0u;
    uint32_t modality = AMA10_CORE_DYNAMIC_MODALITY_TOKEN;
    for (uint32_t i = 0u; i < event_count; ++i) {
        uint16_t id = segment->ids[i];
        if (id == AMA10_TOK_ROLE_SYSTEM) role = 1u;
        else if (id == AMA10_TOK_ROLE_USER) role = 2u;
        else if (id == AMA10_TOK_ROLE_ASSIST) role = 3u;
        else if (id == AMA10_TOK_ROLE_TOOL_C) role = 4u;
        else if (id == AMA10_TOK_ROLE_TOOL_R) role = 5u;
        else if (id == AMA10_TOK_IMAGE)
            modality = AMA10_CORE_DYNAMIC_MODALITY_IMAGE;
        else if (id == AMA10_TOK_AUDIO)
            modality = AMA10_CORE_DYNAMIC_MODALITY_AUDIO;
        else if (id == AMA10_TOK_VIDEO)
            modality = AMA10_CORE_DYNAMIC_MODALITY_PHYSICAL;

        if (segment->record_boundary[i]) {
            /* A record-final EOS gets its own role sentinel. Resetting the
             * parser state makes the following record close that span too. */
            roles[i] = 6u;
            modalities[i] = AMA10_CORE_DYNAMIC_MODALITY_TOKEN;
            role = 0u;
            modality = AMA10_CORE_DYNAMIC_MODALITY_TOKEN;
        } else {
            roles[i] = role;
            modalities[i] = modality;
        }
        byte_present[i] = (uint8_t)(id < 256u);
        byte_values[i] = byte_present[i] ? (uint8_t)id : 0u;
    }
}

static int dt_build_context_map(
    uint32_t events, uint64_t event_offset,
    const ama10_core_dynamic_cell_span_t *spans, uint32_t cells,
    uint32_t *event_cell, uint32_t *range_start, uint32_t *range_count) {
    uint32_t cursor = 0u;
    if (!events || !spans || !cells || !event_cell || !range_start ||
        !range_count) return -1;
    for (uint32_t c = 0u; c < cells; ++c) {
        uint64_t first = spans[c].first_event_offset;
        uint64_t count = spans[c].event_count;
        if (!count || first < event_offset ||
            first - event_offset != cursor || count > events - cursor)
            return -2;
        for (uint32_t j = 0u; j < (uint32_t)count; ++j) {
            uint32_t e = cursor + j;
            event_cell[e] = (j + 1u == (uint32_t)count) ? c :
                            (c == 0u ? UINT32_MAX : c - 1u);
        }
        cursor += (uint32_t)count;
    }
    if (cursor != events) return -3;
    for (uint32_t c = 0u; c < cells; ++c) {
        uint32_t first = UINT32_MAX, count = 0u, last = UINT32_MAX;
        for (uint32_t e = 0u; e < events; ++e) {
            if (event_cell[e] == c) {
                if (first == UINT32_MAX) first = e;
                last = e;
                ++count;
            }
        }
        if (!count || last - first + 1u != count) return -4;
        range_start[c] = first;
        range_count[c] = count;
    }
    return 0;
}

static double dt_router_norm(
    const ama10_core_dynamic_router_gradient_t *gradient) {
    const float *p;
    size_t n;
    double sum = 0.0;
    if (!gradient) return 0.0;
    p = (const float *)gradient;
    n = sizeof(*gradient) / sizeof(float);
    for (size_t i = 0u; i < n; ++i) sum += (double)p[i] * p[i];
    return sqrt(sum);
}

static uint64_t dt_active_bytes(const ama10_core_joint_optimizer_t *optimizer) {
    uint64_t bytes = 0u;
    if (!optimizer) return 0u;
    for (size_t i = 0u; i < optimizer->tensor_count; ++i) {
        if ((optimizer->active[i / 64u] & (UINT64_C(1) << (i % 64u))) != 0u)
            bytes += optimizer->descriptors[i].bytes;
    }
    return bytes;
}

static void dt_free(ama10_ocl_ctx_t *ctx, ama10_cl_mem_t *buffer,
                   size_t bytes) {
    if (ctx && ctx->initialized && buffer && *buffer)
        (void)ama10_ocl_free(ctx, buffer, bytes);
}

int ama10_core_dynamic_text_train_step(
    const ama10_core_dynamic_text_step_config_t *config,
    ama10_core_dynamic_text_step_result_t *result) {
    ama10_ocl_ctx_t ctx;
    ama10_ocl_kernels_t gemm;
    ama10_core_device_weights_t online, target;
    ama10_core_joint_optimizer_t optimizer;
    ama10_core_dynamic_params_binding_t dynamic_binding;
    ama10_core_dynamic_params_t *dynamic_params, *target_params;
    ama10_core_dynamic_gradients_t *dynamic_gradients;
    ama10_core_train_stream_t *stream;
    ama10_core_train_stream_config_t stream_config;
    ama10_core_train_stream_segment_t segment;
    ama10_core_train_stream_info_t stream_info;
    ama10_core_dynamic_cell_state_t cell_state;
    ama10_core_dynamic_cells_t cells;
    ama10_core_predictive_trace_t trace;
    ama10_core_predictive_trace_state_t trace_state, terminal_trace_gradient;
    ama10_core_predictive_trace_state_t initial_trace_gradient;
    ama10_core_dynamic_decoder_t decoder;
    ama10_core_dynamic_cell_input_t cell_input;
    ama10_core_dynamic_cell_span_t *spans;
    ama10_core_sequence_bptt_t bptt;
    ama10_core_event_adapter_t token_adapter, cell_adapter;
    ama10_core_token_objective_t token_objective;
    ama10_core_manifest_t manifest;
    ama10_cl_program_t helper_program;
    ama10_cl_kernel_t context_gather, context_reduce, add_features;
    ama10_cl_mem_t token_embeddings, byte_events, zero_event_query;
    ama10_cl_mem_t cell_features, zero_cell_query, cell_events;
    ama10_cl_mem_t core_outputs, core_d_outputs, core_d_inputs, core_d_queries;
    ama10_cl_mem_t context_device, decoder_d_context, d_core_context;
    ama10_cl_mem_t event_cell_device, range_start_device, range_count_device;
    ama10_cl_mem_t d_cell_features, d_pool_features, d_trace_features;
    ama10_cl_mem_t d_byte_events, d_token_embeddings, d_token_table;
    ama10_cl_mem_t token_adapter_d_query, cell_adapter_d_query;
    ama10_cl_mem_t router_inputs_device, d_router_inputs_device;
    ama10_cl_mem_t d_scan_router_inputs_device, d_combined_router_gradient;
    ama10_cl_mem_t output_logits_device;
    uint32_t *ids_u32;
    uint32_t *roles, *modalities;
    uint64_t *position_ids, *cell_positions;
    uint32_t *event_cell, *range_start, *range_count;
    uint16_t *targets_u16, *history;
    uint8_t *target_mask, *byte_values, *byte_present;
    uint8_t *boundaries, *forced_before, *eligible_mask;
    float *probabilities, *pool_boundary_gradient, *rate_boundary_gradient;
    float *router_boundary_gradient, *open_sum, *open_after, *open_before;
    uint8_t *payload;
    size_t event_bytes, query_bytes, cell_query_bytes, cell_bytes, core_bytes;
    size_t router_bytes, history_bytes, decoder_logits_bytes;
    size_t payload_bytes, n;
    uint32_t input_symbols, events, active_targets, cell_count, core_chunk;
    uint32_t learned_boundary_count = 0u, forced_boundary_count = 0u;
    uint32_t eligible_router_events = 0u;
    float text_loss, rate_loss, target_span, hard_boundary_rate = 0.0f;
    float soft_boundary_rate = 0.0f;
    int status, output_check, stream_status;
    int stream_ready, cells_ready, trace_ready, decoder_ready, bptt_ready;
    int token_adapter_ready, cell_adapter_ready, token_objective_ready;
    int optimizer_ready, weights_ready, target_ready, binding_ready;

    memset(&ctx, 0, sizeof(ctx));
    memset(&gemm, 0, sizeof(gemm));
    memset(&online, 0, sizeof(online));
    memset(&target, 0, sizeof(target));
    memset(&optimizer, 0, sizeof(optimizer));
    memset(&dynamic_binding, 0, sizeof(dynamic_binding));
    memset(&stream_config, 0, sizeof(stream_config));
    memset(&segment, 0, sizeof(segment));
    memset(&stream_info, 0, sizeof(stream_info));
    memset(&cell_state, 0, sizeof(cell_state));
    memset(&cells, 0, sizeof(cells));
    memset(&trace, 0, sizeof(trace));
    memset(&trace_state, 0, sizeof(trace_state));
    memset(&terminal_trace_gradient, 0, sizeof(terminal_trace_gradient));
    memset(&initial_trace_gradient, 0, sizeof(initial_trace_gradient));
    memset(&decoder, 0, sizeof(decoder));
    memset(&cell_input, 0, sizeof(cell_input));
    memset(&bptt, 0, sizeof(bptt));
    memset(&token_adapter, 0, sizeof(token_adapter));
    memset(&cell_adapter, 0, sizeof(cell_adapter));
    memset(&token_objective, 0, sizeof(token_objective));
    memset(&manifest, 0, sizeof(manifest));
    stream = NULL;
    dynamic_params = NULL;
    target_params = NULL;
    dynamic_gradients = NULL;
    helper_program = NULL;
    context_gather = NULL;
    context_reduce = NULL;
    add_features = NULL;
    token_embeddings = byte_events = zero_event_query = NULL;
    cell_features = zero_cell_query = cell_events = NULL;
    core_outputs = core_d_outputs = core_d_inputs = core_d_queries = NULL;
    context_device = decoder_d_context = d_core_context = NULL;
    event_cell_device = range_start_device = range_count_device = NULL;
    d_cell_features = d_pool_features = d_trace_features = NULL;
    d_byte_events = d_token_embeddings = d_token_table = NULL;
    token_adapter_d_query = cell_adapter_d_query = NULL;
    router_inputs_device = d_router_inputs_device = output_logits_device = NULL;
    d_scan_router_inputs_device = d_combined_router_gradient = NULL;
    spans = NULL;
    ids_u32 = NULL;
    roles = modalities = NULL;
    position_ids = cell_positions = NULL;
    event_cell = range_start = range_count = NULL;
    targets_u16 = history = NULL;
    target_mask = byte_values = byte_present = NULL;
    boundaries = forced_before = eligible_mask = NULL;
    probabilities = pool_boundary_gradient = rate_boundary_gradient = NULL;
    router_boundary_gradient = open_sum = open_after = open_before = NULL;
    payload = NULL;
    stream_ready = cells_ready = trace_ready = decoder_ready = bptt_ready = 0;
    token_adapter_ready = cell_adapter_ready = token_objective_ready = 0;
    optimizer_ready = weights_ready = target_ready = binding_ready = 0;
    event_bytes = query_bytes = cell_bytes = core_bytes = router_bytes = 0u;
    cell_query_bytes = history_bytes = decoder_logits_bytes = 0u;
    payload_bytes = n = 0u;
    input_symbols = events = active_targets = cell_count = core_chunk = 0u;
    text_loss = rate_loss = 0.0f;
    target_span = 0.0f;
    status = -1;

    if (result) memset(result, 0, sizeof(*result));
    if (!config || !result || !config->train_path || !config->seed_checkpoint ||
        !config->candidate_out || config->platform_idx < 0 ||
        config->device_idx < 0 || config->max_events < 2u ||
        config->max_events > 512u || !config->chunk_size ||
        config->chunk_size > config->max_events ||
        !isfinite(config->learning_rate) || config->learning_rate <= 0.0f ||
        !isfinite(config->rate_lambda) || config->rate_lambda < 0.0f ||
        !isfinite(config->target_span) ||
        (config->target_span > 0.0f && config->target_span <= 1.0f) ||
        !isfinite(config->weight_decay) || config->weight_decay < 0.0f ||
        !isfinite(config->target_ema_beta) || config->target_ema_beta < 0.0f ||
        config->target_ema_beta >= 1.0f ||
        strcmp(config->seed_checkpoint, config->candidate_out) == 0)
        goto done;
    target_span = config->target_span > 0.0f ? config->target_span : 4.5f;
    output_check = dt_candidate_is_new(config->candidate_out);
    if (output_check != 0) { status = output_check > 0 ? -2 : -3; goto done; }
    dynamic_params = (ama10_core_dynamic_params_t *)calloc(
        1u, sizeof(*dynamic_params));
    target_params = (ama10_core_dynamic_params_t *)calloc(
        1u, sizeof(*target_params));
    dynamic_gradients = (ama10_core_dynamic_gradients_t *)calloc(
        1u, sizeof(*dynamic_gradients));
    if (!dynamic_params || !target_params || !dynamic_gradients) {
        status = -4; goto done;
    }

    stream_config.path = config->train_path;
    stream_config.seed = config->stream_seed;
    stream_config.epoch = config->stream_epoch;
    if (ama10_core_train_stream_open(&stream, &stream_config) !=
        AMA10_CORE_TRAIN_STREAM_OK) { status = -4; goto done; }
    stream_ready = 1;
    if (ama10_core_train_stream_get_info(stream, &stream_info) !=
        AMA10_CORE_TRAIN_STREAM_OK) { status = -5; goto done; }
    stream_status = ama10_core_train_stream_next_segment(
        stream, config->max_events, &segment);
    if (stream_status != AMA10_CORE_TRAIN_STREAM_OK ||
        segment.count < 2u || segment.count > config->max_events) {
        status = -6; goto done;
    }
    input_symbols = (uint32_t)segment.count;
    events = input_symbols - 1u;
    n = (size_t)events;
    for (uint32_t i = 0u; i < input_symbols; ++i) {
        if (segment.ids[i] >= AMA10_CORE_VOCAB ||
            segment.assistant_target[i] > 1u) { status = -7; goto done; }
        if (i && segment.assistant_target[i]) ++active_targets;
    }
    if (!active_targets) { status = -8; goto done; }
    if (dt_mul_size(n, DT_WIDTH * sizeof(float), &event_bytes) != 0 ||
        dt_mul_size(n, DT_QUERY * sizeof(float), &query_bytes) != 0 ||
        dt_mul_size(n, AMA10_CORE_DYNAMIC_ROUTER_INPUT_WIDTH * sizeof(float),
                    &router_bytes) != 0 ||
        dt_mul_size(n, DT_HISTORY * sizeof(uint16_t), &history_bytes) != 0 ||
        dt_mul_size(n, AMA10_CORE_VOCAB * sizeof(float),
                    &decoder_logits_bytes) != 0) { status = -9; goto done; }

    ids_u32 = (uint32_t *)malloc(n * sizeof(*ids_u32));
    target_mask = (uint8_t *)malloc(n * sizeof(*target_mask));
    targets_u16 = (uint16_t *)malloc(n * sizeof(*targets_u16));
    history = (uint16_t *)malloc(history_bytes);
    roles = (uint32_t *)malloc(n * sizeof(*roles));
    modalities = (uint32_t *)malloc(n * sizeof(*modalities));
    byte_values = (uint8_t *)malloc(n);
    byte_present = (uint8_t *)malloc(n);
    position_ids = (uint64_t *)malloc(n * sizeof(*position_ids));
    if (!ids_u32 || !target_mask ||
        !targets_u16 || !history || !roles || !modalities || !byte_values ||
        !byte_present || !position_ids) { status = -10; goto done; }
    for (uint32_t t = 0u; t < events; ++t) {
        ids_u32[t] = segment.ids[t];
        targets_u16[t] = segment.ids[t + 1u];
        target_mask[t] = segment.assistant_target[t + 1u];
        if (targets_u16[t] != segment.ids[t + 1u] ||
            target_mask[t] != segment.assistant_target[t + 1u]) {
            status = -10; goto done;
        }
        position_ids[t] = (uint64_t)t;
        for (uint32_t k = 0u; k < DT_HISTORY; ++k) {
            int64_t source = (int64_t)t + 1 - (int64_t)DT_HISTORY +
                             (int64_t)k;
            history[(size_t)t * DT_HISTORY + k] = source < 0 ?
                AMA10_TOK_BOS : segment.ids[(size_t)source];
        }
    }
    dt_make_protocol_metadata(&segment, events, roles, modalities,
                              byte_values, byte_present);

    if (ama10_ocl_init(&ctx, config->platform_idx, config->device_idx) != 0 ||
        ama10_ocl_kernels_init(&gemm, &ctx) != 0) { status = -11; goto done; }
    if (ama10_core_checkpoint_load_device(&ctx, config->seed_checkpoint,
                                         &online) != 0) {
        status = -12; goto done;
    }
    weights_ready = 1;
    if (ama10_core_checkpoint_load_device(&ctx, config->seed_checkpoint,
                                         &target) != 0) {
        status = -13; goto done;
    }
    target_ready = 1;
    if (online.seed != target.seed ||
        online.manifest.tensor_count != AMA10_CORE_TENSOR_COUNT ||
        target.manifest.tensor_count != AMA10_CORE_TENSOR_COUNT ||
        ama10_core_manifest_validate(&online.manifest) != 0) {
        status = -14; goto done;
    }
    manifest = online.manifest;
    if (ama10_core_joint_optimizer_init(&optimizer, &ctx, &online, &target) != 0) {
        status = -15; goto done;
    }
    optimizer_ready = 1;
    if (ama10_core_dynamic_params_load_online(&optimizer, dynamic_params) != 0 ||
        ama10_core_dynamic_params_load_target(&optimizer, target_params) != 0 ||
        ama10_core_joint_optimizer_zero_grad(&optimizer) != 0) {
        status = -16; goto done;
    }
    if (ama10_core_dynamic_cells_init(&cells, &ctx, DT_WIDTH, events) != 0) {
        status = -17; goto done;
    }
    cells_ready = 1;
    if (ama10_core_dynamic_cell_state_init_opencl(&cell_state, &cells, 0u, 0u,
                                                   0u) != 0) {
        status = -18; goto done;
    }
    if (ama10_core_predictive_trace_init(&trace, &ctx, events) != 0) {
        status = -19; goto done;
    }
    trace_ready = 1;
    ama10_core_predictive_trace_state_reset(&trace_state);
    if (ama10_core_dynamic_decoder_init(&decoder, &ctx, events) != 0) {
        status = -20; goto done;
    }
    decoder_ready = 1;
    core_chunk = config->chunk_size < events ? config->chunk_size : events;
    if (ama10_core_sequence_bptt_init(&bptt, &ctx, &gemm, events,
                                       core_chunk) != 0) {
        status = -21; goto done;
    }
    bptt_ready = 1;
    if (ama10_core_event_adapter_init(&token_adapter, &ctx, &gemm, events) != 0) {
        status = -22; goto done;
    }
    token_adapter_ready = 1;
    if (ama10_core_event_adapter_init(&cell_adapter, &ctx, &gemm, events) != 0) {
        status = -23; goto done;
    }
    cell_adapter_ready = 1;
    if (ama10_core_token_objective_init(&token_objective, &ctx, &gemm) != 0) {
        status = -24; goto done;
    }
    token_objective_ready = 1;
    if (ama10_core_dynamic_params_binding_init(&dynamic_binding, &ctx) != 0) {
        status = -25; goto done;
    }
    binding_ready = 1;

    token_embeddings = ama10_ocl_alloc(&ctx, event_bytes);
    byte_events = ama10_ocl_alloc(&ctx, event_bytes);
    zero_event_query = ama10_ocl_alloc(&ctx, query_bytes);
    if (!token_embeddings || !byte_events || !zero_event_query ||
        ama10_ocl_zero(&ctx, zero_event_query, 0u, query_bytes) != 0 ||
        ama10_core_token_objective_lookup(&token_objective, &online, ids_u32,
            1u, events, token_embeddings) != 0 ||
        ama10_core_event_adapter_forward_u64(&token_adapter, &online,
            AMA10_CORE_EVENT_TOKEN, events, token_embeddings,
            zero_event_query, position_ids, byte_events) != 0) {
        status = -26; goto done;
    }
    if (ama10_core_predictive_trace_forward_opencl(&trace, &dynamic_params->traces,
            &trace_state, byte_events, events, &router_inputs_device) != 0) {
        status = -27; goto done;
    }
    probabilities = (float *)malloc(n * sizeof(*probabilities));
    boundaries = (uint8_t *)malloc(n);
    forced_before = (uint8_t *)malloc(n);
    eligible_mask = (uint8_t *)malloc(n);
    spans = (ama10_core_dynamic_cell_span_t *)calloc(
        n + 1u, sizeof(*spans));
    if (!probabilities || !boundaries || !forced_before || !eligible_mask || !spans) {
        status = -28; goto done;
    }
    memset(&cell_input, 0, sizeof(cell_input));
    cell_input.event_count = events;
    cell_input.event_offset = 0u;
    cell_input.byte_offset = 0u;
    cell_input.features = NULL;
    cell_input.router_inputs = NULL;
    cell_input.symbols = segment.ids;
    cell_input.byte_values = byte_values;
    cell_input.byte_present = byte_present;
    cell_input.role_ids = roles;
    cell_input.modality_ids = modalities;
    cell_input.assistant_target_mask = segment.assistant_target;
    cell_input.record_boundary = segment.record_boundary;
    if (ama10_core_dynamic_cells_forward_opencl_device(&cells, &cell_state,
            &dynamic_params->router, &cell_input, byte_events,
            router_inputs_device, 1, &cell_features, spans, n + 1u,
            probabilities, boundaries, forced_before, &cell_count) != 0 ||
        !cell_count || cell_count > events) {
        status = -29; goto done;
    }
    if (dt_mul_size(cell_count, DT_WIDTH * sizeof(float), &cell_bytes) != 0 ||
        dt_mul_size(cell_count, DT_QUERY * sizeof(float), &cell_query_bytes) != 0 ||
        dt_mul_size(cell_count, DT_WIDTH * sizeof(float), &core_bytes) != 0 ||
        core_bytes != cell_bytes) { status = -30; goto done; }
    cell_positions = (uint64_t *)malloc((size_t)cell_count * sizeof(*cell_positions));
    event_cell = (uint32_t *)malloc(n * sizeof(*event_cell));
    range_start = (uint32_t *)malloc((size_t)cell_count * sizeof(*range_start));
    range_count = (uint32_t *)malloc((size_t)cell_count * sizeof(*range_count));
    pool_boundary_gradient = (float *)malloc(n * sizeof(*pool_boundary_gradient));
    rate_boundary_gradient = (float *)malloc(n * sizeof(*rate_boundary_gradient));
    router_boundary_gradient = (float *)malloc(n * sizeof(*router_boundary_gradient));
    open_sum = (float *)calloc(DT_WIDTH, sizeof(*open_sum));
    open_after = (float *)calloc(DT_WIDTH, sizeof(*open_after));
    open_before = (float *)malloc(DT_WIDTH * sizeof(*open_before));
    if (!cell_positions || !event_cell || !range_start || !range_count ||
        !pool_boundary_gradient || !rate_boundary_gradient ||
        !router_boundary_gradient || !open_sum || !open_after || !open_before ||
        dt_build_context_map(events, 0u, spans, cell_count, event_cell,
                             range_start, range_count) != 0) {
        status = -31; goto done;
    }
    for (uint32_t c = 0u; c < cell_count; ++c) {
        if (spans[c].cell_id > AMA10_CORE_MAX_LONG_POSITION ||
            (c && spans[c].cell_id != spans[c - 1u].cell_id + 1u)) {
            status = -31; goto done;
        }
        cell_positions[c] = spans[c].cell_id;
    }
    zero_cell_query = ama10_ocl_alloc(&ctx, cell_query_bytes);
    cell_events = ama10_ocl_alloc(&ctx, cell_bytes);
    core_outputs = ama10_ocl_alloc(&ctx, core_bytes);
    core_d_outputs = ama10_ocl_alloc(&ctx, core_bytes);
    core_d_inputs = ama10_ocl_alloc(&ctx, cell_bytes);
    core_d_queries = ama10_ocl_alloc(&ctx, cell_query_bytes);
    context_device = ama10_ocl_alloc(&ctx, event_bytes);
    /* backward_device returns the decoder-owned d_context buffer here. */
    decoder_d_context = NULL;
    d_core_context = ama10_ocl_alloc(&ctx, core_bytes);
    event_cell_device = ama10_ocl_alloc(&ctx, n * sizeof(uint32_t));
    range_start_device = ama10_ocl_alloc(&ctx, (size_t)cell_count * sizeof(uint32_t));
    range_count_device = ama10_ocl_alloc(&ctx, (size_t)cell_count * sizeof(uint32_t));
    token_adapter_d_query = ama10_ocl_alloc(&ctx, query_bytes);
    cell_adapter_d_query = ama10_ocl_alloc(&ctx, cell_query_bytes);
    d_cell_features = ama10_ocl_alloc(&ctx, cell_bytes);
    d_byte_events = ama10_ocl_alloc(&ctx, event_bytes);
    d_token_embeddings = ama10_ocl_alloc(&ctx, event_bytes);
    d_token_table = ama10_ocl_alloc(&ctx,
        (size_t)AMA10_CORE_VOCAB * DT_WIDTH * sizeof(float));
    if (!zero_cell_query || !cell_events || !core_outputs || !core_d_outputs ||
        !core_d_inputs || !core_d_queries || !context_device ||
        !d_core_context || !event_cell_device ||
        !range_start_device || !range_count_device || !token_adapter_d_query ||
        !cell_adapter_d_query || !d_cell_features || !d_byte_events ||
        !d_token_embeddings || !d_token_table ||
        ama10_ocl_zero(&ctx, zero_cell_query, 0u, cell_query_bytes) != 0 ||
        ama10_ocl_zero(&ctx, token_adapter_d_query, 0u, query_bytes) != 0 ||
        ama10_ocl_zero(&ctx, cell_adapter_d_query, 0u,
                       cell_query_bytes) != 0 ||
        ama10_ocl_zero(&ctx, d_token_table, 0u,
            (size_t)AMA10_CORE_VOCAB * DT_WIDTH * sizeof(float)) != 0 ||
        ama10_ocl_h2d(&ctx, event_cell_device, 0u, event_cell,
            n * sizeof(uint32_t)) != 0 ||
        ama10_ocl_h2d(&ctx, range_start_device, 0u, range_start,
            (size_t)cell_count * sizeof(uint32_t)) != 0 ||
        ama10_ocl_h2d(&ctx, range_count_device, 0u, range_count,
            (size_t)cell_count * sizeof(uint32_t)) != 0) {
        status = -32; goto done;
    }
    if (ama10_core_event_adapter_forward_u64(&cell_adapter, &online,
            AMA10_CORE_EVENT_TOKEN, cell_count, cell_features,
            zero_cell_query, cell_positions, cell_events) != 0 ||
        ama10_core_sequence_bptt_forward(&bptt, &online, cell_count,
            cell_events, zero_cell_query, core_outputs) != 0) {
        status = -33; goto done;
    }
    if (ama10_ocl_build_program(&ctx, dt_device_source, NULL,
                                &helper_program) != 0 ||
        ama10_ocl_create_kernel(helper_program, "dt_context_gather",
                                &context_gather) != 0 ||
        ama10_ocl_create_kernel(helper_program, "dt_context_reduce",
                                &context_reduce) != 0 ||
        ama10_ocl_create_kernel(helper_program, "dt_add", &add_features) != 0) {
        status = -34; goto done;
    }
    if (dt_set_mem(context_gather, 0u, core_outputs) != 0 ||
        dt_set_mem(context_gather, 1u, event_cell_device) != 0 ||
        dt_set_mem(context_gather, 2u, context_device) != 0 ||
        ama10_ocl_set_arg(context_gather, 3u, sizeof(events), &events) != 0 ||
        ama10_ocl_set_arg(context_gather, 4u, sizeof((uint32_t){DT_WIDTH}),
                          &(uint32_t){DT_WIDTH}) != 0 ||
        dt_launch(&ctx, context_gather, n * DT_WIDTH) != 0) {
        status = -35; goto done;
    }
    if (ama10_core_dynamic_decoder_forward_device(&decoder, &dynamic_params->decoder,
            context_device, history, events, &output_logits_device) != 0 ||
        ama10_core_dynamic_decoder_masked_ce_device(&decoder, targets_u16,
            target_mask, events, &text_loss) != 0 ||
        ama10_core_dynamic_decoder_backward_device(&decoder,
            &dynamic_params->decoder, events, &decoder_d_context,
            &dynamic_gradients->decoder) != 0) {
        status = -36; goto done;
    }
    {
        uint32_t width = DT_WIDTH;
        if (dt_set_mem(context_reduce, 0u, decoder_d_context) != 0 ||
            dt_set_mem(context_reduce, 1u, range_start_device) != 0 ||
            dt_set_mem(context_reduce, 2u, range_count_device) != 0 ||
            dt_set_mem(context_reduce, 3u, d_core_context) != 0 ||
            ama10_ocl_set_arg(context_reduce, 4u, sizeof(cell_count),
                              &cell_count) != 0 ||
            ama10_ocl_set_arg(context_reduce, 5u, sizeof(events), &events) != 0 ||
            ama10_ocl_set_arg(context_reduce, 6u, sizeof(width), &width) != 0 ||
            dt_launch(&ctx, context_reduce, (size_t)cell_count * DT_WIDTH) != 0) {
            status = -37; goto done;
        }
    }
    if (ama10_core_sequence_bptt_backward(&bptt, &online, cell_count,
            cell_events, zero_cell_query, d_core_context, &optimizer,
            core_d_inputs, core_d_queries) != 0 ||
        ama10_core_event_adapter_backward(&cell_adapter, &online,
            AMA10_CORE_EVENT_TOKEN, cell_count, cell_features, zero_cell_query,
            core_d_inputs, &optimizer, d_cell_features,
            cell_adapter_d_query) != 0) {
        status = -38; goto done;
    }
    if (ama10_core_dynamic_cells_scan_vjp_opencl_device(&cells, events, 0u,
            byte_events, router_inputs_device, &dynamic_params->router,
            boundaries, forced_before, spans, cell_count, d_cell_features,
            open_sum, 0u, open_after, &d_pool_features,
            &d_scan_router_inputs_device, pool_boundary_gradient, open_before,
            &dynamic_gradients->router) != 0) {
        status = -39; goto done;
    }
    for (uint32_t t = 0u; t < events; ++t)
        eligible_mask[t] = (uint8_t)(forced_before[t] == 0u &&
                                     byte_present[t] != 0u);
    if (ama10_core_dynamic_cells_ratio_objective_eligible_opencl(&cells, events,
            probabilities, boundaries, eligible_mask, target_span,
            config->rate_lambda, &rate_loss, &hard_boundary_rate,
            &soft_boundary_rate, &eligible_router_events,
            rate_boundary_gradient) != 0) {
        status = -40; goto done;
    }
    for (uint32_t t = 0u; t < events; ++t) {
        learned_boundary_count += eligible_mask[t] && boundaries[t] != 0u;
        forced_boundary_count += forced_before[t] != 0u;
        router_boundary_gradient[t] = pool_boundary_gradient[t] +
                                      rate_boundary_gradient[t];
    }
    if (ama10_core_dynamic_cells_route_vjp_opencl_device(&cells, events,
            router_inputs_device, modalities, probabilities,
            router_boundary_gradient, &dynamic_params->router,
            &d_router_inputs_device, &dynamic_gradients->router) != 0 ||
        ama10_core_dynamic_cells_add_router_input_gradients(&cells, events,
            d_router_inputs_device, d_scan_router_inputs_device,
            &d_combined_router_gradient) != 0 ||
        ama10_core_predictive_trace_backward_device(&trace,
            &dynamic_params->traces, byte_events, d_combined_router_gradient, events,
            &terminal_trace_gradient, &d_trace_features,
            &initial_trace_gradient, &dynamic_gradients->traces) != 0) {
        status = -41; goto done;
    }
    if (dt_set_mem(add_features, 0u, d_pool_features) != 0 ||
        dt_set_mem(add_features, 1u, d_trace_features) != 0 ||
        dt_set_mem(add_features, 2u, d_byte_events) != 0) {
        status = -42; goto done;
    }
    {
        uint64_t count = (uint64_t)events * DT_WIDTH;
        if (ama10_ocl_set_arg(add_features, 3u, sizeof(count), &count) != 0 ||
            dt_launch(&ctx, add_features, (size_t)count) != 0) {
            status = -43; goto done;
        }
    }
    if (ama10_core_event_adapter_backward(&token_adapter, &online,
            AMA10_CORE_EVENT_TOKEN, events, token_embeddings,
            zero_event_query, d_byte_events, &optimizer, d_token_embeddings,
            token_adapter_d_query) != 0 ||
        ama10_core_token_objective_lookup_vjp(&token_objective,
            d_token_embeddings, d_token_table, 1u, events) != 0 ||
        ama10_core_event_adapter_accumulate_token_table_gradient(
            &token_adapter, d_token_table, &optimizer) != 0) {
        status = -44; goto done;
    }
    if (ama10_core_dynamic_params_accumulate(&dynamic_binding, &optimizer,
            dynamic_gradients, 1.0f) != 0 ||
        ama10_core_joint_optimizer_apply(&optimizer, config->learning_rate,
                                          config->weight_decay) != 0 ||
        ama10_core_joint_optimizer_update_target_ema(
            &optimizer, config->target_ema_beta) != 0) {
        status = -45; goto done;
    }
    if (online.payload_bytes > SIZE_MAX) { status = -46; goto done; }
    payload_bytes = (size_t)online.payload_bytes;
    payload = (uint8_t *)malloc(payload_bytes);
    if (!payload || ama10_ocl_d2h(&ctx, payload, online.bf16_weights, 0u,
                                  payload_bytes) != 0 ||
        ama10_ocl_finish(&ctx) != 0 ||
        ama10_core_candidate_write_atomic(config->candidate_out, &manifest,
            online.seed, payload, payload_bytes) != 0) {
        status = -47; goto done;
    }
    result->text_loss = text_loss;
    result->rate_loss = rate_loss;
    result->total_loss = text_loss + rate_loss;
    result->active_bytes = dt_active_bytes(&optimizer);
    result->event_count = events;
    result->cell_count = cell_count;
    result->mean_span_events = (double)events / (double)cell_count;
    result->target_span = target_span;
    result->learned_boundary_rate = hard_boundary_rate;
    result->soft_boundary_rate = soft_boundary_rate;
    result->learned_boundary_count = learned_boundary_count;
    result->forced_boundary_count = forced_boundary_count;
    result->eligible_router_events = eligible_router_events;
    result->router_gradient_norm = dt_router_norm(&dynamic_gradients->router);
    result->optimizer_step = optimizer.step;
    result->active_targets = active_targets;
    status = 0;

done:
    if (stream_ready) ama10_core_train_stream_close(&stream);
    if (optimizer_ready) ama10_core_joint_optimizer_destroy(&optimizer);
    if (binding_ready) ama10_core_dynamic_params_binding_destroy(&dynamic_binding);
    if (token_objective_ready) ama10_core_token_objective_destroy(&token_objective);
    if (token_adapter_ready) ama10_core_event_adapter_destroy(&token_adapter);
    if (cell_adapter_ready) ama10_core_event_adapter_destroy(&cell_adapter);
    if (bptt_ready) ama10_core_sequence_bptt_destroy(&bptt);
    if (decoder_ready) ama10_core_dynamic_decoder_destroy(&decoder);
    if (trace_ready) ama10_core_predictive_trace_destroy(&trace);
    if (cell_state.ctx) ama10_core_dynamic_cell_state_destroy(&cell_state);
    if (cells_ready) ama10_core_dynamic_cells_destroy(&cells);
    if (ctx.initialized) {
        dt_free(&ctx, &token_embeddings, event_bytes);
        dt_free(&ctx, &byte_events, event_bytes);
        dt_free(&ctx, &zero_event_query, query_bytes);
        dt_free(&ctx, &zero_cell_query, cell_query_bytes);
        dt_free(&ctx, &cell_events, cell_bytes);
        dt_free(&ctx, &core_outputs, core_bytes);
        dt_free(&ctx, &core_d_outputs, core_bytes);
        dt_free(&ctx, &core_d_inputs, cell_bytes);
        dt_free(&ctx, &core_d_queries, cell_query_bytes);
        dt_free(&ctx, &context_device, event_bytes);
        dt_free(&ctx, &d_core_context, core_bytes);
        dt_free(&ctx, &event_cell_device, n * sizeof(uint32_t));
        dt_free(&ctx, &range_start_device, (size_t)cell_count * sizeof(uint32_t));
        dt_free(&ctx, &range_count_device, (size_t)cell_count * sizeof(uint32_t));
        dt_free(&ctx, &token_adapter_d_query, query_bytes);
        dt_free(&ctx, &cell_adapter_d_query, cell_query_bytes);
        dt_free(&ctx, &d_cell_features, cell_bytes);
        dt_free(&ctx, &d_byte_events, event_bytes);
        dt_free(&ctx, &d_token_embeddings, event_bytes);
        dt_free(&ctx, &d_token_table,
            (size_t)AMA10_CORE_VOCAB * DT_WIDTH * sizeof(float));
    }
    if (context_gather) ama10_ocl_release_kernel(context_gather);
    if (context_reduce) ama10_ocl_release_kernel(context_reduce);
    if (add_features) ama10_ocl_release_kernel(add_features);
    if (helper_program) ama10_ocl_release_program(helper_program);
    if (weights_ready) ama10_core_device_weights_release(&ctx, &online);
    if (target_ready) ama10_core_device_weights_release(&ctx, &target);
    if (gemm.prog_gemm || gemm.prog_core || gemm.prog_opt_laahe)
        ama10_ocl_kernels_destroy(&gemm);
    if (ctx.initialized) ama10_ocl_destroy(&ctx);

    free(ids_u32);
    free(target_mask);
    free(targets_u16);
    free(history);
    free(roles);
    free(modalities);
    free(byte_values);
    free(byte_present);
    free(position_ids);
    free(cell_positions);
    free(event_cell);
    free(range_start);
    free(range_count);
    free(spans);
    free(probabilities);
    free(boundaries);
    free(forced_before);
    free(eligible_mask);
    free(pool_boundary_gradient);
    free(rate_boundary_gradient);
    free(router_boundary_gradient);
    free(open_sum);
    free(open_after);
    free(open_before);
    free(payload);
    free(dynamic_params);
    free(target_params);
    free(dynamic_gradients);
    return status;
}
