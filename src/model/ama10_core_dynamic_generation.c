#include "ama10_core_dynamic_generation.h"

#include "ama10_core_dynamic_params.h"
#include "ama10_typed_sft.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#define CORE_GEN_WIDTH AMA10_CORE_WIDTH
#define CORE_GEN_ROUTER_INPUT AMA10_CORE_DYNAMIC_ROUTER_INPUT_WIDTH
#define CORE_GEN_HISTORY AMA10_CORE_DD_HISTORY
#define CORE_GEN_TENSOR_COUNT 18u
#define CORE_GEN_PREFILL_BATCH 128u
#define CORE_GEN_CELL_CAPACITY (CORE_GEN_PREFILL_BATCH + 1u)
#define CORE_GEN_MEMORY_CAPACITY (CORE_GEN_CELL_CAPACITY + 1u)

typedef struct {
    ama10_ocl_ctx_t *ctx;
    ama10_ocl_kernels_t *gemm;
    ama10_core_device_weights_t weights;
    ama10_core_model_t model;
    ama10_core_event_adapter_t adapter;
    ama10_core_token_objective_t token_objective;
    ama10_core_predictive_trace_t trace;
    ama10_core_predictive_trace_state_t trace_state;
    ama10_core_dynamic_cells_t cells;
    ama10_core_dynamic_cell_state_t cell_state;
    ama10_core_dynamic_cells_t supercells;
    ama10_core_dynamic_cell_state_t supercell_state;
    ama10_core_predictive_trace_t supercell_trace;
    ama10_core_predictive_trace_state_t supercell_trace_state;
    ama10_core_hier_memory_t memory;
    ama10_core_hier_memory_state_t memory_state;
    ama10_core_dynamic_decoder_t decoder;
    ama10_core_dynamic_params_t *params;
    ama10_cl_mem_t token_embedding;
    ama10_cl_mem_t zero_query;
    ama10_cl_mem_t event_features;
    ama10_cl_mem_t cell_feature;
    ama10_cl_mem_t fused_cell;
    ama10_cl_mem_t core_output;
    ama10_cl_mem_t last_context;
    uint16_t history[CORE_GEN_HISTORY];
    uint64_t next_event_position;
    uint64_t processed_events;
    uint64_t generated_tokens;
    uint64_t generated_bytes;
    uint64_t closed_cells;
    uint64_t closed_cell_events;
    uint64_t prompt_events;
    uint64_t prompt_bytes;
    uint64_t last_global_event_position;
    uint64_t last_global_cell_position;
    uint32_t role_id;
    uint32_t modality_id;
    uint32_t dynamic_tensors_loaded;
    uint16_t terminal_token_id;
    uint8_t ended_by_control_token;
    uint8_t session_flags;
    uint8_t utf8_pending[AMA10_CORE_DYNAMIC_GENERATION_UTF8_PENDING];
    uint32_t utf8_pending_count;
    uint32_t utf8_expected_count;
    int weights_ready;
    int model_ready;
    int adapter_ready;
    int token_objective_ready;
    int trace_ready;
    int cells_ready;
    int cell_state_ready;
    int supercells_ready;
    int supercell_state_ready;
    int supercell_trace_ready;
    int memory_ready;
    int decoder_ready;
} core_dynamic_generation_impl_t;

_Static_assert(AMA10_CORE_DYNAMIC_ROUTER_HIDDEN == AMA10_CORE_ROUTER_HIDDEN,
               "schema-7 dynamic router hidden width mismatch");
_Static_assert(AMA10_CORE_DYNAMIC_ROUTER_INPUT_WIDTH ==
                   AMA10_CORE_ROUTER_INPUT_WIDTH,
               "schema-7 dynamic router input width mismatch");
_Static_assert(AMA10_CORE_DD_CONTEXT_WIDTH == AMA10_CORE_WIDTH,
               "schema-7 dynamic decoder context width mismatch");
_Static_assert(AMA10_CORE_DD_VOCAB == AMA10_CORE_VOCAB,
               "schema-7 byte/control decoder alphabet mismatch");

static const ama10_core_tensor_desc_t *core_gen_find_tensor(
    const ama10_core_manifest_t *manifest, uint32_t tensor_id) {
    const ama10_core_tensor_desc_t *found = NULL;
    if (!manifest) return NULL;
    for (uint32_t i = 0u; i < manifest->tensor_count; ++i) {
        const ama10_core_tensor_desc_t *d = &manifest->tensors[i];
        if (d->tensor_id == tensor_id &&
            d->layer == UINT16_MAX) {
            if (found) return NULL;
            found = d;
        }
    }
    return found;
}

static int core_gen_load_bf16_tensor(
    ama10_ocl_ctx_t *ctx, ama10_core_device_weights_t *weights,
    uint32_t tensor_id,
    uint8_t expected_rank, uint32_t dim0, uint32_t dim1,
    float *destination, size_t expected_elements) {
    const ama10_core_tensor_desc_t *d;
    uint16_t *staging;
    uint64_t offset;
    size_t bytes;
    if (!ctx || !ctx->initialized || !weights || !weights->bf16_weights ||
        !destination ||
        !expected_elements || expected_elements > SIZE_MAX / sizeof(uint16_t) ||
        expected_elements > SIZE_MAX / sizeof(float) ||
        !(d = core_gen_find_tensor(&weights->manifest, tensor_id)) ||
        d->rank != expected_rank || d->dtype != AMA10_CORE_DTYPE_BF16 ||
        d->dims[0] != dim0 ||
        d->dims[1] != (expected_rank == 2u ? dim1 : 0u) ||
        d->dims[2] != 0u || d->dims[3] != 0u ||
        d->elements != (uint64_t)expected_elements ||
        d->bytes != (uint64_t)expected_elements * sizeof(uint16_t) ||
        d->offset < weights->manifest.metadata_bytes) return -1;
    offset = d->offset - weights->manifest.metadata_bytes;
    if (offset > weights->payload_bytes || d->bytes > weights->payload_bytes - offset ||
        offset > SIZE_MAX || d->bytes > SIZE_MAX) return -2;
    bytes = (size_t)d->bytes;
    staging = (uint16_t *)malloc(bytes);
    if (!staging) return -3;
    if (ama10_ocl_d2h(ctx, staging, weights->bf16_weights,
                      (size_t)offset, bytes) != 0) {
        free(staging);
        return -4;
    }
    for (size_t i = 0u; i < expected_elements; ++i) {
        uint32_t bits = (uint32_t)staging[i] << 16;
        memcpy(destination + i, &bits, sizeof(bits));
        if (!isfinite(destination[i])) {
            free(staging);
            return -5;
        }
    }
    free(staging);
    return 0;
}

static int core_gen_load_dynamic_params(
    ama10_ocl_ctx_t *ctx, ama10_core_device_weights_t *weights,
    ama10_core_dynamic_params_t *params, uint32_t *out_loaded) {
    uint32_t loaded = 0u;
#define CORE_GEN_LOAD(ID, RANK, D0, D1, FIELD, COUNT) \
    do { \
        if (core_gen_load_bf16_tensor(ctx, weights, (ID), (RANK), (D0), \
                (D1), (float *)(FIELD), (COUNT)) != 0) return -1; \
        ++loaded; \
    } while (0)
    if (!params || !out_loaded ||
        ama10_core_manifest_validate(&weights->manifest) != 0) return -1;
    memset(params, 0, sizeof(*params));
    CORE_GEN_LOAD(AMA10_CORE_T_DYNAMIC_ROUTER_INPUT, 2u,
        AMA10_CORE_ROUTER_HIDDEN, AMA10_CORE_ROUTER_INPUT_WIDTH,
        &params->router.input_weights[0][0],
        sizeof(params->router.input_weights) / sizeof(float));
    CORE_GEN_LOAD(AMA10_CORE_T_DYNAMIC_ROUTER_HIDDEN_BIAS, 1u,
        AMA10_CORE_ROUTER_HIDDEN, 0u, params->router.hidden_bias,
        sizeof(params->router.hidden_bias) / sizeof(float));
    CORE_GEN_LOAD(AMA10_CORE_T_DYNAMIC_ROUTER_MODALITY, 2u,
        AMA10_CORE_DYNAMIC_MODALITY_COUNT, AMA10_CORE_ROUTER_HIDDEN,
        &params->router.modality_weights[0][0],
        sizeof(params->router.modality_weights) / sizeof(float));
    CORE_GEN_LOAD(AMA10_CORE_T_DYNAMIC_ROUTER_MODALITY_BIAS, 1u,
        AMA10_CORE_DYNAMIC_MODALITY_COUNT, 0u,
        params->router.modality_bias,
        sizeof(params->router.modality_bias) / sizeof(float));
    CORE_GEN_LOAD(AMA10_CORE_T_PREDICTIVE_DECAY, 2u,
        2u, AMA10_CORE_WIDTH, params->traces.fast_logit,
        sizeof(params->traces) / sizeof(float));
    CORE_GEN_LOAD(AMA10_CORE_T_TEXT_DECODER_CONTEXT, 2u,
        AMA10_CORE_DD_CONTEXT_WIDTH, AMA10_CORE_DD_HIDDEN_WIDTH,
        params->decoder.context_weights,
        sizeof(params->decoder.context_weights) / sizeof(float));
    CORE_GEN_LOAD(AMA10_CORE_T_TEXT_DECODER_HISTORY, 2u,
        AMA10_CORE_DD_VOCAB, AMA10_CORE_DD_HIDDEN_WIDTH,
        params->decoder.history_embedding,
        sizeof(params->decoder.history_embedding) / sizeof(float));
    CORE_GEN_LOAD(AMA10_CORE_T_TEXT_DECODER_HISTORY_GAIN, 2u,
        AMA10_CORE_DD_HISTORY, AMA10_CORE_DD_HIDDEN_WIDTH,
        params->decoder.history_gain,
        sizeof(params->decoder.history_gain) / sizeof(float));
    CORE_GEN_LOAD(AMA10_CORE_T_TEXT_DECODER_BIAS, 1u,
        AMA10_CORE_DD_HIDDEN_WIDTH, 0u, params->decoder.hidden_bias,
        sizeof(params->decoder.hidden_bias) / sizeof(float));
    CORE_GEN_LOAD(AMA10_CORE_T_TEXT_DECODER_OUTPUT, 2u,
        AMA10_CORE_DD_HIDDEN_WIDTH, AMA10_CORE_DD_VOCAB,
        params->decoder.output_weights,
        sizeof(params->decoder.output_weights) / sizeof(float));
    CORE_GEN_LOAD(AMA10_CORE_T_TEXT_DECODER_OUTPUT_BIAS, 1u,
        AMA10_CORE_DD_VOCAB, 0u, params->decoder.output_bias,
        sizeof(params->decoder.output_bias) / sizeof(float));
    CORE_GEN_LOAD(AMA10_CORE_T_DYNAMIC_CELL_SCAN_DECAY, 1u,
        AMA10_CORE_WIDTH, 0u, params->router.cell_scan_decay_logit,
        AMA10_CORE_WIDTH);
    CORE_GEN_LOAD(AMA10_CORE_T_DYNAMIC_CELL_SCAN_RESIDUAL, 2u,
        2u, AMA10_CORE_WIDTH, params->router.cell_prediction_gain,
        2u * AMA10_CORE_WIDTH);
    CORE_GEN_LOAD(AMA10_CORE_T_DYNAMIC_MEMORY_QUERY, 2u,
        AMA10_CORE_HIER_MEMORY_WIDTH, AMA10_CORE_WIDTH,
        &params->memory.query[0][0],
        AMA10_CORE_HIER_MEMORY_WIDTH * AMA10_CORE_WIDTH);
    CORE_GEN_LOAD(AMA10_CORE_T_DYNAMIC_MEMORY_KEY, 2u,
        AMA10_CORE_HIER_MEMORY_WIDTH, AMA10_CORE_WIDTH,
        &params->memory.key[0][0],
        AMA10_CORE_HIER_MEMORY_WIDTH * AMA10_CORE_WIDTH);
    CORE_GEN_LOAD(AMA10_CORE_T_DYNAMIC_MEMORY_VALUE, 2u,
        AMA10_CORE_HIER_MEMORY_WIDTH, AMA10_CORE_WIDTH,
        &params->memory.value[0][0],
        AMA10_CORE_HIER_MEMORY_WIDTH * AMA10_CORE_WIDTH);
    CORE_GEN_LOAD(AMA10_CORE_T_DYNAMIC_MEMORY_OUTPUT, 2u,
        AMA10_CORE_WIDTH, AMA10_CORE_HIER_MEMORY_WIDTH,
        &params->memory.output[0][0],
        AMA10_CORE_WIDTH * AMA10_CORE_HIER_MEMORY_WIDTH);
    CORE_GEN_LOAD(AMA10_CORE_T_DYNAMIC_MEMORY_MERGE_DECAY, 1u,
        AMA10_CORE_WIDTH, 0u, params->memory.merge_decay_logit,
        AMA10_CORE_WIDTH);
#undef CORE_GEN_LOAD
    params->router.threshold = 0.5f;
    *out_loaded = loaded;
    return loaded == CORE_GEN_TENSOR_COUNT ? 0 : -2;
}

static void core_gen_free_device_buffer(ama10_ocl_ctx_t *ctx,
                                         ama10_cl_mem_t *buffer,
                                         size_t bytes) {
    if (ctx && ctx->initialized && buffer && *buffer)
        ama10_ocl_free(ctx, buffer, bytes);
}

static int core_gen_valid_utf8(const uint8_t *text, size_t bytes) {
    size_t i = 0u;
    if (!text && bytes) return 0;
    while (i < bytes) {
        uint8_t a = text[i++];
        uint32_t codepoint;
        uint32_t continuation;
        if (a == 0u) return 0; /* raw NUL is reserved for EOS/control. */
        if (a < 0x80u) continue;
        if (a >= 0xc2u && a <= 0xdfu) {
            codepoint = (uint32_t)(a & 0x1fu);
            continuation = 1u;
        } else if (a >= 0xe0u && a <= 0xefu) {
            codepoint = (uint32_t)(a & 0x0fu);
            continuation = 2u;
        } else if (a >= 0xf0u && a <= 0xf4u) {
            codepoint = (uint32_t)(a & 0x07u);
            continuation = 3u;
        } else {
            return 0;
        }
        if ((size_t)continuation > bytes - i) return 0;
        for (uint32_t j = 0u; j < continuation; ++j) {
            uint8_t b = text[i++];
            if ((b & 0xc0u) != 0x80u) return 0;
            if (j == 0u && ((a == 0xe0u && b < 0xa0u) ||
                            (a == 0xedu && b >= 0xa0u) ||
                            (a == 0xf0u && b < 0x90u) ||
                            (a == 0xf4u && b >= 0x90u))) return 0;
            codepoint = (codepoint << 6) | (uint32_t)(b & 0x3fu);
        }
        if (codepoint > 0x10ffffu ||
            (codepoint >= 0xd800u && codepoint <= 0xdfffu)) return 0;
    }
    return 1;
}

static void core_gen_history_push(core_dynamic_generation_impl_t *g,
                                  uint16_t token_id) {
    memmove(g->history, g->history + 1u,
            (CORE_GEN_HISTORY - 1u) * sizeof(g->history[0]));
    g->history[CORE_GEN_HISTORY - 1u] = token_id;
}

static int core_gen_process_closed_cell(
    core_dynamic_generation_impl_t *g,
    ama10_cl_mem_t cell_features,
    const ama10_core_dynamic_cell_span_t *spans,
    uint32_t cell_count) {
    ama10_core_dynamic_cell_input_t page_input;
    uint64_t core_positions[CORE_GEN_CELL_CAPACITY];
    uint16_t page_symbols[CORE_GEN_CELL_CAPACITY];
    uint8_t page_bytes[CORE_GEN_CELL_CAPACITY];
    uint8_t page_byte_present[CORE_GEN_CELL_CAPACITY];
    uint8_t page_masks[CORE_GEN_CELL_CAPACITY];
    uint8_t page_record_boundaries[CORE_GEN_CELL_CAPACITY];
    uint32_t page_roles[CORE_GEN_CELL_CAPACITY];
    uint32_t page_modalities[CORE_GEN_CELL_CAPACITY];
    ama10_core_dynamic_cell_span_t page_spans[CORE_GEN_CELL_CAPACITY + 1u];
    ama10_core_hier_page_span_t memory_spans[CORE_GEN_CELL_CAPACITY + 1u];
    ama10_cl_mem_t page_router_inputs = NULL;
    ama10_cl_mem_t page_features = NULL;
    ama10_cl_mem_t fused_cells = NULL;
    uint32_t page_count = 0u;
    size_t width_bytes = (size_t)CORE_GEN_WIDTH * sizeof(float);
    if (!g || !cell_features || !spans || !cell_count ||
        cell_count > CORE_GEN_CELL_CAPACITY ||
        spans[0].cell_id != g->memory_state.next_cell_ordinal ||
        g->supercell_state.next_event_offset != spans[0].cell_id ||
        g->supercell_state.next_cell_id !=
            g->memory_state.next_supercell_ordinal) return -1;

    /* The second router consumes the closed first-level cells in one batch. */
    for (uint32_t c = 0u; c < cell_count; ++c) {
        if (!spans[c].event_count ||
            spans[c].cell_id != spans[0].cell_id + c) return -2;
        page_symbols[c] = 0u;
        page_bytes[c] = 0u;
        page_byte_present[c] = 0u;
        page_masks[c] = (uint8_t)spans[c].assistant_target_mask;
        page_record_boundaries[c] = 0u;
        page_roles[c] = spans[c].role_id;
        page_modalities[c] = spans[c].modality_id;
    }
    if (ama10_core_predictive_trace_forward_opencl(&g->supercell_trace,
            &g->params->traces, &g->supercell_trace_state,
            cell_features, cell_count, &page_router_inputs) != 0 ||
        !page_router_inputs) return -3;
    memset(&page_input, 0, sizeof(page_input));
    page_input.event_count = cell_count;
    page_input.event_offset = spans[0].cell_id;
    page_input.byte_offset = 0u;
    page_input.symbols = page_symbols;
    page_input.byte_values = page_bytes;
    page_input.byte_present = page_byte_present;
    page_input.role_ids = page_roles;
    page_input.modality_ids = page_modalities;
    page_input.assistant_target_mask = page_masks;
    page_input.record_boundary = page_record_boundaries;
    memset(page_spans, 0, sizeof(page_spans));
    if (ama10_core_dynamic_cells_forward_opencl_device(&g->supercells,
            &g->supercell_state, &g->params->router, &page_input,
            cell_features, page_router_inputs, 0, &page_features,
            page_spans, CORE_GEN_CELL_CAPACITY + 1u,
            (float[CORE_GEN_CELL_CAPACITY]){ 0.0f },
            (uint8_t[CORE_GEN_CELL_CAPACITY]){ 0u },
            (uint8_t[CORE_GEN_CELL_CAPACITY]){ 0u }, &page_count) != 0 ||
        page_count > CORE_GEN_CELL_CAPACITY + 1u ||
        (page_count && !page_features)) return -4;
    for (uint32_t p = 0u; p < page_count; ++p) {
        if (!page_spans[p].event_count ||
            page_spans[p].cell_id !=
                g->memory_state.next_supercell_ordinal + p) return -5;
        memory_spans[p].first_cell_ordinal =
            page_spans[p].first_event_offset;
        memory_spans[p].cell_count = page_spans[p].event_count;
        memory_spans[p].page_ordinal = page_spans[p].cell_id;
    }
    if (ama10_core_hier_memory_forward_opencl_device(&g->memory,
            &g->params->memory, &g->memory_state,
            g->memory_state.next_cell_ordinal, cell_features, cell_count,
            memory_spans, page_features, page_count, &fused_cells) != 0 ||
        !fused_cells) return -6;
    for (uint32_t c = 0u; c < cell_count; ++c)
        core_positions[c] = spans[c].cell_id;
    if (ama10_core_event_adapter_forward_u64(&g->adapter, &g->weights,
            AMA10_CORE_EVENT_TOKEN, cell_count, fused_cells, g->zero_query,
            core_positions, g->event_features) != 0) return -7;
    {
        uint32_t first_count = cell_count <
            AMA10_CORE_CAUSAL_SEQUENCE_MAX ? cell_count :
            AMA10_CORE_CAUSAL_SEQUENCE_MAX;
        if (ama10_core_model_forward_event_sequence(&g->model, &g->weights,
                first_count, g->event_features, g->zero_query,
                g->core_output) != 0) return -8;
        if (cell_count > first_count) {
            size_t source_offset = (size_t)first_count * width_bytes;
            if (ama10_ocl_copy_d2d(g->ctx, g->cell_feature, 0u,
                    g->event_features, source_offset, width_bytes) != 0 ||
                ama10_core_model_forward_event_sequence(&g->model,
                    &g->weights, cell_count - first_count,
                    g->cell_feature, g->zero_query, g->core_output) != 0)
                return -9;
            first_count = 1u;
        } else {
            first_count = cell_count;
        }
        if (ama10_ocl_copy_d2d(g->ctx, g->last_context, 0u,
                g->core_output, (size_t)(first_count - 1u) * width_bytes,
                width_bytes) != 0) return -10;
    }
    for (uint32_t c = 0u; c < cell_count; ++c) {
        ++g->closed_cells;
        g->closed_cell_events += spans[c].event_count;
        g->last_global_cell_position = spans[c].cell_id;
    }
    return 0;
}

static void core_gen_update_protocol_state(
    core_dynamic_generation_impl_t *g, uint16_t token_id,
    uint32_t *role_id, uint32_t *modality_id, uint8_t *assistant_mask) {
    *role_id = g->role_id;
    *modality_id = g->modality_id;
    if (token_id == AMA10_TOK_ROLE_SYSTEM) *role_id = 1u;
    else if (token_id == AMA10_TOK_ROLE_USER) *role_id = 2u;
    else if (token_id == AMA10_TOK_ROLE_ASSIST) *role_id = 3u;
    else if (token_id == AMA10_TOK_ROLE_TOOL_C) *role_id = 4u;
    else if (token_id == AMA10_TOK_ROLE_TOOL_R) *role_id = 5u;
    if (token_id == AMA10_TOK_IMAGE)
        *modality_id = AMA10_CORE_DYNAMIC_MODALITY_IMAGE;
    else if (token_id == AMA10_TOK_AUDIO)
        *modality_id = AMA10_CORE_DYNAMIC_MODALITY_AUDIO;
    else if (token_id == AMA10_TOK_VIDEO)
        *modality_id = AMA10_CORE_DYNAMIC_MODALITY_PHYSICAL;
    if (token_id == AMA10_TOK_EOS) {
        *role_id = 6u;
        *modality_id = AMA10_CORE_DYNAMIC_MODALITY_TOKEN;
    }
    *assistant_mask = (uint8_t)(token_id < 256u && *role_id == 3u);
}

static void core_gen_destroy_impl(core_dynamic_generation_impl_t *g) {
    size_t single_width_bytes = (size_t)CORE_GEN_WIDTH * sizeof(float);
    size_t event_width_bytes = single_width_bytes * CORE_GEN_PREFILL_BATCH;
    size_t output_width_bytes = single_width_bytes *
                                AMA10_CORE_CAUSAL_SEQUENCE_MAX;
    size_t cell_width_bytes = single_width_bytes * CORE_GEN_MEMORY_CAPACITY;
    size_t query_bytes = (size_t)AMA10_CORE_QUERY * sizeof(float) *
                         CORE_GEN_MEMORY_CAPACITY;
    if (!g) return;
    if (g->cell_state_ready)
        ama10_core_dynamic_cell_state_destroy(&g->cell_state);
    if (g->cells_ready) ama10_core_dynamic_cells_destroy(&g->cells);
    if (g->supercell_state_ready)
        ama10_core_dynamic_cell_state_destroy(&g->supercell_state);
    if (g->supercells_ready)
        ama10_core_dynamic_cells_destroy(&g->supercells);
    if (g->supercell_trace_ready)
        ama10_core_predictive_trace_destroy(&g->supercell_trace);
    if (g->memory_ready) ama10_core_hier_memory_destroy(&g->memory);
    if (g->trace_ready) ama10_core_predictive_trace_destroy(&g->trace);
    if (g->decoder_ready)
        ama10_core_dynamic_decoder_destroy(&g->decoder);
    if (g->adapter_ready)
        ama10_core_event_adapter_destroy(&g->adapter);
    if (g->token_objective_ready)
        ama10_core_token_objective_destroy(&g->token_objective);
    if (g->model_ready) ama10_core_model_destroy(&g->model);
    if (g->ctx && g->ctx->initialized) {
        core_gen_free_device_buffer(g->ctx, &g->last_context,
                                    single_width_bytes);
        core_gen_free_device_buffer(g->ctx, &g->core_output,
                                    output_width_bytes);
        core_gen_free_device_buffer(g->ctx, &g->cell_feature,
                                    single_width_bytes);
        core_gen_free_device_buffer(g->ctx, &g->event_features,
                                    cell_width_bytes);
        core_gen_free_device_buffer(g->ctx, &g->zero_query, query_bytes);
        core_gen_free_device_buffer(g->ctx, &g->token_embedding,
                                    event_width_bytes);
    }
    if (g->weights_ready)
        ama10_core_device_weights_release(g->ctx, &g->weights);
    free(g->params);
    free(g);
}

int ama10_core_dynamic_generation_init(
    ama10_core_dynamic_generation_t *generation,
    ama10_ocl_ctx_t *ctx, ama10_ocl_kernels_t *gemm,
    const char *checkpoint_path) {
    core_dynamic_generation_impl_t *g;
    size_t width_bytes = (size_t)CORE_GEN_WIDTH * sizeof(float);
    size_t query_bytes = (size_t)AMA10_CORE_QUERY * sizeof(float);
    int rc = -1;
    if (!generation || !ctx || !ctx->initialized || !gemm ||
        !checkpoint_path || !checkpoint_path[0]) return -1;
    generation->implementation = NULL;
    g = (core_dynamic_generation_impl_t *)calloc(1u, sizeof(*g));
    if (!g) return -2;
    g->ctx = ctx;
    g->gemm = gemm;
    g->params = (ama10_core_dynamic_params_t *)calloc(1u,
        sizeof(*g->params));
    if (!g->params ||
        ama10_core_checkpoint_load_device(ctx, checkpoint_path,
                                          &g->weights) != 0) goto cleanup;
    g->weights_ready = 1;
    if (core_gen_load_dynamic_params(ctx, &g->weights, g->params,
                                     &g->dynamic_tensors_loaded) != 0 ||
        g->dynamic_tensors_loaded != CORE_GEN_TENSOR_COUNT) goto cleanup;
    if (ama10_core_model_init(&g->model, ctx, gemm, 1u) != 0) goto cleanup;
    g->model_ready = 1;
    if (ama10_core_event_adapter_init(&g->adapter, ctx, gemm,
            CORE_GEN_MEMORY_CAPACITY) != 0)
        goto cleanup;
    g->adapter_ready = 1;
    if (ama10_core_token_objective_init(&g->token_objective, ctx, gemm) != 0)
        goto cleanup;
    g->token_objective_ready = 1;
    if (ama10_core_predictive_trace_init(&g->trace, ctx,
            CORE_GEN_PREFILL_BATCH) != 0)
        goto cleanup;
    g->trace_ready = 1;
    if (ama10_core_dynamic_cells_init(&g->cells, ctx, CORE_GEN_WIDTH,
            CORE_GEN_PREFILL_BATCH) != 0)
        goto cleanup;
    g->cells_ready = 1;
    if (ama10_core_dynamic_cell_state_init_opencl(&g->cell_state,
            &g->cells, 0u, 0u, 0u) != 0) goto cleanup;
    g->cell_state_ready = 1;
    if (ama10_core_dynamic_cells_init(&g->supercells, ctx,
            CORE_GEN_WIDTH, CORE_GEN_CELL_CAPACITY) != 0) goto cleanup;
    g->supercells_ready = 1;
    if (ama10_core_dynamic_cell_state_init_opencl(&g->supercell_state,
            &g->supercells, 0u, 0u, 0u) != 0) goto cleanup;
    g->supercell_state_ready = 1;
    if (ama10_core_predictive_trace_init(&g->supercell_trace, ctx,
            CORE_GEN_CELL_CAPACITY) != 0)
        goto cleanup;
    g->supercell_trace_ready = 1;
    if (ama10_core_hier_memory_init(&g->memory, ctx,
            CORE_GEN_MEMORY_CAPACITY) != 0)
        goto cleanup;
    g->memory_ready = 1;
    ama10_core_hier_memory_state_reset(&g->memory_state, 0u, 0u);
    if (ama10_core_hier_memory_bind_state(&g->memory,
            &g->memory_state) != 0) goto cleanup;
    if (ama10_core_dynamic_decoder_init(&g->decoder, ctx, 1u) != 0)
        goto cleanup;
    g->decoder_ready = 1;

    if (width_bytes > SIZE_MAX / CORE_GEN_MEMORY_CAPACITY ||
        query_bytes > SIZE_MAX / CORE_GEN_MEMORY_CAPACITY) goto cleanup;
    g->token_embedding = ama10_ocl_alloc(ctx,
        width_bytes * CORE_GEN_PREFILL_BATCH);
    g->zero_query = ama10_ocl_alloc(ctx,
        query_bytes * CORE_GEN_MEMORY_CAPACITY);
    g->event_features = ama10_ocl_alloc(ctx,
        width_bytes * CORE_GEN_MEMORY_CAPACITY);
    g->cell_feature = ama10_ocl_alloc(ctx, width_bytes);
    g->core_output = ama10_ocl_alloc(ctx,
        width_bytes * AMA10_CORE_CAUSAL_SEQUENCE_MAX);
    g->last_context = ama10_ocl_alloc(ctx, width_bytes);
    if (!g->token_embedding || !g->zero_query || !g->event_features ||
        !g->cell_feature || !g->core_output || !g->last_context ||
        ama10_core_predictive_trace_bind_params(&g->trace,
            &g->params->traces) != 0 ||
        ama10_core_dynamic_cells_bind_params(&g->cells,
            &g->params->router) != 0 ||
        ama10_core_dynamic_cells_bind_params(&g->supercells,
            &g->params->router) != 0 ||
        ama10_core_predictive_trace_bind_params(&g->supercell_trace,
            &g->params->traces) != 0 ||
        ama10_core_dynamic_decoder_bind_params(&g->decoder,
            &g->params->decoder) != 0 ||
        ama10_ocl_zero(ctx, g->zero_query, 0u,
            query_bytes * CORE_GEN_MEMORY_CAPACITY) != 0 ||
        ama10_core_model_reset(&g->model) != 0 ||
        ama10_ocl_zero(ctx, g->last_context, 0u, width_bytes) != 0)
        goto cleanup;
    for (uint32_t i = 0u; i < CORE_GEN_HISTORY; ++i)
        g->history[i] = AMA10_TOK_BOS;
    g->dynamic_tensors_loaded = CORE_GEN_TENSOR_COUNT;
    generation->implementation = g;
    return 0;

cleanup:
    core_gen_destroy_impl(g);
    generation->implementation = NULL;
    return rc;
}

int ama10_core_dynamic_generation_reset(
    ama10_core_dynamic_generation_t *generation) {
    core_dynamic_generation_impl_t *g;
    size_t width_bytes = (size_t)CORE_GEN_WIDTH * sizeof(float);
    if (!generation || !generation->implementation) return -1;
    g = (core_dynamic_generation_impl_t *)generation->implementation;
    if (ama10_core_model_reset(&g->model) != 0 ||
        ama10_core_dynamic_cell_state_reset(&g->cell_state,
            0u, 0u, 0u) != 0 ||
        ama10_core_dynamic_cell_state_reset(&g->supercell_state,
            0u, 0u, 0u) != 0) return -2;
    ama10_core_predictive_trace_state_reset(&g->trace_state);
    ama10_core_predictive_trace_state_reset(&g->supercell_trace_state);
    ama10_core_hier_memory_state_reset(&g->memory_state, 0u, 0u);
    if (ama10_core_hier_memory_bind_state(&g->memory,
            &g->memory_state) != 0) return -2;
    memset(g->history, 0, sizeof(g->history));
    for (uint32_t i = 0u; i < CORE_GEN_HISTORY; ++i)
        g->history[i] = AMA10_TOK_BOS;
    g->next_event_position = 0u;
    g->processed_events = 0u;
    g->generated_tokens = 0u;
    g->generated_bytes = 0u;
    g->closed_cells = 0u;
    g->closed_cell_events = 0u;
    g->prompt_events = 0u;
    g->prompt_bytes = 0u;
    g->last_global_event_position = 0u;
    g->last_global_cell_position = 0u;
    g->role_id = 0u;
    g->modality_id = AMA10_CORE_DYNAMIC_MODALITY_TOKEN;
    g->terminal_token_id = 0u;
    g->ended_by_control_token = 0u;
    g->session_flags = 0u;
    memset(g->utf8_pending, 0, sizeof(g->utf8_pending));
    g->utf8_pending_count = 0u;
    g->utf8_expected_count = 0u;
    if (ama10_ocl_zero(g->ctx, g->last_context, 0u, width_bytes) != 0)
        return -3;
    return 0;
}

static int core_gen_feed_batch(core_dynamic_generation_impl_t *g,
                               const uint16_t *tokens, uint32_t event_count,
                               int prompt_input) {
    ama10_core_dynamic_cell_input_t input;
    ama10_core_dynamic_cell_span_t spans[CORE_GEN_PREFILL_BATCH + 1u];
    ama10_cl_mem_t router_inputs = NULL, cell_features = NULL;
    uint32_t token_ids[CORE_GEN_PREFILL_BATCH];
    uint64_t event_positions[CORE_GEN_PREFILL_BATCH];
    uint8_t byte_values[CORE_GEN_PREFILL_BATCH];
    uint8_t byte_present[CORE_GEN_PREFILL_BATCH];
    uint32_t roles[CORE_GEN_PREFILL_BATCH];
    uint32_t modalities[CORE_GEN_PREFILL_BATCH];
    uint8_t assistant_masks[CORE_GEN_PREFILL_BATCH];
    float probabilities[CORE_GEN_PREFILL_BATCH];
    uint8_t boundaries[CORE_GEN_PREFILL_BATCH];
    uint8_t forced_before[CORE_GEN_PREFILL_BATCH];
    uint32_t role_id, modality_id, cell_count = 0u;
    uint64_t first_event, input_end;
    if (!g || !tokens || !event_count ||
        event_count > CORE_GEN_PREFILL_BATCH ||
        g->next_event_position > AMA10_CORE_MAX_LONG_POSITION ||
        (uint64_t)(event_count - 1u) >
            AMA10_CORE_MAX_LONG_POSITION - g->next_event_position ||
        g->next_event_position != g->cell_state.next_event_offset ||
        g->processed_events > UINT64_MAX - event_count ||
        (prompt_input && !(g->session_flags &
            AMA10_CORE_DYNAMIC_GENERATION_STATE_PROMPT_OPEN))) return -1;
    first_event = g->next_event_position;
    input_end = first_event + event_count;
    for (uint32_t i = 0u; i < event_count; ++i) {
        if (tokens[i] >= AMA10_CORE_VOCAB) return -1;
        token_ids[i] = tokens[i];
        event_positions[i] = first_event + i;
        byte_values[i] = tokens[i] < 256u ? (uint8_t)tokens[i] : 0u;
        byte_present[i] = (uint8_t)(tokens[i] < 256u);
        core_gen_update_protocol_state(g, tokens[i], &role_id, &modality_id,
                                       &assistant_masks[i]);
        roles[i] = role_id;
        modalities[i] = modality_id;
        g->role_id = role_id;
        g->modality_id = modality_id;
    }
    if (ama10_core_token_objective_lookup(&g->token_objective, &g->weights,
            token_ids, 1u, event_count, g->token_embedding) != 0 ||
        ama10_core_event_adapter_forward_u64(&g->adapter, &g->weights,
            AMA10_CORE_EVENT_TOKEN, event_count, g->token_embedding,
            g->zero_query, event_positions, g->event_features) != 0 ||
        ama10_core_predictive_trace_forward_opencl(&g->trace,
            &g->params->traces, &g->trace_state, g->event_features,
            event_count, &router_inputs) != 0 || !router_inputs) return -2;
    memset(&input, 0, sizeof(input));
    input.event_count = event_count;
    input.event_offset = first_event;
    input.byte_offset = g->cell_state.next_byte_offset;
    input.symbols = tokens;
    input.byte_values = byte_values;
    input.byte_present = byte_present;
    input.role_ids = roles;
    input.modality_ids = modalities;
    input.assistant_target_mask = assistant_masks;
    memset(spans, 0, sizeof(spans));
    if (ama10_core_dynamic_cells_forward_opencl_device(&g->cells,
            &g->cell_state, &g->params->router, &input, g->event_features,
            router_inputs, 0, &cell_features, spans,
            (size_t)event_count + 1u, probabilities, boundaries,
            forced_before, &cell_count) != 0 ||
        cell_count > event_count + 1u || (cell_count && !cell_features))
        return -3;
    for (uint32_t c = 0u; c < cell_count; ++c) {
        uint64_t end;
        if (!spans[c].event_count ||
            spans[c].cell_id != g->closed_cells + c ||
            spans[c].cell_id > AMA10_CORE_MAX_LONG_POSITION ||
            spans[c].event_count > UINT64_MAX - spans[c].first_event_offset ||
            spans[c].event_count > UINT64_MAX - g->closed_cell_events)
            return -4;
        end = spans[c].first_event_offset + spans[c].event_count;
        if (spans[c].first_event_offset >= input_end || end > input_end)
            return -4;
    }
    if (cell_count && core_gen_process_closed_cell(g, cell_features,
            spans, cell_count) != 0) return -5;
    if (g->cell_state.next_event_offset != input_end) return -6;
    g->next_event_position = input_end;
    g->processed_events += event_count;
    g->last_global_event_position = input_end - 1u;
    if (prompt_input) g->prompt_events += event_count;
    for (uint32_t i = 0u; i < event_count; ++i)
        core_gen_history_push(g, tokens[i]);
    return 0;
}

static int core_gen_feed_event(core_dynamic_generation_impl_t *g,
                               uint16_t token_id, int prompt_input) {
    return core_gen_feed_batch(g, &token_id, 1u, prompt_input);
}

static int core_gen_decode_one(core_dynamic_generation_impl_t *g,
                               uint16_t *out_token_id) {
    ama10_cl_mem_t logits_device = NULL;
    float logits[AMA10_CORE_VOCAB];
    uint32_t best_id = 0u;
    float best_logit = -INFINITY;
    if (!g || !out_token_id ||
        ama10_core_dynamic_decoder_forward_device(&g->decoder,
            &g->params->decoder, g->last_context, g->history, 1u,
            &logits_device) != 0 || !logits_device ||
        ama10_ocl_d2h(g->ctx, logits, logits_device, 0u,
            sizeof(logits)) != 0) return -1;
    for (uint32_t id = 0u; id < AMA10_CORE_VOCAB; ++id) {
        if (!isfinite(logits[id])) return -2;
        if (logits[id] > best_logit) {
            best_logit = logits[id];
            best_id = id;
        }
    }
    *out_token_id = (uint16_t)best_id;
    return 0;
}

static void core_gen_make_report(
    const core_dynamic_generation_impl_t *g, uint64_t prompt_events,
    ama10_core_dynamic_generation_report_t *report) {
    memset(report, 0, sizeof(*report));
    report->checkpoint_seed = g->weights.seed;
    report->prompt_events = prompt_events;
    report->processed_events = g->processed_events;
    report->generated_tokens = g->generated_tokens;
    report->generated_bytes = g->generated_bytes;
    report->closed_cells = g->closed_cells;
    report->closed_cell_events = g->closed_cell_events;
    report->open_span_events = g->cell_state.open_event_count;
    report->last_global_event_position = g->last_global_event_position;
    report->last_global_cell_position = g->last_global_cell_position;
    report->dynamic_tensors_loaded = g->dynamic_tensors_loaded;
    report->terminal_token_id = g->terminal_token_id;
    report->ended_by_control_token = g->ended_by_control_token;
    if (g->closed_cells)
        report->mean_closed_span_events =
            (double)g->closed_cell_events / (double)g->closed_cells;
}

static int core_gen_utf8_advance(uint8_t pending[4], uint32_t *pending_count,
                                 uint32_t *expected_count, uint8_t byte,
                                 uint8_t completed[4],
                                 uint32_t *completed_count) {
    if (!pending || !pending_count || !expected_count || !completed ||
        !completed_count) return -1;
    *completed_count = 0u;
    if (*pending_count == 0u) {
        if (byte == 0u) return -1;
        if (byte < 0x80u) {
            completed[0] = byte;
            *completed_count = 1u;
            return 0;
        }
        if (byte >= 0xc2u && byte <= 0xdfu) *expected_count = 1u;
        else if (byte >= 0xe0u && byte <= 0xefu) *expected_count = 2u;
        else if (byte >= 0xf0u && byte <= 0xf4u) *expected_count = 3u;
        else return -1;
        pending[0] = byte;
        *pending_count = 1u;
        return 0;
    }
    if (*pending_count > 3u || *expected_count == 0u ||
        *expected_count > 3u || *pending_count > *expected_count ||
        (byte & 0xc0u) != 0x80u) return -1;
    if (*pending_count == 1u) {
        uint8_t lead = pending[0];
        if ((lead == 0xe0u && byte < 0xa0u) ||
            (lead == 0xedu && byte >= 0xa0u) ||
            (lead == 0xf0u && byte < 0x90u) ||
            (lead == 0xf4u && byte >= 0x90u)) return -1;
    }
    pending[(*pending_count)++] = byte;
    if (*pending_count == *expected_count + 1u) {
        memcpy(completed, pending, *pending_count);
        *completed_count = *pending_count;
        memset(pending, 0, 4u);
        *pending_count = 0u;
        *expected_count = 0u;
    }
    return 0;
}

int ama10_core_dynamic_generation_prompt_begin(
    ama10_core_dynamic_generation_t *generation) {
    core_dynamic_generation_impl_t *g;
    const uint16_t prefix[3] = {
        AMA10_TOK_BOS, AMA10_TOK_MSG_START, AMA10_TOK_ROLE_USER
    };
    if (!generation || !generation->implementation ||
        ama10_core_dynamic_generation_reset(generation) != 0) return -1;
    g = (core_dynamic_generation_impl_t *)generation->implementation;
    g->session_flags = AMA10_CORE_DYNAMIC_GENERATION_STATE_PROMPT_OPEN;
    return core_gen_feed_batch(g, prefix, 3u, 1);
}

int ama10_core_dynamic_generation_prompt_feed(
    ama10_core_dynamic_generation_t *generation,
    const uint8_t *chunk, size_t chunk_bytes) {
    core_dynamic_generation_impl_t *g;
    uint8_t check_pending[4], completed[4];
    uint32_t check_count, check_expected, completed_count;
    uint64_t newly_tokenized;
    uint16_t batch[CORE_GEN_PREFILL_BATCH];
    uint32_t batch_count = 0u;
    if (!generation || !generation->implementation || (!chunk && chunk_bytes))
        return -1;
    g = (core_dynamic_generation_impl_t *)generation->implementation;
    if (!(g->session_flags &
          AMA10_CORE_DYNAMIC_GENERATION_STATE_PROMPT_OPEN) ||
        (g->session_flags &
          AMA10_CORE_DYNAMIC_GENERATION_STATE_PROMPT_ENDED) ||
        (uint64_t)chunk_bytes != chunk_bytes ||
        g->prompt_bytes > UINT64_MAX - (uint64_t)chunk_bytes) return -1;
    memcpy(check_pending, g->utf8_pending, sizeof(check_pending));
    check_count = g->utf8_pending_count;
    check_expected = g->utf8_expected_count;
    for (size_t i = 0u; i < chunk_bytes; ++i)
        if (core_gen_utf8_advance(check_pending, &check_count,
                &check_expected, chunk[i], completed,
                &completed_count) != 0) return -2;
    newly_tokenized = (uint64_t)chunk_bytes + g->utf8_pending_count -
                      check_count;
    {
        uint64_t event_limit =
            AMA10_CORE_DYNAMIC_GENERATION_MAX_POSITION + UINT64_C(1);
        if (g->next_event_position > event_limit ||
            event_limit - g->next_event_position < 3u ||
            newly_tokenized > event_limit - g->next_event_position - 3u)
            return -3;
    }

    for (size_t i = 0u; i < chunk_bytes; ++i) {
        if (core_gen_utf8_advance(g->utf8_pending,
                &g->utf8_pending_count, &g->utf8_expected_count,
                chunk[i], completed, &completed_count) != 0) return -4;
        for (uint32_t j = 0u; j < completed_count; ++j) {
            batch[batch_count++] = completed[j];
            if (batch_count == CORE_GEN_PREFILL_BATCH) {
                if (core_gen_feed_batch(g, batch, batch_count, 1) != 0)
                    return -5;
                batch_count = 0u;
            }
        }
    }
    if (batch_count && core_gen_feed_batch(g, batch, batch_count, 1) != 0)
        return -6;
    g->prompt_bytes += (uint64_t)chunk_bytes;
    return 0;
}

int ama10_core_dynamic_generation_prompt_end(
    ama10_core_dynamic_generation_t *generation) {
    core_dynamic_generation_impl_t *g;
    const uint16_t suffix[3] = {
        AMA10_TOK_MSG_END, AMA10_TOK_MSG_START, AMA10_TOK_ROLE_ASSIST
    };
    if (!generation || !generation->implementation) return -1;
    g = (core_dynamic_generation_impl_t *)generation->implementation;
    if (!(g->session_flags &
          AMA10_CORE_DYNAMIC_GENERATION_STATE_PROMPT_OPEN) ||
        g->utf8_pending_count != 0u || g->utf8_expected_count != 0u)
        return -2;
    if (core_gen_feed_batch(g, suffix, 3u, 1) != 0) return -3;
    g->session_flags &= (uint8_t)~
        AMA10_CORE_DYNAMIC_GENERATION_STATE_PROMPT_OPEN;
    g->session_flags |=
        AMA10_CORE_DYNAMIC_GENERATION_STATE_PROMPT_ENDED;
    return 0;
}

int ama10_core_dynamic_generation_continue(
    ama10_core_dynamic_generation_t *generation,
    uint32_t max_new_tokens,
    ama10_core_dynamic_generation_emit_fn emit, void *emit_context,
    ama10_core_dynamic_generation_report_t *out_report) {
    core_dynamic_generation_impl_t *g;
    int rc = 0;
    if (out_report) memset(out_report, 0, sizeof(*out_report));
    if (!generation || !generation->implementation || !out_report ||
        max_new_tokens > AMA10_CORE_DYNAMIC_GENERATION_MAX_NEW) return -1;
    g = (core_dynamic_generation_impl_t *)generation->implementation;
    if (!(g->session_flags &
          AMA10_CORE_DYNAMIC_GENERATION_STATE_PROMPT_ENDED)) return -2;
    for (uint32_t n = 0u; n < max_new_tokens; ++n) {
        uint16_t token_id;
        int terminal;
        if (g->session_flags &
            AMA10_CORE_DYNAMIC_GENERATION_STATE_TERMINAL) break;
        if (g->next_event_position >
            AMA10_CORE_DYNAMIC_GENERATION_MAX_POSITION) {
            rc = -3;
            break;
        }
        if (core_gen_decode_one(g, &token_id) != 0) { rc = -4; break; }
        if (emit && emit(emit_context, token_id) != 0) { rc = -5; break; }
        if (g->generated_tokens == UINT64_MAX ||
            (token_id < 256u && g->generated_bytes == UINT64_MAX)) {
            rc = -6;
            break;
        }
        ++g->generated_tokens;
        if (token_id < 256u) ++g->generated_bytes;
        terminal = token_id == AMA10_TOK_EOS ||
                   token_id == AMA10_TOK_MSG_END;
        if (terminal) {
            g->terminal_token_id = token_id;
            g->ended_by_control_token = 1u;
            g->session_flags |=
                AMA10_CORE_DYNAMIC_GENERATION_STATE_TERMINAL;
        }
        if (core_gen_feed_event(g, token_id, 0) != 0) { rc = -7; break; }
        if (terminal) break;
    }
    core_gen_make_report(g, g->prompt_events, out_report);
    return rc;
}

static int core_gen_all_finite(const float *values, size_t count) {
    if (!values && count) return 0;
    for (size_t i = 0u; i < count; ++i)
        if (!isfinite(values[i])) return 0;
    return 1;
}

int ama10_core_dynamic_generation_state_validate(
    const ama10_core_dynamic_generation_state_t *s,
    uint64_t expected_checkpoint_seed) {
    uint64_t event_limit = AMA10_CORE_DYNAMIC_GENERATION_MAX_POSITION +
                           UINT64_C(1);
    const uint32_t known_flags =
        AMA10_CORE_DYNAMIC_GENERATION_STATE_PROMPT_OPEN |
        AMA10_CORE_DYNAMIC_GENERATION_STATE_PROMPT_ENDED |
        AMA10_CORE_DYNAMIC_GENERATION_STATE_TERMINAL;
    uint64_t open_end;
    if (!s || s->schema_version !=
            AMA10_CORE_DYNAMIC_GENERATION_STATE_SCHEMA ||
        s->payload_bytes != sizeof(*s) ||
        s->checkpoint_seed != expected_checkpoint_seed ||
        (s->state_flags & ~known_flags) ||
        ((s->state_flags & AMA10_CORE_DYNAMIC_GENERATION_STATE_PROMPT_OPEN) &&
         (s->state_flags & AMA10_CORE_DYNAMIC_GENERATION_STATE_PROMPT_ENDED)) ||
        ((s->state_flags & AMA10_CORE_DYNAMIC_GENERATION_STATE_TERMINAL) &&
         !(s->state_flags & AMA10_CORE_DYNAMIC_GENERATION_STATE_PROMPT_ENDED)) ||
        s->next_event_position > event_limit ||
        s->processed_events != s->next_event_position ||
        s->prompt_events > s->processed_events ||
        s->generated_tokens > UINT64_MAX - s->prompt_events ||
        s->processed_events != s->prompt_events + s->generated_tokens ||
        s->next_byte_position > s->next_event_position ||
        s->closed_cells != s->next_cell_ordinal ||
        s->closed_cells > s->processed_events ||
        s->next_cell_ordinal != s->hierarchical_memory.next_cell_ordinal ||
        s->supercell_next_event_position != s->closed_cells ||
        s->supercell_next_cell_ordinal !=
            s->hierarchical_memory.next_supercell_ordinal ||
        s->supercell_next_cell_ordinal > s->closed_cells ||
        s->supercell_open_event_count > s->closed_cells ||
        s->closed_cell_events > s->processed_events ||
        s->open_event_count != s->processed_events -
                               s->closed_cell_events ||
        s->last_global_event_position !=
            (s->processed_events ? s->processed_events - 1u : 0u) ||
        s->last_global_cell_position !=
            (s->closed_cells ? s->closed_cells - 1u : 0u) ||
        s->utf8_pending_count > 3u || s->utf8_expected_count > 3u ||
        (s->utf8_pending_count == 0u) != (s->utf8_expected_count == 0u) ||
        s->dynamic_tensors_loaded != CORE_GEN_TENSOR_COUNT ||
        s->role_id > 6u || s->modality_id >=
            AMA10_CORE_DYNAMIC_MODALITY_COUNT ||
        s->open_role_id > 6u || s->previous_role_id > 6u ||
        s->supercell_open_role_id > 6u ||
        s->supercell_previous_role_id > 6u ||
        s->has_previous > 1u || s->supercell_has_previous > 1u ||
        s->open_assistant_target_mask > 1u ||
        s->previous_assistant_target_mask > 1u ||
        s->supercell_open_assistant_target_mask > 1u ||
        s->supercell_previous_assistant_target_mask > 1u ||
        s->open_modality_id >= AMA10_CORE_DYNAMIC_MODALITY_COUNT ||
        s->supercell_open_modality_id >=
            AMA10_CORE_DYNAMIC_MODALITY_COUNT ||
        ama10_core_hier_memory_state_validate(&s->hierarchical_memory) != 0)
        return -1;
    if (s->open_event_count) {
        if (s->open_first_event_position > UINT64_MAX - s->open_event_count)
            return -2;
        open_end = s->open_first_event_position + s->open_event_count;
        if (open_end != s->next_event_position) return -2;
    }
    if (s->supercell_open_event_count) {
        if (s->supercell_open_first_event_position >
                UINT64_MAX - s->supercell_open_event_count ||
            s->supercell_open_first_event_position +
                s->supercell_open_event_count != s->closed_cells) return -3;
    }
    if (s->state_flags & AMA10_CORE_DYNAMIC_GENERATION_STATE_PROMPT_OPEN) {
        if (s->prompt_bytes < s->utf8_pending_count ||
            s->prompt_events != UINT64_C(3) + s->prompt_bytes -
                                s->utf8_pending_count ||
            s->prompt_bytes - s->utf8_pending_count >
                UINT64_MAX - s->generated_bytes ||
            s->next_byte_position != s->prompt_bytes -
                s->utf8_pending_count + s->generated_bytes) return -4;
    } else if (s->state_flags &
               AMA10_CORE_DYNAMIC_GENERATION_STATE_PROMPT_ENDED) {
        if (s->utf8_pending_count || s->utf8_expected_count ||
            s->prompt_bytes > UINT64_MAX - 6u ||
            s->prompt_events != UINT64_C(6) + s->prompt_bytes ||
            s->prompt_bytes > UINT64_MAX - s->generated_bytes ||
            s->next_byte_position != s->prompt_bytes +
                                     s->generated_bytes) return -5;
    } else if (s->processed_events || s->prompt_events || s->prompt_bytes) {
        return -6;
    }
    if (s->utf8_pending_count) {
        uint8_t lead = s->utf8_pending[0];
        if (lead < 0xc2u || lead > 0xf4u ||
            (lead <= 0xdfu && s->utf8_expected_count != 1u) ||
            (lead >= 0xe0u && lead <= 0xefu &&
             s->utf8_expected_count != 2u) ||
            (lead >= 0xf0u && s->utf8_expected_count != 3u) ||
            s->utf8_pending_count > s->utf8_expected_count) return -7;
        for (uint32_t i = 1u; i < s->utf8_pending_count; ++i) {
            uint8_t b = s->utf8_pending[i];
            int invalid = (b & 0xc0u) != 0x80u;
            if (i == 1u && ((lead == 0xe0u && b < 0xa0u) ||
                            (lead == 0xedu && b >= 0xa0u) ||
                            (lead == 0xf0u && b < 0x90u) ||
                            (lead == 0xf4u && b >= 0x90u))) invalid = 1;
            if (invalid) return -7;
        }
    }
#define GEN_FINITE(field, count) \
    if (!core_gen_all_finite(&(s->field[0]), (count))) return -8
    GEN_FINITE(open_cell_scan_state, AMA10_CORE_WIDTH);
    GEN_FINITE(trace_fast, AMA10_CORE_WIDTH);
    GEN_FINITE(trace_slow, AMA10_CORE_WIDTH);
    GEN_FINITE(open_supercell_scan_state, AMA10_CORE_WIDTH);
    GEN_FINITE(supercell_trace_fast, AMA10_CORE_WIDTH);
    GEN_FINITE(supercell_trace_slow, AMA10_CORE_WIDTH);
    GEN_FINITE(last_context, AMA10_CORE_WIDTH);
    GEN_FINITE(model_activity[0],
        (size_t)AMA10_CORE_LAYERS * AMA10_CORE_NODES);
    GEN_FINITE(model_fast[0],
        (size_t)AMA10_CORE_LAYERS * AMA10_CORE_EDGES);
    GEN_FINITE(model_slow[0],
        (size_t)AMA10_CORE_LAYERS * AMA10_CORE_EDGES);
#undef GEN_FINITE
    return 0;
}

int ama10_core_dynamic_generation_state_export(
    ama10_core_dynamic_generation_t *generation,
    ama10_core_dynamic_generation_state_t *s) {
    core_dynamic_generation_impl_t *g;
    size_t width_bytes = (size_t)AMA10_CORE_WIDTH * sizeof(float);
    size_t node_bytes = (size_t)AMA10_CORE_NODES * sizeof(float);
    size_t edge_bytes = (size_t)AMA10_CORE_EDGES * sizeof(float);
    if (!generation || !generation->implementation || !s) return -1;
    g = (core_dynamic_generation_impl_t *)generation->implementation;
    memset(s, 0, sizeof(*s));
    s->schema_version = AMA10_CORE_DYNAMIC_GENERATION_STATE_SCHEMA;
    s->payload_bytes = (uint32_t)sizeof(*s);
    s->checkpoint_seed = g->weights.seed;
    s->next_event_position = g->next_event_position;
    s->processed_events = g->processed_events;
    s->prompt_events = g->prompt_events;
    s->prompt_bytes = g->prompt_bytes;
    s->generated_tokens = g->generated_tokens;
    s->generated_bytes = g->generated_bytes;
    s->closed_cells = g->closed_cells;
    s->closed_cell_events = g->closed_cell_events;
    s->last_global_event_position = g->last_global_event_position;
    s->last_global_cell_position = g->last_global_cell_position;
    s->next_byte_position = g->cell_state.next_byte_offset;
    s->next_cell_ordinal = g->cell_state.next_cell_id;
    s->open_first_event_position = g->cell_state.open_first_event_offset;
    s->open_first_byte_position = g->cell_state.open_first_byte_offset;
    s->open_event_count = g->cell_state.open_event_count;
    s->open_byte_count = g->cell_state.open_byte_count;
    s->supercell_next_event_position = g->supercell_state.next_event_offset;
    s->supercell_next_cell_ordinal = g->supercell_state.next_cell_id;
    s->supercell_open_first_event_position =
        g->supercell_state.open_first_event_offset;
    s->supercell_open_event_count = g->supercell_state.open_event_count;
    s->state_flags = g->session_flags;
    s->role_id = g->role_id;
    s->modality_id = g->modality_id;
    s->open_role_id = g->cell_state.open_role_id;
    s->open_modality_id = g->cell_state.open_modality_id;
    s->open_assistant_target_mask =
        g->cell_state.open_assistant_target_mask;
    s->previous_role_id = g->cell_state.previous_role_id;
    s->previous_modality_id = g->cell_state.previous_modality_id;
    s->previous_assistant_target_mask =
        g->cell_state.previous_assistant_target_mask;
    s->has_previous = g->cell_state.has_previous;
    s->supercell_open_role_id = g->supercell_state.open_role_id;
    s->supercell_open_modality_id = g->supercell_state.open_modality_id;
    s->supercell_open_assistant_target_mask =
        g->supercell_state.open_assistant_target_mask;
    s->supercell_previous_role_id = g->supercell_state.previous_role_id;
    s->supercell_previous_modality_id =
        g->supercell_state.previous_modality_id;
    s->supercell_previous_assistant_target_mask =
        g->supercell_state.previous_assistant_target_mask;
    s->supercell_has_previous = g->supercell_state.has_previous;
    s->utf8_pending_count = g->utf8_pending_count;
    s->utf8_expected_count = g->utf8_expected_count;
    s->dynamic_tensors_loaded = g->dynamic_tensors_loaded;
    s->terminal_token_id = g->terminal_token_id;
    s->ended_by_control_token = g->ended_by_control_token;
    memcpy(s->utf8_pending, g->utf8_pending, sizeof(s->utf8_pending));
    memcpy(s->history, g->history, sizeof(s->history));
    memcpy(s->open_cell_scan_state, g->cell_state.host_accumulator,
           width_bytes);
    if (ama10_ocl_d2h(g->ctx, s->open_cell_scan_state,
            g->cell_state.device_accumulator, 0u, width_bytes) != 0 ||
        ama10_ocl_d2h(g->ctx, s->open_supercell_scan_state,
            g->supercell_state.device_accumulator, 0u, width_bytes) != 0 ||
        ama10_ocl_d2h(g->ctx, s->last_context, g->last_context, 0u,
                      width_bytes) != 0) return -2;
    memcpy(s->trace_fast, g->trace_state.fast, width_bytes);
    memcpy(s->trace_slow, g->trace_state.slow, width_bytes);
    memcpy(s->supercell_trace_fast, g->supercell_trace_state.fast,
           width_bytes);
    memcpy(s->supercell_trace_slow, g->supercell_trace_state.slow,
           width_bytes);
    for (uint32_t l = 0u; l < AMA10_CORE_LAYERS; ++l)
        if (ama10_ocl_d2h(g->ctx, s->model_activity[l],
                g->model.activity[l], 0u, node_bytes) != 0 ||
            ama10_ocl_d2h(g->ctx, s->model_fast[l],
                g->model.fast[l], 0u, edge_bytes) != 0 ||
            ama10_ocl_d2h(g->ctx, s->model_slow[l],
                g->model.slow[l], 0u, edge_bytes) != 0) return -3;
    if (ama10_core_hier_memory_export_state(&g->memory,
            &s->hierarchical_memory) != 0) return -4;
    return ama10_core_dynamic_generation_state_validate(s,
        g->weights.seed);
}

int ama10_core_dynamic_generation_state_import(
    ama10_core_dynamic_generation_t *generation,
    const ama10_core_dynamic_generation_state_t *s) {
    core_dynamic_generation_impl_t *g;
    size_t width_bytes = (size_t)AMA10_CORE_WIDTH * sizeof(float);
    size_t node_bytes = (size_t)AMA10_CORE_NODES * sizeof(float);
    size_t edge_bytes = (size_t)AMA10_CORE_EDGES * sizeof(float);
    if (!generation || !generation->implementation || !s) return -1;
    g = (core_dynamic_generation_impl_t *)generation->implementation;
    if (ama10_core_dynamic_generation_state_validate(s,
            g->weights.seed) != 0) return -2;
    if (ama10_ocl_h2d(g->ctx, g->cell_state.device_accumulator, 0u,
            s->open_cell_scan_state, width_bytes) != 0 ||
        ama10_ocl_h2d(g->ctx, g->supercell_state.device_accumulator, 0u,
            s->open_supercell_scan_state, width_bytes) != 0 ||
        ama10_ocl_h2d(g->ctx, g->last_context, 0u,
            s->last_context, width_bytes) != 0) return -3;
    memcpy(g->cell_state.host_accumulator, s->open_cell_scan_state,
           width_bytes);
    memcpy(g->supercell_state.host_accumulator,
           s->open_supercell_scan_state, width_bytes);
    g->cell_state.next_event_offset = s->next_event_position;
    g->cell_state.next_byte_offset = s->next_byte_position;
    g->cell_state.next_cell_id = s->next_cell_ordinal;
    g->cell_state.open_first_event_offset = s->open_first_event_position;
    g->cell_state.open_first_byte_offset = s->open_first_byte_position;
    g->cell_state.open_event_count = s->open_event_count;
    g->cell_state.open_byte_count = s->open_byte_count;
    g->cell_state.open_role_id = s->open_role_id;
    g->cell_state.open_modality_id = s->open_modality_id;
    g->cell_state.open_assistant_target_mask =
        s->open_assistant_target_mask;
    g->cell_state.previous_role_id = s->previous_role_id;
    g->cell_state.previous_modality_id = s->previous_modality_id;
    g->cell_state.previous_assistant_target_mask =
        s->previous_assistant_target_mask;
    g->cell_state.has_previous = s->has_previous;
    g->supercell_state.next_event_offset = s->supercell_next_event_position;
    g->supercell_state.next_byte_offset = 0u;
    g->supercell_state.next_cell_id = s->supercell_next_cell_ordinal;
    g->supercell_state.open_first_event_offset =
        s->supercell_open_first_event_position;
    g->supercell_state.open_first_byte_offset = 0u;
    g->supercell_state.open_event_count = s->supercell_open_event_count;
    g->supercell_state.open_byte_count = 0u;
    g->supercell_state.open_role_id = s->supercell_open_role_id;
    g->supercell_state.open_modality_id = s->supercell_open_modality_id;
    g->supercell_state.open_assistant_target_mask =
        s->supercell_open_assistant_target_mask;
    g->supercell_state.previous_role_id = s->supercell_previous_role_id;
    g->supercell_state.previous_modality_id =
        s->supercell_previous_modality_id;
    g->supercell_state.previous_assistant_target_mask =
        s->supercell_previous_assistant_target_mask;
    g->supercell_state.has_previous = s->supercell_has_previous;
    memcpy(g->trace_state.fast, s->trace_fast, width_bytes);
    memcpy(g->trace_state.slow, s->trace_slow, width_bytes);
    memcpy(g->supercell_trace_state.fast, s->supercell_trace_fast,
           width_bytes);
    memcpy(g->supercell_trace_state.slow, s->supercell_trace_slow,
           width_bytes);
    g->memory_state = s->hierarchical_memory;
    if (ama10_core_hier_memory_bind_state(&g->memory,
            &g->memory_state) != 0) return -4;
    for (uint32_t l = 0u; l < AMA10_CORE_LAYERS; ++l)
        if (ama10_ocl_h2d(g->ctx, g->model.activity[l], 0u,
                s->model_activity[l], node_bytes) != 0 ||
            ama10_ocl_h2d(g->ctx, g->model.fast[l], 0u,
                s->model_fast[l], edge_bytes) != 0 ||
            ama10_ocl_h2d(g->ctx, g->model.slow[l], 0u,
                s->model_slow[l], edge_bytes) != 0) return -5;
    g->next_event_position = s->next_event_position;
    g->processed_events = s->processed_events;
    g->prompt_events = s->prompt_events;
    g->prompt_bytes = s->prompt_bytes;
    g->generated_tokens = s->generated_tokens;
    g->generated_bytes = s->generated_bytes;
    g->closed_cells = s->closed_cells;
    g->closed_cell_events = s->closed_cell_events;
    g->last_global_event_position = s->last_global_event_position;
    g->last_global_cell_position = s->last_global_cell_position;
    g->session_flags = (uint8_t)s->state_flags;
    g->role_id = s->role_id;
    g->modality_id = s->modality_id;
    g->utf8_pending_count = s->utf8_pending_count;
    g->utf8_expected_count = s->utf8_expected_count;
    memcpy(g->utf8_pending, s->utf8_pending, sizeof(g->utf8_pending));
    memcpy(g->history, s->history, sizeof(g->history));
    g->terminal_token_id = s->terminal_token_id;
    g->ended_by_control_token = s->ended_by_control_token;
    return 0;
}

int ama10_core_dynamic_generation_run(
    ama10_core_dynamic_generation_t *generation,
    const uint8_t *prompt_utf8, size_t prompt_bytes,
    uint32_t max_new_tokens,
    ama10_core_dynamic_generation_emit_fn emit, void *emit_context,
    ama10_core_dynamic_generation_report_t *out_report) {
    if (out_report) memset(out_report, 0, sizeof(*out_report));
    if (!generation || !generation->implementation || !out_report ||
        (!prompt_utf8 && prompt_bytes) ||
        max_new_tokens > AMA10_CORE_DYNAMIC_GENERATION_MAX_NEW ||
        !core_gen_valid_utf8(prompt_utf8, prompt_bytes)) return -1;
    if (ama10_core_dynamic_generation_prompt_begin(generation) != 0 ||
        ama10_core_dynamic_generation_prompt_feed(generation, prompt_utf8,
            prompt_bytes) != 0 ||
        ama10_core_dynamic_generation_prompt_end(generation) != 0) return -2;
    return ama10_core_dynamic_generation_continue(generation,
        max_new_tokens, emit, emit_context, out_report);
}

void ama10_core_dynamic_generation_destroy(
    ama10_core_dynamic_generation_t *generation) {
    if (!generation) return;
    core_gen_destroy_impl((core_dynamic_generation_impl_t *)
                          generation->implementation);
    generation->implementation = NULL;
}

int ama10_core_dynamic_generation_self_test(
    ama10_ocl_ctx_t *ctx, ama10_ocl_kernels_t *gemm,
    const char *checkpoint_path, const uint8_t *prompt_utf8,
    size_t prompt_bytes, uint32_t max_new_tokens,
    ama10_core_dynamic_generation_report_t *out_report) {
    ama10_core_dynamic_generation_t generation;
    int rc;
    memset(&generation, 0, sizeof(generation));
    if (!out_report || !max_new_tokens ||
        ama10_core_dynamic_generation_init(&generation, ctx, gemm,
            checkpoint_path) != 0) return -1;
    rc = ama10_core_dynamic_generation_run(&generation, prompt_utf8,
        prompt_bytes, max_new_tokens, NULL, NULL, out_report);
    if (rc == 0 &&
        (out_report->dynamic_tensors_loaded != CORE_GEN_TENSOR_COUNT ||
         out_report->prompt_events != (uint64_t)prompt_bytes + 6u ||
         out_report->processed_events != out_report->prompt_events +
             out_report->generated_tokens ||
         out_report->closed_cells == 0u ||
         out_report->last_global_event_position >=
             ((uint64_t)1u << 24) ||
         out_report->last_global_cell_position >=
             ((uint64_t)1u << 24) ||
         !isfinite(out_report->mean_closed_span_events))) rc = -2;
    ama10_core_dynamic_generation_destroy(&generation);
    return rc;
}
