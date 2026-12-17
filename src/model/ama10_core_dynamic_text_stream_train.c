#include "ama10_core_dynamic_text_stream.h"

#include "ama10_core_candidate.h"
#include "ama10_core_dynamic_cells.h"
#include "ama10_core_dynamic_decoder.h"
#include "ama10_core_dynamic_params.h"
#include "ama10_core_predictive_trace.h"
#include "ama10_core_sequence_bptt.h"
#include "ama10_core_token_objective.h"
#include "ama10_ocl_kernels.h"
#include "ama10_typed_sft.h"

#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define DTS_D AMA10_CORE_WIDTH
#define DTS_Q AMA10_CORE_QUERY
#define DTS_H AMA10_CORE_DD_HISTORY
#define DTS_MAX_HIST 4096u
#define DTS_HIST_BINS 4096u
#define DTS_INVALID_CELL UINT32_MAX
#define DTS_PAGE_JEPA_HISTORY 16u

static const uint32_t dts_jepa_horizons[4] = { 1u, 2u, 4u, 8u };
static const uint32_t dts_page_jepa_horizons[5] = { 1u, 2u, 4u, 8u, 16u };

static const char dts_device_source[] =
"__kernel void dts_context_gather(__global const float*core,"
"__global const uint*event_cell,__global const float*previous,uint previous_valid,"
"__global float*context,uint events,uint width){ulong q=get_global_id(0);"
"if(q>=(ulong)events*width)return;uint t=(uint)(q/width),d=(uint)(q%width),c=event_cell[t];"
"context[q]=c==0xffffffffu?(previous_valid?previous[d]:0.0f):core[(ulong)c*width+d];}\n"
"__kernel void dts_context_reduce(__global const float*dcontext,"
"__global const uint*event_cell,__global const uint*starts,"
"__global const uint*counts,__global float*dcore,__global float*dprevious,"
"uint cells,uint events,uint width){ulong q=get_global_id(0);"
"if(q<(ulong)cells*width){uint c=(uint)(q/width),d=(uint)(q%width);"
"float z=0.0f;for(uint e=starts[c];e<starts[c]+counts[c];++e)"
"z+=dcontext[(ulong)e*width+d];dcore[q]=z;return;}"
"q-=(ulong)cells*width;if(q<width){uint d=(uint)q;float z=0.0f;"
"for(uint e=0;e<events;++e)if(event_cell[e]==0xffffffffu)"
"z+=dcontext[(ulong)e*width+d];dprevious[d]=z;}}\n"
"__kernel void dts_add(__global const float*a,__global const float*b,"
"__global float*out,ulong n){ulong i=get_global_id(0);if(i<n)out[i]=a[i]+b[i];}\n"
"__kernel void dts_add_last(__global const float*future,"
"__global float*gradient,uint cells,uint width){uint d=(uint)get_global_id(0);"
"if(d<width)gradient[(ulong)(cells-1u)*width+d]+=future[d];}\n"
"__kernel void dts_add_vector(__global const float*source,"
"__global float*destination,uint width){uint d=(uint)get_global_id(0);"
"if(d<width)destination[d]+=source[d];}\n"
"__kernel void dts_scale(__global float*values,ulong n,float scale){"
"ulong i=get_global_id(0);if(i<n)values[i]*=scale;}\n";

typedef struct {
    uint64_t events;
    uint64_t cells;
    uint64_t assistant_targets;
    uint64_t rate_eligible_positions;
    uint64_t learned_boundaries;
    uint64_t forced_boundaries;
    double probability_sum;
    uint8_t visited;
    uint8_t horizon_flush;
} dts_segment_stat_t;

typedef struct {
    const ama10_core_dynamic_text_stream_train_config_t *config;
    ama10_ocl_ctx_t ctx;
    ama10_ocl_kernels_t gemm;
    ama10_core_device_weights_t online;
    ama10_core_device_weights_t target;
    ama10_core_joint_optimizer_t optimizer;
    ama10_core_dynamic_params_binding_t dynamic_binding;
    ama10_core_dynamic_params_t *dynamic_params;
    ama10_core_dynamic_params_t *target_dynamic_params;
    ama10_core_dynamic_gradients_t *dynamic_gradients;
    ama10_core_train_stream_t *source;
    ama10_core_train_stream_info_t source_info;
    ama10_core_train_stream_cursor_t initial_cursor;
    ama10_core_predictive_trace_state_t trace_state;
    ama10_core_predictive_trace_state_t supercell_trace_state;
    ama10_core_predictive_trace_state_t target_supercell_trace_state;
    ama10_core_dynamic_cells_t cells;
    ama10_core_dynamic_cell_state_t cell_state;
    ama10_core_predictive_trace_t trace;
    ama10_core_dynamic_cells_t supercells;
    ama10_core_dynamic_cell_state_t supercell_state;
    ama10_core_predictive_trace_t supercell_trace;
    ama10_core_dynamic_cells_t target_supercells;
    ama10_core_dynamic_cell_state_t target_supercell_state;
    ama10_core_predictive_trace_t target_supercell_trace;
    ama10_core_hier_memory_t hierarchical_memory;
    ama10_core_dynamic_decoder_t decoder;
    ama10_core_sequence_bptt_t sequence;
    ama10_core_sequence_bptt_t target_sequence;
    ama10_core_jepa_head_t jepa_head;
    ama10_core_dynamic_jepa_t jepa;
    ama10_core_event_adapter_t token_adapter;
    ama10_core_event_adapter_t cell_adapter;
    ama10_core_token_objective_t token_objective;
    ama10_core_manifest_t manifest;
    ama10_cl_program_t helper_program;
    ama10_cl_kernel_t context_gather;
    ama10_cl_kernel_t context_reduce;
    ama10_cl_kernel_t add;
    ama10_cl_kernel_t add_last;
    ama10_cl_kernel_t add_vector;
    ama10_cl_kernel_t scale;
    ama10_cl_mem_t token_embeddings;
    ama10_cl_mem_t byte_events;
    ama10_cl_mem_t event_zero_query;
    ama10_cl_mem_t cell_zero_query;
    ama10_cl_mem_t cell_events;
    ama10_cl_mem_t cell_features;
    ama10_cl_mem_t page_features;
    ama10_cl_mem_t memory_fused_cells;
    ama10_cl_mem_t page_router_inputs_device;
    ama10_cl_mem_t target_page_router_inputs_device;
    ama10_cl_mem_t target_page_latents;
    ama10_cl_mem_t target_latents;
    ama10_cl_mem_t target_window;
    ama10_cl_mem_t d_jepa_context;
    ama10_cl_mem_t d_page_jepa_context;
    ama10_cl_mem_t router_inputs_device;
    ama10_cl_mem_t context_device;
    ama10_cl_mem_t output_logits;
    ama10_cl_mem_t event_cell_device;
    ama10_cl_mem_t range_start_device;
    ama10_cl_mem_t range_count_device;
    ama10_cl_mem_t previous_core_device;
    ama10_cl_mem_t d_previous_core_device;
    ama10_cl_mem_t d_byte_events;
    ama10_cl_mem_t d_token_embeddings;
    ama10_cl_mem_t d_token_table;
    ama10_cl_mem_t d_memory_fused_features_device;
    ama10_cl_mem_t d_base_cell_features_device;
    ama10_cl_mem_t token_adapter_d_query;
    ama10_cl_mem_t cell_adapter_d_query;
    uint32_t event_capacity;
    uint32_t cell_capacity;
    size_t event_bytes;
    size_t event_query_bytes;
    size_t router_input_bytes;
    size_t cell_bytes;
    size_t cell_query_bytes;
    size_t page_router_bytes;
    size_t page_feature_bytes;
    size_t context_bytes;
    size_t target_bytes;
    size_t target_window_bytes;
    size_t token_table_bytes;
    uint32_t *event_ids;
    uint32_t *new_ids;
    uint16_t *event_symbols;
    uint32_t *roles;
    uint32_t *modalities;
    uint64_t *record_ids;
    uint64_t *file_offsets;
    uint64_t *token_offsets;
    uint64_t *new_record_ids;
    uint64_t *new_file_offsets;
    uint64_t *new_token_offsets;
    uint8_t *new_masks;
    uint8_t *new_boundaries;
    uint8_t *new_byte_values;
    uint8_t *new_byte_present;
    uint64_t *event_positions;
    uint64_t *cell_positions;
    uint64_t *cell_record_ids;
    uint32_t *event_cell;
    uint32_t *range_start;
    uint32_t *range_count;
    uint16_t *page_symbols;
    uint32_t *page_roles;
    uint32_t *page_modalities;
    uint64_t *page_record_ids;
    uint64_t *output_page_record_ids;
    uint8_t *page_masks;
    uint8_t *page_record_boundary;
    uint8_t *page_byte_values;
    uint8_t *page_byte_present;
    uint8_t *page_boundaries;
    uint8_t *page_forced_before;
    uint8_t *rate_eligible;
    uint8_t *page_rate_eligible;
    float *page_probabilities;
    float *page_boundary_gradient;
    float *page_router_boundary_gradient;
    uint16_t *targets;
    uint16_t *history;
    uint8_t *target_mask;
    uint8_t *event_masks;
    uint8_t *byte_values;
    uint8_t *byte_present;
    uint8_t *record_boundary;
    uint8_t *boundaries;
    uint8_t *forced_before;
    float *probabilities;
    float *pool_boundary_gradient;
    float *router_boundary_gradient;
    float open_scan_cotangent_before[DTS_D];
    float open_supercell_scan_cotangent_before[DTS_D];
    float previous_core_gradient[DTS_D];
    ama10_core_dynamic_cell_span_t *spans;
    ama10_core_dynamic_cell_span_t *page_spans;
    ama10_core_dynamic_cell_span_t *target_page_spans;
    ama10_core_hier_page_span_t *memory_page_spans;
    ama10_core_dynamic_cell_span_t *window_spans;
    uint64_t *window_record_ids;
    float *target_final_state;
    ama10_core_dynamic_jepa_target_ring_t reverse_future_ring;
    ama10_core_dynamic_jepa_target_ring_t next_future_ring;
    ama10_core_dynamic_jepa_target_ring_t reverse_future_page_ring;
    ama10_core_dynamic_jepa_target_ring_t next_future_page_ring;
    uint64_t pair_history_cell[AMA10_CORE_DYNAMIC_JEPA_TARGET_RING_CELLS];
    uint64_t pair_history_record[AMA10_CORE_DYNAMIC_JEPA_TARGET_RING_CELLS];
    uint64_t page_pair_history_cell[DTS_PAGE_JEPA_HISTORY];
    uint64_t page_pair_history_record[DTS_PAGE_JEPA_HISTORY];
    uint64_t horizon_pair_counts[4];
    uint64_t page_horizon_pair_counts[5];
    uint64_t global_pair_count;
    uint64_t global_page_pair_count;
    uint64_t local_pair_count;
    uint64_t local_page_pair_count;
    uint32_t pair_history_count;
    uint32_t pair_history_next;
    uint32_t page_pair_history_count;
    uint32_t page_pair_history_next;
    uint8_t horizon_flush_this_segment;
    uint32_t events;
    uint32_t active_targets;
    uint32_t cell_count;
    uint32_t page_count;
    uint32_t target_page_count;
    uint32_t final_segment;
    uint64_t open_supercell_record_id;
    uint64_t max_segments;
    dts_segment_stat_t *segment_stats;
    uint64_t total_events;
    uint64_t first_pass_segments;
    uint64_t first_pass_cells;
    uint64_t total_active_targets;
    uint64_t total_rate_eligible_positions;
    uint64_t total_learned_boundaries;
    uint64_t total_forced_boundaries;
    double total_probability_sum;
    uint64_t total_page_rate_eligible_positions;
    uint64_t total_page_learned_boundaries;
    uint64_t total_page_forced_boundaries;
    uint64_t total_page_cells;
    uint64_t total_page_count;
    double total_page_probability_sum;
    double page_rate_loss;
    float page_boundary_cotangent;
    double target_page_span;
    uint64_t probability_histogram[DTS_HIST_BINS];
    double global_ratio_loss;
    float global_boundary_cotangent;
    uint64_t optimizer_step_before;
    uint64_t active_bytes;
    double text_loss;
    double rate_loss;
    double jepa_loss;
    double jepa_page_loss;
    int metrics_finalized;
    int initialized;
} dts_context_t;

static int dts_mul_size(size_t a, size_t b, size_t *out) {
    if (!out || (b && a > SIZE_MAX / b)) return -1;
    *out = a * b;
    return 0;
}

static int dts_launch(ama10_ocl_ctx_t *ctx, ama10_cl_kernel_t kernel,
                      size_t count) {
    size_t local, global;
    if (!ctx || !kernel || !count || !ctx->info.max_wg_size) return -1;
    local = ctx->info.max_wg_size < 128u ? ctx->info.max_wg_size : 128u;
    while (local && (local & (local - 1u))) local &= local - 1u;
    if (!local || count > SIZE_MAX - (local - 1u)) return -1;
    global = ((count + local - 1u) / local) * local;
    return ama10_ocl_launch_1d(ctx, kernel, global, local);
}

static int dts_set_mem(ama10_cl_kernel_t kernel, uint32_t arg,
                       ama10_cl_mem_t memory) {
    return memory ? ama10_ocl_set_arg(kernel, arg, sizeof(memory), &memory) : -1;
}

static int dts_device_add(dts_context_t *d, ama10_cl_mem_t a,
                          ama10_cl_mem_t b, ama10_cl_mem_t out,
                          size_t bytes) {
    uint64_t elements;
    if (!d || !a || !b || !out || bytes % sizeof(float) != 0u) return -1;
    elements = (uint64_t)(bytes / sizeof(float));
    if (!elements || dts_set_mem(d->add, 0u, a) != 0 ||
        dts_set_mem(d->add, 1u, b) != 0 ||
        dts_set_mem(d->add, 2u, out) != 0 ||
        ama10_ocl_set_arg(d->add, 3u, sizeof(elements), &elements) != 0 ||
        elements > SIZE_MAX || dts_launch(&d->ctx, d->add,
            (size_t)elements) != 0) return -2;
    return 0;
}

static void dts_add_host_floats(float *dst, const float *src, size_t count) {
    if (!dst || !src) return;
    for (size_t i = 0u; i < count; ++i) dst[i] += src[i];
}

static int dts_bytes_zero(const void *data, size_t bytes) {
    const uint8_t *p = (const uint8_t *)data;
    if (!p) return 0;
    for (size_t i = 0u; i < bytes; ++i)
        if (p[i] != 0u) return 0;
    return 1;
}

static int dts_device_alloc(ama10_ocl_ctx_t *ctx, ama10_cl_mem_t *out,
                            size_t bytes) {
    if (!ctx || !out || !bytes || bytes > ctx->info.max_mem_alloc_bytes)
        return -1;
    *out = ama10_ocl_alloc(ctx, bytes);
    return *out ? 0 : -2;
}

static int dts_device_buffer_has(ama10_ocl_ctx_t *ctx,
                                 ama10_cl_mem_t memory, size_t required) {
    size_t actual = 0u;
    int cl_status = 0;
    return ctx && memory && required &&
        ama10_ocl_mem_size(ctx, memory, &actual, &cl_status) == 0 &&
        cl_status == 0 && actual >= required;
}

static void dts_device_free(ama10_ocl_ctx_t *ctx, ama10_cl_mem_t *memory,
                            size_t bytes) {
    if (ctx && ctx->initialized && memory && *memory)
        (void)ama10_ocl_free(ctx, memory, bytes);
}

static int dts_candidate_absent(const char *path) {
    FILE *file;
    if (!path || !path[0]) return -1;
    errno = 0;
    file = fopen(path, "rb");
    if (file) { fclose(file); return 1; }
    return errno == ENOENT ? 0 : -1;
}

static int dts_meta_append(dts_context_t *d, uint32_t *count,
                           uint32_t id, uint8_t target, uint8_t boundary,
                           uint64_t record_id, uint64_t file_offset,
                           uint64_t token_offset) {
    uint32_t i = *count;
    if (i >= d->event_capacity || id >= AMA10_CORE_VOCAB || target > 1u ||
        boundary > 1u) return -1;
    d->event_ids[i] = id;
    d->event_symbols[i] = (uint16_t)id;
    d->event_masks[i] = target;
    d->record_boundary[i] = boundary;
    d->byte_present[i] = (uint8_t)(id < 256u);
    d->byte_values[i] = d->byte_present[i] ? (uint8_t)id : 0u;
    d->event_positions[i] = 0u;
    d->record_ids[i] = record_id;
    d->file_offsets[i] = file_offset;
    d->token_offsets[i] = token_offset;
    d->roles[i] = 0u;
    d->modalities[i] = AMA10_CORE_DYNAMIC_MODALITY_TOKEN;
    ++*count;
    return 0;
}

static int dts_build_context_map(dts_context_t *d, uint64_t event_start) {
    if (!d || !d->events || !d->cell_count) return -1;
    for (uint32_t c = 0u; c < d->cell_count; ++c) {
        if (!d->spans[c].event_count ||
            d->spans[c].event_count > UINT64_MAX -
                d->spans[c].first_event_offset ||
            (c && d->spans[c].first_event_offset !=
                d->spans[c - 1u].first_event_offset +
                d->spans[c - 1u].event_count)) return -2;
    }
    for (uint32_t e = 0u; e < d->events; ++e) {
        uint64_t global_event = event_start + e;
        uint32_t latest_closed = DTS_INVALID_CELL;
        for (uint32_t c = 0u; c < d->cell_count; ++c) {
            uint64_t end = d->spans[c].first_event_offset +
                           d->spans[c].event_count;
            if (global_event + 1u == end) {
                latest_closed = c;
                break;
            }
            if (end <= global_event) latest_closed = c;
            else break;
        }
        d->event_cell[e] = latest_closed;
    }
    for (uint32_t c = 0u; c < d->cell_count; ++c) {
        uint32_t first = UINT32_MAX, count = 0u, last = UINT32_MAX;
        for (uint32_t e = 0u; e < d->events; ++e) {
            if (d->event_cell[e] == c) {
                if (first == UINT32_MAX) first = e;
                last = e;
                ++count;
            }
        }
        if (!count || last - first + 1u != count) return -4;
        d->range_start[c] = first;
        d->range_count[c] = count;
    }
    return 0;
}

static void dts_quantile_from_histogram(const uint64_t *histogram,
                                        uint64_t count, double q,
                                        double *out) {
    uint64_t target = count ? (uint64_t)ceil(q * (double)count) : 0u;
    uint64_t cumulative = 0u;
    if (out) *out = 0.0;
    if (!out || !count) return;
    if (!target) target = 1u;
    for (uint32_t i = 0u; i < DTS_HIST_BINS; ++i) {
        cumulative += histogram[i];
        if (cumulative >= target) {
            *out = ((double)i + 0.5) / (double)DTS_HIST_BINS;
            return;
        }
    }
    *out = 1.0;
}

static int dts_restore_state(dts_context_t *d,
                             const ama10_core_dynamic_text_stream_state_t *s) {
    if (!d || !s || ama10_core_dynamic_text_stream_state_validate(s) != 0 ||
        !d->cell_state.device_accumulator ||
        ama10_ocl_h2d(&d->ctx, d->cell_state.device_accumulator, 0u,
            s->open_cell_scan_state, sizeof(s->open_cell_scan_state)) != 0 ||
        !d->supercell_state.device_accumulator ||
        ama10_ocl_h2d(&d->ctx, d->supercell_state.device_accumulator, 0u,
            s->open_supercell_scan_state,
            sizeof(s->open_supercell_scan_state)) != 0 ||
        !d->target_supercell_state.device_accumulator ||
        ama10_ocl_h2d(&d->ctx,
            d->target_supercell_state.device_accumulator, 0u,
            s->target_open_supercell_scan_state,
            sizeof(s->target_open_supercell_scan_state)) != 0 ||
        ama10_core_hier_memory_bind_state(&d->hierarchical_memory,
            &s->hierarchical_memory) != 0)
        return -1;
    d->cell_state.next_event_offset = s->next_event_ordinal;
    d->cell_state.next_byte_offset = s->next_byte_ordinal;
    d->cell_state.next_cell_id = s->next_cell_ordinal;
    d->cell_state.open_first_event_offset = s->open_first_event_ordinal;
    d->cell_state.open_first_byte_offset = s->open_first_byte_ordinal;
    d->cell_state.open_event_count = s->open_event_count;
    d->cell_state.open_byte_count = s->open_byte_count;
    d->cell_state.open_role_id = s->open_role_id;
    d->cell_state.open_modality_id = s->open_modality_id;
    d->cell_state.open_assistant_target_mask =
        s->open_assistant_target_mask;
    d->cell_state.previous_role_id = s->previous_role_id;
    d->cell_state.previous_modality_id = s->previous_modality_id;
    d->cell_state.previous_assistant_target_mask =
        s->previous_assistant_target_mask;
    d->cell_state.has_previous = s->has_previous_event;
    memcpy(d->cell_state.host_accumulator, s->open_cell_scan_state,
           sizeof(s->open_cell_scan_state));
    d->supercell_state.next_event_offset =
        s->hierarchical_memory.next_cell_ordinal;
    d->supercell_state.next_byte_offset = 0u;
    d->supercell_state.next_cell_id =
        s->hierarchical_memory.next_supercell_ordinal;
    d->supercell_state.open_first_event_offset =
        s->open_supercell_first_cell_ordinal;
    d->supercell_state.open_first_byte_offset = 0u;
    d->supercell_state.open_event_count = s->open_supercell_cell_count;
    d->supercell_state.open_byte_count = 0u;
    d->supercell_state.open_role_id = s->open_supercell_role_id;
    d->supercell_state.open_modality_id = s->open_supercell_modality_id;
    d->supercell_state.open_assistant_target_mask =
        s->open_supercell_assistant_target_mask;
    d->open_supercell_record_id = s->open_supercell_record_id;
    d->supercell_state.previous_role_id = s->previous_supercell_role_id;
    d->supercell_state.previous_modality_id =
        s->previous_supercell_modality_id;
    d->supercell_state.previous_assistant_target_mask =
        s->previous_supercell_assistant_target_mask;
    d->supercell_state.has_previous = s->has_previous_supercell;
    memcpy(d->supercell_state.host_accumulator,
           s->open_supercell_scan_state,
           sizeof(s->open_supercell_scan_state));
    d->target_supercell_state.next_event_offset =
        s->hierarchical_memory.next_cell_ordinal;
    d->target_supercell_state.next_byte_offset = 0u;
    d->target_supercell_state.next_cell_id =
        s->hierarchical_memory.next_supercell_ordinal;
    d->target_supercell_state.open_first_event_offset =
        s->target_open_supercell_first_cell_ordinal;
    d->target_supercell_state.open_first_byte_offset = 0u;
    d->target_supercell_state.open_event_count =
        s->target_open_supercell_cell_count;
    d->target_supercell_state.open_byte_count = 0u;
    d->target_supercell_state.open_role_id = s->open_supercell_role_id;
    d->target_supercell_state.open_modality_id =
        s->open_supercell_modality_id;
    d->target_supercell_state.open_assistant_target_mask =
        s->open_supercell_assistant_target_mask;
    d->target_supercell_state.previous_role_id =
        s->previous_supercell_role_id;
    d->target_supercell_state.previous_modality_id =
        s->previous_supercell_modality_id;
    d->target_supercell_state.previous_assistant_target_mask =
        s->previous_supercell_assistant_target_mask;
    d->target_supercell_state.has_previous = s->has_previous_supercell;
    memcpy(d->target_supercell_state.host_accumulator,
        s->target_open_supercell_scan_state,
        sizeof(s->target_open_supercell_scan_state));
    memcpy(d->trace_state.fast, s->trace_fast, sizeof(d->trace_state.fast));
    memcpy(d->trace_state.slow, s->trace_slow, sizeof(d->trace_state.slow));
    memcpy(d->supercell_trace_state.fast, s->supercell_trace_fast,
           sizeof(d->supercell_trace_state.fast));
    memcpy(d->supercell_trace_state.slow, s->supercell_trace_slow,
           sizeof(d->supercell_trace_state.slow));
    memcpy(d->target_supercell_trace_state.fast,
        s->target_supercell_trace_fast,
        sizeof(d->target_supercell_trace_state.fast));
    memcpy(d->target_supercell_trace_state.slow,
        s->target_supercell_trace_slow,
        sizeof(d->target_supercell_trace_state.slow));
    return 0;
}

static int dts_snapshot_router_state(dts_context_t *d,
                                     ama10_core_dynamic_text_stream_state_t *s) {
    if (!d || !s || !d->cell_state.device_accumulator ||
        !d->supercell_state.device_accumulator ||
        !d->target_supercell_state.device_accumulator ||
        ama10_ocl_d2h(&d->ctx, s->open_cell_scan_state,
            d->cell_state.device_accumulator, 0u,
            sizeof(s->open_cell_scan_state)) != 0 ||
        ama10_ocl_d2h(&d->ctx, s->open_supercell_scan_state,
            d->supercell_state.device_accumulator, 0u,
            sizeof(s->open_supercell_scan_state)) != 0 ||
        ama10_ocl_d2h(&d->ctx, s->target_open_supercell_scan_state,
            d->target_supercell_state.device_accumulator, 0u,
            sizeof(s->target_open_supercell_scan_state)) != 0 ||
        ama10_core_hier_memory_export_state(&d->hierarchical_memory,
            &s->hierarchical_memory) != 0) return -1;
    s->next_cell_ordinal = d->cell_state.next_cell_id;
    s->open_first_event_ordinal = d->cell_state.open_first_event_offset;
    s->open_first_byte_ordinal = d->cell_state.open_first_byte_offset;
    s->open_event_count = d->cell_state.open_event_count;
    s->open_byte_count = d->cell_state.open_byte_count;
    s->open_role_id = d->cell_state.open_role_id;
    s->open_modality_id = d->cell_state.open_modality_id;
    s->open_assistant_target_mask = d->cell_state.open_assistant_target_mask;
    s->previous_role_id = d->cell_state.previous_role_id;
    s->previous_modality_id = d->cell_state.previous_modality_id;
    s->previous_assistant_target_mask =
        d->cell_state.previous_assistant_target_mask;
    s->has_previous_event = d->cell_state.has_previous;
    memcpy(s->trace_fast, d->trace_state.fast, sizeof(s->trace_fast));
    memcpy(s->trace_slow, d->trace_state.slow, sizeof(s->trace_slow));
    s->open_supercell_first_cell_ordinal =
        d->supercell_state.open_first_event_offset;
    s->open_supercell_cell_count = d->supercell_state.open_event_count;
    s->open_supercell_record_id = d->open_supercell_record_id;
    s->open_supercell_role_id = d->supercell_state.open_role_id;
    s->open_supercell_modality_id = d->supercell_state.open_modality_id;
    s->open_supercell_assistant_target_mask =
        d->supercell_state.open_assistant_target_mask;
    s->previous_supercell_role_id = d->supercell_state.previous_role_id;
    s->previous_supercell_modality_id =
        d->supercell_state.previous_modality_id;
    s->previous_supercell_assistant_target_mask =
        d->supercell_state.previous_assistant_target_mask;
    s->has_previous_supercell = d->supercell_state.has_previous;
    if (s->hierarchical_memory.next_cell_ordinal !=
            d->cell_state.next_cell_id ||
        s->hierarchical_memory.next_supercell_ordinal !=
            d->supercell_state.next_cell_id) return -2;
    memcpy(s->supercell_trace_fast, d->supercell_trace_state.fast,
           sizeof(s->supercell_trace_fast));
    memcpy(s->supercell_trace_slow, d->supercell_trace_state.slow,
           sizeof(s->supercell_trace_slow));
    s->target_open_supercell_first_cell_ordinal =
        d->target_supercell_state.open_first_event_offset;
    s->target_open_supercell_cell_count =
        d->target_supercell_state.open_event_count;
    memcpy(s->target_supercell_trace_fast,
        d->target_supercell_trace_state.fast,
        sizeof(s->target_supercell_trace_fast));
    memcpy(s->target_supercell_trace_slow,
        d->target_supercell_trace_state.slow,
        sizeof(s->target_supercell_trace_slow));
    return 0;
}

static int dts_set_kernel_uint(ama10_cl_kernel_t kernel, uint32_t index,
                               uint32_t value) {
    return ama10_ocl_set_arg(kernel, index, sizeof(value), &value);
}

static int dts_save_first_pass_stats(dts_context_t *d, uint64_t segment_index) {
    dts_segment_stat_t *stat;
    if (!d || segment_index >= d->max_segments || !d->events) return -1;
    stat = &d->segment_stats[segment_index];
    if (stat->visited) return 0;
    for (uint32_t c = 0u; c < d->cell_count; ++c) {
        const uint64_t cell_id = d->spans[c].cell_id;
        const uint64_t record_id = d->cell_record_ids[c];
        if (d->spans[c].assistant_target_mask) {
            for (uint32_t h = 0u; h < 4u; ++h) {
                uint64_t anchor_id;
                int found = 0;
                if (cell_id < dts_jepa_horizons[h]) continue;
                anchor_id = cell_id - dts_jepa_horizons[h];
                for (uint32_t k = 0u; k < d->pair_history_count; ++k) {
                    if (d->pair_history_cell[k] == anchor_id &&
                        d->pair_history_record[k] == record_id) {
                        found = 1;
                        break;
                    }
                }
                if (found) {
                    if (d->horizon_pair_counts[h] == UINT64_MAX ||
                        d->global_pair_count == UINT64_MAX) return -2;
                    ++d->horizon_pair_counts[h];
                    ++d->global_pair_count;
                }
            }
        }
        d->pair_history_cell[d->pair_history_next] = cell_id;
        d->pair_history_record[d->pair_history_next] = record_id;
        d->pair_history_next = (d->pair_history_next + 1u) %
            AMA10_CORE_DYNAMIC_JEPA_TARGET_RING_CELLS;
        if (d->pair_history_count < AMA10_CORE_DYNAMIC_JEPA_TARGET_RING_CELLS)
            ++d->pair_history_count;
    }
    stat->visited = 1u;
    stat->events = d->events;
    stat->cells = d->cell_count;
    stat->assistant_targets = d->active_targets;
    stat->horizon_flush = d->horizon_flush_this_segment;
    ++d->first_pass_segments;
    d->first_pass_cells += d->cell_count;
    d->total_page_cells += d->cell_count;
    d->total_page_count += d->page_count;
    for (uint32_t i = 0u; i < d->events; ++i) {
        double p = d->probabilities[i];
        if (!isfinite(p) || p < 0.0 || p > 1.0) return -2;
        d->total_forced_boundaries += d->forced_before[i] != 0u;
        stat->forced_boundaries += d->forced_before[i] != 0u;
        d->rate_eligible[i] = (uint8_t)(!d->forced_before[i] &&
                                        d->byte_present[i]);
        if (d->rate_eligible[i]) {
            uint32_t bin;
            ++stat->rate_eligible_positions;
            ++d->total_rate_eligible_positions;
            stat->probability_sum += p;
            bin = (uint32_t)(p * (double)DTS_HIST_BINS);
            if (bin >= DTS_HIST_BINS) bin = DTS_HIST_BINS - 1u;
            ++d->probability_histogram[bin];
            d->total_probability_sum += p;
            stat->learned_boundaries += d->boundaries[i] != 0u;
            d->total_learned_boundaries += d->boundaries[i] != 0u;
        }
    }
    for (uint32_t i = 0u; i < d->cell_count; ++i) {
        if (!isfinite(d->page_probabilities[i]) ||
            d->page_probabilities[i] < 0.0f ||
            d->page_probabilities[i] > 1.0f) return -2;
        d->page_rate_eligible[i] =
            (uint8_t)(!d->page_forced_before[i]);
        d->total_page_forced_boundaries +=
            d->page_forced_before[i] != 0u;
        if (d->page_rate_eligible[i]) {
            ++d->total_page_rate_eligible_positions;
            d->total_page_probability_sum += d->page_probabilities[i];
            d->total_page_learned_boundaries +=
                d->page_boundaries[i] != 0u;
        }
    }
    for (uint32_t p = 0u; p < d->page_count; ++p) {
        const uint64_t page_id = d->page_spans[p].cell_id;
        const uint64_t record_id = d->output_page_record_ids[p];
        if (d->page_spans[p].assistant_target_mask) {
            for (uint32_t h = 0u; h < 5u; ++h) {
                uint64_t anchor_id;
                int found = 0;
                if (page_id < dts_page_jepa_horizons[h]) continue;
                anchor_id = page_id - dts_page_jepa_horizons[h];
                for (uint32_t k = 0u; k < d->page_pair_history_count; ++k) {
                    if (d->page_pair_history_cell[k] == anchor_id &&
                        d->page_pair_history_record[k] == record_id) {
                        found = 1;
                        break;
                    }
                }
                if (found) {
                    if (d->page_horizon_pair_counts[h] == UINT64_MAX ||
                        d->global_page_pair_count == UINT64_MAX) return -2;
                    ++d->page_horizon_pair_counts[h];
                    ++d->global_page_pair_count;
                }
            }
        }
        d->page_pair_history_cell[d->page_pair_history_next] = page_id;
        d->page_pair_history_record[d->page_pair_history_next] = record_id;
        d->page_pair_history_next = (d->page_pair_history_next + 1u) %
            DTS_PAGE_JEPA_HISTORY;
        if (d->page_pair_history_count < DTS_PAGE_JEPA_HISTORY)
            ++d->page_pair_history_count;
    }
    d->total_events += d->events;
    d->total_active_targets += d->active_targets;
    return 0;
}

static int dts_finalize_global_stats(dts_context_t *d) {
    double soft_rate, target_rate, difference;
    float loss;
    if (!d || !d->total_events || !d->total_rate_eligible_positions ||
        !d->total_active_targets) return -1;
    if (d->metrics_finalized) return 0;
    soft_rate = d->total_probability_sum /
                (double)d->total_rate_eligible_positions;
    target_rate = 1.0 / (double)d->config->target_mean_span_events;
    difference = soft_rate - target_rate;
    loss = d->config->rate_distortion_lambda *
           (float)(difference * difference);
    d->global_boundary_cotangent = (float)(2.0 *
        (double)d->config->rate_distortion_lambda * difference /
        (double)d->total_rate_eligible_positions);
    if (!isfinite(loss) || !isfinite(d->global_boundary_cotangent)) return -2;
    d->global_ratio_loss = loss;
    if (d->total_page_rate_eligible_positions) {
        const double page_target_rate = 1.0 / d->target_page_span;
        const double page_soft_rate = d->total_page_probability_sum /
            (double)d->total_page_rate_eligible_positions;
        const double page_difference = page_soft_rate - page_target_rate;
        d->page_rate_loss = (double)d->config->rate_distortion_lambda *
            page_difference * page_difference;
        d->page_boundary_cotangent = (float)(2.0 *
            (double)d->config->rate_distortion_lambda * page_difference /
            (double)d->total_page_rate_eligible_positions);
        if (!isfinite(d->page_rate_loss) ||
            !isfinite(d->page_boundary_cotangent)) return -2;
    }
    d->metrics_finalized = 1;
    return 0;
}

static int dts_read_segment(
    void *user, uint64_t segment_index,
    const ama10_core_stream_position_t *before, uint32_t max_cells,
    ama10_ocl_ctx_t *ctx, ama10_cl_mem_t inputs, ama10_cl_mem_t queries,
    ama10_core_stream_position_t *after, uint32_t *out_cells) {
    dts_context_t *d = (dts_context_t *)user;
    const ama10_core_dynamic_text_stream_state_t *s_before;
    ama10_core_dynamic_text_stream_state_t *s_after;
    ama10_core_train_stream_cursor_t cursor_after;
    ama10_core_train_stream_segment_t new_segment, lookahead;
    ama10_core_dynamic_cell_input_t cell_input;
    ama10_core_dynamic_cell_input_t page_input;
    dts_segment_stat_t *expected_stat;
    uint32_t new_count = 0u, event_count = 0u, lookahead_count = 0u;
    uint32_t role, modality, mask;
    uint32_t new_capacity;
    uint32_t replay_expected = 0u;
    uint64_t byte_delta = 0u;
    uint8_t final_segment = 0u;
    int read_status;
    if (out_cells) *out_cells = 0u;
    if (!d || !before || !after || !out_cells || !ctx || ctx != &d->ctx ||
        !inputs || !queries || !max_cells || max_cells > d->cell_capacity ||
        !before->router_state || !before->callback_cursor ||
        !after->router_state || !after->callback_cursor) {
        fprintf(stderr,
            "[CORE DYNAMIC STREAM] read args invalid segment=%llu max_cells=%u capacity=%u ctx_match=%d before_state=%d before_cursor=%d after_state=%d after_cursor=%d\n",
            (unsigned long long)segment_index, max_cells,
            d ? d->cell_capacity : 0u, d && ctx == &d->ctx,
            before && before->router_state != NULL,
            before && before->callback_cursor != NULL,
            after && after->router_state != NULL,
            after && after->callback_cursor != NULL);
        return -1;
    }
    s_before = (const ama10_core_dynamic_text_stream_state_t *)
        before->router_state;
    s_after = (ama10_core_dynamic_text_stream_state_t *)after->router_state;
    {
        int state_rc = ama10_core_dynamic_text_stream_state_validate(s_before);
        int cursor_rc = AMA10_CORE_TRAIN_STREAM_OK;
        int restore_rc = 0;
        if (state_rc == 0 &&
            (s_before->next_cell_ordinal != before->cell_ordinal ||
             s_before->next_byte_ordinal != before->byte_ordinal ||
             before->source_split == 0u)) state_rc = -2;
        if (state_rc == 0) {
            cursor_rc = ama10_core_train_stream_set_cursor(d->source,
                (const ama10_core_train_stream_cursor_t *)
                    before->callback_cursor);
        }
        if (state_rc == 0 && cursor_rc == AMA10_CORE_TRAIN_STREAM_OK)
            restore_rc = dts_restore_state(d, s_before);
        if (state_rc != 0 || cursor_rc != AMA10_CORE_TRAIN_STREAM_OK ||
            restore_rc != 0) {
            fprintf(stderr,
                "[CORE DYNAMIC STREAM] state/cursor restore failed segment=%llu state_rc=%d cursor_rc=%d restore_rc=%d split=%u state_cell=%llu position_cell=%llu state_byte=%llu position_byte=%llu\n",
                (unsigned long long)segment_index, state_rc, cursor_rc,
                restore_rc, before->source_split,
                (unsigned long long)s_before->next_cell_ordinal,
                (unsigned long long)before->cell_ordinal,
                (unsigned long long)s_before->next_byte_ordinal,
                (unsigned long long)before->byte_ordinal);
            return -2;
        }
    }
    d->events = d->active_targets = d->cell_count = 0u;
    d->page_count = 0u;
    d->target_page_count = 0u;
    d->horizon_flush_this_segment = 0u;
    expected_stat = segment_index < d->max_segments ?
        &d->segment_stats[segment_index] : NULL;
    replay_expected = expected_stat && expected_stat->visited;
    if (!replay_expected && max_cells < 2u)
        return AMA10_CORE_STREAM_READ_END;
    memset(&new_segment, 0, sizeof(new_segment));
    memset(&lookahead, 0, sizeof(lookahead));
    if (replay_expected) {
        uint32_t pending_events = s_before->has_pending_token ? 1u : 0u;
        if (expected_stat->events < pending_events) {
            fprintf(stderr,
                "[CORE DYNAMIC STREAM] replay source expectation invalid segment=%llu expected_events=%llu pending=%u\n",
                (unsigned long long)segment_index,
                (unsigned long long)expected_stat->events, pending_events);
            return -3;
        }
        new_capacity = (uint32_t)(expected_stat->events - pending_events);
        if (new_capacity > d->event_capacity - 1u) {
            fprintf(stderr,
                "[CORE DYNAMIC STREAM] replay source count exceeds capacity segment=%llu new_count=%u event_capacity=%u\n",
                (unsigned long long)segment_index, new_capacity,
                d->event_capacity);
            return -3;
        }
        if (!new_capacity) {
            read_status = ama10_core_train_stream_next_segment(d->source,
                1u, &new_segment);
            if (read_status != AMA10_CORE_TRAIN_STREAM_END) {
                fprintf(stderr,
                    "[CORE DYNAMIC STREAM] replay expected EOF segment=%llu source_rc=%d\n",
                    (unsigned long long)segment_index, read_status);
                return -3;
            }
        } else {
            read_status = ama10_core_train_stream_next_segment(d->source,
                new_capacity, &new_segment);
        }
    } else {
        new_capacity = d->event_capacity > 1u ? d->event_capacity - 1u : 1u;
        if (max_cells - 2u < new_capacity)
            new_capacity = max_cells - 2u;
        if (!new_capacity) return AMA10_CORE_STREAM_READ_END;
        read_status = ama10_core_train_stream_next_segment(d->source,
            new_capacity, &new_segment);
    }
    if (read_status == AMA10_CORE_TRAIN_STREAM_END) {
        final_segment = 1u;
    } else if (read_status != AMA10_CORE_TRAIN_STREAM_OK ||
               !new_segment.count || new_segment.count > new_capacity) {
        fprintf(stderr,
            "[CORE DYNAMIC STREAM] source segment read failed segment=%llu source_rc=%d requested=%u got=%llu replay=%u\n",
            (unsigned long long)segment_index, read_status, new_capacity,
            (unsigned long long)new_segment.count, replay_expected);
        return -3;
    } else {
        new_count = (uint32_t)new_segment.count;
        for (uint32_t i = 0u; i < new_count; ++i) {
            d->new_ids[i] = new_segment.ids[i];
            d->new_record_ids[i] = new_segment.record_ids[i];
            d->new_file_offsets[i] = new_segment.record_file_offsets[i];
            d->new_token_offsets[i] = new_segment.record_token_offsets[i];
            d->new_byte_values[i] = (uint8_t)(new_segment.ids[i] < 256u ?
                new_segment.ids[i] : 0u);
            d->new_byte_present[i] = (uint8_t)(new_segment.ids[i] < 256u);
            d->new_masks[i] = new_segment.assistant_target[i];
            d->new_boundaries[i] = new_segment.record_boundary[i];
        }
        if (new_count) {
            read_status = ama10_core_train_stream_next_segment(d->source, 1u,
                                                                &lookahead);
            if (read_status == AMA10_CORE_TRAIN_STREAM_END) {
                final_segment = 1u;
            } else if (read_status != AMA10_CORE_TRAIN_STREAM_OK ||
                       lookahead.count != 1u) {
                fprintf(stderr,
                    "[CORE DYNAMIC STREAM] lookahead read failed segment=%llu source_rc=%d got=%llu new_count=%u\n",
                    (unsigned long long)segment_index, read_status,
                    (unsigned long long)lookahead.count, new_count);
                return -4;
            } else {
                lookahead_count = 1u;
            }
        }
    }

    /* The previous segment's one-token lookahead becomes this segment's first
       event. This overlap supplies the exact next-symbol CE target without
       rewinding or retaining any source-byte tape. */
    if (s_before->has_pending_token) {
        if (dts_meta_append(d, &event_count, s_before->pending_token,
                (uint8_t)s_before->pending_assistant_target,
                (uint8_t)s_before->pending_record_boundary,
                s_before->pending_record_id,
                s_before->pending_record_file_offset,
                s_before->pending_record_token_offset) != 0) {
            fprintf(stderr,
                "[CORE DYNAMIC STREAM] pending token append failed segment=%llu token=%u capacity=%u\n",
                (unsigned long long)segment_index,
                s_before->pending_token, d->event_capacity);
            return -5;
        }
    }
    for (uint32_t i = 0u; i < new_count; ++i)
        if (dts_meta_append(d, &event_count, d->new_ids[i], d->new_masks[i],
                d->new_boundaries[i], d->new_record_ids[i],
                d->new_file_offsets[i], d->new_token_offsets[i]) != 0) {
            fprintf(stderr,
                "[CORE DYNAMIC STREAM] source token append failed segment=%llu token_index=%u token=%u record=%llu capacity=%u\n",
                (unsigned long long)segment_index, i, d->new_ids[i],
                (unsigned long long)d->new_record_ids[i], d->event_capacity);
            return -5;
        }
    if (!event_count) return AMA10_CORE_STREAM_READ_END;
    d->final_segment = final_segment;
    /* train_stream marks the masked EOS at the end of each record. Router
       boundaries instead belong before the first event of the next record. */
    for (uint32_t i = 0u; i < event_count; ++i) {
        if (i != 0u) {
            d->record_boundary[i] = (uint8_t)(
                d->record_ids[i] != d->record_ids[i - 1u]);
        } else {
            d->record_boundary[i] = (uint8_t)(
                s_before->open_event_count != 0u &&
                d->record_ids[i] != s_before->open_record_id);
        }
    }
    for (uint32_t i = 0u; i < event_count; ++i) {
        if (i + 1u < event_count) {
            d->targets[i] = (uint16_t)d->event_ids[i + 1u];
            d->target_mask[i] = d->event_masks[i + 1u];
        } else if (lookahead_count) {
            d->targets[i] = lookahead.ids[0];
            d->target_mask[i] = lookahead.assistant_target[0];
        } else {
            d->targets[i] = (uint16_t)d->event_ids[i];
            d->target_mask[i] = 0u;
        }
        d->active_targets += d->target_mask[i] != 0u;
        byte_delta += d->byte_present[i] != 0u;
    }
    if (event_count > d->event_capacity || !event_count ||
        (replay_expected && event_count != expected_stat->events) ||
        (!replay_expected && event_count > max_cells) ||
        d->active_targets > event_count) {
        fprintf(stderr,
            "[CORE DYNAMIC STREAM] event metadata count invalid segment=%llu events=%u capacity=%u max_cells=%u expected_events=%llu replay=%u targets=%u\n",
            (unsigned long long)segment_index, event_count,
            d->event_capacity, max_cells,
            (unsigned long long)(expected_stat ? expected_stat->events : 0u),
            replay_expected, d->active_targets);
        return -6;
    }
    /* The context mapper consumes the callback's event count from context. */
    d->events = event_count;

    role = s_before->parser_role_id;
    modality = s_before->parser_modality_id;
    mask = s_before->parser_assistant_target_mask;
    for (uint32_t i = 0u; i < event_count; ++i) {
        uint32_t id = d->event_ids[i];
        if (d->record_boundary[i]) {
            role = 0u;
            modality = AMA10_CORE_DYNAMIC_MODALITY_TOKEN;
            mask = 0u;
        }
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
        mask = d->event_masks[i];
        d->roles[i] = role;
        d->modalities[i] = modality;
        for (uint32_t k = 0u; k < DTS_H; ++k) {
            uint32_t prior = s_after->decoder_history_count;
            int32_t source_index = (int32_t)prior - (int32_t)DTS_H +
                                   (int32_t)k;
            d->history[(size_t)i * DTS_H + k] = source_index < 0 ?
                AMA10_TOK_BOS : s_after->decoder_byte_history[source_index];
        }
        memmove(s_after->decoder_byte_history,
                s_after->decoder_byte_history + 1u,
                (DTS_H - 1u) * sizeof(uint16_t));
        s_after->decoder_byte_history[DTS_H - 1u] = (uint16_t)id;
        if (s_after->decoder_history_count < DTS_H)
            ++s_after->decoder_history_count;
        s_after->decoder_history_head = 0u;
    }
    s_after->parser_role_id = role;
    s_after->parser_modality_id = modality;
    s_after->parser_assistant_target_mask = mask;
    if (lookahead_count) {
        s_after->has_pending_token = 1u;
        s_after->pending_token = lookahead.ids[0];
        s_after->pending_assistant_target = lookahead.assistant_target[0];
        s_after->pending_record_boundary = lookahead.record_boundary[0];
        s_after->pending_record_id = lookahead.record_ids[0];
        s_after->pending_record_file_offset = lookahead.record_file_offsets[0];
        s_after->pending_record_token_offset = lookahead.record_token_offsets[0];
    } else {
        s_after->has_pending_token = 0u;
        s_after->pending_token = 0u;
        s_after->pending_assistant_target = 0u;
        s_after->pending_record_boundary = 0u;
        s_after->pending_record_id = 0u;
        s_after->pending_record_file_offset = 0u;
        s_after->pending_record_token_offset = 0u;
    }

    {
        int position_rc, lookup_rc, adapter_rc;
        uint32_t min_id = UINT32_MAX, max_id = 0u;
        position_rc = ama10_core_dynamic_text_stream_global_positions(
            s_before->next_event_ordinal, event_count, d->event_positions);
        if (position_rc != 0) {
            fprintf(stderr,
                "[CORE DYNAMIC STREAM] global positions failed rc=%d events=%u first=%llu\n",
                position_rc, event_count,
                (unsigned long long)s_before->next_event_ordinal);
            return -7;
        }
        for (uint32_t i = 0u; i < event_count; ++i) {
            if (d->event_ids[i] < min_id) min_id = d->event_ids[i];
            if (d->event_ids[i] > max_id) max_id = d->event_ids[i];
        }
        lookup_rc = ama10_core_token_objective_lookup(&d->token_objective,
            &d->online, d->event_ids, 1u, event_count, d->token_embeddings);
        if (lookup_rc != 0) {
            fprintf(stderr,
                "[CORE DYNAMIC STREAM] token lookup failed rc=%d events=%u first_global=%llu token_id_min=%u token_id_max=%u\n",
                lookup_rc, event_count,
                (unsigned long long)d->event_positions[0], min_id, max_id);
            return -7;
        }
        adapter_rc = ama10_core_event_adapter_forward_u64(&d->token_adapter,
            &d->online, AMA10_CORE_EVENT_TOKEN, event_count,
            d->token_embeddings, d->event_zero_query, d->event_positions,
            d->byte_events);
        if (adapter_rc != 0) {
            fprintf(stderr,
                "[CORE DYNAMIC STREAM] token event adapter failed rc=%d events=%u max_positions=%u first_global=%llu last_global=%llu token_id_min=%u token_id_max=%u\n",
                adapter_rc, event_count, d->token_adapter.max_positions,
                (unsigned long long)d->event_positions[0],
                (unsigned long long)d->event_positions[event_count - 1u],
                min_id, max_id);
            return -7;
        }
    }
    memcpy(d->trace_state.fast, s_before->trace_fast,
           sizeof(d->trace_state.fast));
    memcpy(d->trace_state.slow, s_before->trace_slow,
           sizeof(d->trace_state.slow));
    {
        ama10_cl_mem_t router_inputs = NULL;
        int trace_rc = ama10_core_predictive_trace_forward_opencl(&d->trace,
            &d->dynamic_params->traces, &d->trace_state, d->byte_events,
            event_count, &router_inputs);
        if (trace_rc != 0) {
            fprintf(stderr,
                "[CORE DYNAMIC STREAM] predictive trace forward failed rc=%d events=%u first_event=%llu\n",
                trace_rc, event_count,
                (unsigned long long)s_before->next_event_ordinal);
            return -8;
        }
        d->router_inputs_device = router_inputs;
        memset(&cell_input, 0, sizeof(cell_input));
        cell_input.event_count = event_count;
        cell_input.event_offset = s_before->next_event_ordinal;
        cell_input.byte_offset = s_before->next_byte_ordinal;
        cell_input.symbols = d->event_symbols;
        cell_input.byte_values = d->byte_values;
        cell_input.byte_present = d->byte_present;
        cell_input.role_ids = d->roles;
        cell_input.modality_ids = d->modalities;
        cell_input.assistant_target_mask = d->event_masks;
        cell_input.record_boundary = d->record_boundary;
        {
            const uint8_t replay_horizon_flush = (uint8_t)(
                replay_expected && expected_stat->horizon_flush);
            uint8_t use_horizon_flush = replay_horizon_flush;
            int cells_rc;
            int cell_finalize = final_segment || replay_horizon_flush;
            cells_rc = ama10_core_dynamic_cells_forward_opencl_device(
                &d->cells, &d->cell_state, &d->dynamic_params->router,
                &cell_input, d->byte_events, router_inputs, cell_finalize,
                &d->cell_features, d->spans,
                (size_t)d->cell_capacity + 1u, d->probabilities,
                d->boundaries, d->forced_before, &d->cell_count);
            /* If the bounded stream window ends with a live open cell and no
               completed cells, close that one cell and mark the checkpoint
               as the window endpoint. Ordinary outer segments stay open. */
            if (cells_rc == 0 && !d->cell_count && !replay_expected &&
                !final_segment && max_cells < d->cell_capacity &&
                d->cell_state.open_event_count) {
                if (dts_restore_state(d, s_before) != 0) return -9;
                cells_rc = ama10_core_dynamic_cells_forward_opencl_device(
                    &d->cells, &d->cell_state, &d->dynamic_params->router,
                    &cell_input, d->byte_events, router_inputs, 1,
                    &d->cell_features, d->spans,
                    (size_t)d->cell_capacity + 1u, d->probabilities,
                    d->boundaries, d->forced_before, &d->cell_count);
                use_horizon_flush = 1u;
            }
            if (cells_rc == 0 && !d->cell_count &&
                !d->cell_state.open_event_count && !replay_expected)
                return AMA10_CORE_STREAM_READ_END;
            if (use_horizon_flush) {
                d->horizon_flush_this_segment = 1u;
                after->flags |= AMA10_CORE_STREAM_POSITION_FLAG_END_WINDOW;
            }
            if (cells_rc != 0 || !d->cell_count ||
                d->cell_count > max_cells ||
                (replay_expected && d->cell_count != max_cells)) {
                fprintf(stderr,
                    "[CORE DYNAMIC STREAM] dynamic cells forward failed rc=%d events=%u cells=%u max_cells=%u replay=%u final=%u record_boundaries=%u\n",
                    cells_rc, event_count, d->cell_count, max_cells,
                    replay_expected, cell_finalize || use_horizon_flush,
                    (unsigned)(d->record_boundary[0] != 0u));
                return -9;
            }
            for (uint32_t i = 0u; i < d->events; ++i)
                d->rate_eligible[i] = (uint8_t)(
                    !d->forced_before[i] && d->byte_present[i]);
        }
    }
    for (uint32_t c = 0u; c < d->cell_count; ++c) {
        uint64_t first = d->spans[c].first_event_offset;
        uint64_t end = first + d->spans[c].event_count;
        uint64_t lo = first > s_before->next_event_ordinal ? first :
                      s_before->next_event_ordinal;
        uint64_t hi = end < s_before->next_event_ordinal + event_count ? end :
                      s_before->next_event_ordinal + event_count;
        uint64_t record = first < s_before->next_event_ordinal ?
            s_before->open_record_id : 0u;
        int have_record = first < s_before->next_event_ordinal;
        if (lo < hi) {
            uint64_t observed = d->record_ids[lo -
                s_before->next_event_ordinal];
            if (have_record && observed != record) return -10;
            if (!have_record) { record = observed; have_record = 1; }
            for (uint64_t global = lo; global < hi; ++global)
                if (d->record_ids[global - s_before->next_event_ordinal] !=
                    record) return -10;
        }
        if (!have_record) {
            fprintf(stderr,
                "[CORE DYNAMIC STREAM] cell record mapping failed cell=%u first=%llu end=%llu event_start=%llu count=%llu\n",
                c, (unsigned long long)first, (unsigned long long)end,
                (unsigned long long)s_before->next_event_ordinal,
                (unsigned long long)d->spans[c].event_count);
            return -10;
        }
        d->cell_record_ids[c] = record;
        d->cell_positions[c] = d->spans[c].cell_id;
    }
    /* The second ordered-scan router consumes first-level cell latents as
       events. Page metadata retains the source record/role/mask boundaries. */
    memset(&page_input, 0, sizeof(page_input));
    page_input.event_count = d->cell_count;
    page_input.event_offset = s_before->hierarchical_memory.next_cell_ordinal;
    page_input.byte_offset = 0u;
    page_input.symbols = d->page_symbols;
    page_input.byte_values = d->page_byte_values;
    page_input.byte_present = d->page_byte_present;
    page_input.role_ids = d->page_roles;
    page_input.modality_ids = d->page_modalities;
    page_input.assistant_target_mask = d->page_masks;
    page_input.record_boundary = d->page_record_boundary;
    for (uint32_t c = 0u; c < d->cell_count; ++c) {
        d->page_symbols[c] = 0u;
        d->page_byte_values[c] = 0u;
        d->page_byte_present[c] = 0u;
        d->page_roles[c] = d->spans[c].role_id;
        d->page_modalities[c] = d->spans[c].modality_id;
        d->page_masks[c] = (uint8_t)d->spans[c].assistant_target_mask;
        d->page_record_ids[c] = d->cell_record_ids[c];
        d->page_record_boundary[c] = (uint8_t)(c != 0u ?
            d->page_record_ids[c] != d->page_record_ids[c - 1u] :
            (s_before->open_supercell_cell_count != 0u &&
             d->page_record_ids[c] != s_before->open_supercell_record_id));
    }
    s_after->hierarchical_memory = s_before->hierarchical_memory;
    {
        int page_trace_rc, page_cells_rc, memory_rc;
        page_trace_rc = ama10_core_predictive_trace_forward_opencl(
            &d->supercell_trace, &d->dynamic_params->traces,
            &d->supercell_trace_state, d->cell_features, d->cell_count,
            &d->page_router_inputs_device);
        if (page_trace_rc != 0) return -11;
        page_cells_rc = ama10_core_dynamic_cells_forward_opencl_device(
            &d->supercells, &d->supercell_state,
            &d->dynamic_params->router, &page_input, d->cell_features,
            d->page_router_inputs_device,
            final_segment || d->horizon_flush_this_segment,
            &d->page_features, d->page_spans,
            (size_t)d->cell_capacity + 1u, d->page_probabilities,
            d->page_boundaries, d->page_forced_before, &d->page_count);
        if (page_cells_rc != 0 ||
            d->page_count > d->cell_count + 1u) {
            fprintf(stderr,
                "[CORE DYNAMIC STREAM] supercell forward failed rc=%d cells=%u pages=%u final=%u\n",
                page_cells_rc, d->cell_count, d->page_count,
                final_segment || d->horizon_flush_this_segment);
            return -12;
        }
        for (uint32_t i = 0u; i < d->cell_count; ++i)
            d->page_rate_eligible[i] =
                (uint8_t)!d->page_forced_before[i];
        for (uint32_t p = 0u; p < d->page_count; ++p) {
            const uint64_t first = d->page_spans[p].first_event_offset;
            const uint64_t end = first + d->page_spans[p].event_count;
            const uint64_t segment_first =
                s_before->hierarchical_memory.next_cell_ordinal;
            const uint64_t segment_end = segment_first + d->cell_count;
            const uint64_t lo = first > segment_first ? first : segment_first;
            const uint64_t hi = end < segment_end ? end : segment_end;
            uint64_t record = s_before->open_supercell_record_id;
            int have_record = first < segment_first &&
                s_before->open_supercell_cell_count != 0u;
            if (lo < hi) {
                uint64_t observed = d->cell_record_ids[lo - segment_first];
                if (have_record && observed != record) return -15;
                if (!have_record) { record = observed; have_record = 1; }
                for (uint64_t global = lo; global < hi; ++global)
                    if (d->cell_record_ids[global - segment_first] != record)
                        return -15;
            }
            if (!have_record) return -15;
            d->output_page_record_ids[p] = record;
            d->memory_page_spans[p].first_cell_ordinal =
                d->page_spans[p].first_event_offset;
            d->memory_page_spans[p].cell_count =
                d->page_spans[p].event_count;
            d->memory_page_spans[p].page_ordinal = d->page_spans[p].cell_id;
        }
        memory_rc = ama10_core_hier_memory_forward_opencl_device(
            &d->hierarchical_memory, &d->dynamic_params->memory,
            &s_after->hierarchical_memory,
            s_before->hierarchical_memory.next_cell_ordinal,
            d->cell_features, d->cell_count, d->memory_page_spans,
            d->page_features, d->page_count, &d->memory_fused_cells);
        if (memory_rc != 0) {
            fprintf(stderr,
                "[CORE DYNAMIC STREAM] hierarchical memory forward failed rc=%d cells=%u pages=%u cell_offset=%llu\n",
                memory_rc, d->cell_count, d->page_count,
                (unsigned long long)s_before->hierarchical_memory.next_cell_ordinal);
            return -13;
        }
        if (d->supercell_state.open_event_count) {
            uint64_t open_first = d->supercell_state.open_first_event_offset;
            uint64_t segment_first = s_before->hierarchical_memory.next_cell_ordinal;
            uint64_t segment_end = segment_first + d->cell_count;
            if (open_first >= segment_first && open_first < segment_end)
                d->open_supercell_record_id =
                    d->cell_record_ids[open_first - segment_first];
            else if (open_first < segment_first &&
                     s_before->open_supercell_cell_count)
                d->open_supercell_record_id =
                    s_before->open_supercell_record_id;
            else return -14;
        } else {
            d->open_supercell_record_id = 0u;
        }
    }
    {
        int adapter_rc = ama10_core_event_adapter_forward_u64(&d->cell_adapter,
            &d->online, AMA10_CORE_EVENT_TOKEN, d->cell_count,
            d->memory_fused_cells, d->cell_zero_query, d->cell_positions,
            d->cell_events);
        int context_rc = adapter_rc == 0 ?
            dts_build_context_map(d, s_before->next_event_ordinal) : -99;
        int event_map_rc = context_rc == 0 ? ama10_ocl_h2d(ctx,
            d->event_cell_device, 0u, d->event_cell,
            (size_t)event_count * sizeof(uint32_t)) : -99;
        int starts_rc = event_map_rc == 0 ? ama10_ocl_h2d(ctx,
            d->range_start_device, 0u, d->range_start,
            (size_t)d->cell_count * sizeof(uint32_t)) : -99;
        int counts_rc = starts_rc == 0 ? ama10_ocl_h2d(ctx,
            d->range_count_device, 0u, d->range_count,
            (size_t)d->cell_count * sizeof(uint32_t)) : -99;
        int input_copy_rc = counts_rc == 0 ? ama10_ocl_copy_d2d(ctx, inputs,
            0u, d->cell_events, 0u,
            (size_t)d->cell_count * DTS_D * sizeof(float)) : -99;
        int query_copy_rc = input_copy_rc == 0 ? ama10_ocl_copy_d2d(ctx,
            queries, 0u, d->cell_zero_query, 0u,
            (size_t)d->cell_count * DTS_Q * sizeof(float)) : -99;
        int snapshot_rc = query_copy_rc == 0 ?
            dts_snapshot_router_state(d, s_after) : -99;
        if (adapter_rc != 0 || context_rc != 0 || event_map_rc != 0 ||
            starts_rc != 0 || counts_rc != 0 || input_copy_rc != 0 ||
            query_copy_rc != 0 || snapshot_rc != 0) {
            fprintf(stderr,
                "[CORE DYNAMIC STREAM] cell adapter/context commit failed events=%u cells=%u adapter=%d context=%d event_map=%d starts=%d counts=%d inputs=%d queries=%d snapshot=%d first_cell=%llu last_cell=%llu\n",
                event_count, d->cell_count, adapter_rc, context_rc,
                event_map_rc, starts_rc, counts_rc, input_copy_rc,
                query_copy_rc, snapshot_rc,
                (unsigned long long)d->cell_positions[0],
                (unsigned long long)d->cell_positions[d->cell_count - 1u]);
            return -10;
        }
    }

    s_after->next_event_ordinal = s_before->next_event_ordinal + event_count;
    s_after->next_byte_ordinal = s_before->next_byte_ordinal + byte_delta;
    s_after->next_cell_ordinal = before->cell_ordinal + d->cell_count;
    if (d->cell_state.open_event_count) {
        uint64_t open_first = d->cell_state.open_first_event_offset;
        if (open_first >= s_before->next_event_ordinal &&
            open_first < s_before->next_event_ordinal + event_count)
            s_after->open_record_id = d->record_ids[open_first -
                s_before->next_event_ordinal];
        else
            s_after->open_record_id = s_before->open_record_id;
    } else {
        s_after->open_record_id = 0u;
    }
    after->cell_ordinal = s_after->next_cell_ordinal;
    after->byte_ordinal = s_after->next_byte_ordinal;
    after->source_split = AMA10_CORE_STREAM_SOURCE_TRAIN;
    if (lookahead_count) {
        after->source_record_id = lookahead.record_ids[0];
        after->source_byte_offset = lookahead.record_file_offsets[0];
    } else if (new_count) {
        after->source_record_id = d->new_record_ids[new_count - 1u];
        after->source_byte_offset = d->new_file_offsets[new_count - 1u];
    }
    read_status = ama10_core_train_stream_get_cursor(d->source,
                                                     &cursor_after);
    if (read_status != AMA10_CORE_TRAIN_STREAM_OK) {
        fprintf(stderr,
            "[CORE DYNAMIC STREAM] source cursor snapshot failed rc=%d segment=%llu\n",
            read_status, (unsigned long long)segment_index);
        return -11;
    }
    memcpy(after->callback_cursor, &cursor_after, sizeof(cursor_after));
    after->sampler_epoch = cursor_after.epoch;
    after->sampler_position = cursor_after.permutation_cursor;
    after->rng_state[0] = cursor_after.rng_state;
    memcpy(after->source_sha256, cursor_after.source_sha256,
           sizeof(after->source_sha256));
    d->events = event_count;
    *out_cells = d->cell_count;
    read_status = dts_save_first_pass_stats(d, segment_index);
    if (read_status != 0) {
        fprintf(stderr,
            "[CORE DYNAMIC STREAM] first-pass stat save failed rc=%d segment=%llu events=%u cells=%u max_segments=%llu\n",
            read_status, (unsigned long long)segment_index, event_count,
            d->cell_count, (unsigned long long)d->max_segments);
        return -12;
    }
    return 0;
}

static int dts_page_spans_equal(
    const ama10_core_dynamic_cell_span_t *a,
    const ama10_core_dynamic_cell_span_t *b, uint32_t count) {
    if ((!a || !b) && count) return 0;
    for (uint32_t i = 0u; i < count; ++i)
        if (a[i].cell_id != b[i].cell_id ||
            a[i].first_event_offset != b[i].first_event_offset ||
            a[i].event_count != b[i].event_count ||
            a[i].first_byte_offset != b[i].first_byte_offset ||
            a[i].byte_count != b[i].byte_count ||
            a[i].role_id != b[i].role_id ||
            a[i].modality_id != b[i].modality_id ||
            a[i].assistant_target_mask != b[i].assistant_target_mask)
            return 0;
    return 1;
}

static int dts_commit_segment_state(
    void *user, uint64_t segment_index,
    const ama10_core_stream_position_t *before, uint32_t cells,
    ama10_ocl_ctx_t *ctx, ama10_cl_mem_t outputs,
    const ama10_core_stream_position_t *expected_after,
    ama10_core_stream_position_t *after) {
    dts_context_t *d = (dts_context_t *)user;
    ama10_core_dynamic_text_stream_state_t *state;
    const ama10_core_dynamic_text_stream_state_t *state_before;
    const ama10_core_dynamic_text_stream_state_t *expected_state = NULL;
    size_t target_state_floats = ama10_core_sequence_bptt_state_float_count();
    (void)segment_index;
    if (!d || !ctx || ctx != &d->ctx || !cells || cells != d->cell_count ||
        !outputs || !before || !before->router_state || !after ||
        !after->router_state || !d->target_sequence.initialized ||
        !d->target_latents || !d->target_final_state ||
        target_state_floats != AMA10_CORE_DYNAMIC_TEXT_STREAM_TARGET_STATE_FLOATS)
        return -1;
    state_before = (const ama10_core_dynamic_text_stream_state_t *)
        before->router_state;
    if (expected_after) {
        if (!expected_after->router_state) return -1;
        expected_state = (const ama10_core_dynamic_text_stream_state_t *)
            expected_after->router_state;
    }
    state = (ama10_core_dynamic_text_stream_state_t *)after->router_state;
    if (ama10_ocl_d2h(ctx, state->last_core_output, outputs,
            (size_t)(cells - 1u) * DTS_D * sizeof(float),
            sizeof(state->last_core_output)) != 0) return -2;
    state->last_core_output_valid = 1u;
    if (ama10_core_dynamic_jepa_target_forward_stateful(
            &d->target_sequence, &d->optimizer, cells, d->cell_events,
            d->cell_zero_query, d->target_latents,
            state_before->target_jepa.ema_target_bdh_state,
            target_state_floats, expected_state ?
                expected_state->target_jepa.ema_target_bdh_state : NULL,
            d->target_final_state) != 0)
        return -3;
    memcpy(state->target_jepa.ema_target_bdh_state, d->target_final_state,
           target_state_floats * sizeof(float));
    if (ama10_core_dynamic_jepa_target_ring_prepend(ctx, d->target_latents,
            cells, d->spans, d->cell_record_ids, NULL,
            &state->target_jepa.segment_target_prefix) != 0) return -4;
    if (ama10_core_predictive_trace_forward_opencl(
            &d->target_supercell_trace,
            &d->target_dynamic_params->traces,
            &d->target_supercell_trace_state, d->target_latents, cells,
            &d->target_page_router_inputs_device) != 0)
        return -5;
    {
        ama10_core_dynamic_cell_input_t page_input;
        memset(&page_input, 0, sizeof(page_input));
        page_input.event_count = cells;
        page_input.event_offset =
            state_before->hierarchical_memory.next_cell_ordinal;
        page_input.byte_offset = 0u;
        page_input.symbols = d->page_symbols;
        page_input.byte_values = d->page_byte_values;
        page_input.byte_present = d->page_byte_present;
        page_input.role_ids = d->page_roles;
        page_input.modality_ids = d->page_modalities;
        page_input.assistant_target_mask = d->page_masks;
        page_input.record_boundary = d->page_record_boundary;
        if (ama10_core_dynamic_cells_forward_partition_opencl_device(
                &d->target_supercells, &d->target_supercell_state,
                &d->target_dynamic_params->router, &page_input,
                d->target_latents, d->target_page_router_inputs_device,
                d->page_boundaries, d->page_forced_before,
                d->final_segment || d->horizon_flush_this_segment,
                &d->target_page_latents, d->target_page_spans,
                (size_t)d->cell_capacity + 1u,
                &d->target_page_count) != 0 ||
            d->target_page_count != d->page_count ||
            !dts_page_spans_equal(d->page_spans, d->target_page_spans,
                                  d->page_count)) return -6;
    }
    if (d->target_supercell_state.open_event_count !=
            state->open_supercell_cell_count ||
        d->target_supercell_state.open_first_event_offset !=
            state->open_supercell_first_cell_ordinal) return -7;
    if (d->target_supercell_state.device_accumulator &&
        ama10_ocl_d2h(ctx, state->target_open_supercell_scan_state,
            d->target_supercell_state.device_accumulator, 0u,
            sizeof(state->target_open_supercell_scan_state)) != 0) return -8;
    state->target_open_supercell_first_cell_ordinal =
        d->target_supercell_state.open_first_event_offset;
    state->target_open_supercell_cell_count =
        d->target_supercell_state.open_event_count;
    memcpy(state->target_supercell_trace_fast,
        d->target_supercell_trace_state.fast,
        sizeof(state->target_supercell_trace_fast));
    memcpy(state->target_supercell_trace_slow,
        d->target_supercell_trace_state.slow,
        sizeof(state->target_supercell_trace_slow));
    if (d->target_page_count) {
        if (ama10_core_dynamic_jepa_target_ring_prepend(ctx,
                d->target_page_latents, d->target_page_count,
                d->page_spans, d->output_page_record_ids, NULL,
                &state->target_supercell_prefix) != 0) return -9;
    } else {
        ama10_core_dynamic_jepa_target_ring_reset(
            &state->target_supercell_prefix);
    }
    if (expected_state &&
        (memcmp(state->target_open_supercell_scan_state,
                expected_state->target_open_supercell_scan_state,
                sizeof(state->target_open_supercell_scan_state)) != 0 ||
         memcmp(state->target_supercell_trace_fast,
                expected_state->target_supercell_trace_fast,
                sizeof(state->target_supercell_trace_fast)) != 0 ||
         memcmp(state->target_supercell_trace_slow,
                expected_state->target_supercell_trace_slow,
                sizeof(state->target_supercell_trace_slow)) != 0 ||
         memcmp(&state->target_supercell_prefix,
                &expected_state->target_supercell_prefix,
                sizeof(state->target_supercell_prefix)) != 0)) return -10;
    return ama10_core_dynamic_text_stream_state_validate(state);
}

static void dts_scale_floats(float *values, size_t count, float scale) {
    if (!values) return;
    for (size_t i = 0u; i < count; ++i) values[i] *= scale;
}

static int dts_context_gather(dts_context_t *d,
    const ama10_core_stream_position_t *before,
    ama10_cl_mem_t outputs) {
    uint32_t previous_valid;
    uint64_t count;
    size_t global_count;
    const ama10_core_dynamic_text_stream_state_t *state;
    if (!d || !before || !outputs || !before->router_state || !d->events)
        return -1;
    state = (const ama10_core_dynamic_text_stream_state_t *)
        before->router_state;
    previous_valid = state->last_core_output_valid;
    if (ama10_ocl_h2d(&d->ctx, d->previous_core_device, 0u,
            state->last_core_output, sizeof(state->last_core_output)) != 0)
        return -2;
    count = (uint64_t)d->events * DTS_D;
    if (count > SIZE_MAX) return -3;
    global_count = (size_t)count;
    if (dts_set_mem(d->context_gather, 0u, outputs) != 0 ||
        dts_set_mem(d->context_gather, 1u, d->event_cell_device) != 0 ||
        dts_set_mem(d->context_gather, 2u, d->previous_core_device) != 0 ||
        dts_set_kernel_uint(d->context_gather, 3u, previous_valid) != 0 ||
        dts_set_mem(d->context_gather, 4u, d->context_device) != 0 ||
        dts_set_kernel_uint(d->context_gather, 5u, d->events) != 0 ||
        dts_set_kernel_uint(d->context_gather, 6u, DTS_D) != 0 ||
        dts_launch(&d->ctx, d->context_gather, global_count) != 0) return -4;
    return 0;
}

static int dts_add_jepa_gradient(dts_context_t *d, uint64_t segment_index,
    uint32_t cells, ama10_cl_mem_t online_outputs,
    ama10_cl_mem_t d_outputs, float *out_loss,
    uint32_t *out_local_pairs) {
    ama10_core_dynamic_jepa_target_ring_t *future;
    ama10_core_dynamic_jepa_pair_plan_t plan;
    ama10_core_dynamic_jepa_report_t report;
    uint32_t window_cells = 0u;
    uint64_t core_elements;
    uint64_t core_bytes;
    int plan_status;
    if (out_loss) *out_loss = 0.0f;
    if (out_local_pairs) *out_local_pairs = 0u;
    if (!d || !out_loss || !out_local_pairs || !cells || !d_outputs ||
        !online_outputs || !d->target_latents || !d->target_window ||
        !d->d_jepa_context ||
        !d->global_pair_count || !d->window_spans || !d->window_record_ids)
        return -1;
    future = &d->reverse_future_ring;
    if (ama10_core_dynamic_jepa_target_window_compose(&d->ctx,
            d->target_latents, cells, future->latents, future->rows,
            d->target_window, d->cell_capacity +
                AMA10_CORE_DYNAMIC_JEPA_TARGET_RING_CELLS,
            &window_cells) != 0 ||
        ama10_core_dynamic_jepa_target_window_metadata_compose(d->spans,
            d->cell_record_ids, cells, future, d->window_spans,
            d->window_record_ids, d->cell_capacity +
                AMA10_CORE_DYNAMIC_JEPA_TARGET_RING_CELLS,
            &window_cells) != 0) return -2;
    memset(&plan, 0, sizeof(plan));
    plan_status = window_cells >= 2u ?
        ama10_core_dynamic_jepa_pair_plan_build(d->window_spans,
            d->window_record_ids, window_cells, cells, dts_jepa_horizons,
            4u, &plan) : -5;
    if (plan_status == 0) {
        uint32_t local_pairs = plan.pair_count;
        ama10_core_dynamic_jepa_pair_plan_destroy(&plan);
        memset(&report, 0, sizeof(report));
        if (ama10_core_dynamic_jepa_compute(&d->jepa, d->window_spans,
                d->window_record_ids, window_cells, cells,
                d->global_pair_count, dts_jepa_horizons, 4u,
                online_outputs, d->target_window,
                d->config->jepa_variance_floor,
                d->config->jepa_prediction_variance_weight,
                d->config->jepa_contrastive_weight,
                d->config->jepa_temperature, &d->optimizer,
                d->d_jepa_context, &report) != 0 ||
            report.pairs != local_pairs || !isfinite(report.loss)) return -3;
        core_elements = (uint64_t)cells * DTS_D;
        if (core_elements > SIZE_MAX / sizeof(float)) return -4;
        core_bytes = core_elements * sizeof(float);
        if (dts_set_mem(d->add, 0u, d_outputs) != 0 ||
            dts_set_mem(d->add, 1u, d->d_jepa_context) != 0 ||
            dts_set_mem(d->add, 2u, d_outputs) != 0 ||
            ama10_ocl_set_arg(d->add, 3u, sizeof(core_bytes),
                              &core_bytes) != 0 ||
            dts_launch(&d->ctx, d->add, (size_t)core_elements) != 0)
            return -5;
        *out_loss = report.loss;
        *out_local_pairs = report.pairs;
        d->jepa_loss += report.loss;
        d->local_pair_count += report.pairs;
    } else if (plan_status != -5) {
        ama10_core_dynamic_jepa_pair_plan_destroy(&plan);
        return -6;
    }
    if (ama10_core_dynamic_jepa_target_ring_prepend(&d->ctx,
            d->target_latents, cells, d->spans, d->cell_record_ids, future,
            &d->next_future_ring) != 0) return -7;
    d->reverse_future_ring = d->next_future_ring;
    (void)segment_index;
    return 0;
}

static int dts_add_page_jepa_gradient(dts_context_t *d,
    ama10_cl_mem_t d_online_page_context, float *out_loss,
    uint32_t *out_local_pairs) {
    ama10_core_dynamic_jepa_target_ring_t *future;
    ama10_core_dynamic_jepa_pair_plan_t plan;
    ama10_core_dynamic_jepa_report_t report;
    uint32_t window_pages = 0u;
    int plan_status = -1;
    if (out_loss) *out_loss = 0.0f;
    if (out_local_pairs) *out_local_pairs = 0u;
    if (!d || !out_loss || !out_local_pairs || !d_online_page_context ||
        !d->page_features || !d->target_page_latents || !d->target_window ||
        !d->d_page_jepa_context || !d->window_spans ||
        !d->window_record_ids) return -1;
    future = &d->reverse_future_page_ring;
    if (d->page_count) {
        size_t page_gradient_bytes;
        if (dts_mul_size((size_t)d->page_count, DTS_D * sizeof(float),
                &page_gradient_bytes) != 0 ||
            ama10_ocl_zero(&d->ctx, d->d_page_jepa_context, 0u,
                page_gradient_bytes) != 0) return -2;
        if (ama10_core_dynamic_jepa_target_window_compose(&d->ctx,
                d->target_page_latents, d->page_count, future->latents,
                future->rows, d->target_window,
                d->cell_capacity + 1u +
                    AMA10_CORE_DYNAMIC_JEPA_TARGET_RING_CELLS,
                &window_pages) != 0 ||
            ama10_core_dynamic_jepa_target_window_metadata_compose(
                d->page_spans, d->output_page_record_ids, d->page_count,
                future, d->window_spans, d->window_record_ids,
                d->cell_capacity + 1u +
                    AMA10_CORE_DYNAMIC_JEPA_TARGET_RING_CELLS,
                &window_pages) != 0) return -2;
        memset(&plan, 0, sizeof(plan));
        plan_status = window_pages >= 2u ?
            ama10_core_dynamic_jepa_pair_plan_build(d->window_spans,
                d->window_record_ids, window_pages, d->page_count,
                dts_page_jepa_horizons, 5u, &plan) : -5;
        if (plan_status == 0) {
            uint32_t local_pairs = plan.pair_count;
            ama10_core_dynamic_jepa_pair_plan_destroy(&plan);
            if (!d->global_page_pair_count ||
                local_pairs > d->global_page_pair_count) return -3;
            memset(&report, 0, sizeof(report));
            if (ama10_core_dynamic_jepa_compute(&d->jepa,
                    d->window_spans, d->window_record_ids, window_pages,
                    d->page_count, d->global_page_pair_count,
                    dts_page_jepa_horizons, 5u,
                    d_online_page_context, d->target_window,
                    d->config->jepa_variance_floor,
                    d->config->jepa_prediction_variance_weight,
                    d->config->jepa_contrastive_weight,
                    d->config->jepa_temperature, &d->optimizer,
                    d->d_page_jepa_context, &report) != 0 ||
                report.pairs != local_pairs || !isfinite(report.loss))
                return -4;
            *out_loss = report.loss;
            *out_local_pairs = report.pairs;
            d->jepa_page_loss += report.loss;
            d->local_page_pair_count += report.pairs;
        } else if (plan_status != -5) {
            ama10_core_dynamic_jepa_pair_plan_destroy(&plan);
            return -5;
        }
        if (ama10_core_dynamic_jepa_target_ring_prepend(&d->ctx,
                d->target_page_latents, d->page_count, d->page_spans,
                d->output_page_record_ids, future,
                &d->next_future_page_ring) != 0) return -6;
        d->reverse_future_page_ring = d->next_future_page_ring;
    }
    return 0;
}

static int dts_make_gradient(
    void *user, uint64_t segment_index,
    const ama10_core_stream_position_t *before,
    const ama10_core_stream_position_t *after, uint32_t cells,
    ama10_ocl_ctx_t *ctx, ama10_cl_mem_t outputs,
    ama10_cl_mem_t d_outputs, const void *future_auxiliary_cotangent,
    size_t auxiliary_cotangent_bytes, double *out_loss_sum) {
    dts_context_t *d = (dts_context_t *)user;
    const ama10_core_dynamic_text_stream_aux_t *future;
    float ce_loss = 0.0f;
    float ce_scale = 0.0f;
    float jepa_loss = 0.0f;
    float page_jepa_loss = 0.0f;
    uint32_t active = 0u;
    uint32_t jepa_pairs = 0u;
    uint32_t page_jepa_pairs = 0u;
    uint64_t core_elements;
    uint64_t context_elements;
    size_t core_bytes;
    if (out_loss_sum) *out_loss_sum = 0.0;
    if (!d || !before || !after || !cells || cells != d->cell_count ||
        !ctx || ctx != &d->ctx || !outputs || !d_outputs || !out_loss_sum ||
        auxiliary_cotangent_bytes !=
            sizeof(ama10_core_dynamic_text_stream_aux_t) ||
        !future_auxiliary_cotangent ||
        d->events == 0u || d->events > d->event_capacity) return -1;
    future = (const ama10_core_dynamic_text_stream_aux_t *)
        future_auxiliary_cotangent;
    if (ama10_core_dynamic_text_stream_aux_validate(future) != 0) return -2;
    if (dts_finalize_global_stats(d) != 0) return -3;
    memset(d->dynamic_gradients, 0, sizeof(*d->dynamic_gradients));
    active = d->active_targets;
    core_elements = (uint64_t)cells * DTS_D;
    if (core_elements > SIZE_MAX ||
        dts_mul_size((size_t)core_elements, sizeof(float), &core_bytes) != 0)
        return -4;

    if (active) {
        float decoder_loss = 0.0f;
        ama10_cl_mem_t d_context = NULL;
        if (dts_context_gather(d, before, outputs) != 0 ||
            ama10_core_dynamic_decoder_forward_device(&d->decoder,
                &d->dynamic_params->decoder, d->context_device, d->history,
                d->events, &d->output_logits) != 0 ||
            ama10_core_dynamic_decoder_masked_ce_device(&d->decoder,
                d->targets, d->target_mask, d->events, &decoder_loss) != 0 ||
            ama10_core_dynamic_decoder_backward_device(&d->decoder,
                &d->dynamic_params->decoder, d->events, &d_context,
                &d->dynamic_gradients->decoder) != 0) return -5;
        ce_scale = (float)active / (float)d->total_active_targets;
        if (!isfinite(ce_scale) || ce_scale <= 0.0f) return -6;
        context_elements = (uint64_t)d->events * DTS_D;
        if (dts_set_mem(d->scale, 0u, d_context) != 0 ||
            ama10_ocl_set_arg(d->scale, 1u, sizeof(context_elements),
                              &context_elements) != 0 ||
            ama10_ocl_set_arg(d->scale, 2u, sizeof(ce_scale), &ce_scale) != 0 ||
            dts_launch(&d->ctx, d->scale, d->events * (size_t)DTS_D) != 0)
            return -7;
        dts_scale_floats((float *)&d->dynamic_gradients->decoder,
            sizeof(d->dynamic_gradients->decoder) / sizeof(float), ce_scale);
        if (dts_set_mem(d->context_reduce, 0u, d_context) != 0 ||
            dts_set_mem(d->context_reduce, 1u, d->event_cell_device) != 0 ||
            dts_set_mem(d->context_reduce, 2u, d->range_start_device) != 0 ||
            dts_set_mem(d->context_reduce, 3u, d->range_count_device) != 0 ||
            dts_set_mem(d->context_reduce, 4u, d_outputs) != 0 ||
            dts_set_mem(d->context_reduce, 5u, d->d_previous_core_device) != 0 ||
            dts_set_kernel_uint(d->context_reduce, 6u, cells) != 0 ||
            dts_set_kernel_uint(d->context_reduce, 7u, d->events) != 0 ||
            dts_set_kernel_uint(d->context_reduce, 8u, DTS_D) != 0 ||
            dts_launch(&d->ctx, d->context_reduce,
                ((size_t)cells + 1u) * DTS_D) != 0 ||
            ama10_ocl_finish(&d->ctx) != 0 ||
            ama10_ocl_d2h(&d->ctx, d->previous_core_gradient,
                d->d_previous_core_device, 0u,
                sizeof(d->previous_core_gradient)) != 0) return -8;
        ce_loss = decoder_loss * ce_scale;
    } else {
        if (ama10_ocl_zero(&d->ctx, d_outputs, 0u, core_bytes) != 0 ||
            ama10_ocl_zero(&d->ctx, d->d_previous_core_device, 0u,
                sizeof(d->previous_core_gradient)) != 0) return -9;
        memset(&d->dynamic_gradients->decoder, 0,
               sizeof(d->dynamic_gradients->decoder));
        memset(d->previous_core_gradient, 0,
               sizeof(d->previous_core_gradient));
    }
    if (d->global_pair_count && dts_add_jepa_gradient(d, segment_index,
            cells, outputs, d_outputs, &jepa_loss, &jepa_pairs) != 0) return -10;
    if (dts_add_page_jepa_gradient(d, d->page_features,
            &page_jepa_loss, &page_jepa_pairs) != 0) return -10;
    if (ama10_ocl_h2d(&d->ctx, d->previous_core_device, 0u,
            future->d_last_core_output, sizeof(future->d_last_core_output)) != 0 ||
        dts_set_mem(d->add_last, 0u, d->previous_core_device) != 0 ||
        dts_set_mem(d->add_last, 1u, d_outputs) != 0 ||
        dts_set_kernel_uint(d->add_last, 2u, cells) != 0 ||
        dts_set_kernel_uint(d->add_last, 3u, DTS_D) != 0 ||
        dts_launch(&d->ctx, d->add_last, DTS_D) != 0) return -11;

    *out_loss_sum = (double)ce_loss + (double)jepa_loss +
                    (double)page_jepa_loss;
    d->text_loss += (double)ce_loss;
    (void)jepa_pairs;
    (void)page_jepa_pairs;
    if (segment_index == 0u) {
        *out_loss_sum += d->global_ratio_loss;
        *out_loss_sum += d->page_rate_loss;
        d->rate_loss = d->global_ratio_loss + d->page_rate_loss;
    }
    return isfinite(*out_loss_sum) ? 0 : -11;
}

static int dts_backward_input(
    void *user, uint64_t segment_index,
    const ama10_core_stream_position_t *before,
    const ama10_core_stream_position_t *after, uint32_t cells,
    ama10_ocl_ctx_t *ctx, ama10_core_joint_optimizer_t *optimizer,
    ama10_cl_mem_t d_inputs, ama10_cl_mem_t d_queries,
    const void *future_auxiliary_cotangent,
    size_t auxiliary_cotangent_bytes, void *incoming_auxiliary_cotangent) {
    dts_context_t *d = (dts_context_t *)user;
    const ama10_core_dynamic_text_stream_state_t *state;
    const ama10_core_dynamic_text_stream_aux_t *future;
    ama10_core_dynamic_text_stream_aux_t *incoming;
    ama10_core_predictive_trace_state_t terminal_trace, initial_trace;
    ama10_core_predictive_trace_state_t terminal_supercell_trace;
    ama10_core_predictive_trace_state_t initial_supercell_trace;
    ama10_core_predictive_trace_gradient_t supercell_trace_gradient;
    ama10_core_predictive_trace_gradient_t primary_trace_gradient;
    ama10_core_dynamic_router_gradient_t supercell_router_gradient;
    ama10_core_hier_memory_aux_t terminal_memory_aux;
    ama10_cl_mem_t d_event_features = NULL;
    ama10_cl_mem_t d_router_inputs = NULL, d_trace_features = NULL;
    ama10_cl_mem_t d_memory_cell_features;
    ama10_cl_mem_t d_memory_page_features;
    ama10_cl_mem_t d_supercell_scan_features = NULL;
    ama10_cl_mem_t d_supercell_scan_router = NULL;
    ama10_cl_mem_t d_supercell_route_router = NULL;
    ama10_cl_mem_t d_supercell_router = NULL;
    ama10_cl_mem_t d_supercell_trace_features = NULL;
    uint32_t learned_count = 0u;
    if (!d || !before || !after || !cells || cells != d->cell_count ||
        !ctx || ctx != &d->ctx || !optimizer || optimizer != &d->optimizer ||
        !d_inputs || !d_queries ||
        auxiliary_cotangent_bytes !=
            sizeof(ama10_core_dynamic_text_stream_aux_t) ||
        !future_auxiliary_cotangent || !incoming_auxiliary_cotangent ||
        !before->router_state) return -1;
    state = (const ama10_core_dynamic_text_stream_state_t *)before->router_state;
    future = (const ama10_core_dynamic_text_stream_aux_t *)
        future_auxiliary_cotangent;
    incoming = (ama10_core_dynamic_text_stream_aux_t *)
        incoming_auxiliary_cotangent;
    if (ama10_core_dynamic_text_stream_state_validate(state) != 0 ||
        ama10_core_dynamic_text_stream_aux_validate(future) != 0) return -2;
    ama10_core_dynamic_text_stream_aux_reset(incoming);

    if (!dts_device_buffer_has(ctx, d->d_memory_fused_features_device,
                               d->cell_bytes) ||
        ama10_core_event_adapter_backward(&d->cell_adapter, &d->online,
            AMA10_CORE_EVENT_TOKEN, cells, d->memory_fused_cells,
            d->cell_zero_query, d_inputs, optimizer,
            d->d_memory_fused_features_device,
            d->cell_adapter_d_query) != 0)
        return -3;

    if (dts_bytes_zero(&future->hierarchical_memory,
            sizeof(future->hierarchical_memory)))
        ama10_core_hier_memory_aux_reset(&terminal_memory_aux);
    else
        terminal_memory_aux = future->hierarchical_memory;
    d_memory_cell_features = NULL;
    d_memory_page_features = NULL;
    if (ama10_core_hier_memory_backward_opencl_device(
            &d->hierarchical_memory, &d->dynamic_params->memory,
            &state->hierarchical_memory,
            state->hierarchical_memory.next_cell_ordinal,
            d->cell_features, cells, d->memory_page_spans, d->page_features,
            d->page_count, d->d_memory_fused_features_device,
            &terminal_memory_aux, &d_memory_cell_features,
            &d_memory_page_features, &incoming->hierarchical_memory,
            &d->dynamic_gradients->memory) != 0)
        return -4;
    if (d->page_count) {
        size_t page_gradient_bytes;
        if (dts_mul_size((size_t)d->page_count, DTS_D * sizeof(float),
                &page_gradient_bytes) != 0 ||
            dts_device_add(d, d_memory_page_features,
                d->d_page_jepa_context, d_memory_page_features,
                page_gradient_bytes) != 0) return -5;
    }

    memset(&supercell_router_gradient, 0, sizeof(supercell_router_gradient));
    memset(&supercell_trace_gradient, 0, sizeof(supercell_trace_gradient));
    memset(&terminal_supercell_trace, 0, sizeof(terminal_supercell_trace));
    memcpy(terminal_supercell_trace.fast, future->d_supercell_trace_fast,
           sizeof(terminal_supercell_trace.fast));
    memcpy(terminal_supercell_trace.slow, future->d_supercell_trace_slow,
           sizeof(terminal_supercell_trace.slow));
    if (ama10_core_dynamic_cells_scan_vjp_opencl_device(&d->supercells,
            d->cell_count, state->hierarchical_memory.next_cell_ordinal,
            d->cell_features, d->page_router_inputs_device,
            &d->dynamic_params->router, d->page_boundaries,
            d->page_forced_before, d->page_spans, d->page_count,
            d_memory_page_features, state->open_supercell_scan_state,
            state->open_supercell_cell_count,
            future->d_open_supercell_scan_state,
            &d_supercell_scan_features, &d_supercell_scan_router,
            d->page_boundary_gradient, d->open_supercell_scan_cotangent_before,
            &supercell_router_gradient) != 0)
        return -5;
    for (uint32_t i = 0u; i < d->cell_count; ++i)
        d->page_router_boundary_gradient[i] =
            d->page_boundary_gradient[i] +
            (d->page_rate_eligible[i] ? d->page_boundary_cotangent : 0.0f);
    if (ama10_core_dynamic_cells_route_vjp_opencl_device(&d->supercells,
            d->cell_count, d->page_router_inputs_device, d->page_modalities,
            d->page_probabilities, d->page_router_boundary_gradient,
            &d->dynamic_params->router, &d_supercell_route_router,
            &supercell_router_gradient) != 0 ||
        ama10_core_dynamic_cells_add_router_input_gradients(&d->supercells,
            d->cell_count, d_supercell_route_router,
            d_supercell_scan_router, &d_supercell_router) != 0 ||
        ama10_core_predictive_trace_backward_device(&d->supercell_trace,
            &d->dynamic_params->traces, d->cell_features,
            d_supercell_router, d->cell_count, &terminal_supercell_trace,
            &d_supercell_trace_features, &initial_supercell_trace,
            &supercell_trace_gradient) != 0 ||
        dts_device_add(d, d_memory_cell_features,
            d_supercell_scan_features, d->d_base_cell_features_device,
            d->cell_bytes) != 0 ||
        dts_device_add(d, d->d_base_cell_features_device,
            d_supercell_trace_features, d->d_base_cell_features_device,
            d->cell_bytes) != 0)
        return -5;
    dts_add_host_floats((float *)&d->dynamic_gradients->router,
        (const float *)&supercell_router_gradient,
        sizeof(supercell_router_gradient) / sizeof(float));
    dts_add_host_floats((float *)&d->dynamic_gradients->traces,
        (const float *)&supercell_trace_gradient,
        sizeof(supercell_trace_gradient) / sizeof(float));

    if (ama10_core_dynamic_cells_scan_vjp_opencl_device(&d->cells,
            d->events, state->next_event_ordinal, d->byte_events,
            d->router_inputs_device, &d->dynamic_params->router,
            d->boundaries, d->forced_before, d->spans, cells,
            d->d_base_cell_features_device, state->open_cell_scan_state,
            state->open_event_count, future->d_open_cell_scan_state,
            &d_event_features, &d_router_inputs,
            d->pool_boundary_gradient, d->open_scan_cotangent_before,
            &d->dynamic_gradients->router) != 0 ||
        ama10_ocl_copy_d2d(&d->ctx, d->trace.d_router_inputs, 0u,
            d_router_inputs, 0u,
            (size_t)d->events * DTS_D * 2u * sizeof(float)) != 0)
        return -4;

    /* Rate is a global soft-rate MSE over eligible byte positions; hard
       decisions remain a separately reported metric. */
    for (uint32_t i = 0u; i < d->events; ++i) {
        d->router_boundary_gradient[i] = d->pool_boundary_gradient[i] +
            (d->rate_eligible[i] ? d->global_boundary_cotangent : 0.0f);
        learned_count += d->boundaries[i] != 0u;
    }
    if (ama10_core_dynamic_cells_route_vjp_opencl_device(&d->cells,
            d->events, d->router_inputs_device, d->modalities,
            d->probabilities, d->router_boundary_gradient,
            &d->dynamic_params->router, &d_router_inputs,
            &d->dynamic_gradients->router) != 0 ||
        dts_set_mem(d->add, 0u, d->trace.d_router_inputs) != 0 ||
        dts_set_mem(d->add, 1u, d_router_inputs) != 0 ||
        dts_set_mem(d->add, 2u, d->trace.d_router_inputs) != 0 ||
        ama10_ocl_set_arg(d->add, 3u, sizeof(d->router_input_bytes),
                          &d->router_input_bytes) != 0 ||
        dts_launch(&d->ctx, d->add,
            (size_t)d->events * DTS_D * 2u) != 0) return -6;
    memset(&terminal_trace, 0, sizeof(terminal_trace));
    memcpy(terminal_trace.fast, future->d_trace_fast,
           sizeof(terminal_trace.fast));
    memcpy(terminal_trace.slow, future->d_trace_slow,
           sizeof(terminal_trace.slow));
    if (ama10_core_predictive_trace_backward_device(&d->trace,
            &d->dynamic_params->traces, d->byte_events,
            d->trace.d_router_inputs,
            d->events, &terminal_trace, &d_trace_features, &initial_trace,
            &primary_trace_gradient) != 0) return -6;
    dts_add_host_floats((float *)&d->dynamic_gradients->traces,
        (const float *)&primary_trace_gradient,
        sizeof(primary_trace_gradient) / sizeof(float));
    if (dts_set_mem(d->add, 0u, d_event_features) != 0 ||
        dts_set_mem(d->add, 1u, d_trace_features) != 0 ||
        dts_set_mem(d->add, 2u, d->d_byte_events) != 0 ||
        ama10_ocl_set_arg(d->add, 3u, sizeof(d->event_bytes),
                          &d->event_bytes) != 0 ||
        dts_launch(&d->ctx, d->add, d->events * (size_t)DTS_D) != 0 ||
        ama10_core_event_adapter_backward(&d->token_adapter, &d->online,
            AMA10_CORE_EVENT_TOKEN, d->events, d->token_embeddings,
            d->event_zero_query, d->byte_events, optimizer,
            d->d_token_embeddings, d->token_adapter_d_query) != 0 ||
        ama10_ocl_zero(&d->ctx, d->d_token_table, 0u,
                       d->token_table_bytes) != 0 ||
        ama10_core_token_objective_lookup_vjp(&d->token_objective,
            d->d_token_embeddings, d->d_token_table, 1u, d->events) != 0 ||
        ama10_core_event_adapter_accumulate_token_table_gradient(
            &d->token_adapter, d->d_token_table, optimizer) != 0) return -7;

    memcpy(incoming->d_open_cell_scan_state, d->open_scan_cotangent_before,
           sizeof(incoming->d_open_cell_scan_state));
    memcpy(incoming->d_trace_fast, initial_trace.fast,
           sizeof(incoming->d_trace_fast));
    memcpy(incoming->d_trace_slow, initial_trace.slow,
           sizeof(incoming->d_trace_slow));
    memcpy(incoming->d_open_supercell_scan_state,
           d->open_supercell_scan_cotangent_before,
           sizeof(incoming->d_open_supercell_scan_state));
    memcpy(incoming->d_supercell_trace_fast, initial_supercell_trace.fast,
           sizeof(incoming->d_supercell_trace_fast));
    memcpy(incoming->d_supercell_trace_slow, initial_supercell_trace.slow,
           sizeof(incoming->d_supercell_trace_slow));
    memcpy(incoming->d_last_core_output, d->previous_core_gradient,
           sizeof(incoming->d_last_core_output));
    if (ama10_core_dynamic_params_accumulate(&d->dynamic_binding, optimizer,
            d->dynamic_gradients, 1.0f) != 0) return -8;
    (void)after;
    (void)segment_index;
    (void)d_queries;
    (void)learned_count;
    return 0;
}

static void *dts_calloc_array(size_t count, size_t width) {
    size_t bytes;
    if (dts_mul_size(count, width, &bytes) != 0) return NULL;
    return calloc(bytes ? bytes : 1u, 1u);
}

static int dts_host_storage_init(dts_context_t *d) {
    size_t new_capacity;
    if (!d || !d->event_capacity || !d->cell_capacity || !d->max_segments ||
        d->max_segments > SIZE_MAX) return -1;
    new_capacity = d->event_capacity > 1u ? d->event_capacity - 1u : 1u;
    d->event_ids = (uint32_t *)dts_calloc_array(d->event_capacity,
                                                sizeof(*d->event_ids));
    d->new_ids = (uint32_t *)dts_calloc_array(new_capacity,
                                               sizeof(*d->new_ids));
    d->event_symbols = (uint16_t *)dts_calloc_array(d->event_capacity,
                                                    sizeof(*d->event_symbols));
    d->roles = (uint32_t *)dts_calloc_array(d->event_capacity,
                                             sizeof(*d->roles));
    d->modalities = (uint32_t *)dts_calloc_array(d->event_capacity,
                                                 sizeof(*d->modalities));
    d->record_ids = (uint64_t *)dts_calloc_array(d->event_capacity,
                                                 sizeof(*d->record_ids));
    d->file_offsets = (uint64_t *)dts_calloc_array(d->event_capacity,
                                                   sizeof(*d->file_offsets));
    d->token_offsets = (uint64_t *)dts_calloc_array(d->event_capacity,
                                                    sizeof(*d->token_offsets));
    d->new_record_ids = (uint64_t *)dts_calloc_array(new_capacity,
                                                     sizeof(*d->new_record_ids));
    d->new_file_offsets = (uint64_t *)dts_calloc_array(new_capacity,
                                                       sizeof(*d->new_file_offsets));
    d->new_token_offsets = (uint64_t *)dts_calloc_array(new_capacity,
                                                        sizeof(*d->new_token_offsets));
    d->new_masks = (uint8_t *)dts_calloc_array(new_capacity,
                                                sizeof(*d->new_masks));
    d->new_boundaries = (uint8_t *)dts_calloc_array(new_capacity,
                                                     sizeof(*d->new_boundaries));
    d->new_byte_values = (uint8_t *)dts_calloc_array(new_capacity,
                                                      sizeof(*d->new_byte_values));
    d->new_byte_present = (uint8_t *)dts_calloc_array(new_capacity,
                                                       sizeof(*d->new_byte_present));
    d->event_positions = (uint64_t *)dts_calloc_array(d->event_capacity,
                                                       sizeof(*d->event_positions));
    d->cell_positions = (uint64_t *)dts_calloc_array(d->cell_capacity,
                                                      sizeof(*d->cell_positions));
    d->cell_record_ids = (uint64_t *)dts_calloc_array(d->cell_capacity,
                                                       sizeof(*d->cell_record_ids));
    d->event_cell = (uint32_t *)dts_calloc_array(d->event_capacity,
                                                  sizeof(*d->event_cell));
    d->range_start = (uint32_t *)dts_calloc_array(d->cell_capacity,
                                                   sizeof(*d->range_start));
    d->range_count = (uint32_t *)dts_calloc_array(d->cell_capacity,
                                                   sizeof(*d->range_count));
    d->page_symbols = (uint16_t *)dts_calloc_array((size_t)d->cell_capacity + 1u,
                                                    sizeof(*d->page_symbols));
    d->page_roles = (uint32_t *)dts_calloc_array((size_t)d->cell_capacity + 1u,
                                                  sizeof(*d->page_roles));
    d->page_modalities = (uint32_t *)dts_calloc_array((size_t)d->cell_capacity + 1u,
                                                       sizeof(*d->page_modalities));
    d->page_record_ids = (uint64_t *)dts_calloc_array((size_t)d->cell_capacity + 1u,
                                                       sizeof(*d->page_record_ids));
    d->output_page_record_ids = (uint64_t *)dts_calloc_array(
        (size_t)d->cell_capacity + 1u, sizeof(*d->output_page_record_ids));
    d->page_masks = (uint8_t *)dts_calloc_array((size_t)d->cell_capacity + 1u,
                                                 sizeof(*d->page_masks));
    d->page_record_boundary = (uint8_t *)dts_calloc_array((size_t)d->cell_capacity + 1u,
                                                           sizeof(*d->page_record_boundary));
    d->page_byte_values = (uint8_t *)dts_calloc_array((size_t)d->cell_capacity + 1u,
                                                       sizeof(*d->page_byte_values));
    d->page_byte_present = (uint8_t *)dts_calloc_array((size_t)d->cell_capacity + 1u,
                                                        sizeof(*d->page_byte_present));
    d->page_boundaries = (uint8_t *)dts_calloc_array((size_t)d->cell_capacity + 1u,
                                                      sizeof(*d->page_boundaries));
    d->page_forced_before = (uint8_t *)dts_calloc_array((size_t)d->cell_capacity + 1u,
                                                         sizeof(*d->page_forced_before));
    d->rate_eligible = (uint8_t *)dts_calloc_array(d->event_capacity,
                                                    sizeof(*d->rate_eligible));
    d->page_rate_eligible = (uint8_t *)dts_calloc_array((size_t)d->cell_capacity + 1u,
                                                         sizeof(*d->page_rate_eligible));
    d->page_probabilities = (float *)dts_calloc_array((size_t)d->cell_capacity + 1u,
                                                       sizeof(*d->page_probabilities));
    d->page_boundary_gradient = (float *)dts_calloc_array((size_t)d->cell_capacity + 1u,
                                                           sizeof(*d->page_boundary_gradient));
    d->page_router_boundary_gradient = (float *)dts_calloc_array((size_t)d->cell_capacity + 1u,
                                                                 sizeof(*d->page_router_boundary_gradient));
    d->targets = (uint16_t *)dts_calloc_array(d->event_capacity,
                                               sizeof(*d->targets));
    d->history = (uint16_t *)dts_calloc_array(
        (size_t)d->event_capacity * DTS_H, sizeof(*d->history));
    d->target_mask = (uint8_t *)dts_calloc_array(d->event_capacity,
                                                 sizeof(*d->target_mask));
    d->event_masks = (uint8_t *)dts_calloc_array(d->event_capacity,
                                                  sizeof(*d->event_masks));
    d->byte_values = (uint8_t *)dts_calloc_array(d->event_capacity,
                                                  sizeof(*d->byte_values));
    d->byte_present = (uint8_t *)dts_calloc_array(d->event_capacity,
                                                   sizeof(*d->byte_present));
    d->record_boundary = (uint8_t *)dts_calloc_array(d->event_capacity,
                                                      sizeof(*d->record_boundary));
    d->boundaries = (uint8_t *)dts_calloc_array(d->event_capacity,
                                                 sizeof(*d->boundaries));
    d->forced_before = (uint8_t *)dts_calloc_array(d->event_capacity,
                                                    sizeof(*d->forced_before));
    d->probabilities = (float *)dts_calloc_array(d->event_capacity,
                                                  sizeof(*d->probabilities));
    d->pool_boundary_gradient = (float *)dts_calloc_array(d->event_capacity,
        sizeof(*d->pool_boundary_gradient));
    d->router_boundary_gradient = (float *)dts_calloc_array(d->event_capacity,
        sizeof(*d->router_boundary_gradient));
    d->spans = (ama10_core_dynamic_cell_span_t *)dts_calloc_array(
        (size_t)d->cell_capacity + 1u, sizeof(*d->spans));
    d->page_spans = (ama10_core_dynamic_cell_span_t *)dts_calloc_array(
        (size_t)d->cell_capacity + 1u, sizeof(*d->page_spans));
    d->target_page_spans = (ama10_core_dynamic_cell_span_t *)dts_calloc_array(
        (size_t)d->cell_capacity + 1u, sizeof(*d->target_page_spans));
    d->memory_page_spans = (ama10_core_hier_page_span_t *)dts_calloc_array(
        (size_t)d->cell_capacity + 1u, sizeof(*d->memory_page_spans));
    d->window_spans = (ama10_core_dynamic_cell_span_t *)dts_calloc_array(
        (size_t)d->cell_capacity + 1u +
            AMA10_CORE_DYNAMIC_JEPA_TARGET_RING_CELLS,
        sizeof(*d->window_spans));
    d->window_record_ids = (uint64_t *)dts_calloc_array(
        (size_t)d->cell_capacity + 1u +
            AMA10_CORE_DYNAMIC_JEPA_TARGET_RING_CELLS,
        sizeof(*d->window_record_ids));
    d->target_final_state = (float *)calloc(
        ama10_core_sequence_bptt_state_float_count(), sizeof(float));
    d->segment_stats = (dts_segment_stat_t *)dts_calloc_array(
        (size_t)d->max_segments, sizeof(*d->segment_stats));
    if (!d->event_ids || !d->new_ids || !d->event_symbols || !d->roles ||
        !d->modalities || !d->record_ids || !d->file_offsets ||
        !d->token_offsets || !d->new_record_ids || !d->new_file_offsets ||
        !d->new_token_offsets || !d->new_masks || !d->new_boundaries ||
        !d->new_byte_values || !d->new_byte_present || !d->event_positions ||
        !d->cell_positions || !d->cell_record_ids || !d->event_cell ||
        !d->range_start || !d->range_count || !d->targets || !d->history ||
        !d->page_symbols || !d->page_roles || !d->page_modalities ||
        !d->page_record_ids || !d->output_page_record_ids || !d->page_masks ||
        !d->page_record_boundary ||
        !d->page_byte_values || !d->page_byte_present || !d->page_boundaries ||
        !d->page_forced_before || !d->rate_eligible || !d->page_rate_eligible ||
        !d->page_probabilities || !d->page_boundary_gradient ||
        !d->page_router_boundary_gradient || !d->page_spans ||
        !d->target_page_spans ||
        !d->memory_page_spans ||
        !d->target_mask || !d->event_masks || !d->byte_values ||
        !d->byte_present || !d->record_boundary || !d->boundaries ||
        !d->forced_before || !d->probabilities ||
        !d->pool_boundary_gradient || !d->router_boundary_gradient ||
        !d->spans || !d->window_spans || !d->window_record_ids ||
        !d->target_final_state || !d->segment_stats) return -2;
    return 0;
}

static int dts_device_storage_init(dts_context_t *d) {
    uint64_t event_elements, cell_elements;
    if (!d || dts_mul_size(d->event_capacity, DTS_D, &event_elements) != 0 ||
        dts_mul_size(d->cell_capacity, DTS_D, &cell_elements) != 0 ||
        dts_mul_size((size_t)event_elements, sizeof(float), &d->event_bytes) != 0 ||
        dts_mul_size(d->event_capacity, DTS_Q * sizeof(float),
                     &d->event_query_bytes) != 0 ||
        dts_mul_size((size_t)d->event_capacity, 2u * DTS_D * sizeof(float),
                     &d->router_input_bytes) != 0 ||
        dts_mul_size((size_t)cell_elements, sizeof(float), &d->cell_bytes) != 0 ||
        dts_mul_size((size_t)d->cell_capacity + 1u,
                     DTS_D * sizeof(float), &d->page_feature_bytes) != 0 ||
        dts_mul_size((size_t)d->cell_capacity + 1u,
                     2u * DTS_D * sizeof(float),
                     &d->page_router_bytes) != 0 ||
        dts_mul_size(d->cell_capacity, DTS_Q * sizeof(float),
                     &d->cell_query_bytes) != 0) return -1;
    d->context_bytes = d->event_bytes;
    if (dts_mul_size((size_t)d->cell_capacity, DTS_D * sizeof(float),
                     &d->target_bytes) != 0 ||
        dts_mul_size((size_t)d->cell_capacity + 1u +
                AMA10_CORE_DYNAMIC_JEPA_TARGET_RING_CELLS,
            DTS_D * sizeof(float), &d->target_window_bytes) != 0) return -1;
    d->token_table_bytes = (size_t)AMA10_CORE_VOCAB * DTS_D * sizeof(float);
    if (dts_device_alloc(&d->ctx, &d->token_embeddings, d->event_bytes) != 0 ||
        dts_device_alloc(&d->ctx, &d->byte_events, d->event_bytes) != 0 ||
        dts_device_alloc(&d->ctx, &d->event_zero_query,
                         d->event_query_bytes) != 0 ||
        dts_device_alloc(&d->ctx, &d->cell_zero_query,
                         d->cell_query_bytes) != 0 ||
        dts_device_alloc(&d->ctx, &d->cell_events, d->cell_bytes) != 0 ||
        dts_device_alloc(&d->ctx, &d->page_features,
                         d->page_feature_bytes) != 0 ||
        dts_device_alloc(&d->ctx, &d->memory_fused_cells, d->cell_bytes) != 0 ||
        dts_device_alloc(&d->ctx, &d->page_router_inputs_device,
                         d->page_router_bytes) != 0 ||
        dts_device_alloc(&d->ctx, &d->target_latents, d->target_bytes) != 0 ||
        dts_device_alloc(&d->ctx, &d->target_window,
                         d->target_window_bytes) != 0 ||
        dts_device_alloc(&d->ctx, &d->d_jepa_context,
                         d->page_feature_bytes) != 0 ||
        dts_device_alloc(&d->ctx, &d->d_page_jepa_context,
                         d->page_feature_bytes) != 0 ||
        dts_device_alloc(&d->ctx, &d->context_device, d->context_bytes) != 0 ||
        dts_device_alloc(&d->ctx, &d->event_cell_device,
            (size_t)d->event_capacity * sizeof(uint32_t)) != 0 ||
        dts_device_alloc(&d->ctx, &d->range_start_device,
            (size_t)d->cell_capacity * sizeof(uint32_t)) != 0 ||
        dts_device_alloc(&d->ctx, &d->range_count_device,
            (size_t)d->cell_capacity * sizeof(uint32_t)) != 0 ||
        dts_device_alloc(&d->ctx, &d->previous_core_device,
            DTS_D * sizeof(float)) != 0 ||
        dts_device_alloc(&d->ctx, &d->d_previous_core_device,
            DTS_D * sizeof(float)) != 0 ||
        dts_device_alloc(&d->ctx, &d->d_byte_events, d->event_bytes) != 0 ||
        dts_device_alloc(&d->ctx, &d->d_token_embeddings,
                         d->event_bytes) != 0 ||
        dts_device_alloc(&d->ctx, &d->d_memory_fused_features_device,
                         d->cell_bytes) != 0 ||
        dts_device_alloc(&d->ctx, &d->d_base_cell_features_device,
                         d->cell_bytes) != 0 ||
        dts_device_alloc(&d->ctx, &d->d_token_table,
                         d->token_table_bytes) != 0 ||
        dts_device_alloc(&d->ctx, &d->token_adapter_d_query,
                         d->event_query_bytes) != 0 ||
        dts_device_alloc(&d->ctx, &d->cell_adapter_d_query,
                         d->cell_query_bytes) != 0) return -2;
    if (ama10_ocl_zero(&d->ctx, d->event_zero_query, 0u,
            d->event_query_bytes) != 0 ||
        ama10_ocl_zero(&d->ctx, d->cell_zero_query, 0u,
            d->cell_query_bytes) != 0 ||
        ama10_ocl_zero(&d->ctx, d->previous_core_device, 0u,
            DTS_D * sizeof(float)) != 0) return -3;
    if (ama10_ocl_build_program(&d->ctx, dts_device_source, NULL,
                                &d->helper_program) != 0 ||
        ama10_ocl_create_kernel(d->helper_program, "dts_context_gather",
                                &d->context_gather) != 0 ||
        ama10_ocl_create_kernel(d->helper_program, "dts_context_reduce",
                                &d->context_reduce) != 0 ||
        ama10_ocl_create_kernel(d->helper_program, "dts_add", &d->add) != 0 ||
        ama10_ocl_create_kernel(d->helper_program, "dts_add_last",
                                &d->add_last) != 0 ||
        ama10_ocl_create_kernel(d->helper_program, "dts_add_vector",
                                &d->add_vector) != 0 ||
        ama10_ocl_create_kernel(d->helper_program, "dts_scale",
                                &d->scale) != 0) return -4;
    return 0;
}

static int dts_context_init(dts_context_t *d,
    const ama10_core_dynamic_text_stream_train_config_t *config) {
    ama10_core_train_stream_config_t source_config;
    uint64_t cells_per_segment;
#define DTS_INIT_STEP(label, fail_code, ...) do { \
        int dts_step_rc; \
        fprintf(stderr, "[CORE DYNAMIC STREAM] init begin: %s\n", label); \
        dts_step_rc = (__VA_ARGS__); \
        fprintf(stderr, "[CORE DYNAMIC STREAM] init end: %s rc=%d\n", \
                label, dts_step_rc); \
        if (dts_step_rc != 0) return fail_code; \
    } while (0)
    if (!d || !config || !config->train_path || !config->seed_checkpoint ||
        !config->candidate_out || config->platform_idx < 0 ||
        config->device_idx < 0 || config->segment_cells < 16u ||
        config->segment_cells > AMA10_CORE_STREAM_BPTT_MAX_SEGMENT_CELLS ||
        !config->max_cells ||
        config->max_cells > AMA10_CORE_DYNAMIC_TEXT_STREAM_POSITION_LIMIT ||
        !config->bptt_chunk_cells ||
        config->bptt_chunk_cells > config->segment_cells ||
        !isfinite(config->learning_rate) || config->learning_rate <= 0.0f ||
        !isfinite(config->weight_decay) || config->weight_decay < 0.0f ||
        !isfinite(config->target_ema_beta) ||
        config->target_ema_beta < 0.0f || config->target_ema_beta >= 1.0f ||
        !isfinite(config->rate_distortion_lambda) ||
        config->rate_distortion_lambda < 0.0f ||
        !isfinite(config->target_mean_span_events) ||
        config->target_mean_span_events <= 1.0f ||
        !isfinite(config->target_mean_supercell_span_cells) ||
        config->target_mean_supercell_span_cells < 0.0f ||
        (config->target_mean_supercell_span_cells > 0.0f &&
         config->target_mean_supercell_span_cells <= 1.0f) ||
        !isfinite(config->jepa_variance_floor) ||
        config->jepa_variance_floor < 0.0f ||
        !isfinite(config->jepa_prediction_variance_weight) ||
        config->jepa_prediction_variance_weight < 0.0f ||
        !isfinite(config->jepa_contrastive_weight) ||
        config->jepa_contrastive_weight < 0.0f ||
        !isfinite(config->jepa_temperature) ||
        config->jepa_temperature <= 0.0f ||
        strcmp(config->seed_checkpoint, config->candidate_out) == 0 ||
        dts_candidate_absent(config->candidate_out) != 0) return -1;
    memset(d, 0, sizeof(*d));
    d->config = config;
    d->target_page_span = config->target_mean_supercell_span_cells > 0.0f ?
        config->target_mean_supercell_span_cells : 64.0;
    d->cell_capacity = config->segment_cells;
    d->event_capacity = config->segment_cells - 1u;
    cells_per_segment = config->segment_cells / 8u;
    if (!cells_per_segment) cells_per_segment = 1u;
    d->max_segments = 1u + (config->max_cells - 1u) / cells_per_segment;
    DTS_INIT_STEP("host storage", -2, dts_host_storage_init(d));

    memset(&source_config, 0, sizeof(source_config));
    source_config.path = config->train_path;
    source_config.seed = config->stream_seed;
    source_config.epoch = config->stream_epoch;
    DTS_INIT_STEP("source open", -3,
        ama10_core_train_stream_open(&d->source, &source_config));
    DTS_INIT_STEP("source info", -3,
        ama10_core_train_stream_get_info(d->source, &d->source_info));
    DTS_INIT_STEP("source cursor", -3,
        ama10_core_train_stream_get_cursor(d->source, &d->initial_cursor));
    DTS_INIT_STEP("OpenCL context", -4,
        ama10_ocl_init(&d->ctx, config->platform_idx, config->device_idx));
    DTS_INIT_STEP("OpenCL GEMM kernels", -4,
        ama10_ocl_kernels_init(&d->gemm, &d->ctx));
    DTS_INIT_STEP("online seed upload", -4,
        ama10_core_checkpoint_load_device(&d->ctx,
            config->seed_checkpoint, &d->online));
    DTS_INIT_STEP("target seed upload", -4,
        ama10_core_checkpoint_load_device(&d->ctx,
            config->seed_checkpoint, &d->target));
    if (d->online.seed != d->target.seed) return -4;
    DTS_INIT_STEP("manifest validation", -4,
        ama10_core_manifest_validate(&d->online.manifest));
    d->manifest = d->online.manifest;
    d->dynamic_params = (ama10_core_dynamic_params_t *)
        calloc(1u, sizeof(*d->dynamic_params));
    d->target_dynamic_params = (ama10_core_dynamic_params_t *)
        calloc(1u, sizeof(*d->target_dynamic_params));
    d->dynamic_gradients = (ama10_core_dynamic_gradients_t *)
        calloc(1u, sizeof(*d->dynamic_gradients));
    if (!d->dynamic_params || !d->target_dynamic_params ||
        !d->dynamic_gradients) return -5;
    DTS_INIT_STEP("joint optimizer", -5,
        ama10_core_joint_optimizer_init(&d->optimizer, &d->ctx,
            &d->online, &d->target));
    DTS_INIT_STEP("dynamic parameter upload", -5,
        ama10_core_dynamic_params_load_online(&d->optimizer,
            d->dynamic_params));
    DTS_INIT_STEP("EMA dynamic parameter upload", -5,
        ama10_core_dynamic_params_load_target(&d->optimizer,
            d->target_dynamic_params));
    DTS_INIT_STEP("optimizer zero grad", -5,
        ama10_core_joint_optimizer_zero_grad(&d->optimizer));
    DTS_INIT_STEP("dynamic parameter binding", -5,
        ama10_core_dynamic_params_binding_init(&d->dynamic_binding,
            &d->ctx));
    DTS_INIT_STEP("dynamic cell router", -5,
        ama10_core_dynamic_cells_init(&d->cells, &d->ctx, DTS_D,
            d->event_capacity));
    DTS_INIT_STEP("dynamic cell state", -5,
        ama10_core_dynamic_cell_state_init_opencl(&d->cell_state,
            &d->cells, 0u, 0u, 0u));
    DTS_INIT_STEP("predictive trace", -5,
        ama10_core_predictive_trace_init(&d->trace, &d->ctx,
            d->event_capacity));
    DTS_INIT_STEP("supercell router", -5,
        ama10_core_dynamic_cells_init(&d->supercells, &d->ctx, DTS_D,
            d->cell_capacity));
    DTS_INIT_STEP("supercell state", -5,
        ama10_core_dynamic_cell_state_init_opencl(&d->supercell_state,
            &d->supercells, 0u, 0u, 0u));
    DTS_INIT_STEP("supercell predictive trace", -5,
        ama10_core_predictive_trace_init(&d->supercell_trace, &d->ctx,
            d->cell_capacity));
    DTS_INIT_STEP("EMA supercell router", -5,
        ama10_core_dynamic_cells_init(&d->target_supercells, &d->ctx, DTS_D,
            d->cell_capacity));
    DTS_INIT_STEP("EMA supercell state", -5,
        ama10_core_dynamic_cell_state_init_opencl(&d->target_supercell_state,
            &d->target_supercells, 0u, 0u, 0u));
    DTS_INIT_STEP("EMA supercell predictive trace", -5,
        ama10_core_predictive_trace_init(&d->target_supercell_trace, &d->ctx,
            d->cell_capacity));
    DTS_INIT_STEP("hierarchical memory", -5,
        ama10_core_hier_memory_init(&d->hierarchical_memory, &d->ctx,
            d->cell_capacity));
    DTS_INIT_STEP("hierarchical memory parameters", -5,
        ama10_core_hier_memory_bind_params(&d->hierarchical_memory,
            &d->dynamic_params->memory));
    DTS_INIT_STEP("dynamic decoder", -5,
        ama10_core_dynamic_decoder_init(&d->decoder, &d->ctx,
            d->event_capacity));
    DTS_INIT_STEP("online sequence workspace", -5,
        ama10_core_sequence_bptt_init(&d->sequence, &d->ctx, &d->gemm,
            d->cell_capacity, config->bptt_chunk_cells));
    DTS_INIT_STEP("EMA target sequence workspace", -5,
        ama10_core_sequence_bptt_init(&d->target_sequence, &d->ctx,
            &d->gemm, d->cell_capacity, config->bptt_chunk_cells));
    DTS_INIT_STEP("token event adapter", -5,
        ama10_core_event_adapter_init(&d->token_adapter, &d->ctx, &d->gemm,
            d->event_capacity));
    DTS_INIT_STEP("cell event adapter", -5,
        ama10_core_event_adapter_init(&d->cell_adapter, &d->ctx, &d->gemm,
            d->cell_capacity));
    DTS_INIT_STEP("JEPA head", -5,
        ama10_core_jepa_head_init(&d->jepa_head, &d->ctx, &d->gemm,
            AMA10_CORE_DYNAMIC_JEPA_MAX_BATCH));
    DTS_INIT_STEP("dynamic JEPA buffers", -5,
        ama10_core_dynamic_jepa_init(&d->jepa, &d->ctx, &d->jepa_head,
            d->cell_capacity + 1u +
                AMA10_CORE_DYNAMIC_JEPA_TARGET_RING_CELLS));
    DTS_INIT_STEP("token objective", -5,
        ama10_core_token_objective_init(&d->token_objective, &d->ctx,
            &d->gemm));
    DTS_INIT_STEP("device stream buffers", -5,
        dts_device_storage_init(d));
    ama10_core_dynamic_jepa_target_ring_reset(&d->reverse_future_ring);
    ama10_core_dynamic_jepa_target_ring_reset(&d->next_future_ring);
    ama10_core_dynamic_jepa_target_ring_reset(
        &d->reverse_future_page_ring);
    ama10_core_dynamic_jepa_target_ring_reset(
        &d->next_future_page_ring);
    d->optimizer_step_before = d->optimizer.step;
    d->initialized = 1;
#undef DTS_INIT_STEP
    return 0;
}

static void dts_context_destroy(dts_context_t *d) {
    if (!d) return;
    if (d->source) ama10_core_train_stream_close(&d->source);
    if (d->token_objective.initialized)
        ama10_core_token_objective_destroy(&d->token_objective);
    if (d->jepa.initialized) ama10_core_dynamic_jepa_destroy(&d->jepa);
    if (d->jepa_head.initialized)
        ama10_core_jepa_head_destroy(&d->jepa_head);
    if (d->target_sequence.initialized)
        ama10_core_sequence_bptt_destroy(&d->target_sequence);
    if (d->hierarchical_memory.initialized)
        ama10_core_hier_memory_destroy(&d->hierarchical_memory);
    if (d->target_supercell_trace.initialized)
        ama10_core_predictive_trace_destroy(&d->target_supercell_trace);
    if (d->target_supercell_state.ctx)
        ama10_core_dynamic_cell_state_destroy(&d->target_supercell_state);
    if (d->target_supercells.initialized)
        ama10_core_dynamic_cells_destroy(&d->target_supercells);
    if (d->supercell_trace.initialized)
        ama10_core_predictive_trace_destroy(&d->supercell_trace);
    if (d->supercell_state.ctx)
        ama10_core_dynamic_cell_state_destroy(&d->supercell_state);
    if (d->supercells.initialized)
        ama10_core_dynamic_cells_destroy(&d->supercells);
    if (d->cell_adapter.initialized)
        ama10_core_event_adapter_destroy(&d->cell_adapter);
    if (d->token_adapter.initialized)
        ama10_core_event_adapter_destroy(&d->token_adapter);
    if (d->sequence.initialized) ama10_core_sequence_bptt_destroy(&d->sequence);
    if (d->decoder.initialized) ama10_core_dynamic_decoder_destroy(&d->decoder);
    if (d->trace.initialized) ama10_core_predictive_trace_destroy(&d->trace);
    if (d->cell_state.ctx) ama10_core_dynamic_cell_state_destroy(&d->cell_state);
    if (d->cells.initialized) ama10_core_dynamic_cells_destroy(&d->cells);
    if (d->dynamic_binding.initialized)
        ama10_core_dynamic_params_binding_destroy(&d->dynamic_binding);
    if (d->optimizer.initialized)
        ama10_core_joint_optimizer_destroy(&d->optimizer);
    if (d->ctx.initialized) {
        dts_device_free(&d->ctx, &d->token_embeddings, d->event_bytes);
        dts_device_free(&d->ctx, &d->byte_events, d->event_bytes);
        dts_device_free(&d->ctx, &d->event_zero_query,
                        d->event_query_bytes);
        dts_device_free(&d->ctx, &d->cell_zero_query,
                        d->cell_query_bytes);
        dts_device_free(&d->ctx, &d->cell_events, d->cell_bytes);
        dts_device_free(&d->ctx, &d->page_features, d->page_feature_bytes);
        dts_device_free(&d->ctx, &d->memory_fused_cells, d->cell_bytes);
        dts_device_free(&d->ctx, &d->page_router_inputs_device,
                        d->page_router_bytes);
        dts_device_free(&d->ctx, &d->target_latents, d->target_bytes);
        dts_device_free(&d->ctx, &d->target_window,
                        d->target_window_bytes);
        dts_device_free(&d->ctx, &d->d_jepa_context, d->target_bytes);
        dts_device_free(&d->ctx, &d->context_device, d->context_bytes);
        dts_device_free(&d->ctx, &d->event_cell_device,
            (size_t)d->event_capacity * sizeof(uint32_t));
        dts_device_free(&d->ctx, &d->range_start_device,
            (size_t)d->cell_capacity * sizeof(uint32_t));
        dts_device_free(&d->ctx, &d->range_count_device,
            (size_t)d->cell_capacity * sizeof(uint32_t));
        dts_device_free(&d->ctx, &d->previous_core_device,
            DTS_D * sizeof(float));
        dts_device_free(&d->ctx, &d->d_previous_core_device,
            DTS_D * sizeof(float));
        dts_device_free(&d->ctx, &d->d_byte_events, d->event_bytes);
        dts_device_free(&d->ctx, &d->d_token_embeddings, d->event_bytes);
        dts_device_free(&d->ctx, &d->d_memory_fused_features_device,
                        d->cell_bytes);
        dts_device_free(&d->ctx, &d->d_base_cell_features_device,
                        d->cell_bytes);
        dts_device_free(&d->ctx, &d->d_token_table, d->token_table_bytes);
        dts_device_free(&d->ctx, &d->token_adapter_d_query,
                        d->event_query_bytes);
        dts_device_free(&d->ctx, &d->cell_adapter_d_query,
                        d->cell_query_bytes);
        if (d->context_gather) ama10_ocl_release_kernel(d->context_gather);
        if (d->context_reduce) ama10_ocl_release_kernel(d->context_reduce);
        if (d->add) ama10_ocl_release_kernel(d->add);
        if (d->add_last) ama10_ocl_release_kernel(d->add_last);
        if (d->add_vector) ama10_ocl_release_kernel(d->add_vector);
        if (d->scale) ama10_ocl_release_kernel(d->scale);
        if (d->helper_program) ama10_ocl_release_program(d->helper_program);
        if (d->online.bf16_weights)
            ama10_core_device_weights_release(&d->ctx, &d->online);
        if (d->target.bf16_weights)
            ama10_core_device_weights_release(&d->ctx, &d->target);
        if (d->gemm.prog_gemm || d->gemm.prog_core || d->gemm.prog_opt_laahe)
            ama10_ocl_kernels_destroy(&d->gemm);
        ama10_ocl_destroy(&d->ctx);
    }
    free(d->dynamic_params);
    free(d->target_dynamic_params);
    free(d->dynamic_gradients);
    free(d->event_ids);
    free(d->new_ids);
    free(d->event_symbols);
    free(d->roles);
    free(d->modalities);
    free(d->record_ids);
    free(d->file_offsets);
    free(d->token_offsets);
    free(d->new_record_ids);
    free(d->new_file_offsets);
    free(d->new_token_offsets);
    free(d->new_masks);
    free(d->new_boundaries);
    free(d->new_byte_values);
    free(d->new_byte_present);
    free(d->event_positions);
    free(d->cell_positions);
    free(d->cell_record_ids);
    free(d->event_cell);
    free(d->range_start);
    free(d->range_count);
    free(d->page_symbols);
    free(d->page_roles);
    free(d->page_modalities);
    free(d->page_record_ids);
    free(d->output_page_record_ids);
    free(d->page_masks);
    free(d->page_record_boundary);
    free(d->page_byte_values);
    free(d->page_byte_present);
    free(d->page_boundaries);
    free(d->page_forced_before);
    free(d->rate_eligible);
    free(d->page_rate_eligible);
    free(d->page_probabilities);
    free(d->page_boundary_gradient);
    free(d->page_router_boundary_gradient);
    free(d->page_spans);
    free(d->target_page_spans);
    free(d->memory_page_spans);
    free(d->targets);
    free(d->history);
    free(d->target_mask);
    free(d->event_masks);
    free(d->byte_values);
    free(d->byte_present);
    free(d->record_boundary);
    free(d->boundaries);
    free(d->forced_before);
    free(d->probabilities);
    free(d->pool_boundary_gradient);
    free(d->router_boundary_gradient);
    free(d->spans);
    free(d->window_spans);
    free(d->window_record_ids);
    free(d->target_final_state);
    free(d->segment_stats);
    memset(d, 0, sizeof(*d));
}

static uint64_t dts_active_parameter_bytes(
    const ama10_core_joint_optimizer_t *optimizer) {
    uint64_t bytes = 0u;
    if (!optimizer) return 0u;
    for (size_t i = 0u; i < optimizer->tensor_count; ++i)
        if (optimizer->active[i / 64u] & (UINT64_C(1) << (i % 64u)))
            bytes += optimizer->descriptors[i].bytes;
    return bytes;
}

int ama10_core_dynamic_text_stream_train_once(
    const ama10_core_dynamic_text_stream_train_config_t *config,
    ama10_core_dynamic_text_stream_train_result_t *out_result) {
    dts_context_t *d = NULL;
    ama10_core_dynamic_text_stream_t trainer;
    ama10_core_dynamic_text_stream_ops_t ops;
    ama10_core_dynamic_text_stream_state_t *initial_state = NULL;
    ama10_core_dynamic_text_stream_state_t *final_state = NULL;
    ama10_core_train_stream_cursor_t final_cursor;
    ama10_core_stream_position_t initial_position, final_position;
    ama10_core_stream_bptt_report_t report;
    uint8_t *payload = NULL;
    uint64_t checkpoint_budget = UINT64_C(1073741824);
    uint64_t checkpoint_estimate = 0u;
    size_t state_floats;
    int stream_rc;
    int trainer_ready = 0;
    int rc = -1;
    memset(&trainer, 0, sizeof(trainer));
    memset(&ops, 0, sizeof(ops));
    memset(&initial_position, 0, sizeof(initial_position));
    memset(&final_position, 0, sizeof(final_position));
    memset(&final_cursor, 0, sizeof(final_cursor));
    memset(&report, 0, sizeof(report));
    if (out_result) memset(out_result, 0, sizeof(*out_result));
    if (!config || !out_result) return -1;
    fprintf(stderr,
        "[CORE DYNAMIC STREAM] train_once begin max_cells=%llu segment_cells=%u chunk=%u P%d:D%d\n",
        (unsigned long long)config->max_cells, config->segment_cells,
        config->bptt_chunk_cells, config->platform_idx, config->device_idx);
    d = (dts_context_t *)calloc(1u, sizeof(*d));
    initial_state = (ama10_core_dynamic_text_stream_state_t *)
        malloc(sizeof(*initial_state));
    final_state = (ama10_core_dynamic_text_stream_state_t *)
        malloc(sizeof(*final_state));
    if (!d || !initial_state || !final_state) { rc = -2; goto cleanup; }
    fprintf(stderr, "[CORE DYNAMIC STREAM] train stage: context init begin\n");
    rc = dts_context_init(d, config);
    fprintf(stderr, "[CORE DYNAMIC STREAM] train stage: context init end rc=%d\n",
            rc);
    if (rc != 0) { rc = -10 + rc; goto cleanup; }
    if (ama10_core_dynamic_text_stream_checkpoint_bytes(config->max_cells,
            config->segment_cells, &checkpoint_estimate) != 0 ||
        checkpoint_estimate > checkpoint_budget) {
        rc = -11;
        goto cleanup;
    }
    fprintf(stderr,
        "[CORE DYNAMIC STREAM] train stage: checkpoint estimate=%llu\n",
        (unsigned long long)checkpoint_estimate);
    ops.read_segment = dts_read_segment;
    ops.commit_segment_state = dts_commit_segment_state;
    ops.objective_gradient = dts_make_gradient;
    ops.backward_input = dts_backward_input;
    fprintf(stderr, "[CORE DYNAMIC STREAM] train stage: runner init begin\n");
    if (ama10_core_dynamic_text_stream_init(&trainer, &d->sequence,
            &d->optimizer, d->cell_capacity, config->max_cells,
            checkpoint_budget, &ops, d) != 0) {
        rc = -12;
        goto cleanup;
    }
    fprintf(stderr, "[CORE DYNAMIC STREAM] train stage: runner init done\n");
    trainer_ready = 1;
    ama10_core_dynamic_text_stream_state_reset(initial_state);
    initial_state->has_pending_token = 1u;
    initial_state->pending_token = AMA10_TOK_BOS;
    *final_state = *initial_state;
    initial_position.source_split = AMA10_CORE_STREAM_SOURCE_TRAIN;
    initial_position.router_state = (uint8_t *)initial_state;
    initial_position.callback_cursor = (uint8_t *)&d->initial_cursor;
    memcpy(initial_position.source_sha256, d->source_info.source_sha256,
           sizeof(initial_position.source_sha256));
    initial_position.sampler_epoch = d->initial_cursor.epoch;
    initial_position.sampler_position =
        d->initial_cursor.permutation_cursor;
    initial_position.rng_state[0] = d->initial_cursor.rng_state;
    final_position.router_state = (uint8_t *)final_state;
    final_position.callback_cursor = (uint8_t *)&final_cursor;
    state_floats = ama10_core_sequence_bptt_state_float_count();
    if (!state_floats) {
        rc = -13;
        goto cleanup;
    }
    fprintf(stderr, "[CORE DYNAMIC STREAM] train stage: stream forward/reverse begin\n");
    stream_rc = ama10_core_dynamic_text_stream_run(&trainer,
        &initial_position, initial_state, &d->initial_cursor,
        NULL, 0u, &final_position, final_state, &final_cursor,
        NULL, &report);
    fprintf(stderr,
        "[CORE DYNAMIC STREAM] train stage: stream forward/reverse end rc=%d segments=%llu cells=%llu\n",
        stream_rc, (unsigned long long)report.segments,
        (unsigned long long)report.cells);
    if (stream_rc != 0) {
        fprintf(stderr,
            "[CORE DYNAMIC STREAM] BPTT run failed run_rc=%d report_segments=%llu report_cells=%llu first_pass_segments=%llu first_pass_cells=%llu checkpoint_estimate=%llu report_checkpoint_bytes=%llu events=%llu targets=%llu global_pairs=%llu local_pairs=%llu jepa_loss=%.9g metrics_finalized=%d\n",
            stream_rc, (unsigned long long)report.segments,
            (unsigned long long)report.cells,
            (unsigned long long)d->first_pass_segments,
            (unsigned long long)d->first_pass_cells,
            (unsigned long long)checkpoint_estimate,
            (unsigned long long)report.host_checkpoint_bytes,
            (unsigned long long)d->total_events,
            (unsigned long long)d->total_active_targets,
            (unsigned long long)d->global_pair_count,
            (unsigned long long)d->local_pair_count, d->jepa_loss,
            d->metrics_finalized);
        rc = stream_rc;
        goto cleanup;
    }
    if (report.segments < 2u || !report.cells || !d->metrics_finalized ||
        !d->total_events || !d->total_active_targets ||
        !d->global_pair_count || d->local_pair_count != d->global_pair_count ||
        d->local_page_pair_count != d->global_page_pair_count ||
        d->optimizer.step != d->optimizer_step_before ||
        d->optimizer.target_update_pending) {
        rc = -14;
        goto cleanup;
    }
    fprintf(stderr, "[CORE DYNAMIC STREAM] train stage: optimizer apply begin\n");
    if (ama10_core_joint_optimizer_apply(&d->optimizer,
            config->learning_rate, config->weight_decay) != 0 ||
        ama10_core_joint_optimizer_update_target_ema(&d->optimizer,
            config->target_ema_beta) != 0 ||
        d->online.payload_bytes > SIZE_MAX) {
        rc = -15;
        goto cleanup;
    }
    fprintf(stderr, "[CORE DYNAMIC STREAM] train stage: optimizer apply done\n");
    payload = (uint8_t *)malloc((size_t)d->online.payload_bytes);
    if (!payload || ama10_ocl_d2h(&d->ctx, payload, d->online.bf16_weights,
            0u, (size_t)d->online.payload_bytes) != 0 ||
        ama10_ocl_finish(&d->ctx) != 0 ||
        ama10_core_candidate_write_atomic(config->candidate_out,
            &d->manifest, d->online.seed, payload,
            (size_t)d->online.payload_bytes) != 0) {
        rc = -16;
        goto cleanup;
    }
    fprintf(stderr,
        "[CORE DYNAMIC STREAM] train stage: candidate write done path=%s\n",
        config->candidate_out);
    out_result->bptt = report;
    out_result->text_loss = d->text_loss;
    out_result->rate_distortion_loss = d->rate_loss;
    out_result->jepa_loss = d->jepa_loss;
    out_result->jepa_page_loss = d->jepa_page_loss;
    out_result->learned_boundary_rate = (double)d->total_learned_boundaries /
        (double)d->total_rate_eligible_positions;
    out_result->forced_before_rate = (double)d->total_forced_boundaries /
                                      (double)d->total_events;
    out_result->mean_boundary_probability = d->total_probability_sum /
        (double)d->total_rate_eligible_positions;
    dts_quantile_from_histogram(d->probability_histogram,
                                d->total_rate_eligible_positions,
                                0.10, &out_result->probability_q10);
    dts_quantile_from_histogram(d->probability_histogram,
                                d->total_rate_eligible_positions,
                                0.50, &out_result->probability_q50);
    dts_quantile_from_histogram(d->probability_histogram,
                                d->total_rate_eligible_positions,
                                0.90, &out_result->probability_q90);
    out_result->target_mean_span_events = config->target_mean_span_events;
    out_result->target_learned_boundary_rate =
        1.0 / (double)config->target_mean_span_events;
    out_result->actual_mean_span_events = d->first_pass_cells ?
        (double)d->total_events / (double)d->first_pass_cells : 0.0;
    out_result->target_mean_supercell_span_cells = d->target_page_span;
    out_result->target_supercell_boundary_rate = 1.0 / d->target_page_span;
    out_result->supercell_rate_distortion_loss = d->page_rate_loss;
    out_result->supercell_learned_boundary_rate =
        d->total_page_rate_eligible_positions ?
        (double)d->total_page_learned_boundaries /
            (double)d->total_page_rate_eligible_positions : 0.0;
    out_result->supercell_mean_boundary_probability =
        d->total_page_rate_eligible_positions ?
        d->total_page_probability_sum /
            (double)d->total_page_rate_eligible_positions : 0.0;
    out_result->supercell_mean_span_cells = d->total_page_count ?
        (double)d->total_page_cells / (double)d->total_page_count : 0.0;
    out_result->supercell_pages = d->total_page_count;
    out_result->supercell_cells = d->total_page_cells;
    out_result->learned_boundaries = d->total_learned_boundaries;
    out_result->rate_eligible_positions = d->total_rate_eligible_positions;
    out_result->forced_before_boundaries = d->total_forced_boundaries;
    out_result->supercell_learned_boundaries =
        d->total_page_learned_boundaries;
    out_result->supercell_rate_eligible_positions =
        d->total_page_rate_eligible_positions;
    out_result->supercell_forced_before_boundaries =
        d->total_page_forced_boundaries;
    out_result->assistant_targets = d->total_active_targets;
    out_result->jepa_global_pairs = d->global_pair_count;
    out_result->jepa_local_pairs = d->local_pair_count;
    out_result->jepa_page_global_pairs = d->global_page_pair_count;
    out_result->jepa_page_local_pairs = d->local_page_pair_count;
    memcpy(out_result->jepa_page_horizon_pair_counts,
           d->page_horizon_pair_counts,
           sizeof(out_result->jepa_page_horizon_pair_counts));
    out_result->jepa_page_enabled = 1u;
    memcpy(out_result->jepa_horizon_pair_counts, d->horizon_pair_counts,
           sizeof(out_result->jepa_horizon_pair_counts));
    out_result->optimizer_step = d->optimizer.step;
    out_result->active_bytes = dts_active_parameter_bytes(&d->optimizer);
    rc = 0;
cleanup:
    if (trainer_ready) ama10_core_dynamic_text_stream_destroy(&trainer);
    if (d) dts_context_destroy(d);
    free(initial_state);
    free(final_state);
    free(payload);
    return rc;
}
