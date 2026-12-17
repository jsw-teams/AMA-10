#include "ama10_core_dynamic_params.h"

#include <limits.h>
#include <math.h>
#include <string.h>

_Static_assert(AMA10_CORE_ROUTER_HIDDEN ==
                   AMA10_CORE_DYNAMIC_ROUTER_HIDDEN,
               "schema-6 router hidden size must match dynamic cell ABI");
_Static_assert(AMA10_CORE_ROUTER_INPUT_WIDTH ==
                   AMA10_CORE_DYNAMIC_ROUTER_INPUT_WIDTH,
               "schema-6 router input size must match dynamic cell ABI");
_Static_assert(AMA10_CORE_TEXT_DECODER_HIDDEN ==
                   AMA10_CORE_DD_HIDDEN_WIDTH,
               "schema-6 byte decoder hidden size must match decoder ABI");
_Static_assert(AMA10_CORE_TEXT_DECODER_HISTORY == AMA10_CORE_DD_HISTORY,
               "schema-6 byte history must match decoder ABI");
_Static_assert(AMA10_CORE_VOCAB == AMA10_CORE_DD_VOCAB,
               "schema-6 byte/control alphabet must match decoder ABI");
_Static_assert(AMA10_CORE_WIDTH == AMA10_CORE_PREDICTIVE_TRACE_WIDTH,
               "schema-6 trace width must match predictive trace ABI");
_Static_assert(offsetof(ama10_core_predictive_trace_params_t, slow_logit) ==
                   sizeof(((ama10_core_predictive_trace_params_t *)0)->fast_logit),
               "schema-6 predictive decay tensor requires contiguous logits");
_Static_assert(offsetof(ama10_core_predictive_trace_gradient_t, slow_logit) ==
                   sizeof(((ama10_core_predictive_trace_gradient_t *)0)->fast_logit),
               "schema-6 predictive decay gradient requires contiguous logits");
_Static_assert(offsetof(ama10_core_dynamic_router_params_t, cell_novelty_gain) ==
                   offsetof(ama10_core_dynamic_router_params_t, cell_prediction_gain) +
                   sizeof(((ama10_core_dynamic_router_params_t *)0)->cell_prediction_gain),
               "schema-7 residual gain tensor requires contiguous channels");

static const char dp_source[] =
"__kernel void dp_add_scaled(__global float *dst,ulong off,"
"__global const float *src,ulong n,float scale){"
"ulong i=(ulong)get_global_id(0);if(i<n)dst[off+i]+=scale*src[i];}\n";

static const ama10_core_tensor_desc_t *dp_find_tensor(
    const ama10_core_joint_optimizer_t *optimizer, uint32_t id,
    size_t *out_index) {
    const ama10_core_tensor_desc_t *found = NULL;
    size_t found_index = 0u;
    if (!optimizer || !out_index) return NULL;
    for (size_t i = 0u; i < optimizer->tensor_count; ++i) {
        const ama10_core_tensor_desc_t *d = &optimizer->descriptors[i];
        if (d->tensor_id == id &&
            d->layer == AMA10_CORE_JOINT_GLOBAL_LAYER) {
            if (found) return NULL;
            found = d;
            found_index = i;
        }
    }
    if (found) *out_index = found_index;
    return found;
}

static int dp_load_tensor(const ama10_core_joint_optimizer_t *optimizer,
                          ama10_cl_mem_t source, uint32_t id,
                          size_t expected_elements, float *out) {
    const ama10_core_tensor_desc_t *d;
    size_t index, byte_offset, bytes;
    uint64_t float_offset;
    if (!optimizer || !optimizer->initialized || !optimizer->ctx || !source ||
        !out || !(d = dp_find_tensor(optimizer, id, &index)) ||
        d->elements != expected_elements || expected_elements > SIZE_MAX /
            sizeof(float) ||
        optimizer->element_offsets[index] > UINT64_MAX / sizeof(float))
        return -1;
    float_offset = optimizer->element_offsets[index];
    if (float_offset > SIZE_MAX / sizeof(float)) return -2;
    byte_offset = (size_t)float_offset * sizeof(float);
    bytes = expected_elements * sizeof(float);
    if (ama10_ocl_d2h(optimizer->ctx, out, source, byte_offset, bytes) != 0)
        return -3;
    return 0;
}

static int dp_load(const ama10_core_joint_optimizer_t *optimizer,
                   ama10_cl_mem_t source,
                   ama10_core_dynamic_params_t *out) {
    if (!optimizer || !optimizer->initialized || !out || !source ||
        optimizer->tensor_count != AMA10_CORE_TENSOR_COUNT ||
        !optimizer->weights ||
        ama10_core_manifest_validate(&optimizer->weights->manifest) != 0)
        return -1;
    memset(out, 0, sizeof(*out));
    if (dp_load_tensor(optimizer, source, AMA10_CORE_T_DYNAMIC_ROUTER_INPUT,
            sizeof(out->router.input_weights) / sizeof(float),
            &out->router.input_weights[0][0]) != 0 ||
        dp_load_tensor(optimizer, source,
            AMA10_CORE_T_DYNAMIC_ROUTER_HIDDEN_BIAS,
            sizeof(out->router.hidden_bias) / sizeof(float),
            out->router.hidden_bias) != 0 ||
        dp_load_tensor(optimizer, source,
            AMA10_CORE_T_DYNAMIC_ROUTER_MODALITY,
            sizeof(out->router.modality_weights) / sizeof(float),
            &out->router.modality_weights[0][0]) != 0 ||
        dp_load_tensor(optimizer, source,
            AMA10_CORE_T_DYNAMIC_ROUTER_MODALITY_BIAS,
            sizeof(out->router.modality_bias) / sizeof(float),
            out->router.modality_bias) != 0 ||
        dp_load_tensor(optimizer, source, AMA10_CORE_T_PREDICTIVE_DECAY,
            (sizeof(out->traces.fast_logit) +
             sizeof(out->traces.slow_logit)) / sizeof(float),
            out->traces.fast_logit) != 0 ||
        dp_load_tensor(optimizer, source,
            AMA10_CORE_T_TEXT_DECODER_CONTEXT,
            sizeof(out->decoder.context_weights) / sizeof(float),
            out->decoder.context_weights) != 0 ||
        dp_load_tensor(optimizer, source,
            AMA10_CORE_T_TEXT_DECODER_HISTORY,
            sizeof(out->decoder.history_embedding) / sizeof(float),
            out->decoder.history_embedding) != 0 ||
        dp_load_tensor(optimizer, source,
            AMA10_CORE_T_TEXT_DECODER_HISTORY_GAIN,
            sizeof(out->decoder.history_gain) / sizeof(float),
            out->decoder.history_gain) != 0 ||
        dp_load_tensor(optimizer, source, AMA10_CORE_T_TEXT_DECODER_BIAS,
            sizeof(out->decoder.hidden_bias) / sizeof(float),
            out->decoder.hidden_bias) != 0 ||
        dp_load_tensor(optimizer, source,
            AMA10_CORE_T_TEXT_DECODER_OUTPUT,
            sizeof(out->decoder.output_weights) / sizeof(float),
            out->decoder.output_weights) != 0 ||
        dp_load_tensor(optimizer, source,
            AMA10_CORE_T_TEXT_DECODER_OUTPUT_BIAS,
            sizeof(out->decoder.output_bias) / sizeof(float),
            out->decoder.output_bias) != 0 ||
        dp_load_tensor(optimizer, source, AMA10_CORE_T_DYNAMIC_CELL_SCAN_DECAY,
            AMA10_CORE_WIDTH, out->router.cell_scan_decay_logit) != 0 ||
        dp_load_tensor(optimizer, source, AMA10_CORE_T_DYNAMIC_CELL_SCAN_RESIDUAL,
            2u * AMA10_CORE_WIDTH, out->router.cell_prediction_gain) != 0 ||
        dp_load_tensor(optimizer, source, AMA10_CORE_T_DYNAMIC_MEMORY_QUERY,
            AMA10_CORE_HIER_MEMORY_WIDTH * AMA10_CORE_WIDTH,
            &out->memory.query[0][0]) != 0 ||
        dp_load_tensor(optimizer, source, AMA10_CORE_T_DYNAMIC_MEMORY_KEY,
            AMA10_CORE_HIER_MEMORY_WIDTH * AMA10_CORE_WIDTH,
            &out->memory.key[0][0]) != 0 ||
        dp_load_tensor(optimizer, source, AMA10_CORE_T_DYNAMIC_MEMORY_VALUE,
            AMA10_CORE_HIER_MEMORY_WIDTH * AMA10_CORE_WIDTH,
            &out->memory.value[0][0]) != 0 ||
        dp_load_tensor(optimizer, source, AMA10_CORE_T_DYNAMIC_MEMORY_OUTPUT,
            AMA10_CORE_WIDTH * AMA10_CORE_HIER_MEMORY_WIDTH,
            &out->memory.output[0][0]) != 0 ||
        dp_load_tensor(optimizer, source, AMA10_CORE_T_DYNAMIC_MEMORY_MERGE_DECAY,
            AMA10_CORE_WIDTH, out->memory.merge_decay_logit) != 0) return -2;
    out->router.threshold = 0.5f;
    return 0;
}

int ama10_core_dynamic_params_load_online(
    const ama10_core_joint_optimizer_t *optimizer,
    ama10_core_dynamic_params_t *out_params) {
    return optimizer ? dp_load(optimizer, optimizer->master, out_params) : -1;
}

int ama10_core_dynamic_params_load_target(
    const ama10_core_joint_optimizer_t *optimizer,
    ama10_core_dynamic_params_t *out_params) {
    return optimizer ? dp_load(optimizer, optimizer->target_master, out_params) : -1;
}

static int dp_local_size(const ama10_ocl_ctx_t *ctx, size_t *out_local) {
    size_t local;
    if (!ctx || !out_local || !ctx->info.max_wg_size) return -1;
    local = ctx->info.max_wg_size < 256u ? ctx->info.max_wg_size : 256u;
    while (local && (local & (local - 1u)) != 0u) local &= local - 1u;
    if (!local) return -1;
    *out_local = local;
    return 0;
}

int ama10_core_dynamic_params_binding_init(
    ama10_core_dynamic_params_binding_t *binding, ama10_ocl_ctx_t *ctx) {
    const size_t largest_elements =
        (size_t)AMA10_CORE_WIDTH * AMA10_CORE_TEXT_DECODER_HIDDEN;
    if (!binding || !ctx || !ctx->initialized) return -1;
    memset(binding, 0, sizeof(*binding));
    binding->ctx = ctx;
    binding->staging_bytes = largest_elements * sizeof(float);
    if (binding->staging_bytes > ctx->info.max_mem_alloc_bytes ||
        ama10_ocl_build_program(ctx, dp_source, NULL, &binding->program) != 0 ||
        ama10_ocl_create_kernel(binding->program, "dp_add_scaled",
                                &binding->add_scaled) != 0 ||
        !(binding->staging = ama10_ocl_alloc(ctx, binding->staging_bytes))) {
        ama10_core_dynamic_params_binding_destroy(binding);
        return -2;
    }
    binding->initialized = 1;
    return 0;
}

void ama10_core_dynamic_params_binding_destroy(
    ama10_core_dynamic_params_binding_t *binding) {
    if (!binding) return;
    if (binding->ctx && binding->ctx->initialized) {
        if (binding->staging)
            ama10_ocl_free(binding->ctx, &binding->staging,
                           binding->staging_bytes);
        if (binding->add_scaled)
            ama10_ocl_release_kernel(binding->add_scaled);
        if (binding->program) ama10_ocl_release_program(binding->program);
    }
    memset(binding, 0, sizeof(*binding));
}

static int dp_add_one(ama10_core_dynamic_params_binding_t *binding,
                      ama10_core_joint_optimizer_t *optimizer,
                      uint32_t tensor_id, const float *values,
                      size_t elements, float scale) {
    ama10_core_joint_gradient_view_t view;
    size_t local, global;
    uint64_t offset;
    uint64_t n;
    if (!binding || !binding->initialized || !optimizer || !values ||
        !elements || elements > UINT32_MAX || !isfinite(scale) ||
        elements > SIZE_MAX / sizeof(float) ||
        elements * sizeof(float) > binding->staging_bytes ||
        ama10_core_joint_optimizer_gradient_view(optimizer, tensor_id,
            AMA10_CORE_JOINT_GLOBAL_LAYER, &view) != 0 ||
        view.elements != elements ||
        ama10_ocl_h2d(binding->ctx, binding->staging, 0u, values,
            elements * sizeof(float)) != 0 ||
        dp_local_size(binding->ctx, &local) != 0) return -1;
    offset = view.element_offset;
    n = (uint64_t)elements;
    global = ((elements + local - 1u) / local) * local;
    if (!view.buffer || offset > UINT64_MAX / sizeof(float) ||
        ama10_ocl_set_arg(binding->add_scaled, 0u, sizeof(view.buffer),
                          &view.buffer) != 0 ||
        ama10_ocl_set_arg(binding->add_scaled, 1u, sizeof(offset),
                          &offset) != 0 ||
        ama10_ocl_set_arg(binding->add_scaled, 2u,
                          sizeof(binding->staging), &binding->staging) != 0 ||
        ama10_ocl_set_arg(binding->add_scaled, 3u, sizeof(n), &n) != 0 ||
        ama10_ocl_set_arg(binding->add_scaled, 4u, sizeof(scale), &scale) != 0 ||
        ama10_ocl_launch_1d(binding->ctx, binding->add_scaled, global, local) != 0)
        return -2;
    return 0;
}

int ama10_core_dynamic_params_accumulate(
    ama10_core_dynamic_params_binding_t *binding,
    ama10_core_joint_optimizer_t *optimizer,
    const ama10_core_dynamic_gradients_t *g,
    float scale) {
#define DP_ADD(id, field) \
    do { if (dp_add_one(binding, optimizer, (id), (const float *)(field), \
        sizeof(field) / sizeof(float), scale) != 0) return -2; } while (0)
#define DP_ADD_COUNT(id, field, count) \
    do { if (dp_add_one(binding, optimizer, (id), (const float *)(field), \
        (count), scale) != 0) return -2; } while (0)
#define DP_MARK(id) \
    do { if (ama10_core_joint_optimizer_store_tensor(optimizer, (id), \
        AMA10_CORE_JOINT_GLOBAL_LAYER) != 0) return -3; } while (0)
    if (!binding || !binding->initialized || !optimizer ||
        !optimizer->initialized || !g || !isfinite(scale)) return -1;
    DP_ADD(AMA10_CORE_T_DYNAMIC_ROUTER_INPUT,
           g->router.input_weights);
    DP_ADD(AMA10_CORE_T_DYNAMIC_ROUTER_HIDDEN_BIAS,
           g->router.hidden_bias);
    DP_ADD(AMA10_CORE_T_DYNAMIC_ROUTER_MODALITY,
           g->router.modality_weights);
    DP_ADD(AMA10_CORE_T_DYNAMIC_ROUTER_MODALITY_BIAS,
           g->router.modality_bias);
    DP_ADD_COUNT(AMA10_CORE_T_PREDICTIVE_DECAY,
                 g->traces.fast_logit, 2u * AMA10_CORE_WIDTH);
    DP_ADD(AMA10_CORE_T_TEXT_DECODER_CONTEXT, g->decoder.context_weights);
    DP_ADD(AMA10_CORE_T_TEXT_DECODER_HISTORY,
           g->decoder.history_embedding);
    DP_ADD(AMA10_CORE_T_TEXT_DECODER_HISTORY_GAIN,
           g->decoder.history_gain);
    DP_ADD(AMA10_CORE_T_TEXT_DECODER_BIAS, g->decoder.hidden_bias);
    DP_ADD(AMA10_CORE_T_TEXT_DECODER_OUTPUT, g->decoder.output_weights);
    DP_ADD(AMA10_CORE_T_TEXT_DECODER_OUTPUT_BIAS, g->decoder.output_bias);
    DP_ADD(AMA10_CORE_T_DYNAMIC_CELL_SCAN_DECAY,
           g->router.cell_scan_decay_logit);
    DP_ADD_COUNT(AMA10_CORE_T_DYNAMIC_CELL_SCAN_RESIDUAL,
                 g->router.cell_prediction_gain, 2u * AMA10_CORE_WIDTH);
    DP_ADD_COUNT(AMA10_CORE_T_DYNAMIC_MEMORY_QUERY, g->memory.query,
                 AMA10_CORE_HIER_MEMORY_WIDTH * AMA10_CORE_WIDTH);
    DP_ADD_COUNT(AMA10_CORE_T_DYNAMIC_MEMORY_KEY, g->memory.key,
                 AMA10_CORE_HIER_MEMORY_WIDTH * AMA10_CORE_WIDTH);
    DP_ADD_COUNT(AMA10_CORE_T_DYNAMIC_MEMORY_VALUE, g->memory.value,
                 AMA10_CORE_HIER_MEMORY_WIDTH * AMA10_CORE_WIDTH);
    DP_ADD_COUNT(AMA10_CORE_T_DYNAMIC_MEMORY_OUTPUT, g->memory.output,
                 AMA10_CORE_WIDTH * AMA10_CORE_HIER_MEMORY_WIDTH);
    DP_ADD(AMA10_CORE_T_DYNAMIC_MEMORY_MERGE_DECAY,
           g->memory.merge_decay_logit);
    DP_MARK(AMA10_CORE_T_DYNAMIC_ROUTER_INPUT);
    DP_MARK(AMA10_CORE_T_DYNAMIC_ROUTER_HIDDEN_BIAS);
    DP_MARK(AMA10_CORE_T_DYNAMIC_ROUTER_MODALITY);
    DP_MARK(AMA10_CORE_T_DYNAMIC_ROUTER_MODALITY_BIAS);
    DP_MARK(AMA10_CORE_T_PREDICTIVE_DECAY);
    DP_MARK(AMA10_CORE_T_TEXT_DECODER_CONTEXT);
    DP_MARK(AMA10_CORE_T_TEXT_DECODER_HISTORY);
    DP_MARK(AMA10_CORE_T_TEXT_DECODER_HISTORY_GAIN);
    DP_MARK(AMA10_CORE_T_TEXT_DECODER_BIAS);
    DP_MARK(AMA10_CORE_T_TEXT_DECODER_OUTPUT);
    DP_MARK(AMA10_CORE_T_TEXT_DECODER_OUTPUT_BIAS);
    DP_MARK(AMA10_CORE_T_DYNAMIC_CELL_SCAN_DECAY);
    DP_MARK(AMA10_CORE_T_DYNAMIC_CELL_SCAN_RESIDUAL);
    DP_MARK(AMA10_CORE_T_DYNAMIC_MEMORY_QUERY);
    DP_MARK(AMA10_CORE_T_DYNAMIC_MEMORY_KEY);
    DP_MARK(AMA10_CORE_T_DYNAMIC_MEMORY_VALUE);
    DP_MARK(AMA10_CORE_T_DYNAMIC_MEMORY_OUTPUT);
    DP_MARK(AMA10_CORE_T_DYNAMIC_MEMORY_MERGE_DECAY);
#undef DP_ADD
#undef DP_ADD_COUNT
#undef DP_MARK
    return 0;
}
