#include "ama10_core_event_adapter.h"

#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const char core_event_adapter_source[] =
"__kernel void core_ea_generate_position_basis("
"__global const ulong *position_ids,__global float *basis,uint positions,uint long_mode){"
"uint p=(uint)get_global_id(0),feature=(uint)get_global_id(1);"
"if(p>=positions||feature>=32u)return;uint band=feature>>1;"
"uint ex=band+1u;if(long_mode){switch(band){"
"case 0u:ex=1u;break;case 1u:ex=2u;break;case 2u:ex=3u;break;"
"case 3u:ex=4u;break;case 4u:ex=5u;break;case 5u:ex=6u;break;"
"case 6u:ex=7u;break;case 7u:ex=8u;break;case 8u:ex=9u;break;"
"case 9u:ex=10u;break;case 10u:ex=12u;break;case 11u:ex=14u;break;"
"case 12u:ex=16u;break;case 13u:ex=18u;break;case 14u:ex=21u;break;"
"default:ex=24u;break;}}ulong period=((ulong)1)<<ex;"
"ulong phase=position_ids[p]&(period-1UL);"
"float angle=convert_float(phase)*(6.2831853071795864769f/convert_float(period));"
"basis[(ulong)p*32UL+feature]=(feature&1u)?cos(angle):sin(angle);}\n"
"inline float core_ea_bf16(ushort x){return as_float(((uint)x)<<16);}\n"
"__kernel void core_ea_add_components(__global const float *base,"
"__global const float *qproj,__global const ushort *weights,"
"__global float *output,ulong modality_off,uint modality,uint positions){"
"ulong i=get_global_id(0),count=(ulong)positions*1024UL;"
"if(i>=count)return;uint row=(uint)(i/1024UL),col=(uint)(i%1024UL);"
"float m=core_ea_bf16(weights[modality_off+(ulong)modality*1024UL+col]);"
"output[i]=base[i]+qproj[i]+m;}\n"
"__kernel void core_ea_reduce_modality(__global const float *d_output,"
"__global float *gradient,ulong grad_off,uint positions){"
"uint col=(uint)get_global_id(0);if(col>=1024u)return;float sum=0.0f;"
"for(uint p=0u;p<positions;p++)sum+=d_output[(ulong)p*1024UL+col];"
"gradient[grad_off+col]+=sum;}\n"
"__kernel void core_ea_add_token_gradient(__global const float *source,"
"__global float *gradient,ulong grad_off,ulong elements){"
"ulong i=get_global_id(0);if(i<elements)gradient[grad_off+i]+=source[i];}\n";

static int ea_mul_size(size_t a, size_t b, size_t *out) {
    if (!out || (b != 0u && a > SIZE_MAX / b)) return -1;
    *out = a * b;
    return 0;
}

static int ea_local_size(ama10_ocl_ctx_t *ctx, size_t *out_local) {
    size_t local;
    if (!ctx || !out_local || !ctx->info.max_wg_size) return -1;
    local = ctx->info.max_wg_size < 128u ? ctx->info.max_wg_size : 128u;
    while (local && (local & (local - 1u))) local &= local - 1u;
    if (!local) return -1;
    *out_local = local;
    return 0;
}

static int ea_buffer_has(ama10_ocl_ctx_t *ctx, ama10_cl_mem_t mem,
                         size_t needed) {
    size_t actual = 0u;
    int status = 0;
    return mem && ama10_ocl_mem_size(ctx, mem, &actual, &status) == 0 &&
           status == 0 && actual >= needed;
}

static int ea_validate_host_position_ids(const uint32_t *ids,
                                        uint32_t positions) {
    if (!ids || !positions || positions > AMA10_CORE_MAX_POSITIONS) return -1;
    for (uint32_t i = 0u; i < positions; ++i) {
        if (ids[i] >= AMA10_CORE_MAX_POSITIONS ||
            (i != 0u && ids[i] < ids[i - 1u])) return -1;
    }
    return 0;
}

static int ea_validate_host_position_ids_u64(const uint64_t *ids,
                                            uint32_t positions) {
    if (!ids || !positions) return -1;
    for (uint32_t i = 0u; i < positions; ++i) {
        if (ids[i] > AMA10_CORE_MAX_LONG_POSITION ||
            (i != 0u && ids[i] < ids[i - 1u])) return -1;
    }
    return 0;
}

static uint32_t ea_position_exponent(uint32_t band, int long_mode) {
    static const uint8_t long_exponents[16] = {
        1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u,
        9u, 10u, 12u, 14u, 16u, 18u, 21u, 24u
    };
    return long_mode ? long_exponents[band] : band + 1u;
}

static void ea_position_basis_cpu(uint64_t position, int long_mode,
                                  float out[32]) {
    const double two_pi = 6.283185307179586476925286766559;
    for (uint32_t band = 0u; band < 16u; ++band) {
        uint32_t exponent = ea_position_exponent(band, long_mode);
        uint64_t period = UINT64_C(1) << exponent;
        uint64_t phase = position & (period - 1u);
        double angle = two_pi * (double)phase / (double)period;
        out[band * 2u] = (float)sin(angle);
        out[band * 2u + 1u] = (float)cos(angle);
    }
}

static uint32_t ea_input_width(ama10_core_event_kind_t kind) {
    switch (kind) {
        case AMA10_CORE_EVENT_TOKEN: return AMA10_CORE_WIDTH;
        case AMA10_CORE_EVENT_IMAGE: return 192u;
        case AMA10_CORE_EVENT_AUDIO: return 80u;
        case AMA10_CORE_EVENT_PHYSICAL: return AMA10_CORE_PHYSICAL_INPUTS;
        default: return 0u;
    }
}

static uint32_t ea_stem_tensor(ama10_core_event_kind_t kind) {
    switch (kind) {
        case AMA10_CORE_EVENT_IMAGE: return AMA10_CORE_T_IMAGE_STEM;
        case AMA10_CORE_EVENT_AUDIO: return AMA10_CORE_T_AUDIO_STEM;
        case AMA10_CORE_EVENT_PHYSICAL: return AMA10_CORE_T_PHYSICAL_STEM;
        default: return 0u;
    }
}

static int ea_find_tensor(const ama10_core_device_weights_t *weights,
                          uint32_t tensor_id,
                          const ama10_core_tensor_desc_t **out_desc,
                          size_t *out_payload_element_offset) {
    if (!weights || !out_desc || !out_payload_element_offset ||
        !weights->bf16_weights || weights->payload_bytes > SIZE_MAX ||
        weights->payload_bytes != weights->manifest.payload_bytes ||
        ama10_core_manifest_validate(&weights->manifest) != 0) return -1;
    for (uint32_t i = 0u; i < weights->manifest.tensor_count; ++i) {
        const ama10_core_tensor_desc_t *d = &weights->manifest.tensors[i];
        uint64_t rel;
        if (d->tensor_id != tensor_id || d->layer != UINT16_MAX) continue;
        if (d->dtype != AMA10_CORE_DTYPE_BF16 || d->rank != 2u ||
            d->elements > UINT64_MAX / 2u || d->bytes != d->elements * 2u ||
            d->offset < weights->manifest.metadata_bytes ||
            (d->offset & 1u) != 0u) return -2;
        rel = d->offset - weights->manifest.metadata_bytes;
        if ((rel & 1u) != 0u || rel > weights->payload_bytes ||
            d->bytes > weights->payload_bytes - rel || rel / 2u > SIZE_MAX)
            return -2;
        *out_desc = d;
        *out_payload_element_offset = (size_t)(rel / 2u);
        return 0;
    }
    return -3;
}

static int ea_get_view(ama10_core_joint_optimizer_t *optimizer,
                       uint32_t tensor_id,
                       ama10_core_joint_gradient_view_t *view) {
    int rc;
    if (!optimizer || !view) return -1;
    rc = ama10_core_joint_optimizer_gradient_view(
        optimizer, tensor_id, AMA10_CORE_JOINT_GLOBAL_LAYER, view);
    if (rc != 0 || !view->buffer || view->rank != 2u ||
        view->dims[1] != AMA10_CORE_WIDTH ||
        view->elements != (uint64_t)view->dims[0] * view->dims[1] ||
        view->element_offset > SIZE_MAX) return -2;
    return 0;
}

static int ea_set_mem(ama10_cl_kernel_t kernel, uint32_t index,
                      ama10_cl_mem_t mem) {
    return ama10_ocl_set_arg(kernel, index, sizeof(mem), &mem);
}

static int ea_generate_position_basis(ama10_ocl_ctx_t *ctx,
                                     ama10_cl_kernel_t kernel,
                                     ama10_cl_mem_t position_ids,
                                     ama10_cl_mem_t position_features,
                                     uint32_t positions, int long_mode) {
    size_t local, feature_local;
    if (!ctx || !kernel || !position_ids || !position_features ||
        !positions || positions > AMA10_CORE_MAX_POSITIONS ||
        ea_local_size(ctx, &local) != 0) return -1;
    feature_local = local < AMA10_CORE_POSITION_BASIS_WIDTH ?
                    local : AMA10_CORE_POSITION_BASIS_WIDTH;
    if (ea_set_mem(kernel, 0u, position_ids) != 0 ||
        ea_set_mem(kernel, 1u, position_features) != 0 ||
        ama10_ocl_set_arg(kernel, 2u, sizeof(positions), &positions) != 0 ||
        ama10_ocl_set_arg(kernel, 3u, sizeof(long_mode), &long_mode) != 0 ||
        ama10_ocl_launch_2d(ctx, kernel, positions,
            AMA10_CORE_POSITION_BASIS_WIDTH, 1u, feature_local) != 0)
        return -2;
    return 0;
}

int ama10_core_event_adapter_init(ama10_core_event_adapter_t *a,
                                  ama10_ocl_ctx_t *ctx,
                                  ama10_ocl_kernels_t *gemm,
                                  uint32_t max_positions) {
    size_t vectors, elems, position_ids_bytes, position_feature_values;
    size_t position_features_bytes;
    if (!a || !ctx || !ctx->initialized || !gemm || !max_positions ||
        max_positions > AMA10_CORE_MAX_POSITIONS ||
        max_positions > (uint32_t)INT_MAX ||
        ea_mul_size((size_t)max_positions, AMA10_CORE_WIDTH, &elems) != 0 ||
        ea_mul_size(elems, sizeof(float), &vectors) != 0 ||
        ea_mul_size((size_t)max_positions, sizeof(uint64_t),
                    &position_ids_bytes) != 0 ||
        ea_mul_size((size_t)max_positions,
                    AMA10_CORE_POSITION_BASIS_WIDTH,
                    &position_feature_values) != 0 ||
        ea_mul_size(position_feature_values, sizeof(float),
                    &position_features_bytes) != 0)
        return -1;
    memset(a, 0, sizeof(*a));
    a->ctx = ctx;
    a->gemm = gemm;
    a->max_positions = max_positions;
    a->query_projection_bytes = vectors;
    a->position_ids_bytes = position_ids_bytes;
    a->position_features_bytes = position_features_bytes;
    a->host_position_ids64 = (uint64_t *)calloc((size_t)max_positions,
                                                 sizeof(uint64_t));
    if (!a->host_position_ids64) goto fail;
    if ((ctx->info.max_mem_alloc_bytes != 0u &&
         (vectors > ctx->info.max_mem_alloc_bytes ||
          a->position_ids_bytes > ctx->info.max_mem_alloc_bytes ||
          a->position_features_bytes > ctx->info.max_mem_alloc_bytes)) ||
        ama10_ocl_build_program(ctx, core_event_adapter_source, NULL,
                                &a->program) != 0 ||
        ama10_ocl_create_kernel(a->program, "core_ea_add_components",
                                &a->add_components) != 0 ||
        ama10_ocl_create_kernel(a->program,
                                "core_ea_generate_position_basis",
                                &a->generate_position_basis) != 0 ||
        ama10_ocl_create_kernel(a->program, "core_ea_reduce_modality",
                                &a->reduce_modality) != 0 ||
        ama10_ocl_create_kernel(a->program, "core_ea_add_token_gradient",
                                &a->add_token_gradient) != 0) goto fail;
    a->query_projection = ama10_ocl_alloc(ctx, vectors);
    a->position_ids = ama10_ocl_alloc(ctx, a->position_ids_bytes);
    a->position_features = ama10_ocl_alloc(ctx,
                                           a->position_features_bytes);
    if (!a->query_projection || !a->position_ids ||
        !a->position_features) goto fail;
    a->initialized = 1;
    return 0;
fail:
    ama10_core_event_adapter_destroy(a);
    return -2;
}

void ama10_core_event_adapter_destroy(ama10_core_event_adapter_t *a) {
    if (!a) return;
    if (a->ctx && a->ctx->initialized) {
        if (a->query_projection)
            ama10_ocl_free(a->ctx, &a->query_projection,
                           a->query_projection_bytes);
        if (a->position_ids)
            ama10_ocl_free(a->ctx, &a->position_ids,
                           a->position_ids_bytes);
        if (a->position_features)
            ama10_ocl_free(a->ctx, &a->position_features,
                           a->position_features_bytes);
        if (a->add_components) ama10_ocl_release_kernel(a->add_components);
        if (a->generate_position_basis)
            ama10_ocl_release_kernel(a->generate_position_basis);
        if (a->reduce_modality) ama10_ocl_release_kernel(a->reduce_modality);
        if (a->add_token_gradient)
            ama10_ocl_release_kernel(a->add_token_gradient);
        if (a->program) ama10_ocl_release_program(a->program);
    }
    free(a->host_position_ids64);
    memset(a, 0, sizeof(*a));
}

static int ea_event_adapter_forward_impl(
    ama10_core_event_adapter_t *a,
    const ama10_core_device_weights_t *weights,
    ama10_core_event_kind_t kind,
    uint32_t positions,
    ama10_cl_mem_t input_features,
    ama10_cl_mem_t query_features,
    const uint64_t *host_position_ids,
    ama10_cl_mem_t output_events, int long_mode) {
    const ama10_core_tensor_desc_t *d = NULL, *dq = NULL, *dp = NULL, *dm = NULL;
    size_t in_width, input_bytes, query_bytes, output_bytes, local, stem_off = 0u;
    size_t query_off, position_off, modality_off;
    uint32_t stem_id, modality = (uint32_t)kind;
    size_t global;
    if (!a || !a->initialized || !weights || !input_features ||
        !query_features || !host_position_ids || !output_events || !positions ||
        positions > a->max_positions || (in_width = ea_input_width(kind)) == 0u ||
        positions > (uint32_t)INT_MAX ||
        ea_mul_size((size_t)positions, in_width, &input_bytes) != 0 ||
        ea_mul_size(input_bytes, sizeof(float), &input_bytes) != 0 ||
        ea_mul_size((size_t)positions, AMA10_CORE_QUERY * sizeof(float),
                    &query_bytes) != 0 ||
        ea_mul_size((size_t)positions, AMA10_CORE_WIDTH * sizeof(float),
                    &output_bytes) != 0 ||
        ea_local_size(a->ctx, &local) != 0 ||
        weights->payload_bytes > SIZE_MAX ||
        !ea_buffer_has(a->ctx, weights->bf16_weights,
                       (size_t)weights->payload_bytes) ||
        !ea_buffer_has(a->ctx, input_features, input_bytes) ||
        !ea_buffer_has(a->ctx, query_features, query_bytes) ||
        !ea_buffer_has(a->ctx, output_events, output_bytes) ||
        input_features == output_events || query_features == output_events ||
        input_features == query_features ||
        input_features == weights->bf16_weights ||
        query_features == weights->bf16_weights ||
        output_events == weights->bf16_weights ||
        input_features == a->query_projection ||
        query_features == a->query_projection ||
        output_events == a->query_projection ||
        input_features == a->position_ids || query_features == a->position_ids ||
        output_events == a->position_ids ||
        input_features == a->position_features ||
        query_features == a->position_features ||
        output_events == a->position_features) return -1;
    if (ea_find_tensor(weights, AMA10_CORE_T_QUERY_EMBED, &dq, &query_off) != 0 ||
        ea_find_tensor(weights, AMA10_CORE_T_POSITION_BASIS, &dp,
                       &position_off) != 0 ||
        ea_find_tensor(weights, AMA10_CORE_T_MODALITY_EMBED, &dm,
                       &modality_off) != 0 ||
        dq->dims[0] != AMA10_CORE_QUERY || dq->dims[1] != AMA10_CORE_WIDTH ||
        dp->dims[0] != AMA10_CORE_POSITION_BASIS_WIDTH ||
        dp->dims[1] != AMA10_CORE_WIDTH ||
        dm->dims[0] != 4u || dm->dims[1] != AMA10_CORE_WIDTH ||
        modality >= 4u || ama10_ocl_h2d(a->ctx, a->position_ids, 0u,
            host_position_ids, (size_t)positions * sizeof(uint64_t)) != 0)
        return -3;
    stem_id = ea_stem_tensor(kind);
    if (stem_id != 0u) {
        if (ea_find_tensor(weights, stem_id, &d, &stem_off) != 0 ||
            d->dims[0] != in_width || d->dims[1] != AMA10_CORE_WIDTH ||
            ama10_ocl_bgemm_f32_bf16(a->ctx, a->gemm, 0, 0,
                (int)positions, AMA10_CORE_WIDTH, (int)in_width, 1.0f,
                input_features, 0u, (int)in_width, weights->bf16_weights,
                stem_off, (int)AMA10_CORE_WIDTH, 0.0f,
                output_events, 0u, (int)AMA10_CORE_WIDTH) != 0) return -4;
    } else if (ama10_ocl_copy_d2d(a->ctx, output_events, 0u, input_features,
                                  0u, output_bytes) != 0) {
        return -4;
    }
    if (ama10_ocl_bgemm_f32_bf16(a->ctx, a->gemm, 0, 0,
            (int)positions, AMA10_CORE_WIDTH, AMA10_CORE_QUERY, 1.0f,
            query_features, 0u, AMA10_CORE_QUERY, weights->bf16_weights,
            query_off, (int)AMA10_CORE_WIDTH, 0.0f,
            a->query_projection, 0u, (int)AMA10_CORE_WIDTH) != 0)
        return -5;
    global = (size_t)positions * AMA10_CORE_WIDTH;
    if (ea_generate_position_basis(a->ctx, a->generate_position_basis,
            a->position_ids, a->position_features, positions,
            long_mode) != 0)
        return -6;
    if (ea_set_mem(a->add_components, 0u, output_events) != 0 ||
        ea_set_mem(a->add_components, 1u, a->query_projection) != 0 ||
        ea_set_mem(a->add_components, 2u, weights->bf16_weights) != 0 ||
        ea_set_mem(a->add_components, 3u, output_events) != 0 ||
        ama10_ocl_set_arg(a->add_components, 4u, sizeof(modality_off),
                          &modality_off) != 0 ||
        ama10_ocl_set_arg(a->add_components, 5u, sizeof(modality), &modality) != 0 ||
        ama10_ocl_set_arg(a->add_components, 6u, sizeof(positions), &positions) != 0 ||
        ama10_ocl_launch_1d(a->ctx, a->add_components, global, local) != 0)
        return -7;
    if (ama10_ocl_bgemm_f32_bf16(a->ctx, a->gemm, 0, 0,
            (int)positions, AMA10_CORE_WIDTH,
            (int)AMA10_CORE_POSITION_BASIS_WIDTH, 1.0f,
            a->position_features, 0u,
            (int)AMA10_CORE_POSITION_BASIS_WIDTH,
            weights->bf16_weights, position_off,
            (int)AMA10_CORE_WIDTH, 1.0f,
            output_events, 0u, (int)AMA10_CORE_WIDTH) != 0) return -8;
    a->last_input_features = input_features;
    a->last_query_features = query_features;
    a->last_weights_payload = weights->bf16_weights;
    a->last_positions = positions;
    a->last_kind = kind;
    a->has_forward = 1;
    return 0;
}

int ama10_core_event_adapter_forward(
    ama10_core_event_adapter_t *a,
    const ama10_core_device_weights_t *weights,
    ama10_core_event_kind_t kind,
    uint32_t positions,
    ama10_cl_mem_t input_features,
    ama10_cl_mem_t query_features,
    const uint32_t *host_position_ids,
    ama10_cl_mem_t output_events) {
    if (!a || !a->initialized || !host_position_ids || !positions ||
        positions > a->max_positions || !a->host_position_ids64) return -1;
    if (ea_validate_host_position_ids(host_position_ids, positions) != 0)
        return -2;
    for (uint32_t i = 0u; i < positions; ++i)
        a->host_position_ids64[i] = (uint64_t)host_position_ids[i];
    return ea_event_adapter_forward_impl(a, weights, kind, positions,
        input_features, query_features, a->host_position_ids64,
        output_events, 0);
}

int ama10_core_event_adapter_forward_u64(
    ama10_core_event_adapter_t *a,
    const ama10_core_device_weights_t *weights,
    ama10_core_event_kind_t kind,
    uint32_t positions,
    ama10_cl_mem_t input_features,
    ama10_cl_mem_t query_features,
    const uint64_t *global_position_ids,
    ama10_cl_mem_t output_events) {
    if (!a || !a->initialized || positions > a->max_positions ||
        ea_validate_host_position_ids_u64(global_position_ids, positions) != 0)
        return -1;
    return ea_event_adapter_forward_impl(a, weights, kind, positions,
        input_features, query_features, global_position_ids,
        output_events, 1);
}

static int ea_accumulate_position_basis_gradient(
    ama10_core_event_adapter_t *a,
    ama10_core_joint_optimizer_t *optimizer,
    uint32_t positions,
    ama10_cl_mem_t d_output) {
    ama10_core_joint_gradient_view_t view;
    size_t base;
    if (ea_get_view(optimizer, AMA10_CORE_T_POSITION_BASIS, &view) != 0 ||
        view.dims[0] != AMA10_CORE_POSITION_BASIS_WIDTH ||
        view.element_offset > SIZE_MAX / sizeof(float)) return -1;
    base = (size_t)view.element_offset;
    if (ama10_ocl_sgemm(a->ctx, a->gemm, 1, 0,
            (int)AMA10_CORE_POSITION_BASIS_WIDTH, AMA10_CORE_WIDTH,
            (int)positions, 1.0f,
            a->position_features, 0u,
            (int)AMA10_CORE_POSITION_BASIS_WIDTH,
            d_output, 0u, AMA10_CORE_WIDTH, 1.0f,
            view.buffer, base, AMA10_CORE_WIDTH) != 0)
        return -2;
    return ama10_core_joint_optimizer_store_tensor(optimizer,
        AMA10_CORE_T_POSITION_BASIS,
        AMA10_CORE_JOINT_GLOBAL_LAYER);
}

static int ea_accumulate_modality_row(ama10_core_event_adapter_t *a,
                                      ama10_core_joint_optimizer_t *optimizer,
                                      uint32_t modality,
                                      uint32_t positions,
                                      ama10_cl_mem_t d_output) {
    ama10_core_joint_gradient_view_t view;
    size_t row_offset;
    if (modality >= 4u ||
        ea_get_view(optimizer, AMA10_CORE_T_MODALITY_EMBED, &view) != 0 ||
        view.dims[0] != 4u || view.element_offset > SIZE_MAX -
            (size_t)modality * AMA10_CORE_WIDTH) return -1;
    row_offset = (size_t)view.element_offset +
                 (size_t)modality * AMA10_CORE_WIDTH;
    if (ea_set_mem(a->reduce_modality, 0u, d_output) != 0 ||
        ea_set_mem(a->reduce_modality, 1u, view.buffer) != 0 ||
        ama10_ocl_set_arg(a->reduce_modality, 2u, sizeof(row_offset),
                          &row_offset) != 0 ||
        ama10_ocl_set_arg(a->reduce_modality, 3u, sizeof(positions),
                          &positions) != 0 ||
        ama10_ocl_launch_1d(a->ctx, a->reduce_modality,
            AMA10_CORE_WIDTH, 1u) != 0 ||
        ama10_core_joint_optimizer_store_tensor(optimizer,
            AMA10_CORE_T_MODALITY_EMBED,
            AMA10_CORE_JOINT_GLOBAL_LAYER) != 0) return -2;
    return 0;
}

static float ea_bf16_to_float(uint16_t value) {
    uint32_t bits = (uint32_t)value << 16;
    float out;
    memcpy(&out, &bits, sizeof(out));
    return out;
}

static uint16_t ea_float_to_bf16(float value) {
    uint32_t bits;
    memcpy(&bits, &value, sizeof(bits));
    bits += UINT32_C(0x7fff) + ((bits >> 16) & 1u);
    return (uint16_t)(bits >> 16);
}

int ama10_core_event_adapter_position_basis_self_test(
    ama10_ocl_ctx_t *ctx, ama10_ocl_kernels_t *gemm,
    double *out_max_abs_error, double *out_gradient_max_abs_error) {
    enum { TEST_POSITIONS = 5 };
    static const uint32_t test_ids[TEST_POSITIONS] = {
        0u, 1u, 4095u, 16383u, AMA10_CORE_MAX_POSITIONS - 1u
    };
    static const uint64_t long_test_ids[TEST_POSITIONS] = {
        UINT64_C(0), UINT64_C(65535), UINT64_C(65536),
        UINT64_C(262143), UINT64_C(1048575)
    };
    ama10_core_event_adapter_t adapter;
    ama10_cl_program_t program = NULL;
    ama10_cl_kernel_t kernel = NULL;
    ama10_cl_mem_t d_ids = NULL, d_basis = NULL, d_weights = NULL;
    ama10_cl_mem_t d_output = NULL, d_output_gradient = NULL;
    ama10_cl_mem_t d_weight_gradient = NULL;
    float host_basis[TEST_POSITIONS * AMA10_CORE_POSITION_BASIS_WIDTH];
    float device_basis[TEST_POSITIONS * AMA10_CORE_POSITION_BASIS_WIDTH];
    uint16_t host_weights[AMA10_CORE_POSITION_BASIS_WIDTH * AMA10_CORE_WIDTH];
    float device_output[TEST_POSITIONS * AMA10_CORE_WIDTH];
    float host_output_gradient[TEST_POSITIONS * AMA10_CORE_WIDTH];
    float device_weight_gradient[AMA10_CORE_POSITION_BASIS_WIDTH * AMA10_CORE_WIDTH];
    uint32_t invalid_ids[TEST_POSITIONS];
    uint64_t test_ids64[TEST_POSITIONS], invalid_ids64[TEST_POSITIONS];
    size_t ids_bytes = 0u, basis_bytes = 0u, weight_bytes = 0u;
    size_t output_bytes = 0u, weight_gradient_bytes = 0u;
    double basis_output_error = 0.0, gradient_error = 0.0;
    int rc = -1;

    memset(&adapter, 0, sizeof(adapter));
    if (out_max_abs_error) *out_max_abs_error = 0.0;
    if (out_gradient_max_abs_error) *out_gradient_max_abs_error = 0.0;
    if (!ctx || !ctx->initialized || !gemm ||
        ea_validate_host_position_ids(test_ids, TEST_POSITIONS) != 0)
        return -1;
    memcpy(invalid_ids, test_ids, sizeof(test_ids));
    invalid_ids[1] = invalid_ids[0];
    if (ea_validate_host_position_ids(invalid_ids, TEST_POSITIONS) != 0)
        return -2;
    memcpy(invalid_ids, test_ids, sizeof(test_ids));
    invalid_ids[2] = invalid_ids[1] - 1u;
    if (ea_validate_host_position_ids(invalid_ids, TEST_POSITIONS) == 0)
        return -2;
    memcpy(invalid_ids, test_ids, sizeof(test_ids));
    invalid_ids[TEST_POSITIONS - 1] = AMA10_CORE_MAX_POSITIONS;
    if (ea_validate_host_position_ids(invalid_ids, TEST_POSITIONS) == 0)
        return -2;

    for (uint32_t p = 0u; p < TEST_POSITIONS; ++p)
        test_ids64[p] = (uint64_t)test_ids[p];
    memcpy(invalid_ids64, long_test_ids, sizeof(long_test_ids));
    invalid_ids64[TEST_POSITIONS - 1u] =
        AMA10_CORE_MAX_LONG_POSITION + UINT64_C(1);
    if (ea_validate_host_position_ids_u64(invalid_ids64,
            TEST_POSITIONS) == 0) return -2;
    if (ea_mul_size(TEST_POSITIONS, sizeof(uint64_t), &ids_bytes) != 0 ||
        ea_mul_size(TEST_POSITIONS, AMA10_CORE_POSITION_BASIS_WIDTH,
                    &basis_bytes) != 0 ||
        ea_mul_size(basis_bytes, sizeof(float), &basis_bytes) != 0 ||
        ea_mul_size(AMA10_CORE_POSITION_BASIS_WIDTH,
                    AMA10_CORE_WIDTH, &weight_bytes) != 0 ||
        ea_mul_size(weight_bytes, sizeof(uint16_t), &weight_bytes) != 0 ||
        ea_mul_size(TEST_POSITIONS, AMA10_CORE_WIDTH, &output_bytes) != 0 ||
        ea_mul_size(output_bytes, sizeof(float), &output_bytes) != 0 ||
        ea_mul_size(AMA10_CORE_POSITION_BASIS_WIDTH,
                    AMA10_CORE_WIDTH, &weight_gradient_bytes) != 0 ||
        ea_mul_size(weight_gradient_bytes, sizeof(float),
                    &weight_gradient_bytes) != 0) return -3;

    for (uint32_t p = 0u; p < TEST_POSITIONS; ++p) {
        ea_position_basis_cpu((uint64_t)test_ids[p], 0,
            host_basis + (size_t)p * AMA10_CORE_POSITION_BASIS_WIDTH);
        for (uint32_t col = 0u; col < AMA10_CORE_WIDTH; ++col)
            host_output_gradient[(size_t)p * AMA10_CORE_WIDTH + col] =
                (float)(p + 1u) * 0.0625f +
                (float)(col % 11u) * 0.00390625f;
    }
    for (size_t i = 0u; i < weight_gradient_bytes / sizeof(float); ++i) {
        int centered = (int)(i % 7u) - 3;
        float value = (float)centered * 0.03125f;
        host_weights[i] = ea_float_to_bf16(value);
    }

    if (ama10_ocl_build_program_quiet(ctx, core_event_adapter_source, NULL,
                                      &program) != 0 ||
        ama10_ocl_create_kernel(program,
            "core_ea_generate_position_basis", &kernel) != 0) goto cleanup;
    d_ids = ama10_ocl_alloc(ctx, ids_bytes);
    d_basis = ama10_ocl_alloc(ctx, basis_bytes);
    d_weights = ama10_ocl_alloc(ctx, weight_bytes);
    d_output = ama10_ocl_alloc(ctx, output_bytes);
    d_output_gradient = ama10_ocl_alloc(ctx, output_bytes);
    d_weight_gradient = ama10_ocl_alloc(ctx, weight_gradient_bytes);
    if (!d_ids || !d_basis || !d_weights || !d_output ||
        !d_output_gradient || !d_weight_gradient ||
        ama10_ocl_h2d(ctx, d_ids, 0u, test_ids64, ids_bytes) != 0 ||
        ama10_ocl_h2d(ctx, d_weights, 0u, host_weights, weight_bytes) != 0 ||
        ama10_ocl_h2d(ctx, d_output_gradient, 0u, host_output_gradient,
                      output_bytes) != 0) goto cleanup;

    adapter.ctx = ctx;
    adapter.position_ids = d_ids;
    adapter.position_features = d_basis;
    adapter.generate_position_basis = kernel;
    if (ea_generate_position_basis(ctx, kernel, d_ids, d_basis,
                                   TEST_POSITIONS, 0) != 0 ||
        ama10_ocl_bgemm_f32_bf16(ctx, gemm, 0, 0, TEST_POSITIONS,
            AMA10_CORE_WIDTH, AMA10_CORE_POSITION_BASIS_WIDTH, 1.0f,
            d_basis, 0u, AMA10_CORE_POSITION_BASIS_WIDTH,
            d_weights, 0u, AMA10_CORE_WIDTH, 0.0f,
            d_output, 0u, AMA10_CORE_WIDTH) != 0 ||
        ama10_ocl_sgemm(ctx, gemm, 1, 0,
            AMA10_CORE_POSITION_BASIS_WIDTH, AMA10_CORE_WIDTH,
            TEST_POSITIONS, 1.0f, d_basis, 0u,
            AMA10_CORE_POSITION_BASIS_WIDTH, d_output_gradient, 0u,
            AMA10_CORE_WIDTH, 0.0f, d_weight_gradient, 0u,
            AMA10_CORE_WIDTH) != 0 ||
        ama10_ocl_finish(ctx) != 0 ||
        ama10_ocl_d2h(ctx, device_basis, d_basis, 0u,
                      basis_bytes) != 0 ||
        ama10_ocl_d2h(ctx, device_output, d_output, 0u,
                      output_bytes) != 0 ||
        ama10_ocl_d2h(ctx, device_weight_gradient, d_weight_gradient, 0u,
                      weight_gradient_bytes) != 0) goto cleanup;

    for (uint32_t p = 0u; p < TEST_POSITIONS; ++p) {
        float expected_basis[AMA10_CORE_POSITION_BASIS_WIDTH];
        ea_position_basis_cpu((uint64_t)test_ids[p], 0, expected_basis);
        for (uint32_t feature = 0u;
             feature < AMA10_CORE_POSITION_BASIS_WIDTH; ++feature) {
            float actual = device_basis[
                (size_t)p * AMA10_CORE_POSITION_BASIS_WIDTH + feature];
            double error;
            if (!isfinite(actual)) goto cleanup;
            error = fabs((double)actual -
                (double)expected_basis[feature]);
            if (error > basis_output_error) basis_output_error = error;
        }
        for (uint32_t col = 0u; col < AMA10_CORE_WIDTH; ++col) {
            double expected = 0.0;
            for (uint32_t feature = 0u;
                 feature < AMA10_CORE_POSITION_BASIS_WIDTH; ++feature) {
                size_t wi = (size_t)feature * AMA10_CORE_WIDTH + col;
                expected += (double)expected_basis[feature] *
                            (double)ea_bf16_to_float(host_weights[wi]);
            }
            float actual = device_output[
                (size_t)p * AMA10_CORE_WIDTH + col];
            double error;
            if (!isfinite(actual)) goto cleanup;
            error = fabs((double)actual - expected);
            if (error > basis_output_error) basis_output_error = error;
        }
    }
    for (uint32_t feature = 0u;
         feature < AMA10_CORE_POSITION_BASIS_WIDTH; ++feature) {
        for (uint32_t col = 0u; col < AMA10_CORE_WIDTH; ++col) {
            double expected = 0.0;
            for (uint32_t p = 0u; p < TEST_POSITIONS; ++p)
                expected += (double)host_basis[
                    (size_t)p * AMA10_CORE_POSITION_BASIS_WIDTH + feature] *
                    (double)host_output_gradient[
                        (size_t)p * AMA10_CORE_WIDTH + col];
            size_t i = (size_t)feature * AMA10_CORE_WIDTH + col;
            double error;
            if (!isfinite(device_weight_gradient[i])) goto cleanup;
            error = fabs((double)device_weight_gradient[i] - expected);
            if (error > gradient_error) gradient_error = error;
        }
    }
    if (ama10_ocl_h2d(ctx, d_ids, 0u, long_test_ids, ids_bytes) != 0 ||
        ea_generate_position_basis(ctx, kernel, d_ids, d_basis,
                                   TEST_POSITIONS, 1) != 0 ||
        ama10_ocl_finish(ctx) != 0 ||
        ama10_ocl_d2h(ctx, device_basis, d_basis, 0u, basis_bytes) != 0)
        goto cleanup;
    {
        double separation_65535_65536 = 0.0;
        for (uint32_t p = 0u; p < TEST_POSITIONS; ++p) {
            float expected[AMA10_CORE_POSITION_BASIS_WIDTH];
            ea_position_basis_cpu(long_test_ids[p], 1, expected);
            for (uint32_t feature = 0u;
                 feature < AMA10_CORE_POSITION_BASIS_WIDTH; ++feature) {
                double error = fabs((double)device_basis[
                    (size_t)p * AMA10_CORE_POSITION_BASIS_WIDTH + feature] -
                    (double)expected[feature]);
                if (error > basis_output_error) basis_output_error = error;
                if (p == 1u) {
                    double delta = (double)device_basis[
                        (size_t)p * AMA10_CORE_POSITION_BASIS_WIDTH + feature] -
                        (double)device_basis[
                        (size_t)(p + 1u) * AMA10_CORE_POSITION_BASIS_WIDTH + feature];
                    separation_65535_65536 += delta * delta;
                }
            }
        }
        if (separation_65535_65536 < 1.0e-4) goto cleanup;
    }
    if (basis_output_error > 2.0e-4 || gradient_error > 1.0e-5)
        goto cleanup;
    if (out_max_abs_error) *out_max_abs_error = basis_output_error;
    if (out_gradient_max_abs_error)
        *out_gradient_max_abs_error = gradient_error;
    printf("[CORE-POSITION-BASIS-SELFTEST] PASS schema=%u legacy_periods=2..65536 uint64_horizon=1048575 max_period=16777216 basis_project_max_abs=%.9g weight_gradient_max_abs=%.9g\n",
           (unsigned)AMA10_CORE_ARCH_SCHEMA,
           basis_output_error, gradient_error);
    rc = 0;

cleanup:
    (void)ama10_ocl_finish(ctx);
    if (d_weight_gradient)
        ama10_ocl_free(ctx, &d_weight_gradient, weight_gradient_bytes);
    if (d_output_gradient)
        ama10_ocl_free(ctx, &d_output_gradient, output_bytes);
    if (d_output) ama10_ocl_free(ctx, &d_output, output_bytes);
    if (d_weights) ama10_ocl_free(ctx, &d_weights, weight_bytes);
    if (d_basis) ama10_ocl_free(ctx, &d_basis, basis_bytes);
    if (d_ids) ama10_ocl_free(ctx, &d_ids, ids_bytes);
    if (kernel) ama10_ocl_release_kernel(kernel);
    if (program) ama10_ocl_release_program(program);
    return rc;
}

int ama10_core_event_adapter_backward(
    ama10_core_event_adapter_t *a,
    const ama10_core_device_weights_t *weights,
    ama10_core_event_kind_t kind,
    uint32_t positions,
    ama10_cl_mem_t input_features,
    ama10_cl_mem_t query_features,
    ama10_cl_mem_t d_output_events,
    ama10_core_joint_optimizer_t *optimizer,
    ama10_cl_mem_t d_input_features,
    ama10_cl_mem_t d_query_features) {
    const ama10_core_tensor_desc_t *d = NULL, *dq = NULL;
    ama10_core_joint_gradient_view_t view;
    uint32_t width, stem_id;
    size_t input_bytes, query_bytes, output_bytes, local;
    size_t stem_off = 0u, query_off, grad_element_off;
    if (!a || !a->initialized || !weights || !optimizer ||
        !input_features || !query_features || !d_output_events ||
        !d_input_features || !d_query_features || !positions ||
        positions != a->last_positions || kind != a->last_kind ||
        input_features != a->last_input_features ||
        query_features != a->last_query_features ||
        weights->bf16_weights != a->last_weights_payload || !a->has_forward ||
        (width = ea_input_width(kind)) == 0u || positions > a->max_positions ||
        weights->payload_bytes > SIZE_MAX || optimizer->weights != weights ||
        ea_mul_size((size_t)positions, width, &input_bytes) != 0 ||
        ea_mul_size(input_bytes, sizeof(float), &input_bytes) != 0 ||
        ea_mul_size((size_t)positions, AMA10_CORE_QUERY * sizeof(float),
                    &query_bytes) != 0 ||
        ea_mul_size((size_t)positions, AMA10_CORE_WIDTH * sizeof(float),
                    &output_bytes) != 0 || ea_local_size(a->ctx, &local) != 0 ||
        !ea_buffer_has(a->ctx, d_output_events, output_bytes) ||
        !ea_buffer_has(a->ctx, d_input_features, input_bytes) ||
        !ea_buffer_has(a->ctx, d_query_features, query_bytes) ||
        d_output_events == d_input_features || d_output_events == d_query_features ||
        d_input_features == d_query_features || d_output_events == weights->bf16_weights ||
        d_input_features == weights->bf16_weights || d_query_features == weights->bf16_weights ||
        ea_find_tensor(weights, AMA10_CORE_T_QUERY_EMBED, &dq, &query_off) != 0 ||
        dq->dims[0] != AMA10_CORE_QUERY || dq->dims[1] != AMA10_CORE_WIDTH)
        return -1;
    stem_id = ea_stem_tensor(kind);
    if (stem_id != 0u &&
        (ea_find_tensor(weights, stem_id, &d, &stem_off) != 0 ||
         d->dims[0] != width || d->dims[1] != AMA10_CORE_WIDTH)) return -2;

    if (kind == AMA10_CORE_EVENT_TOKEN) {
        if (ama10_ocl_copy_d2d(a->ctx, d_input_features, 0u,
                               d_output_events, 0u, output_bytes) != 0) return -3;
    } else if (ama10_ocl_bgemm_f32_bf16(a->ctx, a->gemm, 0, 1,
            (int)positions, (int)width, AMA10_CORE_WIDTH, 1.0f,
            d_output_events, 0u, (int)AMA10_CORE_WIDTH,
            weights->bf16_weights, stem_off, (int)AMA10_CORE_WIDTH,
            0.0f, d_input_features, 0u, (int)width) != 0) {
        return -3;
    }
    if (ama10_ocl_bgemm_f32_bf16(a->ctx, a->gemm, 0, 1,
            (int)positions, AMA10_CORE_QUERY, AMA10_CORE_WIDTH, 1.0f,
            d_output_events, 0u, (int)AMA10_CORE_WIDTH,
            weights->bf16_weights, query_off, (int)AMA10_CORE_WIDTH,
            0.0f, d_query_features, 0u, AMA10_CORE_QUERY) != 0)
        return -4;

    if (ea_get_view(optimizer, AMA10_CORE_T_QUERY_EMBED, &view) != 0 ||
        view.dims[0] != AMA10_CORE_QUERY ||
        view.element_offset > SIZE_MAX) return -5;
    grad_element_off = (size_t)view.element_offset;
    if (ama10_ocl_sgemm(a->ctx, a->gemm, 1, 0,
            AMA10_CORE_QUERY, AMA10_CORE_WIDTH, (int)positions, 1.0f,
            query_features, 0u, AMA10_CORE_QUERY,
            d_output_events, 0u, AMA10_CORE_WIDTH, 1.0f,
            view.buffer, grad_element_off, AMA10_CORE_WIDTH) != 0 ||
        ama10_core_joint_optimizer_store_tensor(optimizer,
            AMA10_CORE_T_QUERY_EMBED, AMA10_CORE_JOINT_GLOBAL_LAYER) != 0)
        return -5;

    if (stem_id != 0u) {
        if (ea_get_view(optimizer, stem_id, &view) != 0 ||
            view.dims[0] != width ||
            view.element_offset > SIZE_MAX) return -6;
        grad_element_off = (size_t)view.element_offset;
        if (ama10_ocl_sgemm(a->ctx, a->gemm, 1, 0,
                (int)width, AMA10_CORE_WIDTH, (int)positions, 1.0f,
                input_features, 0u, (int)width,
                d_output_events, 0u, AMA10_CORE_WIDTH, 1.0f,
                view.buffer, grad_element_off, AMA10_CORE_WIDTH) != 0 ||
            ama10_core_joint_optimizer_store_tensor(optimizer, stem_id,
                AMA10_CORE_JOINT_GLOBAL_LAYER) != 0) return -6;
    }

    if (ea_accumulate_position_basis_gradient(a, optimizer, positions,
            d_output_events) != 0 ||
        ea_accumulate_modality_row(a, optimizer, (uint32_t)kind,
            positions, d_output_events) != 0) return -7;
    a->has_forward = 0;
    return 0;
}

int ama10_core_event_adapter_accumulate_token_table_gradient(
    ama10_core_event_adapter_t *a,
    ama10_cl_mem_t token_gradient_stage,
    ama10_core_joint_optimizer_t *optimizer) {
    ama10_core_joint_gradient_view_t view;
    const size_t elements = (size_t)AMA10_CORE_VOCAB * AMA10_CORE_WIDTH;
    size_t bytes, local, grad_off;
    if (!a || !a->initialized || !optimizer || !token_gradient_stage ||
        ea_mul_size(elements, sizeof(float), &bytes) != 0 ||
        !ea_buffer_has(a->ctx, token_gradient_stage, bytes) ||
        ea_get_view(optimizer, AMA10_CORE_T_TOKEN_EMBED, &view) != 0 ||
        view.dims[0] != AMA10_CORE_VOCAB ||
        view.element_offset > SIZE_MAX ||
        ea_local_size(a->ctx, &local) != 0 ||
        token_gradient_stage == view.buffer ||
        (optimizer->weights && token_gradient_stage == optimizer->weights->bf16_weights) ||
        (optimizer->target_weights && token_gradient_stage ==
         optimizer->target_weights->bf16_weights)) return -1;
    grad_off = (size_t)view.element_offset;
    if (ea_set_mem(a->add_token_gradient, 0u, token_gradient_stage) != 0 ||
        ea_set_mem(a->add_token_gradient, 1u, view.buffer) != 0 ||
        ama10_ocl_set_arg(a->add_token_gradient, 2u, sizeof(grad_off),
                          &grad_off) != 0 ||
        ama10_ocl_set_arg(a->add_token_gradient, 3u, sizeof(elements),
                          &elements) != 0 ||
        ama10_ocl_launch_1d(a->ctx, a->add_token_gradient, elements, local) != 0 ||
        ama10_core_joint_optimizer_store_tensor(optimizer,
            AMA10_CORE_T_TOKEN_EMBED, AMA10_CORE_JOINT_GLOBAL_LAYER) != 0)
        return -2;
    return 0;
}
