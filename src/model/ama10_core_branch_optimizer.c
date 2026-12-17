#include "ama10_core_branch_optimizer.h"

#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const char core_branch_opt_source[] =
"__kernel void core_branch_opt_decode(__global const ushort*w,__global const ulong*offsets,__global float*p,ulong per_layer,ulong total){ulong i=get_global_id(0);if(i>=total)return;ulong l=i/per_layer,j=i-l*per_layer;p[i]=as_float(((uint)w[offsets[l]+j])<<16);}\n"
"__kernel void core_branch_opt_accumulate(__global const float*src,__global float*dst,ulong off,ulong n){ulong i=get_global_id(0);if(i<n)dst[off+i]+=src[i];}\n"
"inline ushort core_branch_opt_to_bf16(float x){uint u=as_uint(x);u+=0x7fffu+((u>>16)&1u);return (ushort)(u>>16);}\n"
"__kernel void core_branch_opt_adamw(__global float*p,__global float*m,__global float*v,__global const float*g,__global ushort*w,__global const ulong*offsets,ulong per_layer,ulong total,ulong step,float lr,float wd,float b1,float b2,float eps,float bias1,float bias2){ulong i=get_global_id(0);if(i>=total)return;ulong l=i/per_layer,j=i-l*per_layer,wi=offsets[l]+j;float gi=g[i],mi=b1*m[i]+(1.0f-b1)*gi,vi=b2*v[i]+(1.0f-b2)*gi*gi;float mh=mi/bias1,vh=vi/bias2,pi=p[i];pi-=lr*(mh/(sqrt(vh)+eps)+wd*pi);m[i]=mi;v[i]=vi;p[i]=pi;w[wi]=core_branch_opt_to_bf16(pi);}\n";

typedef struct {
    uint32_t tensor_group;
    uint8_t rank;
    uint32_t dim0;
    uint32_t dim1;
} core_branch_opt_tensor_spec_t;

static const core_branch_opt_tensor_spec_t
core_branch_opt_tensor_spec[AMA10_CORE_BRANCH_OPT_GROUPS] = {
    { AMA10_CORE_L_WOUT, 2u, AMA10_CORE_WIDTH, AMA10_CORE_NODES },
    { AMA10_CORE_L_FFN_UP, 2u, AMA10_CORE_WIDTH, AMA10_CORE_FFN },
    { AMA10_CORE_L_FFN_DOWN, 2u, AMA10_CORE_FFN, AMA10_CORE_WIDTH },
    { AMA10_CORE_L_WIN, 2u, AMA10_CORE_NODES, AMA10_CORE_WIDTH },
    { AMA10_CORE_L_EDGE_BASE, 1u, AMA10_CORE_EDGES, 0u },
    { AMA10_CORE_L_EDGE_FAST, 1u, AMA10_CORE_EDGES, 0u },
    { AMA10_CORE_L_EDGE_SLOW, 1u, AMA10_CORE_EDGES, 0u },
    { AMA10_CORE_L_EDGE_QUERY, 2u, AMA10_CORE_EDGES, AMA10_CORE_QUERY },
    { AMA10_CORE_L_THRESHOLD, 1u, AMA10_CORE_NODES, 0u },
    { AMA10_CORE_L_TIME_CONSTANTS, 2u, 2u, AMA10_CORE_NODES }
};

static int core_branch_opt_mul(size_t a, size_t b, size_t *out) {
    if (!out || (b && a > SIZE_MAX / b)) return -1;
    *out = a * b;
    return 0;
}

static int core_branch_opt_add_u64(uint64_t a, uint64_t b, uint64_t *out) {
    if (!out || a > UINT64_MAX - b) return -1;
    *out = a + b;
    return 0;
}

static int core_branch_opt_local(const ama10_ocl_ctx_t *ctx, size_t *out) {
    size_t n;
    if (!ctx || !out || !ctx->info.max_wg_size) return -1;
    n = ctx->info.max_wg_size < 128u ? ctx->info.max_wg_size : 128u;
    if (n > 64u) n = 64u;
    else if (n > 32u) n = 32u;
    else if (n > 16u) n = 16u;
    else if (n > 8u) n = 8u;
    else if (n > 4u) n = 4u;
    else if (n > 2u) n = 2u;
    if (!n) return -1;
    *out = n;
    return 0;
}

static int core_branch_opt_has(ama10_ocl_ctx_t *ctx, ama10_cl_mem_t mem,
                                size_t required) {
    size_t actual = 0;
    int status = 0;
    return mem && ama10_ocl_mem_size(ctx, mem, &actual, &status) == 0 &&
           status == 0 && actual >= required;
}

static int core_branch_opt_find_tensor(const ama10_core_device_weights_t *weights,
                                        uint32_t layer, unsigned group,
                                        uint64_t *out_payload_element_offset,
                                        size_t *out_elements) {
    const core_branch_opt_tensor_spec_t *spec;
    uint32_t id;
    if (!weights || !out_payload_element_offset || !out_elements ||
        layer >= AMA10_CORE_LAYERS || group >= AMA10_CORE_BRANCH_OPT_GROUPS)
        return -1;
    spec = &core_branch_opt_tensor_spec[group];
    id = (uint32_t)AMA10_CORE_T_LAYER_BASE + layer * 16u + spec->tensor_group;
    for (uint32_t i = 0; i < weights->manifest.tensor_count; ++i) {
        const ama10_core_tensor_desc_t *d = &weights->manifest.tensors[i];
        uint64_t relative, elements = spec->dim0;
        if (d->tensor_id != id || d->layer != layer) continue;
        if (d->rank != spec->rank || d->dims[0] != spec->dim0 ||
            d->dims[1] != spec->dim1 ||
            d->offset < weights->manifest.metadata_bytes || (d->offset & 1u) ||
            d->dtype != AMA10_CORE_DTYPE_BF16 ||
            (spec->rank == 2u &&
             (elements > UINT64_MAX / spec->dim1 ||
              (elements *= spec->dim1) == 0u)) ||
            elements != d->elements || elements > UINT64_MAX / 2u ||
            d->bytes != elements * 2u || d->offset > UINT64_MAX - d->bytes)
            return -2;
        relative = d->offset - weights->manifest.metadata_bytes;
        if ((relative & 1u) || relative / 2u > SIZE_MAX ||
            relative > weights->payload_bytes ||
            d->bytes > weights->payload_bytes - relative) return -2;
        *out_payload_element_offset = relative / 2u;
        if (elements > SIZE_MAX) return -2;
        *out_elements = (size_t)elements;
        return 0;
    }
    return -3;
}

static void core_branch_opt_release_buffer(ama10_core_branch_optimizer_t *o,
                                           ama10_cl_mem_t *buffer, size_t bytes) {
    if (o && o->ctx && buffer && *buffer)
        ama10_ocl_free(o->ctx, buffer, bytes);
}

void ama10_core_branch_optimizer_destroy(ama10_core_branch_optimizer_t *o) {
    if (!o) return;
    for (unsigned g = 0; g < AMA10_CORE_BRANCH_OPT_GROUPS; ++g) {
        core_branch_opt_release_buffer(o, &o->offsets[g],
            (size_t)AMA10_CORE_LAYERS * sizeof(uint64_t));
        core_branch_opt_release_buffer(o, &o->master[g], o->group_bytes[g]);
        core_branch_opt_release_buffer(o, &o->moment1[g], o->group_bytes[g]);
        core_branch_opt_release_buffer(o, &o->moment2[g], o->group_bytes[g]);
        core_branch_opt_release_buffer(o, &o->accumulated_gradient[g], o->group_bytes[g]);
        core_branch_opt_release_buffer(o, &o->parameter_gradient_stage[g],
                                       o->stage_bytes[g]);
    }
    core_branch_opt_release_buffer(o, &o->layer_gradients.hidden_in,
                                   o->hidden_stage_bytes);
    core_branch_opt_release_buffer(o, &o->layer_gradients.activity,
                                   o->hidden_stage_bytes);
    core_branch_opt_release_buffer(o, &o->input_projection_gradients.hidden,
                                   o->hidden_stage_bytes);
    if (o->accumulate_layer) ama10_ocl_release_kernel(o->accumulate_layer);
    if (o->decode_bf16) ama10_ocl_release_kernel(o->decode_bf16);
    if (o->adamw_write_bf16) ama10_ocl_release_kernel(o->adamw_write_bf16);
    if (o->program) ama10_ocl_release_program(o->program);
    memset(o, 0, sizeof(*o));
}

int ama10_core_branch_optimizer_init(ama10_core_branch_optimizer_t *o,
                                    ama10_ocl_ctx_t *ctx,
                                    ama10_core_device_weights_t *weights,
                                    uint32_t batch_capacity) {
    uint64_t host_offsets[AMA10_CORE_BRANCH_OPT_GROUPS][AMA10_CORE_LAYERS];
    uint64_t requested_bytes = 0;
    size_t local, max_alloc;
    if (!o || !ctx || !ctx->initialized || !weights || !weights->bf16_weights ||
        !batch_capacity || batch_capacity > (uint32_t)INT_MAX ||
        batch_capacity > UINT32_MAX / AMA10_CORE_FFN ||
        weights->payload_bytes != AMA10_CORE_WEIGHT_BYTES ||
        ama10_core_manifest_validate(&weights->manifest) != 0 ||
        !core_branch_opt_has(ctx, weights->bf16_weights,
                             (size_t)weights->payload_bytes) ||
        core_branch_opt_local(ctx, &local) != 0) return -1;
    memset(o, 0, sizeof(*o));
    memset(host_offsets, 0, sizeof(host_offsets));
    o->ctx = ctx;
    o->weights = weights;
    o->payload_buffer = weights->bf16_weights;
    o->batch_capacity = batch_capacity;
    max_alloc = ctx->info.max_mem_alloc_bytes > SIZE_MAX ? SIZE_MAX :
                (size_t)ctx->info.max_mem_alloc_bytes;
    for (unsigned g = 0; g < AMA10_CORE_BRANCH_OPT_GROUPS; ++g) {
        size_t one_layer = 0u;
        for (uint32_t layer = 0; layer < AMA10_CORE_LAYERS; ++layer) {
            size_t elements = 0u;
            if (core_branch_opt_find_tensor(weights, layer, g,
                    &host_offsets[g][layer], &elements) != 0 ||
                (layer != 0u && elements != one_layer)) goto cleanup;
            if (layer == 0u) one_layer = elements;
        }
        if (one_layer > SIZE_MAX / AMA10_CORE_LAYERS ||
            core_branch_opt_mul(one_layer, AMA10_CORE_LAYERS,
                                &o->group_elements[g]) != 0 ||
            core_branch_opt_mul(o->group_elements[g], sizeof(float),
                                &o->group_bytes[g]) != 0 ||
            core_branch_opt_mul(one_layer, sizeof(float),
                                &o->stage_bytes[g]) != 0 ||
            o->group_bytes[g] > max_alloc || o->stage_bytes[g] > max_alloc)
            goto cleanup;
        if ((uint64_t)o->group_bytes[g] > UINT64_MAX / 4u ||
            core_branch_opt_add_u64(requested_bytes,
                (uint64_t)o->group_bytes[g] * 4u, &requested_bytes) != 0 ||
            core_branch_opt_add_u64(requested_bytes,
                (uint64_t)AMA10_CORE_LAYERS * sizeof(uint64_t),
                &requested_bytes) != 0) goto cleanup;
        o->layer_elements[g] = one_layer;
    }
    if (core_branch_opt_mul((size_t)batch_capacity,
                            AMA10_CORE_WIDTH * sizeof(float),
                            &o->hidden_stage_bytes) != 0 ||
        o->hidden_stage_bytes > max_alloc) goto cleanup;
    for (unsigned g = 0; g < AMA10_CORE_BRANCH_OPT_GROUPS; ++g)
        if (core_branch_opt_add_u64(requested_bytes, o->stage_bytes[g],
                                    &requested_bytes) != 0) goto cleanup;
    if ((uint64_t)o->hidden_stage_bytes > UINT64_MAX / 3u ||
        core_branch_opt_add_u64(requested_bytes,
            (uint64_t)o->hidden_stage_bytes * 3u, &requested_bytes) != 0)
        goto cleanup;
    if (ctx->info.global_mem_bytes &&
        (ctx->live_bytes > ctx->info.global_mem_bytes ||
         requested_bytes > ctx->info.global_mem_bytes - ctx->live_bytes))
        goto cleanup;
    if (ama10_ocl_build_program(ctx, core_branch_opt_source, NULL,
                                &o->program) != 0 ||
        ama10_ocl_create_kernel(o->program, "core_branch_opt_decode",
                                &o->decode_bf16) != 0 ||
        ama10_ocl_create_kernel(o->program, "core_branch_opt_accumulate",
                                &o->accumulate_layer) != 0 ||
        ama10_ocl_create_kernel(o->program, "core_branch_opt_adamw",
                                &o->adamw_write_bf16) != 0) goto cleanup;
    for (unsigned g = 0; g < AMA10_CORE_BRANCH_OPT_GROUPS; ++g) {
        o->offsets[g] = ama10_ocl_alloc(ctx,
            (size_t)AMA10_CORE_LAYERS * sizeof(uint64_t));
        o->master[g] = ama10_ocl_alloc(ctx, o->group_bytes[g]);
        o->moment1[g] = ama10_ocl_alloc(ctx, o->group_bytes[g]);
        o->moment2[g] = ama10_ocl_alloc(ctx, o->group_bytes[g]);
        o->accumulated_gradient[g] = ama10_ocl_alloc(ctx, o->group_bytes[g]);
        if (!o->offsets[g] || !o->master[g] || !o->moment1[g] ||
            !o->moment2[g] || !o->accumulated_gradient[g] ||
            ama10_ocl_h2d(ctx, o->offsets[g], 0, host_offsets[g],
                (size_t)AMA10_CORE_LAYERS * sizeof(uint64_t)) != 0 ||
            ama10_ocl_zero(ctx, o->moment1[g], 0, o->group_bytes[g]) != 0 ||
            ama10_ocl_zero(ctx, o->moment2[g], 0, o->group_bytes[g]) != 0)
            goto cleanup;
        {
            uint64_t per_layer = (uint64_t)o->layer_elements[g];
            uint64_t total = (uint64_t)o->group_elements[g];
            if (ama10_ocl_set_arg(o->decode_bf16, 0,
                    sizeof(weights->bf16_weights), &weights->bf16_weights) != 0 ||
                ama10_ocl_set_arg(o->decode_bf16, 1, sizeof(o->offsets[g]),
                    &o->offsets[g]) != 0 ||
                ama10_ocl_set_arg(o->decode_bf16, 2, sizeof(o->master[g]),
                    &o->master[g]) != 0 ||
                ama10_ocl_set_arg(o->decode_bf16, 3, sizeof(per_layer),
                    &per_layer) != 0 ||
                ama10_ocl_set_arg(o->decode_bf16, 4, sizeof(total), &total) != 0 ||
                ama10_ocl_launch_1d(ctx, o->decode_bf16,
                    o->group_elements[g], local) != 0) goto cleanup;
        }
    }
    for (unsigned g = 0; g < AMA10_CORE_BRANCH_OPT_GROUPS; ++g)
        o->parameter_gradient_stage[g] = ama10_ocl_alloc(ctx, o->stage_bytes[g]);
    o->layer_gradients.wout = o->parameter_gradient_stage[AMA10_CORE_BRANCH_OPT_WOUT];
    o->layer_gradients.ffn_up = o->parameter_gradient_stage[AMA10_CORE_BRANCH_OPT_FFN_UP];
    o->layer_gradients.ffn_down = o->parameter_gradient_stage[AMA10_CORE_BRANCH_OPT_FFN_DOWN];
    o->layer_gradients.hidden_in = ama10_ocl_alloc(ctx, o->hidden_stage_bytes);
    o->layer_gradients.activity = ama10_ocl_alloc(ctx, o->hidden_stage_bytes);
    o->input_projection_gradients.w_in =
        o->parameter_gradient_stage[AMA10_CORE_BRANCH_OPT_W_IN];
    o->input_projection_gradients.hidden = ama10_ocl_alloc(ctx,
        o->hidden_stage_bytes);
    o->synaptic_gradients.edge_base =
        o->parameter_gradient_stage[AMA10_CORE_BRANCH_OPT_EDGE_BASE];
    o->synaptic_gradients.edge_fast_gain =
        o->parameter_gradient_stage[AMA10_CORE_BRANCH_OPT_EDGE_FAST_GAIN];
    o->synaptic_gradients.edge_slow_gain =
        o->parameter_gradient_stage[AMA10_CORE_BRANCH_OPT_EDGE_SLOW_GAIN];
    o->synaptic_gradients.edge_query =
        o->parameter_gradient_stage[AMA10_CORE_BRANCH_OPT_EDGE_QUERY];
    o->synaptic_gradients.threshold =
        o->parameter_gradient_stage[AMA10_CORE_BRANCH_OPT_THRESHOLD];
    o->synaptic_gradients.time_constants =
        o->parameter_gradient_stage[AMA10_CORE_BRANCH_OPT_TIME_CONSTANTS];
    for (unsigned g = 0; g < AMA10_CORE_BRANCH_OPT_GROUPS; ++g)
        if (!o->parameter_gradient_stage[g]) goto cleanup;
    if (!o->layer_gradients.hidden_in || !o->layer_gradients.activity ||
        !o->input_projection_gradients.hidden) goto cleanup;
    o->initialized = 1;
    if (ama10_core_branch_optimizer_zero_grad(o) != 0) goto cleanup;
    return 0;
cleanup:
    ama10_core_branch_optimizer_destroy(o);
    return -2;
}

int ama10_core_branch_optimizer_zero_grad(ama10_core_branch_optimizer_t *o) {
    if (!o || !o->initialized || !o->ctx || !o->ctx->initialized) return -1;
    for (unsigned g = 0; g < AMA10_CORE_BRANCH_OPT_GROUPS; ++g)
        if (ama10_ocl_zero(o->ctx, o->accumulated_gradient[g], 0,
                           o->group_bytes[g]) != 0 ||
            ama10_ocl_zero(o->ctx, o->parameter_gradient_stage[g], 0,
                           o->stage_bytes[g]) != 0) return -2;
    if (ama10_ocl_zero(o->ctx, o->layer_gradients.hidden_in, 0,
                       o->hidden_stage_bytes) != 0 ||
        ama10_ocl_zero(o->ctx, o->input_projection_gradients.hidden, 0,
                       o->hidden_stage_bytes) != 0 ||
        ama10_ocl_zero(o->ctx, o->layer_gradients.activity, 0,
                       o->hidden_stage_bytes) != 0) return -2;
    o->active_group_mask = 0u;
    return 0;
}

ama10_core_residual_vjp_grads_t *ama10_core_branch_optimizer_gradients(
    ama10_core_branch_optimizer_t *o) {
    return o && o->initialized ? &o->layer_gradients : NULL;
}

ama10_core_input_projection_vjp_grads_t *
ama10_core_branch_optimizer_input_projection_gradients(
    ama10_core_branch_optimizer_t *o) {
    return o && o->initialized ? &o->input_projection_gradients : NULL;
}

ama10_core_branch_optimizer_synaptic_grads_t *
ama10_core_branch_optimizer_synaptic_gradients(
    ama10_core_branch_optimizer_t *o) {
    return o && o->initialized ? &o->synaptic_gradients : NULL;
}

static int core_branch_opt_store_group(ama10_core_branch_optimizer_t *o,
                                       unsigned group, uint32_t layer,
                                       size_t local) {
    uint64_t off = (uint64_t)layer * (uint64_t)o->layer_elements[group];
    uint64_t n = (uint64_t)o->layer_elements[group];
    ama10_cl_mem_t stage = o->parameter_gradient_stage[group];
    if (ama10_ocl_set_arg(o->accumulate_layer, 0, sizeof(stage), &stage) != 0 ||
        ama10_ocl_set_arg(o->accumulate_layer, 1,
            sizeof(o->accumulated_gradient[group]),
            &o->accumulated_gradient[group]) != 0 ||
        ama10_ocl_set_arg(o->accumulate_layer, 2, sizeof(off), &off) != 0 ||
        ama10_ocl_set_arg(o->accumulate_layer, 3, sizeof(n), &n) != 0 ||
        ama10_ocl_launch_1d(o->ctx, o->accumulate_layer,
                            o->layer_elements[group], local) != 0) return -2;
    o->active_group_mask |= UINT32_C(1) << group;
    return 0;
}

int ama10_core_branch_optimizer_store_layer_gradient(
    ama10_core_branch_optimizer_t *o, uint32_t layer) {
    size_t local;
    if (!o || !o->initialized || !o->ctx || !o->ctx->initialized ||
        layer >= AMA10_CORE_LAYERS || core_branch_opt_local(o->ctx, &local) != 0)
        return -1;
    for (unsigned g = AMA10_CORE_BRANCH_OPT_WOUT;
         g <= AMA10_CORE_BRANCH_OPT_FFN_DOWN; ++g)
        if (core_branch_opt_store_group(o, g, layer, local) != 0) return -2;
    return 0;
}

int ama10_core_branch_optimizer_store_input_projection_layer_gradient(
    ama10_core_branch_optimizer_t *o, uint32_t layer) {
    size_t local;
    if (!o || !o->initialized || !o->ctx || !o->ctx->initialized ||
        layer >= AMA10_CORE_LAYERS || core_branch_opt_local(o->ctx, &local) != 0)
        return -1;
    return core_branch_opt_store_group(o, AMA10_CORE_BRANCH_OPT_W_IN,
                                        layer, local);
}

int ama10_core_branch_optimizer_store_synaptic_layer_gradient(
    ama10_core_branch_optimizer_t *o, uint32_t layer) {
    size_t local;
    if (!o || !o->initialized || !o->ctx || !o->ctx->initialized ||
        layer >= AMA10_CORE_LAYERS || core_branch_opt_local(o->ctx, &local) != 0)
        return -1;
    for (unsigned g = AMA10_CORE_BRANCH_OPT_EDGE_BASE;
         g < AMA10_CORE_BRANCH_OPT_GROUPS; ++g)
        if (core_branch_opt_store_group(o, g, layer, local) != 0) return -2;
    return 0;
}

int ama10_core_branch_optimizer_apply(ama10_core_branch_optimizer_t *o,
                                     float learning_rate,
                                     float weight_decay) {
    const float beta1 = 0.9f, beta2 = 0.999f, epsilon = 1.0e-8f;
    uint64_t next_step;
    float bias1, bias2;
    size_t local;
    if (!o || !o->initialized || !o->ctx || !o->ctx->initialized ||
        !o->weights || !o->weights->bf16_weights ||
        o->weights->bf16_weights != o->payload_buffer ||
        o->weights->payload_bytes != AMA10_CORE_WEIGHT_BYTES ||
        ama10_core_manifest_validate(&o->weights->manifest) != 0 ||
        !isfinite(learning_rate) || learning_rate <= 0.0f ||
        !isfinite(weight_decay) || weight_decay < 0.0f ||
        o->step == UINT64_MAX || core_branch_opt_local(o->ctx, &local) != 0 ||
        !core_branch_opt_has(o->ctx, o->weights->bf16_weights,
                             (size_t)o->weights->payload_bytes)) return -1;
    if (o->active_group_mask == 0u) return 0;
    next_step = o->step + 1u;
    bias1 = 1.0f - powf(beta1, (float)next_step);
    bias2 = 1.0f - powf(beta2, (float)next_step);
    if (!(bias1 > 0.0f) || !(bias2 > 0.0f)) return -2;
    for (unsigned g = 0; g < AMA10_CORE_BRANCH_OPT_GROUPS; ++g) {
        if ((o->active_group_mask & (UINT32_C(1) << g)) == 0u) continue;
        uint64_t per_layer = (uint64_t)o->layer_elements[g];
        uint64_t total = (uint64_t)o->group_elements[g];
        if (ama10_ocl_set_arg(o->adamw_write_bf16, 0, sizeof(o->master[g]),
                &o->master[g]) != 0 ||
            ama10_ocl_set_arg(o->adamw_write_bf16, 1, sizeof(o->moment1[g]),
                &o->moment1[g]) != 0 ||
            ama10_ocl_set_arg(o->adamw_write_bf16, 2, sizeof(o->moment2[g]),
                &o->moment2[g]) != 0 ||
            ama10_ocl_set_arg(o->adamw_write_bf16, 3,
                sizeof(o->accumulated_gradient[g]),
                &o->accumulated_gradient[g]) != 0 ||
            ama10_ocl_set_arg(o->adamw_write_bf16, 4,
                sizeof(o->weights->bf16_weights), &o->weights->bf16_weights) != 0 ||
            ama10_ocl_set_arg(o->adamw_write_bf16, 5, sizeof(o->offsets[g]),
                &o->offsets[g]) != 0 ||
            ama10_ocl_set_arg(o->adamw_write_bf16, 6, sizeof(per_layer),
                &per_layer) != 0 ||
            ama10_ocl_set_arg(o->adamw_write_bf16, 7, sizeof(total), &total) != 0 ||
            ama10_ocl_set_arg(o->adamw_write_bf16, 8, sizeof(next_step),
                &next_step) != 0 ||
            ama10_ocl_set_arg(o->adamw_write_bf16, 9, sizeof(learning_rate),
                &learning_rate) != 0 ||
            ama10_ocl_set_arg(o->adamw_write_bf16, 10, sizeof(weight_decay),
                &weight_decay) != 0 ||
            ama10_ocl_set_arg(o->adamw_write_bf16, 11, sizeof(beta1), &beta1) != 0 ||
            ama10_ocl_set_arg(o->adamw_write_bf16, 12, sizeof(beta2), &beta2) != 0 ||
            ama10_ocl_set_arg(o->adamw_write_bf16, 13, sizeof(epsilon), &epsilon) != 0 ||
            ama10_ocl_set_arg(o->adamw_write_bf16, 14, sizeof(bias1), &bias1) != 0 ||
            ama10_ocl_set_arg(o->adamw_write_bf16, 15, sizeof(bias2), &bias2) != 0 ||
            ama10_ocl_launch_1d(o->ctx, o->adamw_write_bf16,
                                o->group_elements[g], local) != 0) return -3;
    }
    o->step = next_step;
    return 0;
}

static uint16_t core_branch_opt_host_bf16(float x) {
    uint32_t bits;
    memcpy(&bits, &x, sizeof(bits));
    bits += UINT32_C(0x7fff) + ((bits >> 16) & 1u);
    return (uint16_t)(bits >> 16);
}

static float core_branch_opt_host_from_bf16(uint16_t x) {
    uint32_t bits = (uint32_t)x << 16;
    float value;
    memcpy(&value, &bits, sizeof(value));
    return value;
}

static int core_branch_opt_test_read_word(ama10_ocl_ctx_t *ctx,
                                           ama10_core_device_weights_t *weights,
                                           uint32_t layer, unsigned group,
                                           size_t element, uint16_t *out) {
    uint64_t offset;
    size_t elements = 0u;
    if (!out || group >= AMA10_CORE_BRANCH_OPT_GROUPS ||
        core_branch_opt_find_tensor(weights, layer, group, &offset,
                                    &elements) != 0 || element >= elements)
        return -1;
    return ama10_ocl_d2h(ctx, out, weights->bf16_weights,
                          (size_t)(offset + element) * sizeof(uint16_t),
                          sizeof(*out));
}

static ama10_cl_mem_t core_branch_opt_stage(
    const ama10_core_branch_optimizer_t *o, unsigned group) {
    return o && group < AMA10_CORE_BRANCH_OPT_GROUPS ?
        o->parameter_gradient_stage[group] : NULL;
}

static int core_branch_opt_test_store_layer(
    ama10_core_branch_optimizer_t *o, uint32_t layer) {
    return ama10_core_branch_optimizer_store_layer_gradient(o, layer) == 0 &&
           ama10_core_branch_optimizer_store_input_projection_layer_gradient(
               o, layer) == 0 &&
           ama10_core_branch_optimizer_store_synaptic_layer_gradient(o,
               layer) == 0 ? 0 : -1;
}

static float core_branch_opt_test_adam(float *p, float *m, float *v,
                                      float gradient, uint64_t step,
                                      float lr, float wd) {
    const float beta1 = 0.9f, beta2 = 0.999f, epsilon = 1.0e-8f;
    float bias1, bias2, mhat, vhat;
    *m = beta1 * *m + (1.0f - beta1) * gradient;
    *v = beta2 * *v + (1.0f - beta2) * gradient * gradient;
    bias1 = 1.0f - powf(beta1, (float)step);
    bias2 = 1.0f - powf(beta2, (float)step);
    mhat = *m / bias1;
    vhat = *v / bias2;
    *p -= lr * (mhat / (sqrtf(vhat) + epsilon) + wd * *p);
    return *p;
}

int ama10_core_branch_optimizer_self_test(ama10_ocl_ctx_t *ctx,
                                          double *out_max_abs_error,
                                          uint64_t *out_peak_extra_bytes) {
    const uint32_t test_layers[2] = { 0u, AMA10_CORE_LAYERS - 1u };
    const float g1[AMA10_CORE_BRANCH_OPT_GROUPS] = {
        0.75f, -1.25f, 0.5f, -0.625f, 0.375f,
        -0.875f, 1.125f, -0.25f, 0.625f, -1.0f
    };
    const float g2[AMA10_CORE_BRANCH_OPT_GROUPS] = {
        -0.5f, 0.25f, -0.75f, 0.5f, -0.375f,
        0.625f, -0.875f, 1.25f, -0.25f, 0.75f
    };
    uint64_t expected_offsets[AMA10_CORE_BRANCH_OPT_GROUPS][AMA10_CORE_LAYERS];
    size_t layer_elements[AMA10_CORE_BRANCH_OPT_GROUPS];
    uint16_t initial[AMA10_CORE_BRANCH_OPT_GROUPS][2];
    uint16_t decay_initial;
    float reference_p[AMA10_CORE_BRANCH_OPT_GROUPS][2];
    float reference_m[AMA10_CORE_BRANCH_OPT_GROUPS][2] = {{0.0f}};
    float reference_v[AMA10_CORE_BRANCH_OPT_GROUPS][2] = {{0.0f}};
    float reference_decay_p, reference_decay_m = 0.0f, reference_decay_v = 0.0f;
    ama10_core_manifest_t manifest;
    ama10_core_device_weights_t weights;
    ama10_core_branch_optimizer_t opt;
    double max_error = 0.0;
    uint64_t peak0 = 0u, live0 = 0u;
    int result = -1, stage = 0, live_captured = 0;
    memset(&weights, 0, sizeof(weights));
    memset(&opt, 0, sizeof(opt));
    if (!ctx || !ctx->initialized || ama10_core_manifest_build(&manifest) != 0)
        goto done;
    peak0 = ctx->peak_bytes;
    live0 = ctx->live_bytes;
    live_captured = 1;
    weights.manifest = manifest;
    weights.payload_bytes = AMA10_CORE_WEIGHT_BYTES;
    weights.bf16_weights = ama10_ocl_alloc(ctx, (size_t)weights.payload_bytes);
    if (!weights.bf16_weights || ama10_ocl_zero(ctx, weights.bf16_weights, 0,
            (size_t)weights.payload_bytes) != 0) goto done;
    stage = 1;
    for (unsigned g = 0u; g < AMA10_CORE_BRANCH_OPT_GROUPS; ++g) {
        for (uint32_t layer = 0u; layer < AMA10_CORE_LAYERS; ++layer) {
            size_t elements = 0u;
            if (core_branch_opt_find_tensor(&weights, layer, g,
                    &expected_offsets[g][layer], &elements) != 0 ||
                (layer != 0u && elements != layer_elements[g])) goto done;
            if (layer == 0u) layer_elements[g] = elements;
        }
        for (unsigned p = 0u; p < 2u; ++p) {
            size_t element = p == 0u ? 0u : layer_elements[g] - 1u;
            float initial_value = p == 0u ?
                0.25f + (float)g * 0.0078125f :
                -0.125f - (float)g * 0.00390625f;
            initial[g][p] = core_branch_opt_host_bf16(initial_value);
            reference_p[g][p] = core_branch_opt_host_from_bf16(initial[g][p]);
            for (unsigned li = 0u; li < 2u; ++li) {
                size_t payload_element = (size_t)expected_offsets[g][test_layers[li]] +
                                         element;
                if (ama10_ocl_h2d(ctx, weights.bf16_weights,
                        payload_element * sizeof(uint16_t), &initial[g][p],
                        sizeof(initial[g][p])) != 0) goto done;
            }
        }
    }
    decay_initial = core_branch_opt_host_bf16(0.5f);
    reference_decay_p = core_branch_opt_host_from_bf16(decay_initial);
    if (ama10_ocl_h2d(ctx, weights.bf16_weights,
            ((size_t)expected_offsets[AMA10_CORE_BRANCH_OPT_W_IN][0] + 5u) *
                sizeof(uint16_t), &decay_initial, sizeof(decay_initial)) != 0)
        goto done;
    if (ama10_core_branch_optimizer_init(&opt, ctx, &weights, 2u) != 0)
        goto done;
    stage = 2;
    for (unsigned g = 0u; g < AMA10_CORE_BRANCH_OPT_GROUPS; ++g) {
        uint64_t device_offsets[AMA10_CORE_LAYERS];
        if (opt.layer_elements[g] != layer_elements[g] ||
            ama10_ocl_d2h(ctx, device_offsets, opt.offsets[g], 0u,
                sizeof(device_offsets)) != 0 ||
            memcmp(device_offsets, expected_offsets[g],
                   sizeof(device_offsets)) != 0) goto done;
    }
    stage = 3;
    for (unsigned g = 0u; g < AMA10_CORE_BRANCH_OPT_GROUPS; ++g) {
        size_t last = opt.layer_elements[g] - 1u;
        ama10_cl_mem_t dst = core_branch_opt_stage(&opt, g);
        if (!dst || ama10_ocl_h2d(ctx, dst, 0u, &g1[g], sizeof(float)) != 0 ||
            ama10_ocl_h2d(ctx, dst, last * sizeof(float), &g1[g], sizeof(float)) != 0)
            goto done;
    }
    for (unsigned i = 0u; i < 2u; ++i)
        if (core_branch_opt_test_store_layer(&opt, test_layers[i]) != 0) goto done;
    if (ama10_core_branch_optimizer_apply(&opt, 0.01f, 0.1f) != 0 ||
        ama10_ocl_finish(ctx) != 0) goto done;
    stage = 3;
    {
        for (unsigned g = 0u; g < AMA10_CORE_BRANCH_OPT_GROUPS; ++g)
            for (unsigned p = 0u; p < 2u; ++p) {
                float updated = core_branch_opt_test_adam(&reference_p[g][p],
                    &reference_m[g][p], &reference_v[g][p], g1[g], 1u,
                    0.01f, 0.1f);
                uint16_t expected = core_branch_opt_host_bf16(updated);
                for (unsigned li = 0u; li < 2u; ++li) {
                    uint16_t got;
                    size_t element = p == 0u ? 0u : opt.layer_elements[g] - 1u;
                    if (core_branch_opt_test_read_word(ctx, &weights,
                            test_layers[li], g, element, &got) != 0 ||
                        got != expected) goto done;
                }
        }
        (void)core_branch_opt_test_adam(&reference_decay_p,
            &reference_decay_m, &reference_decay_v, 0.0f, 1u, 0.01f, 0.1f);
        {
            uint16_t got, expected = core_branch_opt_host_bf16(reference_decay_p);
            if (core_branch_opt_test_read_word(ctx, &weights, 0u,
                    AMA10_CORE_BRANCH_OPT_W_IN, 5u, &got) != 0 ||
                got != expected) goto done;
        }
        if (ama10_core_branch_optimizer_zero_grad(&opt) != 0) goto done;
        for (unsigned g = 0u; g < AMA10_CORE_BRANCH_OPT_GROUPS; ++g) {
            size_t last = opt.layer_elements[g] - 1u;
            ama10_cl_mem_t dst = core_branch_opt_stage(&opt, g);
            if (ama10_ocl_h2d(ctx, dst, 0u, &g2[g], sizeof(float)) != 0 ||
                ama10_ocl_h2d(ctx, dst, last * sizeof(float), &g2[g], sizeof(float)) != 0)
                goto done;
        }
        for (unsigned i = 0u; i < 2u; ++i)
            if (core_branch_opt_test_store_layer(&opt, test_layers[i]) != 0) goto done;
        if (ama10_core_branch_optimizer_apply(&opt, 0.005f, 0.2f) != 0 ||
            ama10_ocl_finish(ctx) != 0) goto done;
        stage = 4;
        for (unsigned g = 0u; g < AMA10_CORE_BRANCH_OPT_GROUPS; ++g)
            for (unsigned p = 0u; p < 2u; ++p) {
                float updated = core_branch_opt_test_adam(&reference_p[g][p],
                    &reference_m[g][p], &reference_v[g][p], g2[g], 2u,
                    0.005f, 0.2f);
                uint16_t expected = core_branch_opt_host_bf16(updated);
                for (unsigned li = 0u; li < 2u; ++li) {
                    uint16_t got;
                    size_t element = p == 0u ? 0u : opt.layer_elements[g] - 1u;
                    if (core_branch_opt_test_read_word(ctx, &weights,
                            test_layers[li], g, element, &got) != 0 ||
                        got != expected) {
                        double a = (double)core_branch_opt_host_from_bf16(got);
                        double b = (double)core_branch_opt_host_from_bf16(expected);
                        double error = fabs(a - b);
                        if (error > max_error) max_error = error;
                        goto done;
                    }
                }
            }
        (void)core_branch_opt_test_adam(&reference_decay_p,
            &reference_decay_m, &reference_decay_v, 0.0f, 2u, 0.005f, 0.2f);
        {
            uint16_t got, expected = core_branch_opt_host_bf16(reference_decay_p);
            if (core_branch_opt_test_read_word(ctx, &weights, 0u,
                    AMA10_CORE_BRANCH_OPT_W_IN, 5u, &got) != 0 ||
                got != expected) goto done;
        }
    }
    stage = 5;
    {
        const float g3 = 1.25f;
        const float lr3 = 0.02f, wd3 = 0.2f;
        uint16_t edge_before, wout_before, got;
        ama10_cl_mem_t w_in_stage =
            ama10_core_branch_optimizer_input_projection_gradients(&opt)->w_in;
        if (ama10_core_branch_optimizer_zero_grad(&opt) != 0 ||
            ama10_ocl_h2d(ctx, w_in_stage, 0u, &g3, sizeof(g3)) != 0 ||
            ama10_core_branch_optimizer_store_input_projection_layer_gradient(
                &opt, 0u) != 0 ||
            opt.active_group_mask != (UINT32_C(1) << AMA10_CORE_BRANCH_OPT_W_IN) ||
            core_branch_opt_test_read_word(ctx, &weights, 0u,
                AMA10_CORE_BRANCH_OPT_EDGE_BASE, 0u, &edge_before) != 0 ||
            core_branch_opt_test_read_word(ctx, &weights, 0u,
                AMA10_CORE_BRANCH_OPT_WOUT, 0u, &wout_before) != 0 ||
            ama10_core_branch_optimizer_apply(&opt, lr3, wd3) != 0 ||
            ama10_ocl_finish(ctx) != 0) goto done;
        (void)core_branch_opt_test_adam(&reference_p[AMA10_CORE_BRANCH_OPT_W_IN][0],
            &reference_m[AMA10_CORE_BRANCH_OPT_W_IN][0],
            &reference_v[AMA10_CORE_BRANCH_OPT_W_IN][0], g3, 3u, lr3, wd3);
        (void)core_branch_opt_test_adam(&reference_decay_p,
            &reference_decay_m, &reference_decay_v, 0.0f, 3u, lr3, wd3);
        if (core_branch_opt_test_read_word(ctx, &weights, 0u,
                AMA10_CORE_BRANCH_OPT_W_IN, 0u, &got) != 0 ||
            got != core_branch_opt_host_bf16(
                reference_p[AMA10_CORE_BRANCH_OPT_W_IN][0]) ||
            core_branch_opt_test_read_word(ctx, &weights, 0u,
                AMA10_CORE_BRANCH_OPT_W_IN, 5u, &got) != 0 ||
            got != core_branch_opt_host_bf16(reference_decay_p) ||
            core_branch_opt_test_read_word(ctx, &weights, 0u,
                AMA10_CORE_BRANCH_OPT_EDGE_BASE, 0u, &got) != 0 ||
            got != edge_before ||
            core_branch_opt_test_read_word(ctx, &weights, 0u,
                AMA10_CORE_BRANCH_OPT_WOUT, 0u, &got) != 0 ||
            got != wout_before) goto done;
    }
    stage = 6;
    for (unsigned g = 0u; g < AMA10_CORE_BRANCH_OPT_GROUPS; ++g) {
        for (unsigned li = 0u; li < 2u; ++li) {
            uint16_t after_first, before_last;
            size_t last = opt.layer_elements[g] - 1u;
            if (last < 2u ||
                core_branch_opt_test_read_word(ctx, &weights,
                    test_layers[li], g, 1u, &after_first) != 0 ||
                after_first != 0u ||
                core_branch_opt_test_read_word(ctx, &weights,
                    test_layers[li], g, last - 1u, &before_last) != 0 ||
                before_last != 0u) goto done;
        }
    }
    {
        uint16_t global_canary, layer_boundary, untouched_layer;
        if (ama10_ocl_d2h(ctx, &global_canary, weights.bf16_weights, 0u,
                          sizeof(global_canary)) != 0 || global_canary != 0u ||
            expected_offsets[AMA10_CORE_BRANCH_OPT_W_IN][0] == 0u ||
            ama10_ocl_d2h(ctx, &layer_boundary, weights.bf16_weights,
                (size_t)(expected_offsets[AMA10_CORE_BRANCH_OPT_W_IN][0] - 1u) *
                    sizeof(uint16_t), sizeof(layer_boundary)) != 0 ||
            layer_boundary != 0u ||
            core_branch_opt_test_read_word(ctx, &weights, 7u,
                AMA10_CORE_BRANCH_OPT_W_IN, 0u, &untouched_layer) != 0 ||
            untouched_layer != 0u) goto done;
    }
    if (ama10_core_branch_optimizer_zero_grad(&opt) != 0) goto done;
    for (unsigned g = 0u; g < AMA10_CORE_BRANCH_OPT_GROUPS; ++g) {
        float stage_probe = 1.0f;
        float accum_probe = 1.0f;
        if (ama10_ocl_d2h(ctx, &stage_probe, opt.parameter_gradient_stage[g],
                0u, sizeof(stage_probe)) != 0 || stage_probe != 0.0f ||
            ama10_ocl_d2h(ctx, &accum_probe, opt.accumulated_gradient[g],
                0u, sizeof(accum_probe)) != 0 || accum_probe != 0.0f) goto done;
    }
    if (out_max_abs_error) *out_max_abs_error = max_error;
    if (out_peak_extra_bytes)
        *out_peak_extra_bytes = ctx->peak_bytes >= peak0 ? ctx->peak_bytes - peak0 : 0;
    fprintf(stdout, "[CORE-BRANCH-OPT-SELFTEST] max_abs_error=%.6g groups=%u step=%llu state_bytes=342622208 added_stage_bytes=5353472\n",
            max_error, (unsigned)AMA10_CORE_BRANCH_OPT_GROUPS,
            (unsigned long long)opt.step);
    result = 0;
done:
    if (result != 0)
        fprintf(stderr, "[CORE-BRANCH-OPT-SELFTEST] failed stage=%d\n", stage);
    if (ctx && ctx->initialized) (void)ama10_ocl_finish(ctx);
    ama10_core_branch_optimizer_destroy(&opt);
    if (ctx && weights.bf16_weights)
        ama10_ocl_free(ctx, &weights.bf16_weights, (size_t)weights.payload_bytes);
    if (ctx && live_captured && ctx->live_bytes != live0) result = -2;
    return result;
}
