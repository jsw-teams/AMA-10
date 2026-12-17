#include "ama10_core_joint_optimizer.h"

#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CORE_JOINT_STATUS_COUNT AMA10_CORE_TENSOR_COUNT

static const char core_joint_opt_source[] =
"inline ushort core_joint_to_bf16(float x){uint u=as_uint(x);u+=0x7fffu+((u>>16)&1u);return (ushort)(u>>16);}\n"
"__kernel void core_joint_decode(__global const ushort*w,__global float*p,ulong n){ulong i=get_global_id(0);if(i<n)p[i]=as_float(((uint)w[i])<<16);}\n"
"__kernel void core_joint_validate(__global const float*p,__global const float*m,__global const float*v,__global const float*g,__global int*status,ulong base,ulong n,uint sid,float lr,float wd,float b1,float b2,float eps,float bias1,float bias2){ulong i=get_global_id(0);if(i>=n)return;ulong j=base+i;float gi=g[j],mi=b1*m[j]+(1.0f-b1)*gi,vi=b2*v[j]+(1.0f-b2)*gi*gi,ph=p[j],pn=ph-lr*(mi/bias1/(sqrt(vi/bias2)+eps)+wd*ph);if(!isfinite(gi)||!isfinite(mi)||!isfinite(vi)||vi<0.0f||!isfinite(pn))atomic_or((volatile __global int*)&status[sid],1);}\n"
"__kernel void core_joint_adamw(__global float*p,__global float*m,__global float*v,__global const float*g,__global ushort*w,ulong fbase,ulong wbase,ulong n,ulong step,float lr,float wd,float b1,float b2,float eps,float bias1,float bias2){ulong i=get_global_id(0);if(i>=n)return;ulong j=fbase+i,k=wbase+i;float gi=g[j],mi=b1*m[j]+(1.0f-b1)*gi,vi=b2*v[j]+(1.0f-b2)*gi*gi,ph=p[j];ph-=lr*(mi/bias1/(sqrt(vi/bias2)+eps)+wd*ph);m[j]=mi;v[j]=vi;p[j]=ph;w[k]=core_joint_to_bf16(ph);}\n"
"__kernel void core_joint_validate_ema(__global const float*t,__global const float*p,__global int*status,ulong base,ulong n,uint sid,float beta){ulong i=get_global_id(0);if(i>=n)return;float a=t[base+i],b=p[base+i],v=beta*a+(1.0f-beta)*b;if(!isfinite(a)||!isfinite(b)||!isfinite(v))atomic_or((volatile __global int*)&status[sid],1);}\n"
"__kernel void core_joint_target_ema(__global float*t,__global const float*p,__global ushort*w,ulong base,ulong payload,ulong n,float beta){ulong i=get_global_id(0);if(i>=n)return;ulong j=base+i;float v=beta*t[j]+(1.0f-beta)*p[j];t[j]=v;w[payload+i]=core_joint_to_bf16(v);}\n";

static int core_joint_mul_size(size_t a, size_t b, size_t *out) {
    if (!out || (b && a > SIZE_MAX / b)) return -1;
    *out = a * b;
    return 0;
}

static int core_joint_add_u64(uint64_t a, uint64_t b, uint64_t *out) {
    if (!out || a > UINT64_MAX - b) return -1;
    *out = a + b;
    return 0;
}

static int core_joint_local(ama10_ocl_ctx_t *ctx, size_t *out) {
    size_t n;
    if (!ctx || !out || !ctx->info.max_wg_size) return -1;
    n = ctx->info.max_wg_size < 64u ? ctx->info.max_wg_size : 64u;
    while (n && (n & (n - 1u)) != 0u) n &= n - 1u;
    if (!n) return -1;
    *out = n;
    return 0;
}

static int core_joint_buffer_has(ama10_ocl_ctx_t *ctx,
                                 ama10_cl_mem_t mem, size_t required) {
    size_t actual = 0u;
    int status = 0;
    return mem && ama10_ocl_mem_size(ctx, mem, &actual, &status) == 0 &&
           status == 0 && actual >= required;
}

static int core_joint_descriptor_index(
    const ama10_core_joint_optimizer_t *o, uint32_t tensor_id,
    uint16_t layer, size_t *out_index) {
    size_t found = SIZE_MAX;
    if (!o || !out_index) return -1;
    for (size_t i = 0u; i < o->tensor_count; ++i) {
        const ama10_core_tensor_desc_t *d = &o->descriptors[i];
        if (d->tensor_id == tensor_id && d->layer == layer) {
            if (found != SIZE_MAX) return -2;
            found = i;
        }
    }
    if (found == SIZE_MAX) return -3;
    *out_index = found;
    return 0;
}

static void core_joint_release(ama10_core_joint_optimizer_t *o,
                              ama10_cl_mem_t *mem, size_t bytes) {
    if (o && o->ctx && o->ctx->initialized && mem && *mem)
        (void)ama10_ocl_free(o->ctx, mem, bytes);
}

void ama10_core_joint_optimizer_destroy(
    ama10_core_joint_optimizer_t *o) {
    if (!o) return;
    if (o->ctx && o->ctx->initialized) {
        core_joint_release(o, &o->master, o->state_array_bytes);
        core_joint_release(o, &o->moment1, o->state_array_bytes);
        core_joint_release(o, &o->moment2, o->state_array_bytes);
        core_joint_release(o, &o->gradient, o->state_array_bytes);
        core_joint_release(o, &o->target_master, o->state_array_bytes);
        core_joint_release(o, &o->validation_status, o->status_bytes);
    }
    if (o->adamw_write_bf16)
        (void)ama10_ocl_release_kernel(o->adamw_write_bf16);
    if (o->validate_update)
        (void)ama10_ocl_release_kernel(o->validate_update);
    if (o->validate_target_ema)
        (void)ama10_ocl_release_kernel(o->validate_target_ema);
    if (o->target_ema_write_bf16)
        (void)ama10_ocl_release_kernel(o->target_ema_write_bf16);
    if (o->decode_bf16) (void)ama10_ocl_release_kernel(o->decode_bf16);
    if (o->program) (void)ama10_ocl_release_program(o->program);
    memset(o, 0, sizeof(*o));
}

static int core_joint_validate_manifest(
    const ama10_core_manifest_t *m,
    uint64_t offsets[AMA10_CORE_TENSOR_COUNT],
    uint64_t *out_total_elements) {
    uint64_t total = 0u;
    uint64_t end[AMA10_CORE_TENSOR_COUNT];
    if (!m || !offsets || !out_total_elements ||
        ama10_core_manifest_validate(m) != 0 ||
        m->tensor_count != AMA10_CORE_TENSOR_COUNT ||
        m->parameter_count > UINT64_MAX / 2u ||
        m->payload_bytes != m->parameter_count * 2u) return -1;
    for (uint32_t i = 0u; i < m->tensor_count; ++i) {
        const ama10_core_tensor_desc_t *d = &m->tensors[i];
        uint64_t payload_offset, expected = 1u;
        if (d->dtype != AMA10_CORE_DTYPE_BF16 || d->rank == 0u ||
            d->rank > 4u || d->offset < m->metadata_bytes ||
            (d->offset & 1u) != 0u || d->offset > UINT64_MAX - d->bytes ||
            d->elements > UINT64_MAX / 2u ||
            d->bytes != d->elements * 2u) return -2;
        for (uint32_t k = 0u; k < d->rank; ++k) {
            if (d->dims[k] == 0u || expected > UINT64_MAX / d->dims[k])
                return -2;
            expected *= d->dims[k];
        }
        if (expected != d->elements) return -2;
        payload_offset = d->offset - m->metadata_bytes;
        if ((payload_offset & 1u) != 0u || payload_offset > m->payload_bytes ||
            d->bytes > m->payload_bytes - payload_offset) return -2;
        offsets[i] = payload_offset / 2u;
        end[i] = offsets[i] + d->elements;
        if (end[i] < offsets[i] ||
            core_joint_add_u64(total, d->elements, &total) != 0) return -2;
    }
    for (uint32_t i = 0u; i < m->tensor_count; ++i)
        for (uint32_t j = i + 1u; j < m->tensor_count; ++j)
            if (offsets[i] < end[j] && offsets[j] < end[i]) return -3;
    if (total != m->parameter_count) return -3;
    *out_total_elements = total;
    return 0;
}

int ama10_core_joint_optimizer_init(
    ama10_core_joint_optimizer_t *o,
    ama10_ocl_ctx_t *ctx,
    ama10_core_device_weights_t *weights,
    ama10_core_device_weights_t *target_weights) {
    uint64_t payload_offsets[AMA10_CORE_TENSOR_COUNT];
    uint64_t total_elements;
    uint64_t requested;
    size_t local, max_alloc, status_bytes;
    const char *source_parts[1] = { core_joint_opt_source };
    if (!o || !ctx || !ctx->initialized || !weights ||
        !target_weights ||
        !weights->bf16_weights ||
        !target_weights->bf16_weights ||
        weights->payload_bytes != AMA10_CORE_WEIGHT_BYTES ||
        target_weights->payload_bytes != weights->payload_bytes ||
        weights->manifest.payload_bytes != weights->payload_bytes ||
        target_weights->manifest.payload_bytes != target_weights->payload_bytes ||
        weights->seed != target_weights->seed ||
        memcmp(weights->manifest.topology_sha256,
               target_weights->manifest.topology_sha256, 32u) != 0 ||
        memcmp(weights->manifest.table_sha256,
               target_weights->manifest.table_sha256, 32u) != 0 ||
        weights->bf16_weights == target_weights->bf16_weights ||
        !core_joint_buffer_has(ctx, weights->bf16_weights,
                               (size_t)weights->payload_bytes) ||
        !core_joint_buffer_has(ctx, target_weights->bf16_weights,
                               (size_t)target_weights->payload_bytes) ||
        core_joint_validate_manifest(&weights->manifest, payload_offsets,
                                     &total_elements) != 0 ||
        ama10_core_manifest_validate(&target_weights->manifest) != 0 ||
        core_joint_local(ctx, &local) != 0) return -1;
    memset(o, 0, sizeof(*o));
    o->ctx = ctx;
    o->weights = weights;
    o->target_weights = target_weights;
    o->tensor_count = weights->manifest.tensor_count;
    memcpy(o->descriptors, weights->manifest.tensors,
           o->tensor_count * sizeof(o->descriptors[0]));
    for (size_t i = 0u; i < o->tensor_count; ++i) {
        o->payload_offsets[i] = payload_offsets[i];
        o->element_offsets[i] = payload_offsets[i];
    }
    if (total_elements > SIZE_MAX / sizeof(float) ||
        core_joint_mul_size((size_t)total_elements, sizeof(float),
                            &o->state_array_bytes) != 0 ||
        core_joint_mul_size(o->tensor_count, sizeof(uint32_t),
                            &status_bytes) != 0 ||
        status_bytes > SIZE_MAX) goto fail;
    o->status_bytes = status_bytes;
    max_alloc = ctx->info.max_mem_alloc_bytes > SIZE_MAX ? SIZE_MAX :
                (size_t)ctx->info.max_mem_alloc_bytes;
    if (o->state_array_bytes > max_alloc || status_bytes > max_alloc ||
        (uint64_t)o->state_array_bytes > UINT64_MAX / 4u) goto fail;
    requested = (uint64_t)o->state_array_bytes * 5u;
    if (core_joint_add_u64(requested, (uint64_t)status_bytes,
                           &requested) != 0 ||
        (ctx->info.global_mem_bytes &&
         (ctx->live_bytes > ctx->info.global_mem_bytes ||
          requested > ctx->info.global_mem_bytes - ctx->live_bytes))) goto fail;
    if (ama10_ocl_build_program(ctx, source_parts[0], NULL, &o->program) != 0 ||
        ama10_ocl_create_kernel(o->program, "core_joint_decode",
                                &o->decode_bf16) != 0 ||
        ama10_ocl_create_kernel(o->program, "core_joint_validate",
                                &o->validate_update) != 0 ||
        ama10_ocl_create_kernel(o->program, "core_joint_validate_ema",
                                &o->validate_target_ema) != 0 ||
        ama10_ocl_create_kernel(o->program, "core_joint_adamw",
                                &o->adamw_write_bf16) != 0 ||
        ama10_ocl_create_kernel(o->program, "core_joint_target_ema",
                                &o->target_ema_write_bf16) != 0) goto fail;
    o->master = ama10_ocl_alloc(ctx, o->state_array_bytes);
    o->moment1 = ama10_ocl_alloc(ctx, o->state_array_bytes);
    o->moment2 = ama10_ocl_alloc(ctx, o->state_array_bytes);
    o->gradient = ama10_ocl_alloc(ctx, o->state_array_bytes);
    o->target_master = ama10_ocl_alloc(ctx, o->state_array_bytes);
    o->validation_status = ama10_ocl_alloc(ctx, status_bytes);
    if (!o->master || !o->moment1 || !o->moment2 || !o->gradient ||
        !o->target_master ||
        !o->validation_status || o->master == weights->bf16_weights ||
        o->moment1 == weights->bf16_weights || o->moment2 == weights->bf16_weights ||
        o->gradient == weights->bf16_weights ||
        o->target_master == weights->bf16_weights ||
        o->validation_status == weights->bf16_weights ||
        o->master == target_weights->bf16_weights ||
        o->moment1 == target_weights->bf16_weights ||
        o->moment2 == target_weights->bf16_weights ||
        o->gradient == target_weights->bf16_weights ||
        o->target_master == target_weights->bf16_weights ||
        o->validation_status == target_weights->bf16_weights ||
        o->master == o->moment1 || o->master == o->moment2 ||
        o->master == o->gradient || o->moment1 == o->moment2 ||
        o->moment1 == o->gradient || o->moment2 == o->gradient ||
        o->target_master == o->master || o->target_master == o->moment1 ||
        o->target_master == o->moment2 || o->target_master == o->gradient ||
        o->validation_status == o->master ||
        o->validation_status == o->moment1 ||
        o->validation_status == o->moment2 ||
        o->validation_status == o->gradient ||
        o->validation_status == o->target_master ||
        ama10_ocl_zero(ctx, o->moment1, 0u, o->state_array_bytes) != 0 ||
        ama10_ocl_zero(ctx, o->moment2, 0u, o->state_array_bytes) != 0 ||
        ama10_ocl_zero(ctx, o->gradient, 0u, o->state_array_bytes) != 0 ||
        ama10_ocl_zero(ctx, o->validation_status, 0u, status_bytes) != 0)
        goto fail;
    {
        uint64_t total = total_elements;
        if (ama10_ocl_set_arg(o->decode_bf16, 0u,
                sizeof(weights->bf16_weights), &weights->bf16_weights) != 0 ||
            ama10_ocl_set_arg(o->decode_bf16, 1u, sizeof(o->master),
                &o->master) != 0 ||
            ama10_ocl_set_arg(o->decode_bf16, 2u, sizeof(total), &total) != 0 ||
            ama10_ocl_launch_1d(ctx, o->decode_bf16, (size_t)total, local) != 0)
            goto fail;
        if (ama10_ocl_set_arg(o->decode_bf16, 0u,
                sizeof(target_weights->bf16_weights),
                &target_weights->bf16_weights) != 0 ||
            ama10_ocl_set_arg(o->decode_bf16, 1u,
                sizeof(o->target_master), &o->target_master) != 0 ||
            ama10_ocl_set_arg(o->decode_bf16, 2u, sizeof(total), &total) != 0 ||
            ama10_ocl_launch_1d(ctx, o->decode_bf16,
                                (size_t)total, local) != 0) goto fail;
    }
    o->initialized = 1;
    if (ama10_ocl_finish(ctx) != 0) goto fail;
    return 0;
fail:
    ama10_core_joint_optimizer_destroy(o);
    return -2;
}

int ama10_core_joint_optimizer_zero_grad(
    ama10_core_joint_optimizer_t *o) {
    if (!o || !o->initialized || !o->ctx || !o->ctx->initialized ||
        !o->gradient || o->target_update_pending) return -1;
    if (ama10_ocl_zero(o->ctx, o->gradient, 0u, o->state_array_bytes) != 0)
        return -2;
    memset(o->active, 0, sizeof(o->active));
    return 0;
}

int ama10_core_joint_optimizer_gradient_view(
    ama10_core_joint_optimizer_t *o,
    uint32_t tensor_id,
    uint16_t layer,
    ama10_core_joint_gradient_view_t *out) {
    size_t index;
    const ama10_core_tensor_desc_t *d;
    if (!o || !o->initialized || o->target_update_pending || !out ||
        core_joint_descriptor_index(o, tensor_id, layer, &index) != 0)
        return -1;
    d = &o->descriptors[index];
    out->buffer = o->gradient;
    out->element_offset = o->element_offsets[index];
    out->elements = d->elements;
    out->rank = d->rank;
    memcpy(out->dims, d->dims, sizeof(out->dims));
    return 0;
}

int ama10_core_joint_optimizer_store_tensor(
    ama10_core_joint_optimizer_t *o,
    uint32_t tensor_id,
    uint16_t layer) {
    size_t index;
    if (!o || !o->initialized || o->target_update_pending ||
        core_joint_descriptor_index(o, tensor_id, layer, &index) != 0)
        return -1;
    o->active[index / 64u] |= UINT64_C(1) << (index % 64u);
    return 0;
}

int ama10_core_joint_optimizer_apply(
    ama10_core_joint_optimizer_t *o,
    float learning_rate,
    float weight_decay) {
    const float beta1 = 0.9f, beta2 = 0.999f, epsilon = 1.0e-8f;
    uint64_t next_step;
    float bias1, bias2;
    int *host_status = NULL;
    size_t local;
    int has_active = 0;
    if (!o || !o->initialized || !o->ctx || !o->ctx->initialized ||
        !o->weights || !o->weights->bf16_weights ||
        !o->target_weights || !o->target_weights->bf16_weights ||
        o->weights->payload_bytes != AMA10_CORE_WEIGHT_BYTES ||
        o->target_weights->payload_bytes != o->weights->payload_bytes ||
        o->weights->seed != o->target_weights->seed ||
        ama10_core_manifest_validate(&o->weights->manifest) != 0 ||
        ama10_core_manifest_validate(&o->target_weights->manifest) != 0 ||
        o->weights->manifest.tensor_count != o->tensor_count ||
        memcmp(o->weights->manifest.table_sha256,
               o->target_weights->manifest.table_sha256, 32u) != 0 ||
        memcmp(o->descriptors, o->weights->manifest.tensors,
               o->tensor_count * sizeof(o->descriptors[0])) != 0 ||
        !isfinite(learning_rate) || learning_rate <= 0.0f ||
        !isfinite(weight_decay) || weight_decay < 0.0f ||
        o->step == UINT64_MAX || o->target_update_pending ||
        core_joint_local(o->ctx, &local) != 0 ||
        !core_joint_buffer_has(o->ctx, o->weights->bf16_weights,
                               (size_t)o->weights->payload_bytes) ||
        !core_joint_buffer_has(o->ctx, o->target_weights->bf16_weights,
                               (size_t)o->target_weights->payload_bytes)) return -1;
    for (size_t i = 0u; i < o->tensor_count; ++i)
        if ((o->active[i / 64u] & (UINT64_C(1) << (i % 64u))) != 0u) {
            has_active = 1;
            break;
        }
    if (!has_active) return 0;
    next_step = o->step + 1u;
    bias1 = 1.0f - powf(beta1, (float)next_step);
    bias2 = 1.0f - powf(beta2, (float)next_step);
    if (!(bias1 > 0.0f) || !(bias2 > 0.0f) ||
        !isfinite(bias1) || !isfinite(bias2)) return -2;
    if (ama10_ocl_zero(o->ctx, o->validation_status, 0u,
                       o->status_bytes) != 0) return -3;
    for (size_t i = 0u; i < o->tensor_count; ++i) {
        const ama10_core_tensor_desc_t *d = &o->descriptors[i];
        uint32_t sid = (uint32_t)i;
        uint64_t base = o->element_offsets[i], n = d->elements;
        if ((o->active[i / 64u] & (UINT64_C(1) << (i % 64u))) == 0u) continue;
        if (ama10_ocl_set_arg(o->validate_update, 0u, sizeof(o->master),
                &o->master) != 0 ||
            ama10_ocl_set_arg(o->validate_update, 1u, sizeof(o->moment1),
                &o->moment1) != 0 ||
            ama10_ocl_set_arg(o->validate_update, 2u, sizeof(o->moment2),
                &o->moment2) != 0 ||
            ama10_ocl_set_arg(o->validate_update, 3u, sizeof(o->gradient),
                &o->gradient) != 0 ||
            ama10_ocl_set_arg(o->validate_update, 4u,
                sizeof(o->validation_status), &o->validation_status) != 0 ||
            ama10_ocl_set_arg(o->validate_update, 5u, sizeof(base), &base) != 0 ||
            ama10_ocl_set_arg(o->validate_update, 6u, sizeof(n), &n) != 0 ||
            ama10_ocl_set_arg(o->validate_update, 7u, sizeof(sid), &sid) != 0 ||
            ama10_ocl_set_arg(o->validate_update, 8u, sizeof(learning_rate),
                &learning_rate) != 0 ||
            ama10_ocl_set_arg(o->validate_update, 9u, sizeof(weight_decay),
                &weight_decay) != 0 ||
            ama10_ocl_set_arg(o->validate_update, 10u, sizeof(beta1), &beta1) != 0 ||
            ama10_ocl_set_arg(o->validate_update, 11u, sizeof(beta2), &beta2) != 0 ||
            ama10_ocl_set_arg(o->validate_update, 12u, sizeof(epsilon), &epsilon) != 0 ||
            ama10_ocl_set_arg(o->validate_update, 13u, sizeof(bias1), &bias1) != 0 ||
            ama10_ocl_set_arg(o->validate_update, 14u, sizeof(bias2), &bias2) != 0 ||
            ama10_ocl_launch_1d(o->ctx, o->validate_update,
                                (size_t)n, local) != 0) return -4;
    }
    host_status = (int *)calloc(o->tensor_count, sizeof(int));
    if (!host_status || ama10_ocl_finish(o->ctx) != 0 ||
        ama10_ocl_d2h(o->ctx, host_status, o->validation_status, 0u,
                      o->status_bytes) != 0) {
        free(host_status);
        return -5;
    }
    for (size_t i = 0u; i < o->tensor_count; ++i)
        if (host_status[i] != 0) {
            free(host_status);
            return -6;
        }
    free(host_status);
    for (size_t i = 0u; i < o->tensor_count; ++i) {
        const ama10_core_tensor_desc_t *d = &o->descriptors[i];
        uint64_t fbase = o->element_offsets[i];
        uint64_t wbase = o->payload_offsets[i];
        uint64_t n = d->elements;
        if ((o->active[i / 64u] & (UINT64_C(1) << (i % 64u))) == 0u) continue;
        if (ama10_ocl_set_arg(o->adamw_write_bf16, 0u,
                sizeof(o->master), &o->master) != 0 ||
            ama10_ocl_set_arg(o->adamw_write_bf16, 1u,
                sizeof(o->moment1), &o->moment1) != 0 ||
            ama10_ocl_set_arg(o->adamw_write_bf16, 2u,
                sizeof(o->moment2), &o->moment2) != 0 ||
            ama10_ocl_set_arg(o->adamw_write_bf16, 3u,
                sizeof(o->gradient), &o->gradient) != 0 ||
            ama10_ocl_set_arg(o->adamw_write_bf16, 4u,
                sizeof(o->weights->bf16_weights), &o->weights->bf16_weights) != 0 ||
            ama10_ocl_set_arg(o->adamw_write_bf16, 5u, sizeof(fbase), &fbase) != 0 ||
            ama10_ocl_set_arg(o->adamw_write_bf16, 6u, sizeof(wbase), &wbase) != 0 ||
            ama10_ocl_set_arg(o->adamw_write_bf16, 7u, sizeof(n), &n) != 0 ||
            ama10_ocl_set_arg(o->adamw_write_bf16, 8u, sizeof(next_step),
                &next_step) != 0 ||
            ama10_ocl_set_arg(o->adamw_write_bf16, 9u, sizeof(learning_rate),
                &learning_rate) != 0 ||
            ama10_ocl_set_arg(o->adamw_write_bf16, 10u, sizeof(weight_decay),
                &weight_decay) != 0 ||
            ama10_ocl_set_arg(o->adamw_write_bf16, 11u, sizeof(beta1), &beta1) != 0 ||
            ama10_ocl_set_arg(o->adamw_write_bf16, 12u, sizeof(beta2), &beta2) != 0 ||
            ama10_ocl_set_arg(o->adamw_write_bf16, 13u, sizeof(epsilon), &epsilon) != 0 ||
            ama10_ocl_set_arg(o->adamw_write_bf16, 14u, sizeof(bias1), &bias1) != 0 ||
            ama10_ocl_set_arg(o->adamw_write_bf16, 15u, sizeof(bias2), &bias2) != 0 ||
            ama10_ocl_launch_1d(o->ctx, o->adamw_write_bf16,
                                (size_t)n, local) != 0) return -7;
    }
    if (ama10_ocl_finish(o->ctx) != 0) return -8;
    o->step = next_step;
    o->target_update_pending = 1;
    return 0;
}

int ama10_core_joint_optimizer_update_target_ema(
    ama10_core_joint_optimizer_t *o, float beta) {
    int *host_status = NULL;
    size_t local;
    if (!o || !o->initialized || !o->ctx || !o->ctx->initialized ||
        !o->target_update_pending || !o->target_weights ||
        !o->target_weights->bf16_weights || !o->weights ||
        !isfinite(beta) || beta < 0.0f || beta > 1.0f ||
        o->target_weights->payload_bytes != AMA10_CORE_WEIGHT_BYTES ||
        o->weights->payload_bytes != o->target_weights->payload_bytes ||
        ama10_core_manifest_validate(&o->target_weights->manifest) != 0 ||
        !core_joint_buffer_has(o->ctx, o->target_weights->bf16_weights,
            (size_t)o->target_weights->payload_bytes) ||
        core_joint_local(o->ctx, &local) != 0) return -1;
    if (ama10_ocl_zero(o->ctx, o->validation_status, 0u,
                       o->status_bytes) != 0) return -2;
    for (size_t i = 0u; i < o->tensor_count; ++i) {
        const ama10_core_tensor_desc_t *d = &o->descriptors[i];
        uint32_t sid = (uint32_t)i;
        uint64_t base = o->element_offsets[i], n = d->elements;
        if ((o->active[i / 64u] & (UINT64_C(1) << (i % 64u))) == 0u) continue;
        if (ama10_ocl_set_arg(o->validate_target_ema, 0u,
                sizeof(o->target_master), &o->target_master) != 0 ||
            ama10_ocl_set_arg(o->validate_target_ema, 1u,
                sizeof(o->master), &o->master) != 0 ||
            ama10_ocl_set_arg(o->validate_target_ema, 2u,
                sizeof(o->validation_status), &o->validation_status) != 0 ||
            ama10_ocl_set_arg(o->validate_target_ema, 3u,
                sizeof(base), &base) != 0 ||
            ama10_ocl_set_arg(o->validate_target_ema, 4u, sizeof(n), &n) != 0 ||
            ama10_ocl_set_arg(o->validate_target_ema, 5u,
                sizeof(sid), &sid) != 0 ||
            ama10_ocl_set_arg(o->validate_target_ema, 6u,
                sizeof(beta), &beta) != 0 ||
            ama10_ocl_launch_1d(o->ctx, o->validate_target_ema,
                                (size_t)n, local) != 0) return -3;
    }
    host_status = (int *)calloc(o->tensor_count, sizeof(int));
    if (!host_status || ama10_ocl_finish(o->ctx) != 0 ||
        ama10_ocl_d2h(o->ctx, host_status, o->validation_status, 0u,
                      o->status_bytes) != 0) {
        free(host_status);
        return -4;
    }
    for (size_t i = 0u; i < o->tensor_count; ++i)
        if (host_status[i] != 0) {
            free(host_status);
            return -5;
        }
    free(host_status);
    for (size_t i = 0u; i < o->tensor_count; ++i) {
        const ama10_core_tensor_desc_t *d = &o->descriptors[i];
        uint64_t base = o->element_offsets[i];
        uint64_t payload = o->payload_offsets[i];
        uint64_t n = d->elements;
        if ((o->active[i / 64u] & (UINT64_C(1) << (i % 64u))) == 0u) continue;
        if (ama10_ocl_set_arg(o->target_ema_write_bf16, 0u,
                sizeof(o->target_master), &o->target_master) != 0 ||
            ama10_ocl_set_arg(o->target_ema_write_bf16, 1u,
                sizeof(o->master), &o->master) != 0 ||
            ama10_ocl_set_arg(o->target_ema_write_bf16, 2u,
                sizeof(o->target_weights->bf16_weights),
                &o->target_weights->bf16_weights) != 0 ||
            ama10_ocl_set_arg(o->target_ema_write_bf16, 3u,
                sizeof(base), &base) != 0 ||
            ama10_ocl_set_arg(o->target_ema_write_bf16, 4u,
                sizeof(payload), &payload) != 0 ||
            ama10_ocl_set_arg(o->target_ema_write_bf16, 5u,
                sizeof(n), &n) != 0 ||
            ama10_ocl_set_arg(o->target_ema_write_bf16, 6u,
                sizeof(beta), &beta) != 0 ||
            ama10_ocl_launch_1d(o->ctx, o->target_ema_write_bf16,
                                (size_t)n, local) != 0) return -6;
    }
    if (ama10_ocl_finish(o->ctx) != 0) return -7;
    o->target_update_pending = 0;
    return 0;
}

static uint16_t core_joint_host_to_bf16(float x) {
    uint32_t bits;
    memcpy(&bits, &x, sizeof(bits));
    bits += UINT32_C(0x7fff) + ((bits >> 16) & 1u);
    return (uint16_t)(bits >> 16);
}

static float core_joint_host_from_bf16(uint16_t x) {
    uint32_t bits = (uint32_t)x << 16;
    float value;
    memcpy(&value, &bits, sizeof(value));
    return value;
}

static float core_joint_reference_adam(float p, float *m, float *v,
                                       float g, uint64_t step,
                                       float lr, float wd) {
    const float b1 = 0.9f, b2 = 0.999f, eps = 1.0e-8f;
    float bias1, bias2, mh, vh;
    *m = b1 * *m + (1.0f - b1) * g;
    *v = b2 * *v + (1.0f - b2) * g * g;
    bias1 = 1.0f - powf(b1, (float)step);
    bias2 = 1.0f - powf(b2, (float)step);
    mh = *m / bias1;
    vh = *v / bias2;
    return p - lr * (mh / (sqrtf(vh) + eps) + wd * p);
}

static int core_joint_find_manifest_desc(const ama10_core_manifest_t *m,
                                         uint32_t id, uint16_t layer,
                                         const ama10_core_tensor_desc_t **out) {
    if (!m || !out) return -1;
    *out = NULL;
    for (uint32_t i = 0u; i < m->tensor_count; ++i)
        if (m->tensors[i].tensor_id == id && m->tensors[i].layer == layer) {
            if (*out) return -2;
            *out = &m->tensors[i];
        }
    return *out ? 0 : -3;
}

int ama10_core_joint_optimizer_self_test(
    ama10_ocl_ctx_t *ctx, double *out_max_abs_error,
    uint64_t *out_peak_extra_bytes) {
    ama10_core_manifest_t manifest;
    ama10_core_device_weights_t weights, target_weights;
    ama10_core_joint_optimizer_t opt;
    const ama10_core_tensor_desc_t *token_desc, *image_desc;
    const ama10_core_tensor_desc_t *wout_desc, *ffn_desc, *edge_desc;
    uint16_t token_before, image_canary, wout_before, ffn_canary, edge_before;
    uint16_t token_after, image_after, wout_after, ffn_after, edge_after;
    uint16_t target_token_after, target_image_after, target_wout_after;
    uint16_t target_ffn_after, target_edge_after;
    uint32_t token_index, wout_index;
    uint64_t live0 = 0u, peak0 = 0u;
    double max_error = 0.0;
    float token_m = 0.0f, token_v = 0.0f;
    float wout_m = 0.0f, wout_v = 0.0f;
    float token_expected, wout_expected;
    float token_initial = 0.25f, image_initial = 1.0f;
    float wout_initial = 0.5f, ffn_initial = 0.75f, edge_initial = -0.625f;
    const float token_gradient = 0.5f;
    ama10_core_joint_gradient_view_t token_view, wout_view;
    int result = -1, stage = 0, captured = 0;
    memset(&weights, 0, sizeof(weights));
    memset(&target_weights, 0, sizeof(target_weights));
    memset(&opt, 0, sizeof(opt));
    if (out_max_abs_error) *out_max_abs_error = 0.0;
    if (out_peak_extra_bytes) *out_peak_extra_bytes = 0u;
    if (!ctx || !ctx->initialized ||
        ama10_core_manifest_build(&manifest) != 0) goto done;
    live0 = ctx->live_bytes;
    peak0 = ctx->peak_bytes;
    captured = 1;
    weights.manifest = manifest;
    weights.payload_bytes = manifest.payload_bytes;
    weights.seed = UINT64_C(0x414d55354a4f494e);
    weights.bf16_weights = ama10_ocl_alloc(ctx, (size_t)weights.payload_bytes);
    target_weights.manifest = manifest;
    target_weights.payload_bytes = weights.payload_bytes;
    target_weights.seed = weights.seed;
    target_weights.bf16_weights = ama10_ocl_alloc(ctx,
        (size_t)target_weights.payload_bytes);
    if (!weights.bf16_weights || !target_weights.bf16_weights ||
        ama10_ocl_zero(ctx, weights.bf16_weights,
            0u, (size_t)weights.payload_bytes) != 0 ||
        ama10_ocl_zero(ctx, target_weights.bf16_weights, 0u,
            (size_t)weights.payload_bytes) != 0) goto done;
    stage = 1;
    if (core_joint_find_manifest_desc(&manifest, AMA10_CORE_T_TOKEN_EMBED,
            AMA10_CORE_JOINT_GLOBAL_LAYER, &token_desc) != 0 ||
        core_joint_find_manifest_desc(&manifest, AMA10_CORE_T_IMAGE_STEM,
            AMA10_CORE_JOINT_GLOBAL_LAYER, &image_desc) != 0 ||
        core_joint_find_manifest_desc(&manifest,
            AMA10_CORE_T_LAYER_BASE + AMA10_CORE_L_WOUT, 0u, &wout_desc) != 0 ||
        core_joint_find_manifest_desc(&manifest,
            AMA10_CORE_T_LAYER_BASE + AMA10_CORE_L_FFN_UP, 0u, &ffn_desc) != 0 ||
        core_joint_find_manifest_desc(&manifest,
            AMA10_CORE_T_LAYER_BASE + AMA10_CORE_L_EDGE_BASE, 1u, &edge_desc) != 0)
        goto done;
    token_index = 0u;
    wout_index = 0u;
    token_before = core_joint_host_to_bf16(token_initial);
    image_canary = core_joint_host_to_bf16(image_initial);
    wout_before = core_joint_host_to_bf16(wout_initial);
    ffn_canary = core_joint_host_to_bf16(ffn_initial);
    edge_before = core_joint_host_to_bf16(edge_initial);
    if (token_desc->elements == 0u || image_desc->elements == 0u ||
        wout_desc->elements == 0u || ffn_desc->elements == 0u ||
        edge_desc->elements == 0u ||
        ama10_ocl_h2d(ctx, weights.bf16_weights,
            (size_t)((token_desc->offset - manifest.metadata_bytes) / 2u) * 2u,
            &token_before, sizeof(token_before)) != 0 ||
        ama10_ocl_h2d(ctx, weights.bf16_weights,
            (size_t)((image_desc->offset - manifest.metadata_bytes) / 2u) * 2u,
            &image_canary, sizeof(image_canary)) != 0 ||
        ama10_ocl_h2d(ctx, weights.bf16_weights,
            (size_t)((wout_desc->offset - manifest.metadata_bytes) / 2u) * 2u,
            &wout_before, sizeof(wout_before)) != 0 ||
        ama10_ocl_h2d(ctx, weights.bf16_weights,
            (size_t)((ffn_desc->offset - manifest.metadata_bytes) / 2u) * 2u,
            &ffn_canary, sizeof(ffn_canary)) != 0 ||
        ama10_ocl_h2d(ctx, weights.bf16_weights,
            (size_t)((edge_desc->offset - manifest.metadata_bytes) / 2u) * 2u,
            &edge_before, sizeof(edge_before)) != 0 ||
        ama10_ocl_h2d(ctx, target_weights.bf16_weights,
            (size_t)((token_desc->offset - manifest.metadata_bytes) / 2u) * 2u,
            &token_before, sizeof(token_before)) != 0 ||
        ama10_ocl_h2d(ctx, target_weights.bf16_weights,
            (size_t)((image_desc->offset - manifest.metadata_bytes) / 2u) * 2u,
            &image_canary, sizeof(image_canary)) != 0 ||
        ama10_ocl_h2d(ctx, target_weights.bf16_weights,
            (size_t)((wout_desc->offset - manifest.metadata_bytes) / 2u) * 2u,
            &wout_before, sizeof(wout_before)) != 0 ||
        ama10_ocl_h2d(ctx, target_weights.bf16_weights,
            (size_t)((ffn_desc->offset - manifest.metadata_bytes) / 2u) * 2u,
            &ffn_canary, sizeof(ffn_canary)) != 0 ||
        ama10_ocl_h2d(ctx, target_weights.bf16_weights,
            (size_t)((edge_desc->offset - manifest.metadata_bytes) / 2u) * 2u,
            &edge_before, sizeof(edge_before)) != 0 ||
        ama10_core_joint_optimizer_init(&opt, ctx, &weights,
                                         &target_weights) != 0 ||
        ama10_core_joint_optimizer_gradient_view(&opt,
            AMA10_CORE_T_TOKEN_EMBED, AMA10_CORE_JOINT_GLOBAL_LAYER,
            &token_view) != 0 ||
        ama10_core_joint_optimizer_gradient_view(&opt,
            AMA10_CORE_T_LAYER_BASE + AMA10_CORE_L_WOUT, 0u,
            &wout_view) != 0)
        goto done;
    stage = 2;
    if (token_index >= token_view.elements || wout_index >= wout_view.elements ||
        ama10_ocl_h2d(ctx, token_view.buffer,
            (size_t)(token_view.element_offset + token_index) * sizeof(float),
            &token_gradient, sizeof(token_gradient)) != 0 ||
        ama10_core_joint_optimizer_store_tensor(&opt,
            AMA10_CORE_T_TOKEN_EMBED, AMA10_CORE_JOINT_GLOBAL_LAYER) != 0 ||
        ama10_core_joint_optimizer_store_tensor(&opt,
            AMA10_CORE_T_LAYER_BASE + AMA10_CORE_L_WOUT, 0u) != 0 ||
        ama10_core_joint_optimizer_apply(&opt, 0.01f, 1.0f) != 0 ||
        ama10_core_joint_optimizer_zero_grad(&opt) != -1 ||
        ama10_ocl_d2h(ctx, &token_after, weights.bf16_weights,
            (size_t)((token_desc->offset - manifest.metadata_bytes) / 2u) * 2u,
            sizeof(token_after)) != 0 ||
        ama10_ocl_d2h(ctx, &image_after, weights.bf16_weights,
            (size_t)((image_desc->offset - manifest.metadata_bytes) / 2u) * 2u,
            sizeof(image_after)) != 0 ||
        ama10_ocl_d2h(ctx, &wout_after, weights.bf16_weights,
            (size_t)((wout_desc->offset - manifest.metadata_bytes) / 2u) * 2u,
            sizeof(wout_after)) != 0 ||
        ama10_ocl_d2h(ctx, &ffn_after, weights.bf16_weights,
            (size_t)((ffn_desc->offset - manifest.metadata_bytes) / 2u) * 2u,
            sizeof(ffn_after)) != 0 ||
        ama10_ocl_d2h(ctx, &edge_after, weights.bf16_weights,
            (size_t)((edge_desc->offset - manifest.metadata_bytes) / 2u) * 2u,
            sizeof(edge_after)) != 0 ||
        ama10_core_joint_optimizer_update_target_ema(&opt, 0.5f) != 0 ||
        ama10_ocl_d2h(ctx, &target_token_after, target_weights.bf16_weights,
            (size_t)((token_desc->offset - manifest.metadata_bytes) / 2u) * 2u,
            sizeof(target_token_after)) != 0 ||
        ama10_ocl_d2h(ctx, &target_image_after, target_weights.bf16_weights,
            (size_t)((image_desc->offset - manifest.metadata_bytes) / 2u) * 2u,
            sizeof(target_image_after)) != 0 ||
        ama10_ocl_d2h(ctx, &target_wout_after, target_weights.bf16_weights,
            (size_t)((wout_desc->offset - manifest.metadata_bytes) / 2u) * 2u,
            sizeof(target_wout_after)) != 0 ||
        ama10_ocl_d2h(ctx, &target_ffn_after, target_weights.bf16_weights,
            (size_t)((ffn_desc->offset - manifest.metadata_bytes) / 2u) * 2u,
            sizeof(target_ffn_after)) != 0 ||
        ama10_ocl_d2h(ctx, &target_edge_after, target_weights.bf16_weights,
            (size_t)((edge_desc->offset - manifest.metadata_bytes) / 2u) * 2u,
            sizeof(target_edge_after)) != 0) goto done;
    token_expected = core_joint_reference_adam(
        core_joint_host_from_bf16(token_before), &token_m, &token_v,
        token_gradient, 1u, 0.01f, 1.0f);
    wout_expected = core_joint_reference_adam(
        core_joint_host_from_bf16(wout_before), &wout_m, &wout_v,
        0.0f, 1u, 0.01f, 1.0f);
    if (token_after != core_joint_host_to_bf16(token_expected) ||
        wout_after != core_joint_host_to_bf16(wout_expected) ||
        image_after != image_canary || ffn_after != ffn_canary ||
        edge_after != edge_before ||
        target_token_after != core_joint_host_to_bf16(
            0.5f * core_joint_host_from_bf16(token_before) +
            0.5f * token_expected) ||
        target_wout_after != core_joint_host_to_bf16(
            0.5f * core_joint_host_from_bf16(wout_before) +
            0.5f * wout_expected) || target_image_after != image_canary ||
        target_ffn_after != ffn_canary || target_edge_after != edge_before)
        goto done;
    stage = 3;
    if (ama10_core_joint_optimizer_zero_grad(&opt) != 0 ||
        opt.active[0] != 0u || opt.active[1] != 0u || opt.active[2] != 0u)
        goto done;
    {
        float gradient_probe = 1.0f;
        float master_probe = 0.0f, m_probe = 0.0f, v_probe = 0.0f;
        float got_gradient = -1.0f;
        if (ama10_ocl_d2h(ctx, &got_gradient, opt.gradient,
                (size_t)token_view.element_offset * sizeof(float),
                sizeof(got_gradient)) != 0 || got_gradient != 0.0f ||
            ama10_ocl_d2h(ctx, &master_probe, opt.master,
                (size_t)token_view.element_offset * sizeof(float),
                sizeof(master_probe)) != 0 ||
            ama10_ocl_d2h(ctx, &m_probe, opt.moment1,
                (size_t)token_view.element_offset * sizeof(float),
                sizeof(m_probe)) != 0 ||
            ama10_ocl_d2h(ctx, &v_probe, opt.moment2,
                (size_t)token_view.element_offset * sizeof(float),
                sizeof(v_probe)) != 0 || !isfinite(master_probe) ||
            !isfinite(m_probe) || !isfinite(v_probe)) goto done;
        (void)gradient_probe;
    }
    if (out_max_abs_error) *out_max_abs_error = max_error;
    if (out_peak_extra_bytes && ctx->peak_bytes > peak0)
        *out_peak_extra_bytes = ctx->peak_bytes - peak0;
    fprintf(stdout, "[CORE-JOINT-OPT-SELFTEST] PASS tensors=%u state_bytes=%llu active_zero=1 inactive_preserved=1\n",
            (unsigned)opt.tensor_count,
            (unsigned long long)(opt.state_array_bytes * 4u));
    result = 0;
done:
    if (result != 0)
        fprintf(stderr, "[CORE-JOINT-OPT-SELFTEST] failed stage=%d\n", stage);
    if (ctx && ctx->initialized) (void)ama10_ocl_finish(ctx);
    ama10_core_joint_optimizer_destroy(&opt);
    if (ctx && weights.bf16_weights)
        (void)ama10_ocl_free(ctx, &weights.bf16_weights,
                             (size_t)weights.payload_bytes);
    if (ctx && target_weights.bf16_weights)
        (void)ama10_ocl_free(ctx, &target_weights.bf16_weights,
                             (size_t)target_weights.payload_bytes);
    if (ctx && captured && ctx->live_bytes != live0) result = -2;
    return result;
}
