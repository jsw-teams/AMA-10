#include "ama10_core_modality_heads.h"

#include <limits.h>
#include <math.h>
#include <string.h>

static const char core_modality_heads_source[] =
"__kernel void core_mh_huber(__global const float *prediction,"
"__global const float *target,__global const uint *row_mask,"
"__global float *d_prediction,__global float *terms,uint rows,uint width){"
"ulong i=get_global_id(0),count=(ulong)rows*(ulong)width;"
"if(i>=count)return;uint row=(uint)(i/(ulong)width);"
"float p=prediction[i],t=target[i],d=p-t;"
"if(!isfinite(p)||!isfinite(t)||!isfinite(d)){terms[i]=as_float(0x7fc00000u);"
"d_prediction[i]=0.0f;return;}"
"if(row_mask[row]==0u){terms[i]=0.0f;d_prediction[i]=0.0f;return;}"
"float a=fabs(d);if(a<=1.0f){terms[i]=0.5f*d*d;d_prediction[i]=d;}"
"else{terms[i]=a-0.5f;d_prediction[i]=(d<0.0f)?-1.0f:1.0f;}}\n"
"__kernel void core_mh_reduce(__global const float *terms,"
"__global const uint *row_mask,uint rows,uint width,"
"__global float *loss,__global float *gradient_scale){"
"if(get_global_id(0)!=0)return;ulong count=(ulong)rows*(ulong)width;"
"ulong valid_rows=0;float sum=0.0f;uint invalid=0u;"
"for(uint r=0;r<rows;r++)if(row_mask[r]!=0u)valid_rows++;"
"for(ulong i=0;i<count;i++){float v=terms[i];"
"if(!isfinite(v))invalid=1u;else sum+=v;}"
"if(valid_rows==0u||invalid||!isfinite(sum)){loss[0]=as_float(0x7fc00000u);"
"gradient_scale[0]=0.0f;}else{float denom=(float)valid_rows*(float)width;"
"loss[0]=sum/denom;gradient_scale[0]=1.0f/denom;}}\n"
"__kernel void core_mh_scale_gradient(__global float *gradient,"
"__global const uint *row_mask,uint rows,uint width,"
"__global const float *scale){ulong i=get_global_id(0);"
"ulong count=(ulong)rows*(ulong)width;if(i>=count)return;"
"uint row=(uint)(i/(ulong)width);gradient[i]=row_mask[row]?"
"gradient[i]*scale[0]:0.0f;}\n"
"__kernel void core_mh_validate(__global const float *d_hidden,"
"__global const float *d_head,__global float *flags,ulong hidden_count,"
"ulong head_count,ulong count){ulong i=get_global_id(0);if(i>=count)return;"
"uint bad=0u;if(i<hidden_count&&!isfinite(d_hidden[i]))bad=1u;"
"if(i<head_count&&!isfinite(d_head[i]))bad=1u;flags[i]=(float)bad;}\n"
"__kernel void core_mh_validate_reduce(__global const float *flags,"
"ulong count,__global float *status){if(get_global_id(0)!=0)return;"
"float sum=0.0f;for(ulong i=0;i<count;i++)sum+=flags[i];status[0]=sum;}\n";

static int mh_mul_size(size_t a, size_t b, size_t *out) {
    if (!out || (b && a > SIZE_MAX / b)) return -1;
    *out = a * b;
    return 0;
}

static int mh_local_size(ama10_ocl_ctx_t *ctx, size_t *out_local) {
    size_t local;
    if (!ctx || !out_local || !ctx->info.max_wg_size) return -1;
    local = ctx->info.max_wg_size < 128u ? ctx->info.max_wg_size : 128u;
    while (local && (local & (local - 1u))) local &= local - 1u;
    if (!local) return -1;
    *out_local = local;
    return 0;
}

static int mh_buffer_has(ama10_ocl_ctx_t *ctx, ama10_cl_mem_t mem,
                         size_t needed) {
    size_t actual = 0u;
    int status = 0;
    return mem && ama10_ocl_mem_size(ctx, mem, &actual, &status) == 0 &&
           status == 0 && actual >= needed;
}

static int mh_unique(const ama10_cl_mem_t *buffers, size_t count) {
    for (size_t i = 0u; i < count; ++i) {
        if (!buffers[i]) return 0;
        for (size_t j = 0u; j < i; ++j)
            if (buffers[i] == buffers[j]) return 0;
    }
    return 1;
}

static int mh_output_width(uint32_t tensor_id, uint32_t *out_width) {
    if (!out_width) return -1;
    switch (tensor_id) {
        case AMA10_CORE_T_IMAGE_FLOW: *out_width = 192u; return 0;
        case AMA10_CORE_T_AUDIO_OUTPUT: *out_width = 80u; return 0;
        case AMA10_CORE_T_PHYSICAL_OUTPUT:
            *out_width = AMA10_CORE_PHYSICAL_TARGETS; return 0;
        case AMA10_CORE_T_AUDIO_SPECTRUM:
            *out_width = AMA10_CORE_AUDIO_SPECTRUM_WIDTH; return 0;
        default: return -1;
    }
}

static int mh_find_tensor(const ama10_core_device_weights_t *weights,
                          uint32_t tensor_id, uint32_t width,
                          const ama10_core_tensor_desc_t **out_desc,
                          size_t *out_weight_offset) {
    if (!weights || !out_desc || !out_weight_offset || !weights->bf16_weights ||
        weights->payload_bytes != weights->manifest.payload_bytes ||
        weights->payload_bytes > SIZE_MAX ||
        ama10_core_manifest_validate(&weights->manifest) != 0) return -1;
    for (uint32_t i = 0u; i < weights->manifest.tensor_count; ++i) {
        const ama10_core_tensor_desc_t *desc = &weights->manifest.tensors[i];
        uint64_t payload_offset;
        if (desc->tensor_id != tensor_id || desc->layer != UINT16_MAX) continue;
        if (desc->dtype != AMA10_CORE_DTYPE_BF16 || desc->rank != 2u ||
            desc->dims[0] != AMA10_CORE_WIDTH || desc->dims[1] != width ||
            desc->elements != (uint64_t)AMA10_CORE_WIDTH * width ||
            desc->elements > UINT64_MAX / 2u || desc->bytes != desc->elements * 2u ||
            desc->offset < weights->manifest.metadata_bytes ||
            (desc->offset & 1u) != 0u || desc->offset > UINT64_MAX - desc->bytes)
            return -2;
        payload_offset = desc->offset - weights->manifest.metadata_bytes;
        if ((payload_offset & 1u) != 0u || payload_offset > SIZE_MAX ||
            payload_offset / 2u > SIZE_MAX || payload_offset > weights->payload_bytes ||
            desc->bytes > weights->payload_bytes - payload_offset)
            return -2;
        *out_desc = desc;
        *out_weight_offset = (size_t)(payload_offset / 2u);
        return 0;
    }
    return -3;
}

static int mh_reserve(ama10_core_modality_heads_t *heads, size_t elements) {
    size_t bytes, max_alloc;
    ama10_cl_mem_t next_prediction = NULL, next_terms = NULL;
    if (!heads || !heads->ctx || !elements ||
        mh_mul_size(elements, sizeof(float), &bytes) != 0) return -1;
    max_alloc = heads->ctx->info.max_mem_alloc_bytes > SIZE_MAX ? SIZE_MAX :
                (size_t)heads->ctx->info.max_mem_alloc_bytes;
    if (bytes > max_alloc) return -1;
    if (elements <= heads->element_capacity) return 0;
    next_prediction = ama10_ocl_alloc(heads->ctx, bytes);
    next_terms = ama10_ocl_alloc(heads->ctx, bytes);
    if (!next_prediction || !next_terms) {
        if (next_prediction) ama10_ocl_free(heads->ctx, &next_prediction, bytes);
        if (next_terms) ama10_ocl_free(heads->ctx, &next_terms, bytes);
        return -2;
    }
    if (heads->d_prediction)
        ama10_ocl_free(heads->ctx, &heads->d_prediction,
                       heads->element_capacity * sizeof(float));
    if (heads->terms)
        ama10_ocl_free(heads->ctx, &heads->terms,
                       heads->element_capacity * sizeof(float));
    heads->d_prediction = next_prediction;
    heads->terms = next_terms;
    heads->element_capacity = elements;
    return 0;
}

int ama10_core_modality_heads_init(ama10_core_modality_heads_t *heads,
                                  ama10_ocl_ctx_t *ctx,
                                  ama10_ocl_kernels_t *gemm) {
    if (!heads || !ctx || !ctx->initialized || !gemm) return -1;
    memset(heads, 0, sizeof(*heads));
    heads->ctx = ctx;
    heads->gemm = gemm;
    if (ama10_ocl_build_program(ctx, core_modality_heads_source, NULL,
                                &heads->program) != 0 ||
        ama10_ocl_create_kernel(heads->program, "core_mh_huber",
                                &heads->huber) != 0 ||
        ama10_ocl_create_kernel(heads->program, "core_mh_reduce",
                                &heads->reduce) != 0 ||
        ama10_ocl_create_kernel(heads->program, "core_mh_scale_gradient",
                                &heads->scale_gradient) != 0 ||
        ama10_ocl_create_kernel(heads->program, "core_mh_validate",
                                &heads->validate) != 0 ||
        ama10_ocl_create_kernel(heads->program, "core_mh_validate_reduce",
                                &heads->validate_reduce) != 0) {
        ama10_core_modality_heads_destroy(heads);
        return -2;
    }
    heads->device_loss = ama10_ocl_alloc(ctx, sizeof(float));
    heads->gradient_scale = ama10_ocl_alloc(ctx, sizeof(float));
    if (!heads->device_loss || !heads->gradient_scale) {
        ama10_core_modality_heads_destroy(heads);
        return -2;
    }
    heads->initialized = 1;
    return 0;
}

void ama10_core_modality_heads_destroy(ama10_core_modality_heads_t *heads) {
    if (!heads) return;
    if (heads->ctx) {
        if (heads->d_prediction)
            ama10_ocl_free(heads->ctx, &heads->d_prediction,
                           heads->element_capacity * sizeof(float));
        if (heads->terms)
            ama10_ocl_free(heads->ctx, &heads->terms,
                           heads->element_capacity * sizeof(float));
        if (heads->device_loss)
            ama10_ocl_free(heads->ctx, &heads->device_loss, sizeof(float));
        if (heads->gradient_scale)
            ama10_ocl_free(heads->ctx, &heads->gradient_scale, sizeof(float));
    }
    if (heads->huber) ama10_ocl_release_kernel(heads->huber);
    if (heads->reduce) ama10_ocl_release_kernel(heads->reduce);
    if (heads->scale_gradient)
        ama10_ocl_release_kernel(heads->scale_gradient);
    if (heads->validate) ama10_ocl_release_kernel(heads->validate);
    if (heads->validate_reduce)
        ama10_ocl_release_kernel(heads->validate_reduce);
    if (heads->program) ama10_ocl_release_program(heads->program);
    memset(heads, 0, sizeof(*heads));
}

int ama10_core_modality_heads_compute(
    ama10_core_modality_heads_t *heads,
    const ama10_core_device_weights_t *weights,
    uint32_t tensor_id,
    uint32_t batch,
    uint32_t time,
    ama10_cl_mem_t hidden,
    ama10_cl_mem_t target,
    ama10_cl_mem_t row_mask,
    ama10_cl_mem_t prediction,
    ama10_cl_mem_t d_hidden,
    ama10_cl_mem_t d_head,
    float *out_loss,
    uint32_t *out_tensor_id) {
    const ama10_core_tensor_desc_t *desc = NULL;
    ama10_cl_mem_t all_buffers[11];
    size_t weight_offset, hidden_count, target_count, mask_count;
    size_t hidden_bytes, target_bytes, mask_bytes, weight_bytes;
    size_t elements, capacity_elements, local, work;
    uint64_t rows64;
    uint32_t width, rows;
    float host_loss = 0.0f, host_status = 0.0f;
    int rc;

    if (!heads || !heads->initialized || !heads->ctx ||
        !heads->ctx->initialized || !heads->gemm || !weights || !batch ||
        !time || batch > (uint32_t)INT_MAX || time > (uint32_t)INT_MAX ||
        !hidden || !target || !row_mask || !prediction || !d_hidden ||
        !d_head || !out_loss || !out_tensor_id ||
        mh_output_width(tensor_id, &width) != 0) return -1;
    rows64 = (uint64_t)batch * (uint64_t)time;
    if (rows64 == 0u || rows64 > INT_MAX || rows64 > UINT32_MAX ||
        rows64 > SIZE_MAX / AMA10_CORE_WIDTH ||
        rows64 > SIZE_MAX / width) return -2;
    rows = (uint32_t)rows64;
    hidden_count = (size_t)rows * AMA10_CORE_WIDTH;
    target_count = (size_t)rows * width;
    mask_count = rows;
    if (mh_mul_size(hidden_count, sizeof(float), &hidden_bytes) != 0 ||
        mh_mul_size(target_count, sizeof(float), &target_bytes) != 0 ||
        mh_mul_size(mask_count, sizeof(uint32_t), &mask_bytes) != 0 ||
        mh_mul_size((size_t)AMA10_CORE_WIDTH, width, &elements) != 0 ||
        mh_mul_size(elements, sizeof(float), &weight_bytes) != 0)
        return -2;
    capacity_elements = target_count;
    if (hidden_count > capacity_elements) capacity_elements = hidden_count;
    if (elements > capacity_elements) capacity_elements = elements;
    rc = mh_find_tensor(weights, tensor_id, width, &desc, &weight_offset);
    if (rc != 0) return -2;
    if (!mh_buffer_has(heads->ctx, weights->bf16_weights,
                       (size_t)weights->payload_bytes) ||
        !mh_buffer_has(heads->ctx, hidden, hidden_bytes) ||
        !mh_buffer_has(heads->ctx, target, target_bytes) ||
        !mh_buffer_has(heads->ctx, row_mask, mask_bytes) ||
        !mh_buffer_has(heads->ctx, prediction, target_bytes) ||
        !mh_buffer_has(heads->ctx, d_hidden, hidden_bytes) ||
        !mh_buffer_has(heads->ctx, d_head, weight_bytes)) return -3;
    all_buffers[0] = weights->bf16_weights;
    all_buffers[1] = hidden;
    all_buffers[2] = target;
    all_buffers[3] = row_mask;
    all_buffers[4] = prediction;
    all_buffers[5] = d_hidden;
    all_buffers[6] = d_head;
    if (!mh_unique(all_buffers, 7u) ||
        mh_reserve(heads, capacity_elements) != 0 ||
        mh_local_size(heads->ctx, &local) != 0) return -3;
    all_buffers[7] = heads->d_prediction;
    all_buffers[8] = heads->terms;
    all_buffers[9] = heads->device_loss;
    all_buffers[10] = heads->gradient_scale;
    if (!mh_unique(all_buffers, 11u)) return -3;

    if (ama10_ocl_bgemm_f32_bf16(heads->ctx, heads->gemm, 0, 0,
            (int)rows, (int)width, (int)AMA10_CORE_WIDTH, 1.0f,
            hidden, 0u, (int)AMA10_CORE_WIDTH, weights->bf16_weights,
            weight_offset, (int)width, 0.0f, prediction, 0u,
            (int)width) != 0) return -4;

    {
        uint32_t width_arg = width;
        if (ama10_ocl_set_arg(heads->huber, 0u, sizeof(prediction),
                &prediction) != 0 ||
            ama10_ocl_set_arg(heads->huber, 1u, sizeof(target), &target) != 0 ||
            ama10_ocl_set_arg(heads->huber, 2u, sizeof(row_mask), &row_mask) != 0 ||
            ama10_ocl_set_arg(heads->huber, 3u,
                sizeof(heads->d_prediction), &heads->d_prediction) != 0 ||
            ama10_ocl_set_arg(heads->huber, 4u, sizeof(heads->terms),
                &heads->terms) != 0 ||
            ama10_ocl_set_arg(heads->huber, 5u, sizeof(rows), &rows) != 0 ||
            ama10_ocl_set_arg(heads->huber, 6u, sizeof(width_arg), &width_arg) != 0)
            return -4;
        work = ((size_t)target_count + local - 1u) / local * local;
        if (ama10_ocl_launch_1d(heads->ctx, heads->huber, work, local) != 0)
            return -4;
    }
    {
        uint32_t width_arg = width;
        if (ama10_ocl_set_arg(heads->reduce, 0u, sizeof(heads->terms),
                &heads->terms) != 0 ||
            ama10_ocl_set_arg(heads->reduce, 1u, sizeof(row_mask), &row_mask) != 0 ||
            ama10_ocl_set_arg(heads->reduce, 2u, sizeof(rows), &rows) != 0 ||
            ama10_ocl_set_arg(heads->reduce, 3u, sizeof(width_arg), &width_arg) != 0 ||
            ama10_ocl_set_arg(heads->reduce, 4u, sizeof(heads->device_loss),
                &heads->device_loss) != 0 ||
            ama10_ocl_set_arg(heads->reduce, 5u, sizeof(heads->gradient_scale),
                &heads->gradient_scale) != 0 ||
            ama10_ocl_launch_1d(heads->ctx, heads->reduce, 1u, 1u) != 0 ||
            ama10_ocl_finish(heads->ctx) != 0 ||
            ama10_ocl_d2h(heads->ctx, &host_loss, heads->device_loss, 0u,
                          sizeof(host_loss)) != 0 ||
            ama10_ocl_finish(heads->ctx) != 0) return -4;
    }
    if (!isfinite(host_loss)) return -5;
    {
        uint32_t width_arg = width;
        if (ama10_ocl_set_arg(heads->scale_gradient, 0u,
                sizeof(heads->d_prediction), &heads->d_prediction) != 0 ||
            ama10_ocl_set_arg(heads->scale_gradient, 1u, sizeof(row_mask),
                &row_mask) != 0 ||
            ama10_ocl_set_arg(heads->scale_gradient, 2u, sizeof(rows), &rows) != 0 ||
            ama10_ocl_set_arg(heads->scale_gradient, 3u, sizeof(width_arg),
                &width_arg) != 0 ||
            ama10_ocl_set_arg(heads->scale_gradient, 4u,
                sizeof(heads->gradient_scale), &heads->gradient_scale) != 0)
            return -4;
        work = ((size_t)target_count + local - 1u) / local * local;
        if (ama10_ocl_launch_1d(heads->ctx, heads->scale_gradient,
                                work, local) != 0) return -4;
    }
    if (ama10_ocl_bgemm_f32_bf16(heads->ctx, heads->gemm, 0, 1,
            (int)rows, (int)AMA10_CORE_WIDTH, (int)width, 1.0f,
            heads->d_prediction, 0u, (int)width, weights->bf16_weights,
            weight_offset, (int)width, 0.0f, d_hidden, 0u,
            (int)AMA10_CORE_WIDTH) != 0 ||
        ama10_ocl_sgemm(heads->ctx, heads->gemm, 1, 0,
            (int)AMA10_CORE_WIDTH, (int)width, (int)rows, 1.0f,
            hidden, 0u, (int)AMA10_CORE_WIDTH, heads->d_prediction, 0u,
            (int)width, 0.0f, d_head, 0u, (int)width) != 0 ||
        ama10_ocl_set_arg(heads->validate, 0u, sizeof(d_hidden), &d_hidden) != 0 ||
        ama10_ocl_set_arg(heads->validate, 1u, sizeof(d_head), &d_head) != 0 ||
        ama10_ocl_set_arg(heads->validate, 2u, sizeof(heads->terms),
            &heads->terms) != 0 ||
        ama10_ocl_set_arg(heads->validate, 3u, sizeof(hidden_count),
            &(uint64_t){(uint64_t)hidden_count}) != 0 ||
        ama10_ocl_set_arg(heads->validate, 4u, sizeof(elements),
            &(uint64_t){(uint64_t)elements}) != 0 ||
        ama10_ocl_set_arg(heads->validate, 5u, sizeof(capacity_elements),
            &(uint64_t){(uint64_t)capacity_elements}) != 0) return -4;
    work = ((capacity_elements + local - 1u) / local) * local;
    if (ama10_ocl_launch_1d(heads->ctx, heads->validate, work, local) != 0 ||
        ama10_ocl_set_arg(heads->validate_reduce, 0u, sizeof(heads->terms),
            &heads->terms) != 0 ||
        ama10_ocl_set_arg(heads->validate_reduce, 1u,
            sizeof(capacity_elements), &(uint64_t){(uint64_t)capacity_elements}) != 0 ||
        ama10_ocl_set_arg(heads->validate_reduce, 2u, sizeof(heads->device_loss),
            &heads->device_loss) != 0 ||
        ama10_ocl_launch_1d(heads->ctx, heads->validate_reduce, 1u, 1u) != 0 ||
        ama10_ocl_finish(heads->ctx) != 0 ||
        ama10_ocl_d2h(heads->ctx, &host_status, heads->device_loss, 0u,
                      sizeof(host_status)) != 0 ||
        ama10_ocl_finish(heads->ctx) != 0) return -4;
    if (!isfinite(host_status) || host_status != 0.0f) return -5;
    *out_loss = host_loss;
    *out_tensor_id = tensor_id;
    (void)desc;
    return 0;
}
