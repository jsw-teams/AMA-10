#include "ama10_core_input_projection_vjp.h"

#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CORE_IP_RMS_EPS 1.0e-6
#define CORE_IP_FORWARD_MAX_ABS_ERROR 1.0e-3

static const char core_ip_vjp_source[] =
"__kernel void core_ip_rms_fwd(__global const float*x,__global float*y,uint batch,uint width,__local float*part){uint lid=get_local_id(0),ls=get_local_size(0),b=get_group_id(0);if(b>=batch)return;float ss=0.0f;for(uint d=lid;d<width;d+=ls){float v=x[(ulong)b*width+d];ss=fma(v,v,ss);}part[lid]=ss;barrier(CLK_LOCAL_MEM_FENCE);for(uint s=ls>>1;s;s>>=1){if(lid<s)part[lid]+=part[lid+s];barrier(CLK_LOCAL_MEM_FENCE);}float inv=rsqrt(part[0]/(float)width+1.0e-6f);for(uint d=lid;d<width;d+=ls)y[(ulong)b*width+d]=x[(ulong)b*width+d]*inv;}\n"
"__kernel void core_ip_rms_bwd(__global const float*x,__global const float*dn,__global float*dx,uint batch,uint width,__local float*part){uint lid=get_local_id(0),ls=get_local_size(0),b=get_group_id(0);if(b>=batch)return;float ss=0.0f;for(uint d=lid;d<width;d+=ls){float v=x[(ulong)b*width+d];ss=fma(v,v,ss);}part[lid]=ss;barrier(CLK_LOCAL_MEM_FENCE);for(uint s=ls>>1;s;s>>=1){if(lid<s)part[lid]+=part[lid+s];barrier(CLK_LOCAL_MEM_FENCE);}float inv=rsqrt(part[0]/(float)width+1.0e-6f),dotv=0.0f;for(uint d=lid;d<width;d+=ls)dotv=fma(dn[(ulong)b*width+d],x[(ulong)b*width+d],dotv);part[lid]=dotv;barrier(CLK_LOCAL_MEM_FENCE);for(uint s=ls>>1;s;s>>=1){if(lid<s)part[lid]+=part[lid+s];barrier(CLK_LOCAL_MEM_FENCE);}dotv=part[0];float inv3=inv*inv*inv;for(uint d=lid;d<width;d+=ls){ulong q=(ulong)b*width+d;dx[q]=inv*dn[q]-x[q]*inv3*dotv/(float)width;}}\n";

static int core_ip_mul_size(size_t a, size_t b, size_t *out) {
    if (!out || (b != 0u && a > SIZE_MAX / b)) return -1;
    *out = a * b;
    return 0;
}

static int core_ip_buffer_has(ama10_ocl_ctx_t *ctx, ama10_cl_mem_t mem,
                               size_t required) {
    size_t actual = 0u;
    int cl_status = 0;
    return mem != NULL &&
           ama10_ocl_mem_size(ctx, mem, &actual, &cl_status) == 0 &&
           cl_status == 0 && actual >= required;
}

static int core_ip_local_size(const ama10_ocl_ctx_t *ctx, size_t *out_local) {
    size_t n;
    if (!ctx || !out_local || ctx->info.max_wg_size == 0u) return -1;
    n = ctx->info.max_wg_size < 256u ? ctx->info.max_wg_size : 256u;
    if (n > 128u) n = 128u;
    else if (n > 64u) n = 64u;
    else if (n > 32u) n = 32u;
    else if (n > 16u) n = 16u;
    else if (n > 8u) n = 8u;
    else if (n > 4u) n = 4u;
    else if (n > 2u) n = 2u;
    if (n == 0u || n > SIZE_MAX / sizeof(float) ||
        ctx->info.local_mem_bytes < n * sizeof(float)) return -1;
    *out_local = n;
    return 0;
}

static int core_ip_find_weight(const ama10_core_device_weights_t *weights,
                                uint32_t layer, uint64_t *out_elem_offset,
                                size_t *out_end_bytes) {
    uint32_t wanted_id;
    if (!weights || !out_elem_offset || !out_end_bytes ||
        layer >= AMA10_CORE_LAYERS || layer > (UINT32_MAX - 0x10000u -
        AMA10_CORE_L_WIN) / 16u) return -1;
    wanted_id = 0x10000u + layer * 16u + AMA10_CORE_L_WIN;
    for (uint32_t i = 0u; i < weights->manifest.tensor_count; ++i) {
        const ama10_core_tensor_desc_t *d = &weights->manifest.tensors[i];
        uint64_t payload_offset;
        if (d->tensor_id != wanted_id || d->layer != layer) continue;
        if (d->dtype != AMA10_CORE_DTYPE_BF16 || d->rank != 2u ||
            d->dims[0] != AMA10_CORE_NODES ||
            d->dims[1] != AMA10_CORE_WIDTH ||
            d->elements != (uint64_t)AMA10_CORE_NODES * AMA10_CORE_WIDTH ||
            d->elements > UINT64_MAX / 2u || d->bytes != d->elements * 2u ||
            d->offset < weights->manifest.metadata_bytes ||
            d->offset > UINT64_MAX - d->bytes || (d->offset & 1u) != 0u)
            return -2;
        payload_offset = d->offset - weights->manifest.metadata_bytes;
        if ((payload_offset & 1u) != 0u || payload_offset > SIZE_MAX ||
            payload_offset / 2u > SIZE_MAX || d->bytes > SIZE_MAX - (size_t)payload_offset)
            return -2;
        *out_elem_offset = payload_offset / 2u;
        *out_end_bytes = (size_t)payload_offset + (size_t)d->bytes;
        if ((uint64_t)*out_end_bytes > weights->payload_bytes) return -2;
        return 0;
    }
    return -3;
}

static int core_ip_launch_rms(ama10_core_input_projection_vjp_t *vjp,
                               ama10_cl_kernel_t kernel,
                               ama10_cl_mem_t hidden, ama10_cl_mem_t norm,
                               uint32_t batch, uint32_t width, size_t local,
                               int backward, ama10_cl_mem_t d_norm,
                               ama10_cl_mem_t d_hidden) {
    if ((size_t)batch > SIZE_MAX / local ||
        ama10_ocl_set_arg(kernel, 0u, sizeof(hidden), &hidden) != 0 ||
        ama10_ocl_set_arg(kernel, 1u,
            backward ? sizeof(d_norm) : sizeof(norm), backward ? &d_norm : &norm) != 0)
        return -1;
    if (backward && ama10_ocl_set_arg(kernel, 2u, sizeof(d_hidden), &d_hidden) != 0)
        return -1;
    if (ama10_ocl_set_arg(kernel, backward ? 3u : 2u, sizeof(batch), &batch) != 0 ||
        ama10_ocl_set_arg(kernel, backward ? 4u : 3u, sizeof(width), &width) != 0 ||
        ama10_ocl_set_arg(kernel, backward ? 5u : 4u, local * sizeof(float), NULL) != 0)
        return -1;
    return ama10_ocl_launch_1d(vjp->ctx, kernel, (size_t)batch * local, local);
}

int ama10_core_input_projection_vjp_init(
    ama10_core_input_projection_vjp_t *vjp,
    ama10_ocl_ctx_t *ctx, ama10_ocl_kernels_t *gemm,
    uint32_t batch_capacity) {
    size_t elems, bytes, max_alloc, local;
    if (!vjp || !ctx || !ctx->initialized || !gemm || batch_capacity == 0u ||
        batch_capacity > (uint32_t)INT_MAX ||
        core_ip_mul_size((size_t)batch_capacity, AMA10_CORE_WIDTH, &elems) != 0 ||
        core_ip_mul_size(elems, sizeof(float), &bytes) != 0 ||
        core_ip_local_size(ctx, &local) != 0) return -1;
    max_alloc = (size_t)ctx->info.max_mem_alloc_bytes;
    if (bytes > max_alloc || bytes > SIZE_MAX / 2u) return -1;
    memset(vjp, 0, sizeof(*vjp));
    vjp->ctx = ctx;
    vjp->gemm = gemm;
    vjp->batch_capacity = batch_capacity;
    vjp->hidden_bytes = bytes;
    if (ama10_ocl_build_program(ctx, core_ip_vjp_source, NULL, &vjp->program) != 0 ||
        ama10_ocl_create_kernel(vjp->program, "core_ip_rms_fwd", &vjp->rmsnorm_fwd) != 0 ||
        ama10_ocl_create_kernel(vjp->program, "core_ip_rms_bwd", &vjp->rmsnorm_bwd) != 0)
        goto fail;
    vjp->norm = ama10_ocl_alloc(ctx, bytes);
    vjp->d_norm = ama10_ocl_alloc(ctx, bytes);
    if (!vjp->norm || !vjp->d_norm) goto fail;
    vjp->initialized = 1;
    return 0;
fail:
    ama10_core_input_projection_vjp_destroy(vjp);
    return -2;
}

void ama10_core_input_projection_vjp_destroy(
    ama10_core_input_projection_vjp_t *vjp) {
    if (!vjp) return;
    if (vjp->ctx) {
        ama10_ocl_free(vjp->ctx, &vjp->norm, vjp->hidden_bytes);
        ama10_ocl_free(vjp->ctx, &vjp->d_norm, vjp->hidden_bytes);
    }
    if (vjp->rmsnorm_fwd) ama10_ocl_release_kernel(vjp->rmsnorm_fwd);
    if (vjp->rmsnorm_bwd) ama10_ocl_release_kernel(vjp->rmsnorm_bwd);
    if (vjp->program) ama10_ocl_release_program(vjp->program);
    memset(vjp, 0, sizeof(*vjp));
}

int ama10_core_input_projection_vjp_compute(
    ama10_core_input_projection_vjp_t *vjp,
    const ama10_core_device_weights_t *weights,
    uint32_t layer, uint32_t batch,
    ama10_cl_mem_t hidden, ama10_cl_mem_t d_projection,
    const ama10_core_input_projection_vjp_grads_t *out_grads) {
    uint64_t weight_offset;
    size_t weight_end, hbytes, zbytes, wgrad_bytes, local;
    uint32_t width = AMA10_CORE_WIDTH;
    ama10_ocl_ctx_t *ctx;
    if (!vjp || !vjp->initialized || !weights || !out_grads || batch == 0u ||
        batch > vjp->batch_capacity || batch > (uint32_t)INT_MAX ||
        layer >= AMA10_CORE_LAYERS || !hidden || !d_projection ||
        !out_grads->w_in || !out_grads->hidden) return -1;
    ctx = vjp->ctx;
    if (!ctx || !ctx->initialized || !weights->bf16_weights ||
        weights->payload_bytes != AMA10_CORE_WEIGHT_BYTES ||
        ama10_core_manifest_validate(&weights->manifest) != 0 ||
        core_ip_find_weight(weights, layer, &weight_offset, &weight_end) != 0)
        return -2;
    if (core_ip_mul_size((size_t)batch, AMA10_CORE_WIDTH, &hbytes) != 0 ||
        core_ip_mul_size(hbytes, sizeof(float), &hbytes) != 0 ||
        core_ip_mul_size((size_t)batch, AMA10_CORE_NODES, &zbytes) != 0 ||
        core_ip_mul_size(zbytes, sizeof(float), &zbytes) != 0 ||
        core_ip_mul_size((size_t)AMA10_CORE_NODES * AMA10_CORE_WIDTH,
                         sizeof(float), &wgrad_bytes) != 0 ||
        core_ip_local_size(ctx, &local) != 0) return -3;
    if (!core_ip_buffer_has(ctx, weights->bf16_weights, weight_end) ||
        !core_ip_buffer_has(ctx, hidden, hbytes) ||
        !core_ip_buffer_has(ctx, d_projection, zbytes) ||
        !core_ip_buffer_has(ctx, out_grads->w_in, wgrad_bytes) ||
        !core_ip_buffer_has(ctx, out_grads->hidden, hbytes)) return -3;
    if (weights->bf16_weights == hidden || weights->bf16_weights == d_projection ||
        weights->bf16_weights == out_grads->w_in || weights->bf16_weights == out_grads->hidden ||
        hidden == out_grads->w_in || hidden == out_grads->hidden ||
        d_projection == out_grads->w_in || d_projection == out_grads->hidden ||
        out_grads->w_in == out_grads->hidden || hidden == vjp->norm ||
        hidden == vjp->d_norm || d_projection == vjp->norm ||
        d_projection == vjp->d_norm || out_grads->w_in == vjp->norm ||
        out_grads->w_in == vjp->d_norm || out_grads->hidden == vjp->norm ||
        out_grads->hidden == vjp->d_norm || weights->bf16_weights == vjp->norm ||
        weights->bf16_weights == vjp->d_norm || vjp->norm == vjp->d_norm)
        return -3;

    if (core_ip_launch_rms(vjp, vjp->rmsnorm_fwd, hidden, vjp->norm,
                           batch, width, local, 0, NULL, NULL) != 0 ||
        ama10_ocl_sgemm(ctx, vjp->gemm, 1, 0, (int)AMA10_CORE_NODES,
            (int)AMA10_CORE_WIDTH, (int)batch, 1.0f, d_projection, 0,
            (int)AMA10_CORE_NODES, vjp->norm, 0, (int)AMA10_CORE_WIDTH,
            0.0f, out_grads->w_in, 0, (int)AMA10_CORE_WIDTH) != 0 ||
        ama10_ocl_bgemm_f32_bf16(ctx, vjp->gemm, 0, 0, (int)batch,
            (int)AMA10_CORE_WIDTH, (int)AMA10_CORE_NODES, 1.0f,
            d_projection, 0, (int)AMA10_CORE_NODES,
            weights->bf16_weights, (size_t)weight_offset,
            (int)AMA10_CORE_WIDTH, 0.0f, vjp->d_norm, 0,
            (int)AMA10_CORE_WIDTH) != 0 ||
        core_ip_launch_rms(vjp, vjp->rmsnorm_bwd, hidden, NULL,
                           batch, width, local, 1, vjp->d_norm,
                           out_grads->hidden) != 0)
        return -4;
    return 0;
}

int ama10_core_input_projection_vjp_forward(
    ama10_core_input_projection_vjp_t *vjp,
    const ama10_core_device_weights_t *weights,
    uint32_t layer, uint32_t batch,
    ama10_cl_mem_t hidden, ama10_cl_mem_t z) {
    uint64_t weight_offset;
    size_t weight_end, hbytes, zbytes, local;
    uint32_t width = AMA10_CORE_WIDTH;
    ama10_ocl_ctx_t *ctx;
    if (!vjp || !vjp->initialized || !weights || batch == 0u ||
        batch > vjp->batch_capacity || batch > (uint32_t)INT_MAX ||
        layer >= AMA10_CORE_LAYERS || !hidden || !z) return -1;
    ctx = vjp->ctx;
    if (!ctx || !ctx->initialized || !weights->bf16_weights ||
        weights->payload_bytes != AMA10_CORE_WEIGHT_BYTES ||
        ama10_core_manifest_validate(&weights->manifest) != 0 ||
        core_ip_find_weight(weights, layer, &weight_offset, &weight_end) != 0)
        return -2;
    if (core_ip_mul_size((size_t)batch, AMA10_CORE_WIDTH, &hbytes) != 0 ||
        core_ip_mul_size(hbytes, sizeof(float), &hbytes) != 0 ||
        core_ip_mul_size((size_t)batch, AMA10_CORE_NODES, &zbytes) != 0 ||
        core_ip_mul_size(zbytes, sizeof(float), &zbytes) != 0 ||
        core_ip_local_size(ctx, &local) != 0) return -3;
    if (!core_ip_buffer_has(ctx, weights->bf16_weights, weight_end) ||
        !core_ip_buffer_has(ctx, hidden, hbytes) ||
        !core_ip_buffer_has(ctx, z, zbytes)) return -3;
    if (weights->bf16_weights == hidden || weights->bf16_weights == z ||
        hidden == z || weights->bf16_weights == vjp->norm ||
        weights->bf16_weights == vjp->d_norm || hidden == vjp->norm ||
        hidden == vjp->d_norm || z == vjp->norm || z == vjp->d_norm ||
        vjp->norm == vjp->d_norm) return -3;
    if (core_ip_launch_rms(vjp, vjp->rmsnorm_fwd, hidden, vjp->norm,
                           batch, width, local, 0, NULL, NULL) != 0 ||
        ama10_ocl_bgemm_f32_bf16(ctx, vjp->gemm, 0, 1, (int)batch,
            (int)AMA10_CORE_NODES, (int)AMA10_CORE_WIDTH, 1.0f,
            vjp->norm, 0u, (int)AMA10_CORE_WIDTH,
            weights->bf16_weights, (size_t)weight_offset,
            (int)AMA10_CORE_WIDTH, 0.0f, z, 0u,
            (int)AMA10_CORE_NODES) != 0) return -4;
    return 0;
}

static uint64_t core_ip_rng(uint64_t *state) {
    uint64_t x = *state;
    x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
    *state = x;
    return x * UINT64_C(2685821657736338717);
}

static uint16_t core_ip_to_bf16(float value) {
    uint32_t bits;
    memcpy(&bits, &value, sizeof(bits));
    bits += UINT32_C(0x7fff) + ((bits >> 16) & 1u);
    return (uint16_t)(bits >> 16);
}

static float core_ip_from_bf16(uint16_t value) {
    uint32_t bits = (uint32_t)value << 16;
    float result;
    memcpy(&result, &bits, sizeof(result));
    return result;
}

static double core_ip_group_error(const float *got, const double *reference,
                                   size_t count) {
    double max_abs = 0.0, scale = 0.0;
    for (size_t i = 0u; i < count; ++i) {
        double error = fabs((double)got[i] - reference[i]);
        if (error > max_abs) max_abs = error;
        if (fabs(reference[i]) > scale) scale = fabs(reference[i]);
    }
    if (scale < 1.0e-12) scale = 1.0e-12;
    return max_abs / scale;
}

static int core_ip_reference(uint32_t batch, const float *hidden,
                              const float *weight, const float *d_projection,
                              double *z_projection, double *d_weight,
                              double *d_hidden) {
    const size_t width = AMA10_CORE_WIDTH, nodes = AMA10_CORE_NODES;
    double *norm = NULL, *d_norm = NULL;
    int result = -1;
    norm = (double *)malloc((size_t)batch * width * sizeof(double));
    d_norm = (double *)calloc((size_t)batch * width, sizeof(double));
    if (!norm || !d_norm) goto done;
    memset(d_weight, 0, nodes * width * sizeof(double));
    memset(z_projection, 0, (size_t)batch * nodes * sizeof(double));
    for (uint32_t b = 0u; b < batch; ++b) {
        double ss = 0.0;
        for (size_t d = 0u; d < width; ++d) {
            double x = (double)hidden[(size_t)b * width + d];
            ss += x * x;
        }
        {
            double inv = 1.0 / sqrt(ss / (double)width + CORE_IP_RMS_EPS);
            for (size_t d = 0u; d < width; ++d)
                norm[(size_t)b * width + d] =
                    (double)hidden[(size_t)b * width + d] * inv;
        }
    }
    for (uint32_t b = 0u; b < batch; ++b)
        for (size_t n = 0u; n < nodes; ++n) {
            double sum = 0.0;
            for (size_t d = 0u; d < width; ++d)
                sum += (double)weight[n * width + d] * norm[(size_t)b * width + d];
            z_projection[(size_t)b * nodes + n] = sum;
        }
    for (size_t n = 0u; n < nodes; ++n) {
        for (size_t d = 0u; d < width; ++d) {
            for (uint32_t b = 0u; b < batch; ++b) {
                double dz = (double)d_projection[(size_t)b * nodes + n];
                d_weight[n * width + d] += dz * norm[(size_t)b * width + d];
                d_norm[(size_t)b * width + d] +=
                    (double)d_projection[(size_t)b * nodes + n] *
                    (double)weight[n * width + d];
            }
        }
    }
    for (uint32_t b = 0u; b < batch; ++b) {
        double ss = 0.0, dot = 0.0;
        double inv, inv3;
        for (size_t d = 0u; d < width; ++d) {
            double x = (double)hidden[(size_t)b * width + d];
            ss += x * x;
            dot += d_norm[(size_t)b * width + d] * x;
        }
        inv = 1.0 / sqrt(ss / (double)width + CORE_IP_RMS_EPS);
        inv3 = inv * inv * inv;
        for (size_t d = 0u; d < width; ++d) {
            double x = (double)hidden[(size_t)b * width + d];
            d_hidden[(size_t)b * width + d] = inv * d_norm[(size_t)b * width + d] -
                x * inv3 * dot / (double)width;
        }
    }
    result = 0;
done:
    free(norm);
    free(d_norm);
    return result;
}

static double core_ip_objective(uint32_t batch, const float *hidden,
                                const float *weight, const float *d_projection) {
    const size_t width = AMA10_CORE_WIDTH, nodes = AMA10_CORE_NODES;
    double objective = 0.0;
    for (uint32_t b = 0u; b < batch; ++b) {
        double ss = 0.0;
        for (size_t d = 0u; d < width; ++d) {
            double x = hidden[(size_t)b * width + d];
            ss += x * x;
        }
        {
            double inv = 1.0 / sqrt(ss / (double)width + CORE_IP_RMS_EPS);
            for (size_t n = 0u; n < nodes; ++n) {
                double z = 0.0;
                for (size_t d = 0u; d < width; ++d)
                    z += (double)weight[n * width + d] *
                         ((double)hidden[(size_t)b * width + d] * inv);
                objective += (double)d_projection[(size_t)b * nodes + n] * z;
            }
        }
    }
    return objective;
}

int ama10_core_input_projection_vjp_self_test(
    ama10_ocl_ctx_t *ctx, ama10_ocl_kernels_t *gemm,
    double *out_max_relative_error, uint64_t *out_peak_extra_bytes) {
    enum { BATCH = 2 };
    ama10_core_input_projection_vjp_t vjp;
    ama10_core_manifest_t manifest;
    ama10_core_device_weights_t weights;
    ama10_core_input_projection_vjp_grads_t grads;
    const ama10_core_tensor_desc_t *win_desc = NULL;
    const size_t width = AMA10_CORE_WIDTH, nodes = AMA10_CORE_NODES;
    const size_t hcount = BATCH * width, wcount = nodes * width;
    const size_t zcount = BATCH * nodes;
    const size_t hbytes = hcount * sizeof(float), wbytes = wcount * sizeof(float);
    const size_t zbytes = zcount * sizeof(float);
    size_t weight_test_bytes = 0u;
    uint64_t weight_offset = 0u, rng = UINT64_C(0x4f1bbcdc1234567);
    float *host_weight = NULL, *host_hidden = NULL, *host_dz = NULL;
    float *got_z = NULL, *got_dw = NULL, *got_dx = NULL;
    double *ref_z = NULL, *ref_dw = NULL, *ref_dx = NULL;
    uint16_t *payload = NULL;
    ama10_cl_mem_t d_weights = NULL, d_hidden = NULL, d_dz = NULL;
    ama10_cl_mem_t d_z = NULL, d_dw = NULL, d_dx = NULL;
    uint64_t peak_before = ctx ? ctx->peak_bytes : 0u;
    double max_rel = 0.0, fd_max = 0.0, z_max_abs = 0.0, z_scale = 0.0;
    int stage = 0, result = -1;
    memset(&vjp, 0, sizeof(vjp));
    memset(&manifest, 0, sizeof(manifest));
    memset(&weights, 0, sizeof(weights));
    memset(&grads, 0, sizeof(grads));
    if (!ctx || !ctx->initialized || !gemm ||
        ama10_core_manifest_build(&manifest) != 0) goto done;
    for (uint32_t i = 0u; i < manifest.tensor_count; ++i) {
        const ama10_core_tensor_desc_t *d = &manifest.tensors[i];
        if (d->tensor_id == 0x10000u + AMA10_CORE_L_WIN && d->layer == 0u) {
            win_desc = d;
            break;
        }
    }
    if (!win_desc || win_desc->offset < manifest.metadata_bytes) goto done;
    weight_offset = (win_desc->offset - manifest.metadata_bytes) / 2u;
    if (((win_desc->offset - manifest.metadata_bytes) & 1u) != 0u ||
        win_desc->bytes > SIZE_MAX - (size_t)(win_desc->offset - manifest.metadata_bytes))
        goto done;
    weight_test_bytes = (size_t)(win_desc->offset - manifest.metadata_bytes) +
                        (size_t)win_desc->bytes;
    host_weight = (float *)malloc(wbytes);
    host_hidden = (float *)malloc(hbytes);
    host_dz = (float *)malloc(zbytes);
    got_z = (float *)malloc(zbytes);
    got_dw = (float *)malloc(wbytes);
    got_dx = (float *)malloc(hbytes);
    ref_z = (double *)malloc(zcount * sizeof(double));
    ref_dw = (double *)malloc(wcount * sizeof(double));
    ref_dx = (double *)malloc(hcount * sizeof(double));
    payload = (uint16_t *)calloc(weight_test_bytes / sizeof(uint16_t), sizeof(uint16_t));
    if (!host_weight || !host_hidden || !host_dz || !got_z || !got_dw ||
        !got_dx || !ref_z || !ref_dw || !ref_dx || !payload) goto done;
    for (size_t i = 0u; i < wcount; ++i) {
        float x = (((float)(core_ip_rng(&rng) >> 40) / 16777216.0f) - 0.5f) * 0.08f;
        uint16_t bf16 = core_ip_to_bf16(x);
        host_weight[i] = core_ip_from_bf16(bf16);
        payload[(size_t)weight_offset + i] = bf16;
    }
    for (size_t i = 0u; i < hcount; ++i)
        host_hidden[i] = (((float)(core_ip_rng(&rng) >> 40) / 16777216.0f) - 0.5f) * 1.2f;
    for (size_t i = 0u; i < zcount; ++i)
        host_dz[i] = (((float)(core_ip_rng(&rng) >> 40) / 16777216.0f) - 0.5f) * 0.08f;
    d_weights = ama10_ocl_alloc(ctx, weight_test_bytes);
    d_hidden = ama10_ocl_alloc(ctx, hbytes);
    d_dz = ama10_ocl_alloc(ctx, zbytes);
    d_z = ama10_ocl_alloc(ctx, zbytes);
    d_dw = ama10_ocl_alloc(ctx, wbytes);
    d_dx = ama10_ocl_alloc(ctx, hbytes);
    if (!d_weights || !d_hidden || !d_dz || !d_z || !d_dw || !d_dx ||
        ama10_ocl_h2d(ctx, d_weights, 0u, payload, weight_test_bytes) != 0 ||
        ama10_ocl_h2d(ctx, d_hidden, 0u, host_hidden, hbytes) != 0 ||
        ama10_ocl_h2d(ctx, d_dz, 0u, host_dz, zbytes) != 0) goto done;
    weights.bf16_weights = d_weights;
    weights.payload_bytes = AMA10_CORE_WEIGHT_BYTES;
    weights.manifest = manifest;
    if (ama10_core_input_projection_vjp_init(&vjp, ctx, gemm, BATCH) != 0) goto done;
    grads.w_in = d_dw;
    grads.hidden = d_dx;
    stage = 1;
    if (ama10_core_input_projection_vjp_compute(&vjp, &weights, 0u, BATCH,
            d_hidden, d_dz, &grads) != 0 || ama10_ocl_finish(ctx) != 0 ||
        ama10_ocl_d2h(ctx, got_dw, d_dw, 0u, wbytes) != 0 ||
        ama10_ocl_d2h(ctx, got_dx, d_dx, 0u, hbytes) != 0 ||
        ama10_core_input_projection_vjp_forward(&vjp, &weights, 0u, BATCH,
            d_hidden, d_z) != 0 || ama10_ocl_finish(ctx) != 0 ||
        ama10_ocl_d2h(ctx, got_z, d_z, 0u, zbytes) != 0) goto done;
    stage = 2;
    if (core_ip_reference(BATCH, host_hidden, host_weight, host_dz,
                          ref_z, ref_dw, ref_dx) != 0) goto done;
    for (size_t i = 0u; i < zcount; ++i) {
        double error = fabs((double)got_z[i] - ref_z[i]);
        if (error > z_max_abs) z_max_abs = error;
        if (fabs(ref_z[i]) > z_scale) z_scale = fabs(ref_z[i]);
    }
    {
        double e_w = core_ip_group_error(got_dw, ref_dw, wcount);
        double e_x = core_ip_group_error(got_dx, ref_dx, hcount);
        double e_z = z_max_abs / fmax(z_scale, 1.0e-12);
        max_rel = e_w > e_x ? e_w : e_x;
        if (e_z > max_rel) max_rel = e_z;
        fprintf(stdout, "[CORE-INPUT-PROJ-FWD] max_abs_error=%.8g tolerance=%.8g normalized=%.8g\n",
                z_max_abs, CORE_IP_FORWARD_MAX_ABS_ERROR, e_z);
        fprintf(stdout, "[CORE-INPUT-VJP-REF] w_in=%.8g hidden=%.8g eps=%.1e\n",
                e_w, e_x, CORE_IP_RMS_EPS);
    }
    stage = 3;
    {
        const double eps = 1.0e-2;
        const size_t wi = 17u * nodes + 23u;
        const size_t xi = 83u;
        double plus, minus, fd, denom, rel;
        float old = host_weight[wi];
        host_weight[wi] = old + (float)eps;
        plus = core_ip_objective(BATCH, host_hidden, host_weight, host_dz);
        host_weight[wi] = old - (float)eps;
        minus = core_ip_objective(BATCH, host_hidden, host_weight, host_dz);
        host_weight[wi] = old;
        fd = (plus - minus) / (2.0 * eps);
        denom = fmax(1.0e-5, fmax(fabs(fd), fabs((double)got_dw[wi])));
        rel = fabs(fd - (double)got_dw[wi]) / denom;
        if (rel > fd_max) fd_max = rel;
        fprintf(stdout, "[CORE-INPUT-VJP-FD] group=w_in index=%zu analytic=%.9g fd=%.9g rel=%.6g\n",
                wi, (double)got_dw[wi], fd, rel);
        old = host_hidden[xi];
        host_hidden[xi] = old + (float)eps;
        plus = core_ip_objective(BATCH, host_hidden, host_weight, host_dz);
        host_hidden[xi] = old - (float)eps;
        minus = core_ip_objective(BATCH, host_hidden, host_weight, host_dz);
        host_hidden[xi] = old;
        fd = (plus - minus) / (2.0 * eps);
        denom = fmax(1.0e-5, fmax(fabs(fd), fabs((double)got_dx[xi])));
        rel = fabs(fd - (double)got_dx[xi]) / denom;
        if (rel > fd_max) fd_max = rel;
        fprintf(stdout, "[CORE-INPUT-VJP-FD] group=hidden index=%zu analytic=%.9g fd=%.9g rel=%.6g\n",
                xi, (double)got_dx[xi], fd, rel);
        if (fd_max > max_rel) max_rel = fd_max;
        fprintf(stdout, "[CORE-INPUT-VJP-FD] max_relative_error=%.6g\n", fd_max);
    }
    if (out_max_relative_error) *out_max_relative_error = max_rel;
    if (out_peak_extra_bytes)
        *out_peak_extra_bytes = ctx->peak_bytes >= peak_before ?
            ctx->peak_bytes - peak_before : 0u;
    fprintf(stdout, "[CORE-INPUT-VJP-SELFTEST] max_relative_error=%.6g batch=%u layer=0\n",
            max_rel, (unsigned)BATCH);
    result = max_rel <= 3.0e-3 &&
             z_max_abs <= CORE_IP_FORWARD_MAX_ABS_ERROR ? 0 : -4;
done:
    if (result != 0)
        fprintf(stderr, "[CORE-INPUT-VJP-SELFTEST] failed stage=%d result=%d\n", stage, result);
    if (ctx) {
        if (d_dx) ama10_ocl_free(ctx, &d_dx, hbytes);
        if (d_dw) ama10_ocl_free(ctx, &d_dw, wbytes);
        if (d_z) ama10_ocl_free(ctx, &d_z, zbytes);
        if (d_dz) ama10_ocl_free(ctx, &d_dz, zbytes);
        if (d_hidden) ama10_ocl_free(ctx, &d_hidden, hbytes);
        if (d_weights) ama10_ocl_free(ctx, &d_weights, weight_test_bytes);
        ama10_core_input_projection_vjp_destroy(&vjp);
    }
    free(host_weight); free(host_hidden); free(host_dz);
    free(got_z); free(got_dw); free(got_dx);
    free(ref_z); free(ref_dw); free(ref_dx); free(payload);
    return result;
}
