#include "ama10_core_residual_vjp.h"

#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const char core_vjp_source[] =
"inline float core_vjp_gelu(float x){return 0.5f*x*(1.0f+tanh(0.7978845608028654f*(x+0.044715f*x*x*x)));}\n"
"inline float core_vjp_gelu_grad(float x){float z=0.7978845608028654f*(x+0.044715f*x*x*x);float t=tanh(z);float dz=0.7978845608028654f*(1.0f+0.134145f*x*x);return 0.5f*(1.0f+t)+0.5f*x*(1.0f-t*t)*dz;}\n"
"__kernel void core_vjp_rms_fwd(__global const float*x,__global float*y,uint batch,uint width,__local float*part){uint lid=get_local_id(0),ls=get_local_size(0),b=get_group_id(0);if(b>=batch)return;float ss=0.0f;for(uint d=lid;d<width;d+=ls){float v=x[(ulong)b*width+d];ss=fma(v,v,ss);}part[lid]=ss;barrier(CLK_LOCAL_MEM_FENCE);for(uint s=ls>>1;s;s>>=1){if(lid<s)part[lid]+=part[lid+s];barrier(CLK_LOCAL_MEM_FENCE);}float inv=rsqrt(part[0]/(float)width+1.0e-6f);for(uint d=lid;d<width;d+=ls)y[(ulong)b*width+d]=x[(ulong)b*width+d]*inv;}\n"
"__kernel void core_vjp_rms_bwd(__global const float*x,__global const float*dn,__global const float*dy,__global float*dx,uint batch,uint width,__local float*part){uint lid=get_local_id(0),ls=get_local_size(0),b=get_group_id(0);if(b>=batch)return;float ss=0.0f;for(uint d=lid;d<width;d+=ls){float v=x[(ulong)b*width+d];ss=fma(v,v,ss);}part[lid]=ss;barrier(CLK_LOCAL_MEM_FENCE);for(uint s=ls>>1;s;s>>=1){if(lid<s)part[lid]+=part[lid+s];barrier(CLK_LOCAL_MEM_FENCE);}float inv=rsqrt(part[0]/(float)width+1.0e-6f),dotv=0.0f;for(uint d=lid;d<width;d+=ls)dotv=fma(dn[(ulong)b*width+d],x[(ulong)b*width+d],dotv);part[lid]=dotv;barrier(CLK_LOCAL_MEM_FENCE);for(uint s=ls>>1;s;s>>=1){if(lid<s)part[lid]+=part[lid+s];barrier(CLK_LOCAL_MEM_FENCE);}dotv=part[0];float inv3=inv*inv*inv;for(uint d=lid;d<width;d+=ls){ulong q=(ulong)b*width+d;dx[q]=dy[q]+inv*dn[q]-x[q]*inv3*dotv/(float)width;}}\n"
"__kernel void core_vjp_res_fwd(__global const float*x,__global const float*br,__global float*y,ulong n,float alpha){ulong i=get_global_id(0);if(i<n)y[i]=x[i]+alpha*tanh(br[i]);}\n"
"__kernel void core_vjp_res_bwd(__global const float*br,__global const float*dy,__global float*db,ulong n,float alpha){ulong i=get_global_id(0);if(i<n){float t=tanh(br[i]);db[i]=dy[i]*alpha*(1.0f-t*t);}}\n"
"__kernel void core_vjp_gelu_fwd(__global const float*x,__global float*y,ulong n){ulong i=get_global_id(0);if(i<n)y[i]=core_vjp_gelu(x[i]);}\n"
"__kernel void core_vjp_gelu_bwd(__global const float*x,__global const float*dy,__global float*dx,ulong n){ulong i=get_global_id(0);if(i<n)dx[i]=dy[i]*core_vjp_gelu_grad(x[i]);}\n";

static int core_vjp_mul(size_t a, size_t b, size_t *out) {
    if (!out || (b && a > SIZE_MAX / b)) return -1;
    *out = a * b;
    return 0;
}

static int core_vjp_has(ama10_ocl_ctx_t *ctx, ama10_cl_mem_t mem, size_t bytes) {
    size_t actual = 0;
    int status = 0;
    return mem && ama10_ocl_mem_size(ctx, mem, &actual, &status) == 0 &&
           status == 0 && actual >= bytes;
}

static int core_vjp_local(const ama10_ocl_ctx_t *ctx, size_t *out) {
    size_t n;
    if (!ctx || !out || !ctx->info.max_wg_size) return -1;
    n = ctx->info.max_wg_size < 256u ? ctx->info.max_wg_size : 256u;
    /* The row reductions use a power-of-two tree. */
    if (n > 128u) n = 128u;
    else if (n > 64u) n = 64u;
    else if (n > 32u) n = 32u;
    else if (n > 16u) n = 16u;
    else if (n > 8u) n = 8u;
    else if (n > 4u) n = 4u;
    else if (n > 2u) n = 2u;
    if (n == 0u) return -1;
    *out = n;
    return 0;
}

static int core_vjp_launch_res(ama10_core_residual_vjp_t *v, ama10_cl_kernel_t k,
                                ama10_cl_mem_t branch, ama10_cl_mem_t dy,
                                ama10_cl_mem_t out, size_t n, float alpha) {
    uint64_t n64 = (uint64_t)n;
    size_t local;
    if (!v || core_vjp_local(v->ctx, &local) != 0) return -1;
    if (ama10_ocl_set_arg(k, 0, sizeof(branch), &branch) != 0 ||
        ama10_ocl_set_arg(k, 1, sizeof(dy), &dy) != 0 ||
        ama10_ocl_set_arg(k, 2, sizeof(out), &out) != 0 ||
        ama10_ocl_set_arg(k, 3, sizeof(n64), &n64) != 0 ||
        ama10_ocl_set_arg(k, 4, sizeof(alpha), &alpha) != 0) return -1;
    return ama10_ocl_launch_1d(v->ctx, k, n, local);
}

static int core_vjp_launch_gelu(ama10_core_residual_vjp_t *v,
                                 ama10_cl_kernel_t k, ama10_cl_mem_t x,
                                 ama10_cl_mem_t dy, ama10_cl_mem_t out,
                                 size_t n, int backward) {
    uint64_t n64 = (uint64_t)n;
    size_t local;
    if (!v || core_vjp_local(v->ctx, &local) != 0) return -1;
    if (ama10_ocl_set_arg(k, 0, sizeof(x), &x) != 0) return -1;
    if (backward) {
        if (ama10_ocl_set_arg(k, 1, sizeof(dy), &dy) != 0 ||
            ama10_ocl_set_arg(k, 2, sizeof(out), &out) != 0 ||
            ama10_ocl_set_arg(k, 3, sizeof(n64), &n64) != 0) return -1;
    } else if (ama10_ocl_set_arg(k, 1, sizeof(out), &out) != 0 ||
               ama10_ocl_set_arg(k, 2, sizeof(n64), &n64) != 0) return -1;
    return ama10_ocl_launch_1d(v->ctx, k, n, local);
}

static int core_vjp_tensor(const ama10_core_device_weights_t *w, uint32_t layer,
                            uint32_t group, uint32_t d0, uint32_t d1,
                            uint64_t *elem_offset, size_t *end_bytes) {
    uint32_t id = (uint32_t)AMA10_CORE_T_LAYER_BASE + layer * 16u + group;
    if (!w || !elem_offset || !end_bytes || layer >= AMA10_CORE_LAYERS) return -1;
    for (uint32_t i = 0; i < w->manifest.tensor_count; ++i) {
        const ama10_core_tensor_desc_t *d = &w->manifest.tensors[i];
        uint64_t payload_offset;
        if (d->tensor_id != id || d->layer != layer) continue;
        if (d->dtype != AMA10_CORE_DTYPE_BF16 || d->rank != 2u ||
            d->dims[0] != d0 || d->dims[1] != d1 ||
            d->offset < w->manifest.metadata_bytes || (d->offset & 1u) ||
            d->bytes != d->elements * 2u ||
            d->offset > UINT64_MAX - d->bytes) return -2;
        payload_offset = d->offset - w->manifest.metadata_bytes;
        if ((payload_offset & 1u) || payload_offset / 2u > SIZE_MAX ||
            payload_offset > SIZE_MAX || d->bytes > SIZE_MAX - (size_t)payload_offset)
            return -2;
        *elem_offset = payload_offset / 2u;
        *end_bytes = (size_t)payload_offset + (size_t)d->bytes;
        if (*end_bytes > w->payload_bytes) return -2;
        return 0;
    }
    return -3;
}

int ama10_core_residual_vjp_init(ama10_core_residual_vjp_t *v,
                                ama10_ocl_ctx_t *ctx,
                                ama10_ocl_kernels_t *gemm,
                                uint32_t batch_capacity) {
    size_t hn, fn, hbytes, fbytes, max_alloc;
    if (!v || !ctx || !ctx->initialized || !gemm || !batch_capacity ||
        batch_capacity > (uint32_t)INT_MAX ||
        batch_capacity > UINT32_MAX / AMA10_CORE_FFN) return -1;
    memset(v, 0, sizeof(*v));
    if (core_vjp_mul((size_t)batch_capacity, AMA10_CORE_WIDTH, &hn) != 0 ||
        core_vjp_mul(hn, sizeof(float), &hbytes) != 0 ||
        core_vjp_mul((size_t)batch_capacity, AMA10_CORE_FFN, &fn) != 0 ||
        core_vjp_mul(fn, sizeof(float), &fbytes) != 0) return -1;
    max_alloc = (size_t)ctx->info.max_mem_alloc_bytes;
    if (hbytes > max_alloc || fbytes > max_alloc ||
        hbytes > SIZE_MAX / 12u || fbytes > SIZE_MAX / 4u) return -1;
    v->ctx = ctx;
    v->gemm = gemm;
    v->batch_capacity = batch_capacity;
    v->hidden_bytes = hbytes;
    v->ffn_bytes = fbytes;
    v->wout_gradient_bytes = (size_t)AMA10_CORE_WIDTH * AMA10_CORE_NODES * sizeof(float);
    v->ffn_gradient_bytes = (size_t)AMA10_CORE_WIDTH * AMA10_CORE_FFN * sizeof(float);
    if (core_vjp_mul(hbytes, 8u, &hn) != 0 || hn > max_alloc ||
        core_vjp_mul(fbytes, 3u, &fn) != 0 || fn > max_alloc) goto fail;
    if (ama10_ocl_build_program(ctx, core_vjp_source, NULL, &v->program) != 0 ||
        ama10_ocl_create_kernel(v->program, "core_vjp_rms_fwd", &v->rmsnorm_fwd) != 0 ||
        ama10_ocl_create_kernel(v->program, "core_vjp_rms_bwd", &v->rmsnorm_bwd) != 0 ||
        ama10_ocl_create_kernel(v->program, "core_vjp_res_fwd", &v->residual_fwd) != 0 ||
        ama10_ocl_create_kernel(v->program, "core_vjp_res_bwd", &v->residual_bwd) != 0 ||
        ama10_ocl_create_kernel(v->program, "core_vjp_gelu_fwd", &v->gelu_fwd) != 0 ||
        ama10_ocl_create_kernel(v->program, "core_vjp_gelu_bwd", &v->gelu_bwd) != 0) goto fail;
    v->hidden_out = ama10_ocl_alloc(ctx, hbytes);
    v->norm = ama10_ocl_alloc(ctx, hbytes);
    v->up = ama10_ocl_alloc(ctx, fbytes);
    v->gelu = ama10_ocl_alloc(ctx, fbytes);
    v->down = ama10_ocl_alloc(ctx, hbytes);
    v->d_down = ama10_ocl_alloc(ctx, hbytes);
    v->d_gelu = ama10_ocl_alloc(ctx, fbytes);
    v->d_up = ama10_ocl_alloc(ctx, fbytes);
    v->d_norm = ama10_ocl_alloc(ctx, hbytes);
    v->d_branch_out = ama10_ocl_alloc(ctx, hbytes);
    v->d_hidden_out = ama10_ocl_alloc(ctx, hbytes);
    if (!v->hidden_out || !v->norm || !v->up || !v->gelu || !v->down ||
        !v->d_down || !v->d_gelu || !v->d_up || !v->d_norm ||
        !v->d_branch_out || !v->d_hidden_out) goto fail;
    v->initialized = 1;
    return 0;
fail:
    ama10_core_residual_vjp_destroy(v);
    return -2;
}

void ama10_core_residual_vjp_destroy(ama10_core_residual_vjp_t *v) {
    if (!v) return;
    if (v->ctx) {
        ama10_ocl_free(v->ctx, &v->hidden_out, v->hidden_bytes);
        ama10_ocl_free(v->ctx, &v->norm, v->hidden_bytes);
        ama10_ocl_free(v->ctx, &v->up, v->ffn_bytes);
        ama10_ocl_free(v->ctx, &v->gelu, v->ffn_bytes);
        ama10_ocl_free(v->ctx, &v->down, v->hidden_bytes);
        ama10_ocl_free(v->ctx, &v->d_down, v->hidden_bytes);
        ama10_ocl_free(v->ctx, &v->d_gelu, v->ffn_bytes);
        ama10_ocl_free(v->ctx, &v->d_up, v->ffn_bytes);
        ama10_ocl_free(v->ctx, &v->d_norm, v->hidden_bytes);
        ama10_ocl_free(v->ctx, &v->d_branch_out, v->hidden_bytes);
        ama10_ocl_free(v->ctx, &v->d_hidden_out, v->hidden_bytes);
    }
    if (v->rmsnorm_fwd) ama10_ocl_release_kernel(v->rmsnorm_fwd);
    if (v->rmsnorm_bwd) ama10_ocl_release_kernel(v->rmsnorm_bwd);
    if (v->residual_fwd) ama10_ocl_release_kernel(v->residual_fwd);
    if (v->residual_bwd) ama10_ocl_release_kernel(v->residual_bwd);
    if (v->gelu_fwd) ama10_ocl_release_kernel(v->gelu_fwd);
    if (v->gelu_bwd) ama10_ocl_release_kernel(v->gelu_bwd);
    if (v->program) ama10_ocl_release_program(v->program);
    memset(v, 0, sizeof(*v));
}

int ama10_core_residual_vjp_compute(
    ama10_core_residual_vjp_t *v,
    const ama10_core_device_weights_t *w, uint32_t layer, uint32_t batch,
    ama10_cl_mem_t hidden_in, ama10_cl_mem_t activity,
    ama10_cl_mem_t d_hidden_next,
    const ama10_core_residual_vjp_grads_t *g) {
    uint64_t wout, up, down;
    size_t ends[3], required_weight_bytes, hbytes, fbytes, local;
    uint32_t width = AMA10_CORE_WIDTH;
    uint64_t total_h, total_f;
    const float alpha = 1.0f / (2.0f * (float)AMA10_CORE_LAYERS);
    ama10_ocl_ctx_t *ctx;
    if (!v || !v->initialized || !w || !g || !batch || batch > v->batch_capacity ||
        layer >= AMA10_CORE_LAYERS || !hidden_in || !activity || !d_hidden_next ||
        !g->wout || !g->ffn_up || !g->ffn_down || !g->hidden_in || !g->activity ||
        batch > (uint32_t)INT_MAX || batch > UINT32_MAX / AMA10_CORE_FFN) return -1;
    ctx = v->ctx;
    if (!ctx || !ctx->initialized || !w->bf16_weights ||
        w->payload_bytes != AMA10_CORE_WEIGHT_BYTES ||
        ama10_core_manifest_validate(&w->manifest) != 0 ||
        core_vjp_tensor(w, layer, AMA10_CORE_L_WOUT, AMA10_CORE_WIDTH,
                        AMA10_CORE_NODES, &wout, &ends[0]) != 0 ||
        core_vjp_tensor(w, layer, AMA10_CORE_L_FFN_UP, AMA10_CORE_WIDTH,
                        AMA10_CORE_FFN, &up, &ends[1]) != 0 ||
        core_vjp_tensor(w, layer, AMA10_CORE_L_FFN_DOWN, AMA10_CORE_FFN,
                        AMA10_CORE_WIDTH, &down, &ends[2]) != 0) return -2;
    required_weight_bytes = ends[0] > ends[1] ? ends[0] : ends[1];
    if (ends[2] > required_weight_bytes) required_weight_bytes = ends[2];
    if (core_vjp_mul((size_t)batch, AMA10_CORE_WIDTH * sizeof(float), &hbytes) != 0 ||
        core_vjp_mul((size_t)batch, AMA10_CORE_FFN * sizeof(float), &fbytes) != 0 ||
        core_vjp_local(ctx, &local) != 0) return -3;
    if (!core_vjp_has(ctx, w->bf16_weights, required_weight_bytes) ||
        !core_vjp_has(ctx, hidden_in, hbytes) || !core_vjp_has(ctx, activity, hbytes) ||
        !core_vjp_has(ctx, d_hidden_next, hbytes) ||
        !core_vjp_has(ctx, g->wout, v->wout_gradient_bytes) ||
        !core_vjp_has(ctx, g->ffn_up, v->ffn_gradient_bytes) ||
        !core_vjp_has(ctx, g->ffn_down, v->ffn_gradient_bytes) ||
        !core_vjp_has(ctx, g->hidden_in, hbytes) ||
        !core_vjp_has(ctx, g->activity, hbytes)) return -3;
    if (g->wout == w->bf16_weights || g->ffn_up == w->bf16_weights ||
        g->ffn_down == w->bf16_weights || g->hidden_in == w->bf16_weights ||
        g->activity == w->bf16_weights || g->wout == hidden_in ||
        g->wout == activity || g->wout == d_hidden_next ||
        g->ffn_up == hidden_in || g->ffn_up == activity ||
        g->ffn_up == d_hidden_next || g->ffn_down == hidden_in ||
        g->ffn_down == activity || g->ffn_down == d_hidden_next ||
        g->hidden_in == hidden_in || g->hidden_in == activity ||
        g->hidden_in == d_hidden_next || g->activity == hidden_in ||
        g->activity == activity || g->activity == d_hidden_next ||
        g->wout == g->ffn_up || g->wout == g->ffn_down ||
        g->wout == g->hidden_in || g->wout == g->activity ||
        g->ffn_up == g->ffn_down || g->ffn_up == g->hidden_in ||
        g->ffn_up == g->activity || g->ffn_down == g->hidden_in ||
        g->ffn_down == g->activity || g->hidden_in == g->activity) return -3;
    {
        const ama10_cl_mem_t external[8] = { w->bf16_weights, hidden_in, activity,
            d_hidden_next, g->wout, g->ffn_up, g->ffn_down, g->hidden_in };
        const ama10_cl_mem_t scratch[11] = { v->hidden_out, v->norm, v->up, v->gelu,
            v->down, v->d_down, v->d_gelu, v->d_up, v->d_norm,
            v->d_branch_out, v->d_hidden_out };
        for (unsigned i = 0; i < 11u; ++i)
            for (unsigned j = 0; j < 8u; ++j)
                if (scratch[i] == external[j]) return -3;
        for (unsigned i = 0; i < 11u; ++i)
            if (scratch[i] == g->activity) return -3;
    }
    total_h = (uint64_t)batch * AMA10_CORE_WIDTH;
    total_f = (uint64_t)batch * AMA10_CORE_FFN;

    /* Forward values required by the local VJP. */
    if (ama10_ocl_bgemm_f32_bf16(ctx, v->gemm, 0, 1, (int)batch,
            (int)AMA10_CORE_WIDTH, (int)AMA10_CORE_NODES, 1.0f,
            activity, 0, (int)AMA10_CORE_NODES, w->bf16_weights, (size_t)wout,
            (int)AMA10_CORE_NODES, 0.0f, v->down, 0, (int)AMA10_CORE_WIDTH) != 0 ||
        ama10_ocl_set_arg(v->residual_fwd, 0, sizeof(hidden_in), &hidden_in) != 0 ||
        ama10_ocl_set_arg(v->residual_fwd, 1, sizeof(v->down), &v->down) != 0 ||
        ama10_ocl_set_arg(v->residual_fwd, 2, sizeof(v->hidden_out), &v->hidden_out) != 0 ||
        ama10_ocl_set_arg(v->residual_fwd, 3, sizeof(total_h), &total_h) != 0 ||
        ama10_ocl_set_arg(v->residual_fwd, 4, sizeof(alpha), &alpha) != 0 ||
        ama10_ocl_launch_1d(ctx, v->residual_fwd, (size_t)total_h, local) != 0 ||
        ama10_ocl_set_arg(v->rmsnorm_fwd, 0, sizeof(v->hidden_out), &v->hidden_out) != 0 ||
        ama10_ocl_set_arg(v->rmsnorm_fwd, 1, sizeof(v->norm), &v->norm) != 0 ||
        ama10_ocl_set_arg(v->rmsnorm_fwd, 2, sizeof(batch), &batch) != 0 ||
        ama10_ocl_set_arg(v->rmsnorm_fwd, 3, sizeof(width), &width) != 0 ||
        ama10_ocl_set_arg(v->rmsnorm_fwd, 4, local * sizeof(float), NULL) != 0 ||
        ama10_ocl_launch_1d(ctx, v->rmsnorm_fwd, (size_t)batch * local, local) != 0 ||
        ama10_ocl_bgemm_f32_bf16(ctx, v->gemm, 0, 0, (int)batch,
            (int)AMA10_CORE_FFN, (int)AMA10_CORE_WIDTH, 1.0f,
            v->norm, 0, (int)AMA10_CORE_WIDTH, w->bf16_weights, (size_t)up,
            (int)AMA10_CORE_FFN, 0.0f, v->up, 0, (int)AMA10_CORE_FFN) != 0 ||
        core_vjp_launch_gelu(v, v->gelu_fwd, v->up, NULL, v->gelu,
                            (size_t)total_f, 0) != 0 ||
        ama10_ocl_bgemm_f32_bf16(ctx, v->gemm, 0, 0, (int)batch,
            (int)AMA10_CORE_WIDTH, (int)AMA10_CORE_FFN, 1.0f,
            v->gelu, 0, (int)AMA10_CORE_FFN, w->bf16_weights, (size_t)down,
            (int)AMA10_CORE_WIDTH, 0.0f, v->down, 0, (int)AMA10_CORE_WIDTH) != 0 ||
        core_vjp_launch_res(v, v->residual_bwd, v->down, d_hidden_next,
                            v->d_down, (size_t)total_h, alpha) != 0) return -4;

    /* W_down and GELU reverse path. */
    if (ama10_ocl_sgemm(ctx, v->gemm, 1, 0, (int)AMA10_CORE_FFN,
            (int)AMA10_CORE_WIDTH, (int)batch, 1.0f, v->gelu, 0,
            (int)AMA10_CORE_FFN, v->d_down, 0, (int)AMA10_CORE_WIDTH,
            0.0f, g->ffn_down, 0, (int)AMA10_CORE_WIDTH) != 0 ||
        ama10_ocl_bgemm_f32_bf16(ctx, v->gemm, 0, 1, (int)batch,
            (int)AMA10_CORE_FFN, (int)AMA10_CORE_WIDTH, 1.0f,
            v->d_down, 0, (int)AMA10_CORE_WIDTH, w->bf16_weights,
            (size_t)down, (int)AMA10_CORE_WIDTH, 0.0f, v->d_gelu, 0,
            (int)AMA10_CORE_FFN) != 0 ||
        core_vjp_launch_gelu(v, v->gelu_bwd, v->up, v->d_gelu, v->d_up,
                            (size_t)total_f, 1) != 0 ||
        ama10_ocl_sgemm(ctx, v->gemm, 1, 0, (int)AMA10_CORE_WIDTH,
            (int)AMA10_CORE_FFN, (int)batch, 1.0f, v->norm, 0,
            (int)AMA10_CORE_WIDTH, v->d_up, 0, (int)AMA10_CORE_FFN,
            0.0f, g->ffn_up, 0, (int)AMA10_CORE_FFN) != 0 ||
        ama10_ocl_bgemm_f32_bf16(ctx, v->gemm, 0, 1, (int)batch,
            (int)AMA10_CORE_WIDTH, (int)AMA10_CORE_FFN, 1.0f,
            v->d_up, 0, (int)AMA10_CORE_FFN, w->bf16_weights,
            (size_t)up, (int)AMA10_CORE_FFN, 0.0f, v->d_norm, 0,
            (int)AMA10_CORE_WIDTH) != 0 ||
        ama10_ocl_set_arg(v->rmsnorm_bwd, 0, sizeof(v->hidden_out), &v->hidden_out) != 0 ||
        ama10_ocl_set_arg(v->rmsnorm_bwd, 1, sizeof(v->d_norm), &v->d_norm) != 0 ||
        ama10_ocl_set_arg(v->rmsnorm_bwd, 2, sizeof(d_hidden_next), &d_hidden_next) != 0 ||
        ama10_ocl_set_arg(v->rmsnorm_bwd, 3, sizeof(v->d_hidden_out), &v->d_hidden_out) != 0 ||
        ama10_ocl_set_arg(v->rmsnorm_bwd, 4, sizeof(batch), &batch) != 0 ||
        ama10_ocl_set_arg(v->rmsnorm_bwd, 5, sizeof(width), &width) != 0 ||
        ama10_ocl_set_arg(v->rmsnorm_bwd, 6, local * sizeof(float), NULL) != 0 ||
        ama10_ocl_launch_1d(ctx, v->rmsnorm_bwd, (size_t)batch * local, local) != 0)
        return -5;

    /* W_out residual reverse path; hidden input is the direct residual gradient. */
    if (ama10_ocl_bgemm_f32_bf16(ctx, v->gemm, 0, 1, (int)batch,
            (int)AMA10_CORE_WIDTH, (int)AMA10_CORE_NODES, 1.0f,
            activity, 0, (int)AMA10_CORE_NODES, w->bf16_weights, (size_t)wout,
            (int)AMA10_CORE_NODES, 0.0f, v->down, 0, (int)AMA10_CORE_WIDTH) != 0 ||
        core_vjp_launch_res(v, v->residual_bwd, v->down, v->d_hidden_out,
                            v->d_branch_out, (size_t)total_h, alpha) != 0 ||
        ama10_ocl_sgemm(ctx, v->gemm, 1, 0, (int)AMA10_CORE_WIDTH,
            (int)AMA10_CORE_NODES, (int)batch, 1.0f, v->d_branch_out, 0,
            (int)AMA10_CORE_WIDTH, activity, 0, (int)AMA10_CORE_NODES,
            0.0f, g->wout, 0, (int)AMA10_CORE_NODES) != 0 ||
        ama10_ocl_bgemm_f32_bf16(ctx, v->gemm, 0, 0, (int)batch,
            (int)AMA10_CORE_NODES, (int)AMA10_CORE_WIDTH, 1.0f,
            v->d_branch_out, 0, (int)AMA10_CORE_WIDTH, w->bf16_weights,
            (size_t)wout, (int)AMA10_CORE_NODES, 0.0f, g->activity, 0,
            (int)AMA10_CORE_NODES) != 0 ||
        ama10_ocl_copy_d2d(ctx, g->hidden_in, 0, v->d_hidden_out, 0, hbytes) != 0)
        return -6;
    return 0;
}

typedef struct {
    const float *wout;
    const float *up;
    const float *down;
    const float *hidden;
    const float *activity;
    const float *upstream;
    uint32_t batch;
} core_vjp_ref_input_t;

typedef struct {
    float *wout;
    float *up;
    float *down;
    float *hidden;
    float *activity;
} core_vjp_ref_grad_t;

static float core_vjp_gelu_host(float x) {
    return 0.5f * x * (1.0f + tanhf(0.7978845608028654f *
                   (x + 0.044715f * x * x * x)));
}

static float core_vjp_gelu_host_grad(float x) {
    float z = 0.7978845608028654f * (x + 0.044715f * x * x * x);
    float t = tanhf(z);
    float dz = 0.7978845608028654f * (1.0f + 0.134145f * x * x);
    return 0.5f * (1.0f + t) + 0.5f * x * (1.0f - t * t) * dz;
}

static double core_vjp_objective(const core_vjp_ref_input_t *in) {
    const size_t hn = (size_t)in->batch * AMA10_CORE_WIDTH;
    const size_t fn = (size_t)in->batch * AMA10_CORE_FFN;
    const double alpha = 1.0 / (2.0 * (double)AMA10_CORE_LAYERS);
    double *h = (double *)malloc(hn * sizeof(double));
    double *norm = (double *)malloc(hn * sizeof(double));
    double *pre = (double *)malloc(fn * sizeof(double));
    double *gelu = (double *)malloc(fn * sizeof(double));
    double *branch = (double *)malloc(hn * sizeof(double));
    double objective = 0.0;
    if (!h || !norm || !pre || !gelu || !branch) {
        free(h); free(norm); free(pre); free(gelu); free(branch);
        return NAN;
    }
    for (uint32_t b = 0; b < in->batch; ++b) {
        const size_t hb = (size_t)b * AMA10_CORE_WIDTH;
        const size_t fb = (size_t)b * AMA10_CORE_FFN;
        for (uint32_t d = 0; d < AMA10_CORE_WIDTH; ++d) {
            double z = 0.0;
            for (uint32_t n = 0; n < AMA10_CORE_NODES; ++n)
                z += (double)in->activity[(size_t)b * AMA10_CORE_NODES + n] *
                     (double)in->wout[(size_t)d * AMA10_CORE_NODES + n];
            h[hb + d] = (double)in->hidden[hb + d] + alpha * tanh(z);
        }
        double ss = 0.0;
        for (uint32_t d = 0; d < AMA10_CORE_WIDTH; ++d) ss += h[hb + d] * h[hb + d];
        {
            double inv = 1.0 / sqrt(ss / (double)AMA10_CORE_WIDTH + 1.0e-6);
            for (uint32_t d = 0; d < AMA10_CORE_WIDTH; ++d) norm[hb + d] = h[hb + d] * inv;
        }
        for (uint32_t f = 0; f < AMA10_CORE_FFN; ++f) {
            double z = 0.0;
            for (uint32_t d = 0; d < AMA10_CORE_WIDTH; ++d)
                z += norm[hb + d] * (double)in->up[(size_t)d * AMA10_CORE_FFN + f];
            pre[fb + f] = z;
            gelu[fb + f] = 0.5 * z * (1.0 + tanh(0.7978845608028654 *
                (z + 0.044715 * z * z * z)));
        }
        for (uint32_t d = 0; d < AMA10_CORE_WIDTH; ++d) {
            double z = 0.0;
            for (uint32_t f = 0; f < AMA10_CORE_FFN; ++f)
                z += gelu[fb + f] * (double)in->down[(size_t)f * AMA10_CORE_WIDTH + d];
            branch[hb + d] = z;
            objective += (double)in->upstream[hb + d] *
                         (h[hb + d] + alpha * tanh(z));
        }
    }
    free(h); free(norm); free(pre); free(gelu); free(branch);
    return objective;
}

static int core_vjp_reference(const core_vjp_ref_input_t *in,
                              core_vjp_ref_grad_t *g) {
    const size_t hn = (size_t)in->batch * AMA10_CORE_WIDTH;
    const size_t fn = (size_t)in->batch * AMA10_CORE_FFN;
    const size_t wn = (size_t)AMA10_CORE_WIDTH * AMA10_CORE_NODES;
    const size_t wu = (size_t)AMA10_CORE_WIDTH * AMA10_CORE_FFN;
    const float alpha = 1.0f / (2.0f * (float)AMA10_CORE_LAYERS);
    float *h = NULL, *norm = NULL, *pre = NULL, *gelu = NULL, *branch = NULL;
    float *ddown = NULL, *dgelu = NULL, *dpre = NULL, *dnorm = NULL;
    float *dh = NULL, *dbranch = NULL;
    if (!in || !g || !g->wout || !g->up || !g->down || !g->hidden || !g->activity)
        return -1;
    h = (float *)malloc(hn * sizeof(float));
    norm = (float *)malloc(hn * sizeof(float));
    pre = (float *)malloc(fn * sizeof(float));
    gelu = (float *)malloc(fn * sizeof(float));
    branch = (float *)malloc(hn * sizeof(float));
    ddown = (float *)malloc(hn * sizeof(float));
    dgelu = (float *)malloc(fn * sizeof(float));
    dpre = (float *)malloc(fn * sizeof(float));
    dnorm = (float *)malloc(hn * sizeof(float));
    dh = (float *)malloc(hn * sizeof(float));
    dbranch = (float *)malloc(hn * sizeof(float));
    if (!h || !norm || !pre || !gelu || !branch || !ddown || !dgelu ||
        !dpre || !dnorm || !dh || !dbranch) goto fail;
    memset(g->wout, 0, wn * sizeof(float));
    memset(g->up, 0, wu * sizeof(float));
    memset(g->down, 0, wu * sizeof(float));
    for (uint32_t b = 0; b < in->batch; ++b) {
        size_t hb = (size_t)b * AMA10_CORE_WIDTH;
        size_t fb = (size_t)b * AMA10_CORE_FFN;
        for (uint32_t d = 0; d < AMA10_CORE_WIDTH; ++d) {
            float z = 0.0f;
            for (uint32_t n = 0; n < AMA10_CORE_NODES; ++n)
                z = fmaf(in->activity[(size_t)b * AMA10_CORE_NODES + n],
                         in->wout[(size_t)d * AMA10_CORE_NODES + n], z);
            h[hb + d] = in->hidden[hb + d] + alpha * tanhf(z);
        }
        double ss = 0.0;
        for (uint32_t d = 0; d < AMA10_CORE_WIDTH; ++d)
            ss += (double)h[hb + d] * h[hb + d];
        {
            float inv = 1.0f / sqrtf((float)(ss / AMA10_CORE_WIDTH) + 1.0e-6f);
            for (uint32_t d = 0; d < AMA10_CORE_WIDTH; ++d) norm[hb + d] = h[hb + d] * inv;
        }
        for (uint32_t f = 0; f < AMA10_CORE_FFN; ++f) {
            float z = 0.0f;
            for (uint32_t d = 0; d < AMA10_CORE_WIDTH; ++d)
                z = fmaf(norm[hb + d], in->up[(size_t)d * AMA10_CORE_FFN + f], z);
            pre[fb + f] = z;
            gelu[fb + f] = core_vjp_gelu_host(z);
        }
        for (uint32_t d = 0; d < AMA10_CORE_WIDTH; ++d) {
            float z = 0.0f;
            for (uint32_t f = 0; f < AMA10_CORE_FFN; ++f)
                z = fmaf(gelu[fb + f], in->down[(size_t)f * AMA10_CORE_WIDTH + d], z);
            branch[hb + d] = z;
        }
    }
    for (uint32_t b = 0; b < in->batch; ++b) {
        size_t hb = (size_t)b * AMA10_CORE_WIDTH;
        for (uint32_t d = 0; d < AMA10_CORE_WIDTH; ++d) {
            float t = tanhf(branch[hb + d]);
            ddown[hb + d] = in->upstream[hb + d] * alpha * (1.0f - t * t);
        }
    }
    for (uint32_t f = 0; f < AMA10_CORE_FFN; ++f)
        for (uint32_t d = 0; d < AMA10_CORE_WIDTH; ++d) {
            float z = 0.0f;
            for (uint32_t b = 0; b < in->batch; ++b)
                z = fmaf(gelu[(size_t)b * AMA10_CORE_FFN + f],
                         ddown[(size_t)b * AMA10_CORE_WIDTH + d], z);
            g->down[(size_t)f * AMA10_CORE_WIDTH + d] = z;
        }
    for (uint32_t b = 0; b < in->batch; ++b) {
        size_t hb = (size_t)b * AMA10_CORE_WIDTH;
        size_t fb = (size_t)b * AMA10_CORE_FFN;
        for (uint32_t f = 0; f < AMA10_CORE_FFN; ++f) {
            float z = 0.0f;
            for (uint32_t d = 0; d < AMA10_CORE_WIDTH; ++d)
                z = fmaf(ddown[hb + d], in->down[(size_t)f * AMA10_CORE_WIDTH + d], z);
            dgelu[fb + f] = z;
            dpre[fb + f] = z * core_vjp_gelu_host_grad(pre[fb + f]);
        }
    }
    for (uint32_t d = 0; d < AMA10_CORE_WIDTH; ++d)
        for (uint32_t f = 0; f < AMA10_CORE_FFN; ++f) {
            float z = 0.0f;
            for (uint32_t b = 0; b < in->batch; ++b)
                z = fmaf(norm[(size_t)b * AMA10_CORE_WIDTH + d],
                         dpre[(size_t)b * AMA10_CORE_FFN + f], z);
            g->up[(size_t)d * AMA10_CORE_FFN + f] = z;
        }
    for (uint32_t b = 0; b < in->batch; ++b) {
        size_t hb = (size_t)b * AMA10_CORE_WIDTH;
        size_t fb = (size_t)b * AMA10_CORE_FFN;
        double ss = 0.0, dot = 0.0;
        for (uint32_t d = 0; d < AMA10_CORE_WIDTH; ++d) {
            float z = 0.0f;
            for (uint32_t f = 0; f < AMA10_CORE_FFN; ++f)
                z = fmaf(dpre[fb + f], in->up[(size_t)d * AMA10_CORE_FFN + f], z);
            dnorm[hb + d] = z;
            ss += (double)h[hb + d] * h[hb + d];
            dot += (double)z * h[hb + d];
        }
        {
            float inv = 1.0f / sqrtf((float)(ss / AMA10_CORE_WIDTH) + 1.0e-6f);
            float correction = (float)dot * inv * inv * inv / (float)AMA10_CORE_WIDTH;
            for (uint32_t d = 0; d < AMA10_CORE_WIDTH; ++d)
                dh[hb + d] = in->upstream[hb + d] + inv * dnorm[hb + d] - h[hb + d] * correction;
        }
    }
    for (uint32_t b = 0; b < in->batch; ++b) {
        size_t hb = (size_t)b * AMA10_CORE_WIDTH;
        for (uint32_t d = 0; d < AMA10_CORE_WIDTH; ++d) {
            float t = tanhf(0.0f);
            float z = 0.0f;
            for (uint32_t n = 0; n < AMA10_CORE_NODES; ++n)
                z = fmaf(in->activity[(size_t)b * AMA10_CORE_NODES + n],
                         in->wout[(size_t)d * AMA10_CORE_NODES + n], z);
            t = tanhf(z);
            dbranch[hb + d] = dh[hb + d] * alpha * (1.0f - t * t);
        }
    }
    for (uint32_t d = 0; d < AMA10_CORE_WIDTH; ++d)
        for (uint32_t n = 0; n < AMA10_CORE_NODES; ++n) {
            float z = 0.0f;
            for (uint32_t b = 0; b < in->batch; ++b)
                z = fmaf(dbranch[(size_t)b * AMA10_CORE_WIDTH + d],
                         in->activity[(size_t)b * AMA10_CORE_NODES + n], z);
            g->wout[(size_t)d * AMA10_CORE_NODES + n] = z;
        }
    for (uint32_t b = 0; b < in->batch; ++b)
        for (uint32_t n = 0; n < AMA10_CORE_NODES; ++n) {
            float z = 0.0f;
            for (uint32_t d = 0; d < AMA10_CORE_WIDTH; ++d)
                z = fmaf(dbranch[(size_t)b * AMA10_CORE_WIDTH + d],
                         in->wout[(size_t)d * AMA10_CORE_NODES + n], z);
            g->activity[(size_t)b * AMA10_CORE_NODES + n] = z;
        }
    memcpy(g->hidden, dh, hn * sizeof(float));
    free(h); free(norm); free(pre); free(gelu); free(branch); free(ddown);
    free(dgelu); free(dpre); free(dnorm); free(dh); free(dbranch);
    return 0;
fail:
    free(h); free(norm); free(pre); free(gelu); free(branch); free(ddown);
    free(dgelu); free(dpre); free(dnorm); free(dh); free(dbranch);
    return -2;
}

static uint32_t core_vjp_rng(uint32_t *state) {
    uint32_t x = *state;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    *state = x;
    return x;
}

static uint16_t core_vjp_to_bf16(float x) {
    uint32_t bits;
    memcpy(&bits, &x, sizeof(bits));
    bits += UINT32_C(0x7fff) + ((bits >> 16) & 1u);
    return (uint16_t)(bits >> 16);
}

static float core_vjp_from_bf16(uint16_t x) {
    uint32_t bits = (uint32_t)x << 16;
    float value;
    memcpy(&value, &bits, sizeof(value));
    return value;
}

static int core_vjp_test_desc(const ama10_core_manifest_t *m, uint32_t group,
                               uint32_t d0, uint32_t d1,
                               const ama10_core_tensor_desc_t **out) {
    uint32_t id = (uint32_t)AMA10_CORE_T_LAYER_BASE + group;
    if (!m || !out) return -1;
    for (uint32_t i = 0; i < m->tensor_count; ++i) {
        const ama10_core_tensor_desc_t *d = &m->tensors[i];
        if (d->tensor_id == id && d->layer == 0u && d->rank == 2u &&
            d->dims[0] == d0 && d->dims[1] == d1) {
            *out = d;
            return 0;
        }
    }
    return -1;
}

static double core_vjp_group_error(const float *got, const float *ref,
                                    size_t n, double *out_max_abs) {
    double max_error = 0.0, scale = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double e = fabs((double)got[i] - (double)ref[i]);
        if (e > max_error) max_error = e;
        if (fabs((double)ref[i]) > scale) scale = fabs((double)ref[i]);
    }
    if (out_max_abs) *out_max_abs = max_error;
    if (scale < 1.0e-8) scale = 1.0e-8;
    return max_error / scale;
}

int ama10_core_residual_vjp_self_test(ama10_ocl_ctx_t *ctx,
                                     ama10_ocl_kernels_t *gemm,
                                     double *out_max_relative_error,
                                     uint64_t *out_peak_extra_bytes) {
    enum { BATCH = 2, GRAD_COUNT = 5 };
    ama10_core_residual_vjp_t vjp;
    ama10_core_manifest_t manifest;
    ama10_core_device_weights_t weights;
    ama10_core_residual_vjp_grads_t grads;
    const ama10_core_tensor_desc_t *dwout = NULL, *dup = NULL, *ddown = NULL;
    ama10_cl_mem_t dev_hidden = NULL, dev_activity = NULL, dev_upstream = NULL;
    ama10_cl_mem_t dev_grad[GRAD_COUNT] = { NULL, NULL, NULL, NULL, NULL };
    uint16_t *weight_bf16 = NULL;
    float *wout = NULL, *up = NULL, *down = NULL;
    float *hidden = NULL, *activity = NULL, *upstream = NULL;
    float *ref_wout = NULL, *ref_up = NULL, *ref_down = NULL;
    float *ref_hidden = NULL, *ref_activity = NULL;
    float *got_wout = NULL, *got_up = NULL, *got_down = NULL;
    float *got_hidden = NULL, *got_activity = NULL;
    size_t payload_test_bytes = 0, hcount = (size_t)BATCH * AMA10_CORE_WIDTH;
    size_t wout_count = (size_t)AMA10_CORE_WIDTH * AMA10_CORE_NODES;
    size_t ff_count = (size_t)AMA10_CORE_WIDTH * AMA10_CORE_FFN;
    size_t hbytes = hcount * sizeof(float);
    size_t wout_bytes = wout_count * sizeof(float), ff_bytes = ff_count * sizeof(float);
    uint64_t peak0 = 0;
    uint32_t rng = UINT32_C(0x6d2b79f5);
    int result = -1, stage = 0;
    double max_rel = 0.0;
    core_vjp_ref_input_t ref_input;
    core_vjp_ref_grad_t ref_grad;
    memset(&vjp, 0, sizeof(vjp));
    memset(&weights, 0, sizeof(weights));
    memset(&grads, 0, sizeof(grads));
    memset(&ref_input, 0, sizeof(ref_input));
    memset(&ref_grad, 0, sizeof(ref_grad));
    if (!ctx || !ctx->initialized || !gemm ||
        ama10_core_manifest_build(&manifest) != 0 ||
        core_vjp_test_desc(&manifest, AMA10_CORE_L_WOUT, AMA10_CORE_WIDTH,
                           AMA10_CORE_NODES, &dwout) != 0 ||
        core_vjp_test_desc(&manifest, AMA10_CORE_L_FFN_UP, AMA10_CORE_WIDTH,
                           AMA10_CORE_FFN, &dup) != 0 ||
        core_vjp_test_desc(&manifest, AMA10_CORE_L_FFN_DOWN, AMA10_CORE_FFN,
                           AMA10_CORE_WIDTH, &ddown) != 0) goto done;
    peak0 = ctx->peak_bytes;
    stage = 1;
    {
        const ama10_core_tensor_desc_t *all[3] = { dwout, dup, ddown };
        for (unsigned i = 0; i < 3u; ++i) {
            size_t end = (size_t)(all[i]->offset - manifest.metadata_bytes + all[i]->bytes);
            if (end > payload_test_bytes) payload_test_bytes = end;
        }
    }
    weights.payload_bytes = manifest.payload_bytes;
    weights.manifest = manifest;
    weights.bf16_weights = ama10_ocl_alloc(ctx, payload_test_bytes);
    weight_bf16 = (uint16_t *)calloc(payload_test_bytes / sizeof(uint16_t), sizeof(uint16_t));
    wout = (float *)malloc(wout_count * sizeof(float));
    up = (float *)malloc(ff_count * sizeof(float));
    down = (float *)malloc(ff_count * sizeof(float));
    hidden = (float *)malloc(hbytes);
    activity = (float *)malloc(hbytes);
    upstream = (float *)malloc(hbytes);
    ref_wout = (float *)malloc(wout_bytes);
    ref_up = (float *)malloc(ff_bytes);
    ref_down = (float *)malloc(ff_bytes);
    ref_hidden = (float *)malloc(hbytes);
    ref_activity = (float *)malloc(hbytes);
    got_wout = (float *)malloc(wout_bytes);
    got_up = (float *)malloc(ff_bytes);
    got_down = (float *)malloc(ff_bytes);
    got_hidden = (float *)malloc(hbytes);
    got_activity = (float *)malloc(hbytes);
    if (!weights.bf16_weights || !weight_bf16 || !wout || !up || !down ||
        !hidden || !activity || !upstream || !ref_wout || !ref_up || !ref_down ||
        !ref_hidden || !ref_activity || !got_wout || !got_up || !got_down ||
        !got_hidden || !got_activity) goto done;
    for (size_t i = 0; i < wout_count; ++i) {
        float x = (((float)(core_vjp_rng(&rng) >> 8) / 16777216.0f) - 0.5f) * 0.05f;
        wout[i] = core_vjp_from_bf16(core_vjp_to_bf16(x));
    }
    for (size_t i = 0; i < ff_count; ++i) {
        float a = (((float)(core_vjp_rng(&rng) >> 8) / 16777216.0f) - 0.5f) * 0.05f;
        float b = (((float)(core_vjp_rng(&rng) >> 8) / 16777216.0f) - 0.5f) * 0.05f;
        up[i] = core_vjp_from_bf16(core_vjp_to_bf16(a));
        down[i] = core_vjp_from_bf16(core_vjp_to_bf16(b));
    }
    for (size_t i = 0; i < hcount; ++i) {
        hidden[i] = (((float)(core_vjp_rng(&rng) >> 8) / 16777216.0f) - 0.5f) * 0.6f;
        activity[i] = (((float)(core_vjp_rng(&rng) >> 8) / 16777216.0f) - 0.5f) * 0.8f;
        upstream[i] = (((float)(core_vjp_rng(&rng) >> 8) / 16777216.0f) - 0.5f) * 4.0f;
    }
    for (size_t i = 0; i < wout_count; ++i)
        weight_bf16[((size_t)(dwout->offset - manifest.metadata_bytes) / 2u) + i] = core_vjp_to_bf16(wout[i]);
    for (size_t i = 0; i < ff_count; ++i) {
        weight_bf16[((size_t)(dup->offset - manifest.metadata_bytes) / 2u) + i] = core_vjp_to_bf16(up[i]);
        weight_bf16[((size_t)(ddown->offset - manifest.metadata_bytes) / 2u) + i] = core_vjp_to_bf16(down[i]);
    }
    if (ama10_ocl_h2d(ctx, weights.bf16_weights, 0, weight_bf16, payload_test_bytes) != 0)
        goto done;
    stage = 2;
    if (ama10_core_residual_vjp_init(&vjp, ctx, gemm, BATCH) != 0) goto done;
    dev_hidden = ama10_ocl_alloc(ctx, hbytes);
    dev_activity = ama10_ocl_alloc(ctx, hbytes);
    dev_upstream = ama10_ocl_alloc(ctx, hbytes);
    dev_grad[0] = ama10_ocl_alloc(ctx, wout_bytes);
    dev_grad[1] = ama10_ocl_alloc(ctx, ff_bytes);
    dev_grad[2] = ama10_ocl_alloc(ctx, ff_bytes);
    dev_grad[3] = ama10_ocl_alloc(ctx, hbytes);
    dev_grad[4] = ama10_ocl_alloc(ctx, hbytes);
    if (!dev_hidden || !dev_activity || !dev_upstream || !dev_grad[0] ||
        !dev_grad[1] || !dev_grad[2] || !dev_grad[3] || !dev_grad[4] ||
        ama10_ocl_h2d(ctx, dev_hidden, 0, hidden, hbytes) != 0 ||
        ama10_ocl_h2d(ctx, dev_activity, 0, activity, hbytes) != 0 ||
        ama10_ocl_h2d(ctx, dev_upstream, 0, upstream, hbytes) != 0) goto done;
    grads.wout = dev_grad[0]; grads.ffn_up = dev_grad[1]; grads.ffn_down = dev_grad[2];
    grads.hidden_in = dev_grad[3]; grads.activity = dev_grad[4];
    stage = 3;
    if (ama10_core_residual_vjp_compute(&vjp, &weights, 0, BATCH,
            dev_hidden, dev_activity, dev_upstream, &grads) != 0 ||
        ama10_ocl_finish(ctx) != 0 ||
        ama10_ocl_d2h(ctx, got_wout, dev_grad[0], 0, wout_bytes) != 0 ||
        ama10_ocl_d2h(ctx, got_up, dev_grad[1], 0, ff_bytes) != 0 ||
        ama10_ocl_d2h(ctx, got_down, dev_grad[2], 0, ff_bytes) != 0 ||
        ama10_ocl_d2h(ctx, got_hidden, dev_grad[3], 0, hbytes) != 0 ||
        ama10_ocl_d2h(ctx, got_activity, dev_grad[4], 0, hbytes) != 0) goto done;
    stage = 4;
    ref_input.wout = wout; ref_input.up = up; ref_input.down = down;
    ref_input.hidden = hidden; ref_input.activity = activity;
    ref_input.upstream = upstream; ref_input.batch = BATCH;
    ref_grad.wout = ref_wout; ref_grad.up = ref_up; ref_grad.down = ref_down;
    ref_grad.hidden = ref_hidden; ref_grad.activity = ref_activity;
    if (core_vjp_reference(&ref_input, &ref_grad) != 0) goto done;
    {
        double rel[5];
        rel[0] = core_vjp_group_error(got_wout, ref_wout, wout_count, NULL);
        rel[1] = core_vjp_group_error(got_up, ref_up, ff_count, NULL);
        rel[2] = core_vjp_group_error(got_down, ref_down, ff_count, NULL);
        rel[3] = core_vjp_group_error(got_hidden, ref_hidden, hcount, NULL);
        rel[4] = core_vjp_group_error(got_activity, ref_activity, hcount, NULL);
        fprintf(stdout, "[CORE-RESIDUAL-VJP-REF] wout=%.6g up=%.6g down=%.6g hidden=%.6g activity=%.6g\n",
                rel[0], rel[1], rel[2], rel[3], rel[4]);
        for (unsigned i = 0; i < 5u; ++i) if (rel[i] > max_rel) max_rel = rel[i];
    }
    stage = 5;
    {
        const double eps = 2.0e-2;
        const size_t wi[5] = { 17u * AMA10_CORE_NODES + 23u,
            11u * AMA10_CORE_FFN + 77u, 31u * AMA10_CORE_WIDTH + 9u,
            83u, AMA10_CORE_NODES + 123u };
        const float analytic[5] = { got_wout[wi[0]], got_up[wi[1]],
            got_down[wi[2]], got_hidden[wi[3]], got_activity[wi[4]] };
        double fd_rel_max = 0.0;
        for (unsigned k = 0; k < 5u; ++k) {
            float *target;
            size_t idx;
            float original;
            double plus, minus, fd, denom, rel;
            if (k == 0u) { target = wout; idx = wi[k]; }
            else if (k == 1u) { target = up; idx = wi[k]; }
            else if (k == 2u) { target = down; idx = wi[k]; }
            else if (k == 3u) { target = hidden; idx = wi[k]; }
            else { target = activity; idx = wi[k]; }
            original = target[idx];
            target[idx] = original + (float)eps;
            plus = core_vjp_objective(&ref_input);
            target[idx] = original - (float)eps;
            minus = core_vjp_objective(&ref_input);
            target[idx] = original;
            if (!isfinite(plus) || !isfinite(minus)) goto done;
            fd = (plus - minus) / (2.0 * eps);
            denom = fmax(1.0e-4, fmax(fabs(fd), fabs((double)analytic[k])));
            rel = fabs(fd - (double)analytic[k]) / denom;
            fprintf(stdout, "[CORE-RESIDUAL-VJP-FD] group=%u index=%zu analytic=%.8g fd=%.8g rel=%.6g\n",
                    k, idx, (double)analytic[k], fd, rel);
            if (rel > fd_rel_max) fd_rel_max = rel;
        }
        fprintf(stdout, "[CORE-RESIDUAL-VJP-FD] max_relative_error=%.6g\n", fd_rel_max);
        if (fd_rel_max > max_rel) max_rel = fd_rel_max;
    }
    if (out_max_relative_error) *out_max_relative_error = max_rel;
    if (out_peak_extra_bytes)
        *out_peak_extra_bytes = ctx->peak_bytes >= peak0 ? ctx->peak_bytes - peak0 : 0;
    fprintf(stdout, "[CORE-RESIDUAL-VJP-SELFTEST] max_relative_error=%.6g batch=%u layer=0\n",
            max_rel, (unsigned)BATCH);
    result = max_rel <= 2.0e-2 ? 0 : -4;
done:
    if (result != 0) fprintf(stderr, "[CORE-RESIDUAL-VJP-SELFTEST] failed stage=%d result=%d\n",
                             stage, result);
    if (ctx) {
        for (unsigned i = 0; i < GRAD_COUNT; ++i) {
            size_t nbytes = (i == 0u) ? wout_bytes :
                ((i == 1u || i == 2u) ? ff_bytes : hbytes);
            if (dev_grad[i]) ama10_ocl_free(ctx, &dev_grad[i], nbytes);
        }
        if (dev_hidden) ama10_ocl_free(ctx, &dev_hidden, hbytes);
        if (dev_activity) ama10_ocl_free(ctx, &dev_activity, hbytes);
        if (dev_upstream) ama10_ocl_free(ctx, &dev_upstream, hbytes);
        if (weights.bf16_weights) ama10_ocl_free(ctx, &weights.bf16_weights, payload_test_bytes);
        ama10_core_residual_vjp_destroy(&vjp);
    }
    free(weight_bf16); free(wout); free(up); free(down);
    free(hidden); free(activity); free(upstream);
    free(ref_wout); free(ref_up); free(ref_down); free(ref_hidden); free(ref_activity);
    free(got_wout); free(got_up); free(got_down); free(got_hidden); free(got_activity);
    return result;
}
