#include "ama10_core_dynamic_decoder.h"

#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define DD_D AMA10_CORE_DD_CONTEXT_WIDTH
#define DD_H AMA10_CORE_DD_HIDDEN_WIDTH
#define DD_V AMA10_CORE_DD_VOCAB
#define DD_K AMA10_CORE_DD_HISTORY
#define DD_WC 0u
#define DD_E (DD_D * DD_H)
#define DD_G (DD_E + DD_V * DD_H)
#define DD_BH (DD_G + DD_K * DD_H)
#define DD_WO (DD_BH + DD_H)
#define DD_BO (DD_WO + DD_H * DD_V)
#define DD_PCOUNT (DD_BO + DD_V)

_Static_assert(sizeof(ama10_core_dynamic_decoder_params_t) ==
               (size_t)DD_PCOUNT * sizeof(float),
               "dynamic decoder parameters must be contiguous FP32");

#define DD_STRING_INNER(x) #x
#define DD_STRING(x) DD_STRING_INNER(x)

static const char dd_opencl_source[] =
"#define DD_D " DD_STRING(DD_D) "\n"
"#define DD_H " DD_STRING(DD_H) "\n"
"#define DD_V " DD_STRING(DD_V) "\n"
"#define DD_K " DD_STRING(DD_K) "\n"
"#define DD_WC 0u\n"
"#define DD_E (DD_D*DD_H)\n"
"#define DD_G (DD_E+DD_V*DD_H)\n"
"#define DD_BH (DD_G+DD_K*DD_H)\n"
"#define DD_WO (DD_BH+DD_H)\n"
"#define DD_BO (DD_WO+DD_H*DD_V)\n"
"inline float dd_tanh(float x){return tanh(x);}\n"
"__kernel void dd_hidden(__global const float*c,__global const ushort*ids,__global const float*p,__global float*h,uint n){ulong q=get_global_id(0);if(q>=(ulong)n*DD_H)return;uint t=(uint)(q/DD_H),j=(uint)(q%DD_H);float z=p[DD_BH+j];for(uint d=0;d<DD_D;d++)z+=c[(ulong)t*DD_D+d]*p[(ulong)DD_WC+(ulong)d*DD_H+j];for(uint k=0;k<DD_K;k++){uint id=(uint)ids[(ulong)t*DD_K+k];z+=p[(ulong)DD_G+(ulong)k*DD_H+j]*p[(ulong)DD_E+(ulong)id*DD_H+j];}h[q]=dd_tanh(z);}\n"
"__kernel void dd_logits(__global const float*h,__global const float*p,__global float*y,uint n){ulong q=get_global_id(0);if(q>=(ulong)n*DD_V)return;uint t=(uint)(q/DD_V),v=(uint)(q%DD_V);float z=p[DD_BO+v];for(uint j=0;j<DD_H;j++)z+=h[(ulong)t*DD_H+j]*p[(ulong)DD_WO+(ulong)j*DD_V+v];y[q]=z;}\n"
"__kernel void dd_ce(__global const float*y,__global const ushort*target,__global const uchar*mask,__global float*dy,__global float*terms,uint n,uint active){uint t=(uint)get_global_id(0);if(t>=n)return;ulong base=(ulong)t*DD_V;if(mask[t]==0){terms[t]=0.0f;for(uint v=0;v<DD_V;v++)dy[base+v]=0.0f;return;}float mx=-3.402823466e38f;for(uint v=0;v<DD_V;v++)mx=fmax(mx,y[base+v]);float den=0.0f;for(uint v=0;v<DD_V;v++)den+=exp(y[base+v]-mx);float logz=mx+log(den);uint target_id=(uint)target[t];terms[t]=logz-y[base+target_id];float inv=1.0f/(float)active;for(uint v=0;v<DD_V;v++){float prob=exp(y[base+v]-mx)/den;dy[base+v]=(prob-((v==target_id)?1.0f:0.0f))*inv;}}\n"
"__kernel void dd_loss(__global const float*terms,__global float*out,uint n,uint active){if(get_global_id(0)!=0)return;float s=0.0f;for(uint t=0;t<n;t++)s+=terms[t];out[0]=s/(float)active;}\n"
"__kernel void dd_dhidden(__global const float*dy,__global const float*h,__global const float*p,__global float*dz,uint n){ulong q=get_global_id(0);if(q>=(ulong)n*DD_H)return;uint t=(uint)(q/DD_H),j=(uint)(q%DD_H);float z=0.0f;for(uint v=0;v<DD_V;v++)z+=dy[(ulong)t*DD_V+v]*p[(ulong)DD_WO+(ulong)j*DD_V+v];float a=h[q];dz[q]=z*(1.0f-a*a);}\n"
"__kernel void dd_dcontext(__global const float*dz,__global const float*p,__global float*dc,uint n){ulong q=get_global_id(0);if(q>=(ulong)n*DD_D)return;uint t=(uint)(q/DD_D),d=(uint)(q%DD_D);float z=0.0f;for(uint j=0;j<DD_H;j++)z+=dz[(ulong)t*DD_H+j]*p[(ulong)DD_WC+(ulong)d*DD_H+j];dc[q]=z;}\n"
"__kernel void dd_gwcontext(__global const float*c,__global const float*dz,__global float*g,uint n){ulong q=get_global_id(0);if(q>=(ulong)DD_D*DD_H)return;uint d=(uint)(q/DD_H),j=(uint)(q%DD_H);float z=0.0f;for(uint t=0;t<n;t++)z+=c[(ulong)t*DD_D+d]*dz[(ulong)t*DD_H+j];g[(ulong)DD_WC+q]=z;}\n"
"__kernel void dd_gembedding(__global const ushort*ids,__global const float*dz,__global const float*p,__global float*g,uint n){ulong q=get_global_id(0);if(q>=(ulong)DD_V*DD_H)return;uint v=(uint)(q/DD_H),j=(uint)(q%DD_H);float z=0.0f;for(uint t=0;t<n;t++)for(uint k=0;k<DD_K;k++)if((uint)ids[(ulong)t*DD_K+k]==v)z+=dz[(ulong)t*DD_H+j]*p[(ulong)DD_G+(ulong)k*DD_H+j];g[(ulong)DD_E+q]=z;}\n"
"__kernel void dd_ggain(__global const ushort*ids,__global const float*dz,__global const float*p,__global float*g,uint n){ulong q=get_global_id(0);if(q>=(ulong)DD_K*DD_H)return;uint k=(uint)(q/DD_H),j=(uint)(q%DD_H);float z=0.0f;for(uint t=0;t<n;t++){uint id=(uint)ids[(ulong)t*DD_K+k];z+=dz[(ulong)t*DD_H+j]*p[(ulong)DD_E+(ulong)id*DD_H+j];}g[(ulong)DD_G+q]=z;}\n"
"__kernel void dd_gbh(__global const float*dz,__global float*g,uint n){uint j=(uint)get_global_id(0);if(j>=DD_H)return;float z=0.0f;for(uint t=0;t<n;t++)z+=dz[(ulong)t*DD_H+j];g[(ulong)DD_BH+j]=z;}\n"
"__kernel void dd_gwoutput(__global const float*h,__global const float*dy,__global float*g,uint n){ulong q=get_global_id(0);if(q>=(ulong)DD_H*DD_V)return;uint j=(uint)(q/DD_V),v=(uint)(q%DD_V);float z=0.0f;for(uint t=0;t<n;t++)z+=h[(ulong)t*DD_H+j]*dy[(ulong)t*DD_V+v];g[(ulong)DD_WO+q]=z;}\n"
"__kernel void dd_gbout(__global const float*dy,__global float*g,uint n){uint v=(uint)get_global_id(0);if(v>=DD_V)return;float z=0.0f;for(uint t=0;t<n;t++)z+=dy[(ulong)t*DD_V+v];g[(ulong)DD_BO+v]=z;}\n";

static uint64_t dd_rng_next(uint64_t *s) {
    uint64_t x = *s;
    if (!x) x = UINT64_C(0x9e3779b97f4a7c15);
    x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
    *s = x;
    return x * UINT64_C(0x2545f4914f6cdd1d);
}

static float dd_rng_signed(uint64_t *s) {
    return (float)((double)(dd_rng_next(s) >> 40) *
                   (2.0 / 16777216.0) - 1.0);
}

static int dd_mul_size(size_t a, size_t b, size_t *out) {
    if (!out || (b && a > SIZE_MAX / b)) return -1;
    *out = a * b;
    return 0;
}

void ama10_core_dynamic_decoder_default(
    ama10_core_dynamic_decoder_params_t *p, uint64_t seed) {
    uint64_t s = seed ? seed : UINT64_C(0xd1b54a32d192ed03);
    const float wc_scale = 0.018f;
    const float emb_scale = 0.035f;
    const float wo_scale = 0.035f;
    if (!p) return;
    memset(p, 0, sizeof(*p));
    for (size_t i = 0; i < sizeof(p->context_weights) / sizeof(float); ++i)
        p->context_weights[i] = dd_rng_signed(&s) * wc_scale;
    for (size_t i = 0; i < sizeof(p->history_embedding) / sizeof(float); ++i)
        p->history_embedding[i] = dd_rng_signed(&s) * emb_scale;
    for (size_t i = 0; i < sizeof(p->history_gain) / sizeof(float); ++i)
        p->history_gain[i] = 0.125f + dd_rng_signed(&s) * 0.02f;
    for (size_t i = 0; i < sizeof(p->output_weights) / sizeof(float); ++i)
        p->output_weights[i] = dd_rng_signed(&s) * wo_scale;
}

int ama10_core_dynamic_decoder_forward_cpu(
    const ama10_core_dynamic_decoder_params_t *p,
    const float *context, const uint16_t *ids, uint32_t n,
    float *hidden, float *logits) {
    if (!p || !context || !ids || !n || !hidden || !logits) return -1;
    for (uint32_t t = 0; t < n; ++t) {
        for (uint32_t j = 0; j < DD_H; ++j) {
            float z = p->hidden_bias[j];
            for (uint32_t d = 0; d < DD_D; ++d)
                z = fmaf(context[(size_t)t * DD_D + d],
                         p->context_weights[(size_t)d * DD_H + j], z);
            for (uint32_t k = 0; k < DD_K; ++k) {
                uint16_t id = ids[(size_t)t * DD_K + k];
                if (id >= DD_V) return -2;
                z = fmaf(p->history_gain[(size_t)k * DD_H + j],
                         p->history_embedding[(size_t)id * DD_H + j], z);
            }
            hidden[(size_t)t * DD_H + j] = tanhf(z);
        }
        for (uint32_t v = 0; v < DD_V; ++v) {
            float z = p->output_bias[v];
            for (uint32_t j = 0; j < DD_H; ++j)
                z = fmaf(hidden[(size_t)t * DD_H + j],
                         p->output_weights[(size_t)j * DD_V + v], z);
            logits[(size_t)t * DD_V + v] = z;
        }
    }
    return 0;
}

int ama10_core_dynamic_decoder_masked_ce_cpu(
    const float *logits, const uint16_t *targets, const uint8_t *mask,
    uint32_t n, float *loss, float *d_logits) {
    uint32_t active = 0;
    double total = 0.0;
    if (!logits || !targets || !mask || !n || !loss || !d_logits) return -1;
    for (uint32_t t = 0; t < n; ++t) {
        if (targets[t] >= DD_V) return -2;
        active += mask[t] != 0;
    }
    if (!active) return -3;
    for (uint32_t t = 0; t < n; ++t) {
        size_t base = (size_t)t * DD_V;
        if (!mask[t]) {
            memset(d_logits + base, 0, DD_V * sizeof(float));
            continue;
        }
        float mx = -FLT_MAX, den = 0.0f;
        for (uint32_t v = 0; v < DD_V; ++v)
            if (logits[base + v] > mx) mx = logits[base + v];
        for (uint32_t v = 0; v < DD_V; ++v)
            den += expf(logits[base + v] - mx);
        float logz = mx + logf(den);
        total += (double)logz - logits[base + targets[t]];
        for (uint32_t v = 0; v < DD_V; ++v) {
            float prob = expf(logits[base + v] - mx) / den;
            d_logits[base + v] = (prob - (v == targets[t] ? 1.0f : 0.0f)) /
                                 (float)active;
        }
    }
    *loss = (float)(total / (double)active);
    return isfinite(*loss) ? 0 : -4;
}

int ama10_core_dynamic_decoder_backward_cpu(
    const ama10_core_dynamic_decoder_params_t *p,
    const float *context, const uint16_t *ids, uint32_t n,
    const float *hidden, const float *dy, float *dc,
    ama10_core_dynamic_decoder_gradient_t *g) {
    float *dz = NULL;
    size_t dz_values, dz_bytes;
    if (!p || !context || !ids || !n || !hidden || !dy || !dc || !g ||
        dd_mul_size((size_t)n, DD_H, &dz_values) != 0 ||
        dd_mul_size(dz_values, sizeof(float), &dz_bytes) != 0) return -1;
    dz = (float *)malloc(dz_bytes);
    if (!dz) return -2;
    memset(g, 0, sizeof(*g));
    memset(dc, 0, (size_t)n * DD_D * sizeof(float));
    for (uint32_t t = 0; t < n; ++t) {
        for (uint32_t j = 0; j < DD_H; ++j) {
            float s = 0.0f;
            for (uint32_t v = 0; v < DD_V; ++v) {
                float dv = dy[(size_t)t * DD_V + v];
                s += dv * p->output_weights[(size_t)j * DD_V + v];
                g->output_weights[(size_t)j * DD_V + v] +=
                    hidden[(size_t)t * DD_H + j] * dv;
            }
            dz[(size_t)t * DD_H + j] =
                s * (1.0f - hidden[(size_t)t * DD_H + j] *
                           hidden[(size_t)t * DD_H + j]);
            g->hidden_bias[j] += dz[(size_t)t * DD_H + j];
        }
        for (uint32_t v = 0; v < DD_V; ++v) {
            float dv = dy[(size_t)t * DD_V + v];
            g->output_bias[v] += dv;
        }
    }
    for (uint32_t t = 0; t < n; ++t) {
        for (uint32_t d = 0; d < DD_D; ++d) {
            float s = 0.0f;
            for (uint32_t j = 0; j < DD_H; ++j) {
                float z = dz[(size_t)t * DD_H + j];
                g->context_weights[(size_t)d * DD_H + j] +=
                    context[(size_t)t * DD_D + d] * z;
                s += z * p->context_weights[(size_t)d * DD_H + j];
            }
            dc[(size_t)t * DD_D + d] = s;
        }
        for (uint32_t k = 0; k < DD_K; ++k) {
            uint16_t id = ids[(size_t)t * DD_K + k];
            if (id >= DD_V) { free(dz); return -3; }
            for (uint32_t j = 0; j < DD_H; ++j) {
                float z = dz[(size_t)t * DD_H + j];
                g->history_embedding[(size_t)id * DD_H + j] +=
                    z * p->history_gain[(size_t)k * DD_H + j];
                g->history_gain[(size_t)k * DD_H + j] +=
                    z * p->history_embedding[(size_t)id * DD_H + j];
            }
        }
    }
    free(dz);
    return 0;
}

static size_t dd_round_up(size_t value, size_t local) {
    return value % local ? value + local - value % local : value;
}

static int dd_local(ama10_ocl_ctx_t *ctx, size_t *out) {
    size_t n;
    if (!ctx || !out || !ctx->info.max_wg_size) return -1;
    n = ctx->info.max_wg_size < 64u ? ctx->info.max_wg_size : 64u;
    while (n && (n & (n - 1u))) n &= n - 1u;
    if (!n) return -1;
    *out = n;
    return 0;
}

static void dd_release(ama10_core_dynamic_decoder_t *d,
                       ama10_cl_mem_t *m, size_t bytes) {
    if (d && d->ctx && d->ctx->initialized && m && *m)
        ama10_ocl_free(d->ctx, m, bytes);
}

static int dd_alloc(ama10_core_dynamic_decoder_t *d,
                    ama10_cl_mem_t *m, size_t bytes) {
    *m = ama10_ocl_alloc(d->ctx, bytes);
    return *m ? 0 : -1;
}

#define DD_ALLOC(member, bytes) \
    do { if (dd_alloc(d, &d->member, (bytes)) != 0) goto fail; } while (0)
#define DD_FREE(member, bytes) dd_release(d, &d->member, (bytes))

int ama10_core_dynamic_decoder_init(ama10_core_dynamic_decoder_t *d,
                                    ama10_ocl_ctx_t *ctx,
                                    uint32_t capacity) {
    size_t max_alloc;
    if (!d || !ctx || !ctx->initialized || !capacity) return -1;
    memset(d, 0, sizeof(*d));
    d->ctx = ctx;
    d->capacity = capacity;
    d->context_bytes = (size_t)capacity * DD_D * sizeof(float);
    d->history_bytes = (size_t)capacity * DD_K * sizeof(uint16_t);
    d->hidden_bytes = (size_t)capacity * DD_H * sizeof(float);
    d->logits_bytes = (size_t)capacity * DD_V * sizeof(float);
    d->target_bytes = (size_t)capacity * sizeof(uint16_t);
    d->loss_terms_bytes = (size_t)capacity * sizeof(float);
    d->gradient_bytes = sizeof(ama10_core_dynamic_decoder_gradient_t);
    max_alloc = ctx->info.max_mem_alloc_bytes > SIZE_MAX ? SIZE_MAX :
                (size_t)ctx->info.max_mem_alloc_bytes;
    if (d->context_bytes > max_alloc || d->history_bytes > max_alloc ||
        d->hidden_bytes > max_alloc || d->logits_bytes > max_alloc ||
        d->gradient_bytes > max_alloc ||
        ama10_ocl_build_program(ctx, dd_opencl_source, NULL, &d->program) != 0 ||
        ama10_ocl_create_kernel(d->program, "dd_hidden", &d->hidden_kernel) != 0 ||
        ama10_ocl_create_kernel(d->program, "dd_logits", &d->logits_kernel) != 0 ||
        ama10_ocl_create_kernel(d->program, "dd_ce", &d->ce_kernel) != 0 ||
        ama10_ocl_create_kernel(d->program, "dd_loss", &d->loss_kernel) != 0 ||
        ama10_ocl_create_kernel(d->program, "dd_dhidden", &d->dhidden_kernel) != 0 ||
        ama10_ocl_create_kernel(d->program, "dd_dcontext", &d->dcontext_kernel) != 0 ||
        ama10_ocl_create_kernel(d->program, "dd_gwcontext", &d->gwcontext_kernel) != 0 ||
        ama10_ocl_create_kernel(d->program, "dd_gembedding", &d->gembedding_kernel) != 0 ||
        ama10_ocl_create_kernel(d->program, "dd_ggain", &d->ggain_kernel) != 0 ||
        ama10_ocl_create_kernel(d->program, "dd_gbh", &d->gbias_kernel) != 0 ||
        ama10_ocl_create_kernel(d->program, "dd_gwoutput", &d->gwoutput_kernel) != 0 ||
        ama10_ocl_create_kernel(d->program, "dd_gbout", &d->gboutput_kernel) != 0)
        goto fail;
    DD_ALLOC(context, d->context_bytes);
    DD_ALLOC(history_ids, d->history_bytes);
    DD_ALLOC(params, sizeof(ama10_core_dynamic_decoder_params_t));
    DD_ALLOC(hidden, d->hidden_bytes);
    DD_ALLOC(logits, d->logits_bytes);
    DD_ALLOC(targets, d->target_bytes);
    DD_ALLOC(mask, (size_t)capacity * sizeof(uint8_t));
    DD_ALLOC(d_logits, d->logits_bytes);
    DD_ALLOC(d_hidden, d->hidden_bytes);
    DD_ALLOC(d_context, d->context_bytes);
    DD_ALLOC(loss_terms, d->loss_terms_bytes);
    DD_ALLOC(loss, sizeof(float));
    DD_ALLOC(gradients, d->gradient_bytes);
    d->initialized = 1;
    return 0;
fail:
    ama10_core_dynamic_decoder_destroy(d);
    return -2;
}

void ama10_core_dynamic_decoder_destroy(ama10_core_dynamic_decoder_t *d) {
    if (!d) return;
    if (d->ctx && d->ctx->initialized) {
        DD_FREE(context, d->context_bytes);
        DD_FREE(history_ids, d->history_bytes);
        DD_FREE(params, sizeof(ama10_core_dynamic_decoder_params_t));
        DD_FREE(hidden, d->hidden_bytes);
        DD_FREE(logits, d->logits_bytes);
        DD_FREE(targets, d->target_bytes);
        DD_FREE(mask, (size_t)d->capacity * sizeof(uint8_t));
        DD_FREE(d_logits, d->logits_bytes);
        DD_FREE(d_hidden, d->hidden_bytes);
        DD_FREE(d_context, d->context_bytes);
        DD_FREE(loss_terms, d->loss_terms_bytes);
        DD_FREE(loss, sizeof(float));
        DD_FREE(gradients, d->gradient_bytes);
#define DD_KFREE(member) do { if (d->member) ama10_ocl_release_kernel(d->member); } while (0)
        DD_KFREE(hidden_kernel); DD_KFREE(logits_kernel); DD_KFREE(ce_kernel);
        DD_KFREE(loss_kernel); DD_KFREE(dhidden_kernel); DD_KFREE(dcontext_kernel);
        DD_KFREE(gwcontext_kernel); DD_KFREE(gembedding_kernel); DD_KFREE(ggain_kernel);
        DD_KFREE(gbias_kernel); DD_KFREE(gwoutput_kernel); DD_KFREE(gboutput_kernel);
#undef DD_KFREE
        if (d->program) ama10_ocl_release_program(d->program);
    }
    memset(d, 0, sizeof(*d));
}

int ama10_core_dynamic_decoder_bind_params(
    ama10_core_dynamic_decoder_t *d,
    const ama10_core_dynamic_decoder_params_t *p) {
    if (!d || !d->initialized || !p ||
        ama10_ocl_h2d(d->ctx, d->params, 0u, p, sizeof(*p)) != 0) return -1;
    d->parameters_bound = 1;
    return 0;
}

void ama10_core_dynamic_decoder_unbind_params(
    ama10_core_dynamic_decoder_t *d) {
    if (d) d->parameters_bound = 0;
}

static int dd_set_mem(ama10_cl_kernel_t k, uint32_t i, ama10_cl_mem_t m) {
    return ama10_ocl_set_arg(k, i, sizeof(m), &m);
}

static int dd_set_u32(ama10_cl_kernel_t k, uint32_t i, uint32_t n) {
    return ama10_ocl_set_arg(k, i, sizeof(n), &n);
}

static int dd_launch(ama10_ocl_ctx_t *ctx, ama10_cl_kernel_t k, size_t n) {
    size_t local, global;
    if (dd_local(ctx, &local) != 0) return -1;
    global = dd_round_up(n, local);
    return ama10_ocl_launch_1d(ctx, k, global, local);
}

static int dd_buffer_has(ama10_ocl_ctx_t *ctx, ama10_cl_mem_t mem,
                         size_t bytes) {
    size_t actual = 0u;
    int status = 0;
    return mem && ama10_ocl_mem_size(ctx, mem, &actual, &status) == 0 &&
           status == 0 && actual >= bytes;
}

int ama10_core_dynamic_decoder_forward_device(
    ama10_core_dynamic_decoder_t *d,
    const ama10_core_dynamic_decoder_params_t *p,
    ama10_cl_mem_t context_device, const uint16_t *ids, uint32_t n,
    ama10_cl_mem_t *out_logits_device) {
    size_t context_bytes;
    if (out_logits_device) *out_logits_device = NULL;
    if (!d || !d->initialized || !p || !context_device || !ids || !n ||
        n > d->capacity || !out_logits_device ||
        dd_mul_size((size_t)n, (size_t)DD_D * sizeof(float),
                    &context_bytes) != 0 ||
        !dd_buffer_has(d->ctx, context_device, context_bytes) ||
        context_device == d->hidden || context_device == d->logits ||
        context_device == d->params || context_device == d->history_ids ||
        context_device == d->d_logits || context_device == d->d_hidden ||
        context_device == d->d_context || context_device == d->gradients)
        return -1;
    for (size_t i = 0; i < (size_t)n * DD_K; ++i)
        if (ids[i] >= DD_V) return -2;
    d->forward_ready = 0;
    d->ce_ready = 0;
    d->active_context = NULL;
    if (ama10_ocl_h2d(d->ctx, d->history_ids, 0u, ids,
            (size_t)n * DD_K * sizeof(uint16_t)) != 0 ||
        (!d->parameters_bound &&
         ama10_ocl_h2d(d->ctx, d->params, 0u, p, sizeof(*p)) != 0) ||
        dd_set_mem(d->hidden_kernel, 0u, context_device) != 0 ||
        dd_set_mem(d->hidden_kernel, 1u, d->history_ids) != 0 ||
        dd_set_mem(d->hidden_kernel, 2u, d->params) != 0 ||
        dd_set_mem(d->hidden_kernel, 3u, d->hidden) != 0 ||
        dd_set_u32(d->hidden_kernel, 4u, n) != 0 ||
        dd_launch(d->ctx, d->hidden_kernel, (size_t)n * DD_H) != 0 ||
        dd_set_mem(d->logits_kernel, 0u, d->hidden) != 0 ||
        dd_set_mem(d->logits_kernel, 1u, d->params) != 0 ||
        dd_set_mem(d->logits_kernel, 2u, d->logits) != 0 ||
        dd_set_u32(d->logits_kernel, 3u, n) != 0 ||
        dd_launch(d->ctx, d->logits_kernel, (size_t)n * DD_V) != 0)
        return -3;
    d->active_context = context_device;
    d->last_positions = n;
    d->forward_ready = 1;
    *out_logits_device = d->logits;
    return 0;
}

int ama10_core_dynamic_decoder_forward_opencl(
    ama10_core_dynamic_decoder_t *d,
    const ama10_core_dynamic_decoder_params_t *p,
    const float *context, const uint16_t *ids, uint32_t n,
    float *out_logits) {
    ama10_cl_mem_t logits_device = NULL;
    if (!d || !d->initialized || !p || !context || !ids || !n ||
        n > d->capacity || !out_logits ||
        ama10_ocl_h2d(d->ctx, d->context, 0u, context,
            (size_t)n * DD_D * sizeof(float)) != 0 ||
        ama10_core_dynamic_decoder_forward_device(d, p, d->context, ids, n,
            &logits_device) != 0 ||
        ama10_ocl_d2h(d->ctx, out_logits, logits_device, 0u,
            (size_t)n * DD_V * sizeof(float)) != 0) return -3;
    return 0;
}

int ama10_core_dynamic_decoder_masked_ce_device(
    ama10_core_dynamic_decoder_t *d, const uint16_t *targets,
    const uint8_t *mask, uint32_t n, float *out_loss) {
    uint32_t active = 0;
    if (!d || !d->initialized || !targets || !mask || !n ||
        n > d->capacity || !out_loss || !d->forward_ready ||
        d->last_positions != n) return -1;
    d->ce_ready = 0;
    for (uint32_t i = 0; i < n; ++i) {
        if (targets[i] >= DD_V) return -2;
        active += mask[i] != 0;
    }
    if (!active || ama10_ocl_h2d(d->ctx, d->targets, 0u, targets,
            (size_t)n * sizeof(uint16_t)) != 0 ||
        ama10_ocl_h2d(d->ctx, d->mask, 0u, mask,
            (size_t)n * sizeof(uint8_t)) != 0 ||
        dd_set_mem(d->ce_kernel, 0u, d->logits) != 0 ||
        dd_set_mem(d->ce_kernel, 1u, d->targets) != 0 ||
        dd_set_mem(d->ce_kernel, 2u, d->mask) != 0 ||
        dd_set_mem(d->ce_kernel, 3u, d->d_logits) != 0 ||
        dd_set_mem(d->ce_kernel, 4u, d->loss_terms) != 0 ||
        dd_set_u32(d->ce_kernel, 5u, n) != 0 ||
        dd_set_u32(d->ce_kernel, 6u, active) != 0 ||
        dd_launch(d->ctx, d->ce_kernel, n) != 0 ||
        dd_set_mem(d->loss_kernel, 0u, d->loss_terms) != 0 ||
        dd_set_mem(d->loss_kernel, 1u, d->loss) != 0 ||
        dd_set_u32(d->loss_kernel, 2u, n) != 0 ||
        dd_set_u32(d->loss_kernel, 3u, active) != 0 ||
        dd_launch(d->ctx, d->loss_kernel, 1u) != 0 ||
        ama10_ocl_d2h(d->ctx, out_loss, d->loss, 0u, sizeof(float)) != 0)
        return -3;
    if (!isfinite(*out_loss)) return -4;
    d->ce_ready = 1;
    return 0;
}

int ama10_core_dynamic_decoder_masked_ce_opencl(
    ama10_core_dynamic_decoder_t *d, const uint16_t *targets,
    const uint8_t *mask, uint32_t n, float *out_loss) {
    return ama10_core_dynamic_decoder_masked_ce_device(
        d, targets, mask, n, out_loss);
}

int ama10_core_dynamic_decoder_backward_device(
    ama10_core_dynamic_decoder_t *d,
    const ama10_core_dynamic_decoder_params_t *p,
    uint32_t n, ama10_cl_mem_t *out_d_context_device,
    ama10_core_dynamic_decoder_gradient_t *out_g) {
    size_t gwc = (size_t)DD_D * DD_H, ge = (size_t)DD_V * DD_H;
    size_t ggain = (size_t)DD_K * DD_H, gwo = (size_t)DD_H * DD_V;
    if (out_d_context_device) *out_d_context_device = NULL;
    if (!d || !d->initialized || !p || !n || n > d->capacity ||
        !out_d_context_device || !out_g || !d->forward_ready ||
        !d->ce_ready || d->last_positions != n || !d->active_context ||
        ama10_ocl_h2d(d->ctx, d->params, 0u, p, sizeof(*p)) != 0) return -1;
    if (dd_set_mem(d->dhidden_kernel, 0u, d->d_logits) != 0 ||
        dd_set_mem(d->dhidden_kernel, 1u, d->hidden) != 0 ||
        dd_set_mem(d->dhidden_kernel, 2u, d->params) != 0 ||
        dd_set_mem(d->dhidden_kernel, 3u, d->d_hidden) != 0 ||
        dd_set_u32(d->dhidden_kernel, 4u, n) != 0 ||
        dd_launch(d->ctx, d->dhidden_kernel, (size_t)n * DD_H) != 0 ||
        dd_set_mem(d->dcontext_kernel, 0u, d->d_hidden) != 0 ||
        dd_set_mem(d->dcontext_kernel, 1u, d->params) != 0 ||
        dd_set_mem(d->dcontext_kernel, 2u, d->d_context) != 0 ||
        dd_set_u32(d->dcontext_kernel, 3u, n) != 0 ||
        dd_launch(d->ctx, d->dcontext_kernel, (size_t)n * DD_D) != 0 ||
        dd_set_mem(d->gwcontext_kernel, 0u, d->active_context) != 0 ||
        dd_set_mem(d->gwcontext_kernel, 1u, d->d_hidden) != 0 ||
        dd_set_mem(d->gwcontext_kernel, 2u, d->gradients) != 0 ||
        dd_set_u32(d->gwcontext_kernel, 3u, n) != 0 ||
        dd_launch(d->ctx, d->gwcontext_kernel, gwc) != 0 ||
        dd_set_mem(d->gembedding_kernel, 0u, d->history_ids) != 0 ||
        dd_set_mem(d->gembedding_kernel, 1u, d->d_hidden) != 0 ||
        dd_set_mem(d->gembedding_kernel, 2u, d->params) != 0 ||
        dd_set_mem(d->gembedding_kernel, 3u, d->gradients) != 0 ||
        dd_set_u32(d->gembedding_kernel, 4u, n) != 0 ||
        dd_launch(d->ctx, d->gembedding_kernel, ge) != 0 ||
        dd_set_mem(d->ggain_kernel, 0u, d->history_ids) != 0 ||
        dd_set_mem(d->ggain_kernel, 1u, d->d_hidden) != 0 ||
        dd_set_mem(d->ggain_kernel, 2u, d->params) != 0 ||
        dd_set_mem(d->ggain_kernel, 3u, d->gradients) != 0 ||
        dd_set_u32(d->ggain_kernel, 4u, n) != 0 ||
        dd_launch(d->ctx, d->ggain_kernel, ggain) != 0 ||
        dd_set_mem(d->gbias_kernel, 0u, d->d_hidden) != 0 ||
        dd_set_mem(d->gbias_kernel, 1u, d->gradients) != 0 ||
        dd_set_u32(d->gbias_kernel, 2u, n) != 0 ||
        dd_launch(d->ctx, d->gbias_kernel, DD_H) != 0 ||
        dd_set_mem(d->gwoutput_kernel, 0u, d->hidden) != 0 ||
        dd_set_mem(d->gwoutput_kernel, 1u, d->d_logits) != 0 ||
        dd_set_mem(d->gwoutput_kernel, 2u, d->gradients) != 0 ||
        dd_set_u32(d->gwoutput_kernel, 3u, n) != 0 ||
        dd_launch(d->ctx, d->gwoutput_kernel, gwo) != 0 ||
        dd_set_mem(d->gboutput_kernel, 0u, d->d_logits) != 0 ||
        dd_set_mem(d->gboutput_kernel, 1u, d->gradients) != 0 ||
        dd_set_u32(d->gboutput_kernel, 2u, n) != 0 ||
        dd_launch(d->ctx, d->gboutput_kernel, DD_V) != 0 ||
        ama10_ocl_d2h(d->ctx, out_g, d->gradients, 0u, sizeof(*out_g)) != 0)
        return -2;
    *out_d_context_device = d->d_context;
    return 0;
}

int ama10_core_dynamic_decoder_backward_opencl(
    ama10_core_dynamic_decoder_t *d,
    const ama10_core_dynamic_decoder_params_t *p,
    const float *context, const uint16_t *ids, uint32_t n,
    float *out_dc, ama10_core_dynamic_decoder_gradient_t *out_g) {
    ama10_cl_mem_t dc_device = NULL;
    if (!context || !ids) return -1;
    (void)context;
    (void)ids;
    if (!d || !out_dc ||
        ama10_core_dynamic_decoder_backward_device(d, p, n, &dc_device,
            out_g) != 0 ||
        ama10_ocl_d2h(d->ctx, out_dc, dc_device, 0u,
            (size_t)n * DD_D * sizeof(float)) != 0) return -1;
    return 0;
}

static double dd_max_abs(const float *a, const float *b, size_t n) {
    double m = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double e = fabs((double)a[i] - (double)b[i]);
        if (e > m) m = e;
    }
    return m;
}

int ama10_core_dynamic_decoder_self_test(
    ama10_ocl_ctx_t *ctx, double *out_forward, double *out_vjp,
    double *out_fd) {
    enum { TEST_POSITIONS = 3 };
    const uint32_t n = TEST_POSITIONS;
    ama10_core_dynamic_decoder_t d;
    ama10_core_dynamic_decoder_params_t *p = NULL;
    ama10_core_dynamic_decoder_gradient_t *g_cpu = NULL, *g_gpu = NULL;
    ama10_core_dynamic_decoder_gradient_t *g_device = NULL;
    float *context = NULL, *hidden_cpu = NULL, *hidden_gpu = NULL;
    float *logits_cpu = NULL, *logits_gpu = NULL, *dy_cpu = NULL;
    float *dc_cpu = NULL, *dc_gpu = NULL;
    float *logits_device_host = NULL, *dc_device_host = NULL;
    ama10_cl_mem_t external_context = NULL, logits_device = NULL;
    ama10_cl_mem_t dcontext_device = NULL;
    uint16_t ids[n * DD_K], targets[n];
    uint8_t mask[TEST_POSITIONS] = {1u, 0u, 1u};
    float loss_cpu = 0.0f, loss_gpu = 0.0f, loss_host_api = 0.0f;
    uint64_t seed = UINT64_C(0x4192e1);
    double mf = 0.0, mv = 0.0, mfd = 0.0;
    const char *stage = "allocate host fixture";
    int ready = 0, rc = -1;
    if (!ctx || !ctx->initialized || !out_forward || !out_vjp || !out_fd)
        return -1;
    memset(&d, 0, sizeof(d));
    p = (ama10_core_dynamic_decoder_params_t *)malloc(sizeof(*p));
    g_cpu = (ama10_core_dynamic_decoder_gradient_t *)malloc(sizeof(*g_cpu));
    g_gpu = (ama10_core_dynamic_decoder_gradient_t *)malloc(sizeof(*g_gpu));
    g_device = (ama10_core_dynamic_decoder_gradient_t *)malloc(sizeof(*g_device));
    if (!p || !g_cpu || !g_gpu || !g_device) goto cleanup;
    ama10_core_dynamic_decoder_default(p, seed);
    context = (float *)malloc((size_t)n * DD_D * sizeof(float));
    hidden_cpu = (float *)malloc((size_t)n * DD_H * sizeof(float));
    hidden_gpu = (float *)malloc((size_t)n * DD_H * sizeof(float));
    logits_cpu = (float *)malloc((size_t)n * DD_V * sizeof(float));
    logits_gpu = (float *)malloc((size_t)n * DD_V * sizeof(float));
    dy_cpu = (float *)malloc((size_t)n * DD_V * sizeof(float));
    dc_cpu = (float *)malloc((size_t)n * DD_D * sizeof(float));
    dc_gpu = (float *)malloc((size_t)n * DD_D * sizeof(float));
    logits_device_host = (float *)malloc((size_t)n * DD_V * sizeof(float));
    dc_device_host = (float *)malloc((size_t)n * DD_D * sizeof(float));
    if (!context || !hidden_cpu || !hidden_gpu || !logits_cpu || !logits_gpu ||
        !dy_cpu || !dc_cpu || !dc_gpu || !logits_device_host ||
        !dc_device_host) goto cleanup;
    for (size_t i = 0; i < (size_t)n * DD_D; ++i)
        context[i] = dd_rng_signed(&seed) * 0.1f;
    for (size_t i = 0; i < (size_t)n * DD_K; ++i)
        ids[i] = (uint16_t)(dd_rng_next(&seed) % DD_V);
    for (uint32_t i = 0; i < n; ++i)
        targets[i] = (uint16_t)((i * 17u + 3u) % DD_V);
    stage = "CPU forward/CE/VJP";
    if (ama10_core_dynamic_decoder_forward_cpu(p, context, ids, n,
            hidden_cpu, logits_cpu) != 0 ||
        ama10_core_dynamic_decoder_masked_ce_cpu(logits_cpu, targets, mask,
            n, &loss_cpu, dy_cpu) != 0 ||
        ama10_core_dynamic_decoder_backward_cpu(p, context, ids, n,
            hidden_cpu, dy_cpu, dc_cpu, g_cpu) != 0 ||
        (stage = "OpenCL init/build", ama10_core_dynamic_decoder_init(&d, ctx, n)) != 0) goto cleanup;
    ready = 1;
    stage = "OpenCL forward/CE/VJP";
    if (ama10_core_dynamic_decoder_forward_opencl(&d, p, context, ids, n,
            logits_gpu) != 0 ||
        ama10_core_dynamic_decoder_masked_ce_opencl(&d, targets, mask, n,
            &loss_gpu) != 0 ||
        ama10_core_dynamic_decoder_backward_opencl(&d, p, context, ids, n,
            dc_gpu, g_gpu) != 0) goto cleanup;
    loss_host_api = loss_gpu;
    mf = dd_max_abs(logits_cpu, logits_gpu, (size_t)n * DD_V);
    if (fabs((double)loss_cpu - loss_gpu) > mf) mf = fabs((double)loss_cpu - loss_gpu);
    mv = dd_max_abs(dc_cpu, dc_gpu, (size_t)n * DD_D);
    if (dd_max_abs((float *)g_cpu, (float *)g_gpu,
            sizeof(*g_cpu) / sizeof(float)) > mv)
        mv = dd_max_abs((float *)g_cpu, (float *)g_gpu,
            sizeof(*g_cpu) / sizeof(float));

    /* Exercise the device-buffer API with a separately allocated GPU context.
     * Its context input and its logits / context-gradient outputs stay device
     * resident; only test observations and parameter gradients cross to host. */
    stage = "device-buffer forward/CE/VJP parity";
    external_context = ama10_ocl_alloc(ctx, (size_t)n * DD_D * sizeof(float));
    if (!external_context || ama10_ocl_h2d(ctx, external_context, 0u,
            context, (size_t)n * DD_D * sizeof(float)) != 0 ||
        ama10_core_dynamic_decoder_forward_device(&d, p, external_context,
            ids, n, &logits_device) != 0 ||
        ama10_ocl_d2h(ctx, logits_device_host, logits_device, 0u,
            (size_t)n * DD_V * sizeof(float)) != 0 ||
        ama10_core_dynamic_decoder_masked_ce_device(&d, targets, mask, n,
            &loss_gpu) != 0 ||
        ama10_core_dynamic_decoder_backward_device(&d, p, n,
            &dcontext_device, g_device) != 0 ||
        ama10_ocl_d2h(ctx, dc_device_host, dcontext_device, 0u,
            (size_t)n * DD_D * sizeof(float)) != 0) goto cleanup;
    {
        double err = dd_max_abs(logits_gpu, logits_device_host,
                                (size_t)n * DD_V);
        double loss_err = fabs((double)loss_host_api - loss_gpu);
        if (loss_err > err) err = loss_err;
        if (err > mf) mf = err;
        err = dd_max_abs(dc_gpu, dc_device_host, (size_t)n * DD_D);
        loss_err = dd_max_abs((float *)g_gpu, (float *)g_device,
                              sizeof(*g_gpu) / sizeof(float));
        if (loss_err > err) err = loss_err;
        if (err > mv) mv = err;
    }

    /* Check representative entries from each parameter block and context. */
    {
        float *probe[7] = {
            &p->context_weights[13],
            &p->history_embedding[(size_t)ids[0] * DD_H + 7u],
            &p->history_gain[19], &p->hidden_bias[5],
            &p->output_weights[31], &p->output_bias[3], &context[41]
        };
        float analytic[7] = {
            g_cpu->context_weights[13],
            g_cpu->history_embedding[(size_t)ids[0] * DD_H + 7u],
            g_cpu->history_gain[19], g_cpu->hidden_bias[5],
            g_cpu->output_weights[31], g_cpu->output_bias[3], dc_cpu[41]
        };
        for (unsigned i = 0; i < 7; ++i) {
            float old = *probe[i], lp, lm, eps = 2.5e-1f;
            *probe[i] = old + eps;
            if (ama10_core_dynamic_decoder_forward_cpu(p, context, ids, n,
                    hidden_cpu, logits_cpu) != 0 ||
                ama10_core_dynamic_decoder_masked_ce_cpu(logits_cpu, targets,
                    mask, n, &lp, dy_cpu) != 0) goto cleanup;
            *probe[i] = old - eps;
            if (ama10_core_dynamic_decoder_forward_cpu(p, context, ids, n,
                    hidden_cpu, logits_cpu) != 0 ||
                ama10_core_dynamic_decoder_masked_ce_cpu(logits_cpu, targets,
                    mask, n, &lm, dy_cpu) != 0) goto cleanup;
            *probe[i] = old;
            {
                double numeric = ((double)lp - lm) / (2.0 * eps);
                double err = fabs(numeric - analytic[i]) /
                    fmax(1.0e-4, fmax(fabs(numeric), fabs(analytic[i])));
                if (err > mfd) mfd = err;
            }
        }
    }
    *out_forward = mf;
    *out_vjp = mv;
    *out_fd = mfd;
    if (mf < 3e-4 && mv < 3e-4 && mfd < 3e-2) {
        printf("[CORE-DYNAMIC-DECODER] PASS positions=%u forward_abs=%.9g vjp_abs=%.9g fd_rel=%.9g active_mask=2 causal_history=%u\n",
               n, mf, mv, mfd, DD_K);
        rc = 0;
    } else {
        fprintf(stderr, "[CORE-DYNAMIC-DECODER] FAIL forward=%.9g vjp=%.9g fd=%.9g\n",
                mf, mv, mfd);
        rc = -2;
    }
cleanup:
    if (rc != 0) fprintf(stderr, "[CORE-DYNAMIC-DECODER] self-test stage=%s failed\n", stage);
    if (external_context) ama10_ocl_free(ctx, &external_context,
                                         (size_t)n * DD_D * sizeof(float));
    if (ready) ama10_core_dynamic_decoder_destroy(&d);
    free(context); free(hidden_cpu); free(hidden_gpu); free(logits_cpu);
    free(logits_gpu); free(dy_cpu); free(dc_cpu); free(dc_gpu);
    free(logits_device_host); free(dc_device_host);
    free(p); free(g_cpu); free(g_gpu); free(g_device);
    return rc;
}
