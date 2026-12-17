#include "ama10_core_synaptic_vjp.h"

#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define SVJP_N AMA10_CORE_NODES
#define SVJP_E AMA10_CORE_EDGES
#define SVJP_Q AMA10_CORE_QUERY

static const char core_svjp_source_0[] =
"#define N 1024u\n#define E 8192u\n#define Q 32u\n"
"inline float sv_sig(float x){return 1.0f/(1.0f+exp(-x));}\n"
"inline float sv_drive(float u){float p=fmax(u,0.0f);return p/(1.0f+p);}\n"
"inline float sv_logit(uint b,uint e,__global const float *base,__global const float *gf,__global const float *gs,__global const float *eq,__global const float *fast,__global const float *slow,__global const float *query){float v=base[e]+gf[e]*fast[(ulong)b*E+e]+gs[e]*slow[(ulong)b*E+e];for(uint q=0;q<Q;q++)v=fma(eq[(ulong)e*Q+q],query[(ulong)b*Q+q],v);return v;}\n"
"__kernel void sv_forward(__global const float *z,__global const float *query,__global const float *prev,__global const float *fast,__global const float *slow,__global const float *base,__global const float *gf,__global const float *gs,__global const float *eq,__global const float *tc,__global const float *th,__global const uint *source,__global const uint *inoff,__global const uint *inedge,__global float *activity,__global float *prob,uint batch){ulong ix=get_global_id(0);if(ix>=(ulong)batch*N)return;uint b=(uint)(ix/N),i=(uint)(ix%N),first=inoff[i],last=inoff[i+1],ne=last-first;float logits[8],mx=-3.402823466e38f,den=0.0f,msg=0.0f;for(uint k=0;k<ne;k++){uint e=inedge[first+k];logits[k]=sv_logit(b,e,base,gf,gs,eq,fast,slow,query);mx=fmax(mx,logits[k]);}for(uint k=0;k<ne;k++){uint e=inedge[first+k];float p=exp(logits[k]-mx);prob[(ulong)b*E+e]=p;den+=p;}if(ne&&den>0.0f){for(uint k=0;k<ne;k++){uint e=inedge[first+k],s=source[e];ulong be=(ulong)b*E+e;float p=prob[be]/den;prob[be]=p;msg=fma(p,prev[(ulong)b*N+s],msg);}}float rho=sv_sig(tc[i]),u=z[ix]-th[i];activity[ix]=(1.0f-rho)*sv_drive(u)+rho*msg;}\n"
"__kernel void sv_trace_bwd(__global const uint *source,__global const uint *target,__global const float *activity,__global const float *fast,__global const float *slow,__global const float *dnextf,__global const float *dnexts,__global const float *base,__global const float *tc,__global float *dpre,__global float *dpost,__global float *dbase,__global float *drf,__global float *drs,__global float *dfast,__global float *dslow,uint batch){ulong ix=get_global_id(0);if(ix>=(ulong)batch*E)return;uint b=(uint)(ix/E),e=(uint)(ix%E),s=source[e],t=target[e];ulong si=(ulong)b*N+s,ti=(ulong)b*N+t;float pre=activity[si],post=activity[ti],w=base[e],th=tanh(w*pre),err=post-th,elig=pre*err,rf=sv_sig(tc[s]),rs=sv_sig(tc[N+s]),fn=rf*fast[ix]+(1.0f-rf)*elig;float gslow=dnexts[ix],gfn=dnextf[ix]+(1.0f-rs)*gslow,gelig=(1.0f-rf)*gfn,one=1.0f-th*th;dpre[ix]=gelig*(err-w*pre*one);dpost[ix]=gelig*pre;dbase[ix]=-gelig*pre*pre*one;drf[ix]=gfn*(fast[ix]-elig);drs[ix]=gslow*(slow[ix]-fn);dfast[ix]=rf*gfn;dslow[ix]=rs*gslow;}\n"
;

static const char core_svjp_source_1[] =
"__kernel void sv_node_bwd(__global const float *z,__global const float *query,__global const float *prev,__global const float *fast,__global const float *slow,__global const float *base,__global const float *gf,__global const float *gs,__global const float *eq,__global const float *tc,__global const float *th,__global const uint *source,__global const uint *inoff,__global const uint *inedge,__global const uint *outoff,__global const uint *outedge,__global const float *prob,__global const float *dpre,__global const float *dpost,__global const float *ddirect,__global const float *activity,__global float *dactivity,__global float *dz,__global float *dmsg,__global float *dlogit,__global float *dleak,__global float *dthreshold,uint batch){ulong ix=get_global_id(0);if(ix>=(ulong)batch*N)return;uint b=(uint)(ix/N),i=(uint)(ix%N);float da=ddirect[ix],msg=0.0f;for(uint p=outoff[i];p<outoff[i+1];p++)da+=dpre[(ulong)b*E+outedge[p]];uint first=inoff[i],last=inoff[i+1];for(uint p=first;p<last;p++){uint e=inedge[p],s=source[e];da+=dpost[(ulong)b*E+e];msg=fma(prob[(ulong)b*E+e],prev[(ulong)b*N+s],msg);}dactivity[ix]=da;float rho=sv_sig(tc[i]),u=z[ix]-th[i],pos=fmax(u,0.0f),dp=(u>0.0f)?1.0f/((1.0f+pos)*(1.0f+pos)):0.0f;dz[ix]=da*(1.0f-rho)*dp;dthreshold[ix]=-dz[ix];float drho=da*(msg-sv_drive(u));dleak[ix]=drho*rho*(1.0f-rho);float gm=rho*da;dmsg[ix]=gm;for(uint p=first;p<last;p++){uint e=inedge[p],s=source[e];dlogit[(ulong)b*E+e]=prob[(ulong)b*E+e]*(prev[(ulong)b*N+s]-msg)*gm;}}\n"
;

static const char core_svjp_source_2[] =
"__kernel void sv_edge_bwd(__global const float *query,__global const float *fast,__global const float *slow,__global const float *gf,__global const float *gs,__global const float *prob,__global const float *dlogit,__global const float *dbase_trace,__global const float *dfast_trace,__global const float *dslow_trace,__global float *dfast,__global float *dslow,__global float *dbase,__global float *dgf,__global float *dgs,__global float *deq,uint batch){uint e=(uint)get_global_id(0);if(e>=E)return;float sb=0.0f,sgf=0.0f,sgs=0.0f;for(uint b=0;b<batch;b++){ulong be=(ulong)b*E+e;float g=dlogit[be];sb+=g+dbase_trace[be];sgf=fma(g,fast[be],sgf);sgs=fma(g,slow[be],sgs);dfast[be]=dfast_trace[be]+g*gf[e];dslow[be]=dslow_trace[be]+g*gs[e];}dbase[e]=sb;dgf[e]=sgf;dgs[e]=sgs;for(uint q=0;q<Q;q++){float v=0.0f;for(uint b=0;b<batch;b++)v=fma(dlogit[(ulong)b*E+e],query[(ulong)b*Q+q],v);deq[(ulong)e*Q+q]=v;}}\n"
"__kernel void sv_prev_bwd(__global const uint *target,__global const uint *outoff,__global const uint *outedge,__global const float *prob,__global const float *dmsg,__global float *dprev,uint batch){ulong ix=get_global_id(0);if(ix>=(ulong)batch*N)return;uint b=(uint)(ix/N),s=(uint)(ix%N);float sum=0.0f;for(uint p=outoff[s];p<outoff[s+1];p++){uint e=outedge[p],t=target[e];sum=fma(prob[(ulong)b*E+e],dmsg[(ulong)b*N+t],sum);}dprev[ix]=sum;}\n"
"__kernel void sv_query_bwd(__global const float *eq,__global const float *dlogit,__global float *dq,uint batch){ulong ix=get_global_id(0);if(ix>=(ulong)batch*Q)return;uint b=(uint)(ix/Q),q=(uint)(ix%Q);float sum=0.0f;for(uint e=0;e<E;e++)sum=fma(dlogit[(ulong)b*E+e],eq[(ulong)e*Q+q],sum);dq[ix]=sum;}\n"
"__kernel void sv_param_reduce(__global const uint *outoff,__global const uint *outedge,__global const float *tc,__global const float *drf,__global const float *drs,__global const float *dleak,__global const float *dthreshold_in,__global float *dtc,__global float *dthreshold,uint batch){uint i=(uint)get_global_id(0);if(i>=N)return;float gf=0.0f,gs=0.0f,gh=0.0f;for(uint b=0;b<batch;b++){ulong bi=(ulong)b*N+i;gf+=dleak[bi];gh+=dthreshold_in[bi];for(uint p=outoff[i];p<outoff[i+1];p++){uint e=outedge[p];ulong be=(ulong)b*E+e;float rf=sv_sig(tc[i]),rs=sv_sig(tc[N+i]);gf+=drf[be]*rf*(1.0f-rf);gs+=drs[be]*rs*(1.0f-rs);}}dtc[i]=gf;dtc[N+i]=gs;dthreshold[i]=gh;}\n"
"__kernel void sv_decode_bf16(__global const ushort *weights,ulong source_offset,__global float *output,ulong elements){ulong i=get_global_id(0);if(i<elements)output[i]=as_float(((uint)weights[source_offset+i])<<16);}\n";


static int svjp_mul(size_t a, size_t b, size_t *out) {
    if (!out || (b && a > SIZE_MAX / b)) return -1;
    *out = a * b;
    return 0;
}

static int svjp_mem_ok(ama10_ocl_ctx_t *ctx, ama10_cl_mem_t mem, size_t bytes) {
    size_t actual = 0u;
    int status = 0;
    return mem && ama10_ocl_mem_size(ctx, mem, &actual, &status) == 0 &&
           status == 0 && actual >= bytes;
}

static int svjp_local(ama10_ocl_ctx_t *ctx, size_t *local) {
    if (!ctx || !local || !ctx->info.max_wg_size) return -1;
    *local = ctx->info.max_wg_size < 64u ? ctx->info.max_wg_size : 64u;
    while (*local && ((*local & (*local - 1u)) != 0u))
        *local &= *local - 1u;
    return *local ? 0 : -1;
}

static int svjp_set_batch(ama10_cl_kernel_t k, uint32_t arg, uint32_t batch) {
    return ama10_ocl_set_arg(k, arg, sizeof(batch), &batch);
}

static int svjp_unique_buffers(const ama10_cl_mem_t *list, size_t count) {
    for (size_t i = 0u; i < count; ++i) {
        if (!list[i]) return 0;
        for (size_t j = 0u; j < i; ++j)
            if (list[i] == list[j]) return 0;
    }
    return 1;
}

typedef struct {
    uint32_t group;
    uint8_t rank;
    uint32_t dim0;
    uint32_t dim1;
} svjp_param_spec_t;

static const svjp_param_spec_t svjp_param_specs[6] = {
    { AMA10_CORE_L_EDGE_BASE, 1u, AMA10_CORE_EDGES, 0u },
    { AMA10_CORE_L_EDGE_FAST, 1u, AMA10_CORE_EDGES, 0u },
    { AMA10_CORE_L_EDGE_SLOW, 1u, AMA10_CORE_EDGES, 0u },
    { AMA10_CORE_L_EDGE_QUERY, 2u, AMA10_CORE_EDGES, AMA10_CORE_QUERY },
    { AMA10_CORE_L_TIME_CONSTANTS, 2u, 2u, AMA10_CORE_NODES },
    { AMA10_CORE_L_THRESHOLD, 1u, AMA10_CORE_NODES, 0u }
};

static int svjp_find_param_tensor(const ama10_core_device_weights_t *weights,
                                  uint32_t layer,
                                  const svjp_param_spec_t *spec,
                                  uint64_t *out_element_offset,
                                  size_t *out_elements,
                                  size_t *out_bytes) {
    uint32_t tensor_id;
    uint64_t expected_elements;
    if (!weights || !spec || !out_element_offset || !out_elements ||
        !out_bytes || layer >= AMA10_CORE_LAYERS ||
        layer > (UINT32_MAX - (uint32_t)AMA10_CORE_T_LAYER_BASE - spec->group) / 16u)
        return -1;
    tensor_id = (uint32_t)AMA10_CORE_T_LAYER_BASE + layer * 16u + spec->group;
    expected_elements = spec->dim0;
    if (spec->rank == 2u) {
        if (!spec->dim1 || expected_elements > UINT64_MAX / spec->dim1)
            return -2;
        expected_elements *= spec->dim1;
    } else if (spec->rank != 1u) return -2;
    for (uint32_t i = 0u; i < weights->manifest.tensor_count; ++i) {
        const ama10_core_tensor_desc_t *d = &weights->manifest.tensors[i];
        uint64_t payload_offset;
        if (d->tensor_id != tensor_id || d->layer != layer) continue;
        if (d->dtype != AMA10_CORE_DTYPE_BF16 || d->rank != spec->rank ||
            d->dims[0] != spec->dim0 || d->dims[1] != spec->dim1 ||
            d->elements != expected_elements ||
            expected_elements > UINT64_MAX / 2u ||
            d->bytes != expected_elements * 2u ||
            d->offset < weights->manifest.metadata_bytes ||
            (d->offset & 1u) != 0u || d->offset > UINT64_MAX - d->bytes)
            return -2;
        payload_offset = d->offset - weights->manifest.metadata_bytes;
        if ((payload_offset & 1u) != 0u || payload_offset > SIZE_MAX ||
            payload_offset / 2u > SIZE_MAX ||
            payload_offset > weights->payload_bytes ||
            d->bytes > weights->payload_bytes - payload_offset ||
            expected_elements > SIZE_MAX || expected_elements > SIZE_MAX / sizeof(float))
            return -2;
        *out_element_offset = payload_offset / 2u;
        *out_elements = (size_t)expected_elements;
        *out_bytes = (size_t)expected_elements * sizeof(float);
        return 0;
    }
    return -3;
}

int ama10_core_synaptic_vjp_load_params(
    ama10_core_synaptic_vjp_t *v,
    const ama10_core_device_weights_t *weights,
    uint32_t layer,
    const ama10_core_synaptic_vjp_params_t *params) {
    ama10_ocl_ctx_t *ctx;
    const ama10_cl_mem_t dest[6] = {
        params ? params->edge_base : NULL,
        params ? params->edge_fast_gain : NULL,
        params ? params->edge_slow_gain : NULL,
        params ? params->edge_query : NULL,
        params ? params->time_constants : NULL,
        params ? params->threshold : NULL
    };
    ama10_cl_mem_t scratch[19];
    uint64_t offsets[6];
    size_t elements[6], bytes[6], local;
    size_t max_alloc;
    if (!v || !v->initialized || !v->ctx || !v->ctx->initialized ||
        !v->decode_bf16 || !weights || !weights->bf16_weights || !params ||
        layer >= AMA10_CORE_LAYERS ||
        weights->payload_bytes != weights->manifest.payload_bytes ||
        weights->payload_bytes > SIZE_MAX ||
        ama10_core_manifest_validate(&weights->manifest) != 0 ||
        !svjp_mem_ok(v->ctx, weights->bf16_weights,
                     (size_t)weights->payload_bytes) ||
        svjp_local(v->ctx, &local) != 0) return -1;
    ctx = v->ctx;
    max_alloc = ctx->info.max_mem_alloc_bytes > SIZE_MAX ? SIZE_MAX :
                (size_t)ctx->info.max_mem_alloc_bytes;
    for (size_t i = 0u; i < 6u; ++i)
        if (svjp_find_param_tensor(weights, layer, &svjp_param_specs[i],
                &offsets[i], &elements[i], &bytes[i]) != 0 ||
            bytes[i] > max_alloc || !svjp_mem_ok(ctx, dest[i], bytes[i]))
            return -2;
    if (!svjp_unique_buffers(dest, 6u)) return -3;

    scratch[0] = v->source; scratch[1] = v->target;
    scratch[2] = v->incoming_offsets; scratch[3] = v->incoming_edges;
    scratch[4] = v->outgoing_offsets; scratch[5] = v->outgoing_edges;
    scratch[6] = v->activity; scratch[7] = v->probabilities;
    scratch[8] = v->dlogits; scratch[9] = v->dmessages;
    scratch[10] = v->trace_dpre; scratch[11] = v->trace_dpost;
    scratch[12] = v->trace_dbase; scratch[13] = v->trace_drf;
    scratch[14] = v->trace_drs; scratch[15] = v->trace_dfast;
    scratch[16] = v->trace_dslow; scratch[17] = v->dnode_leak;
    scratch[18] = v->dnode_threshold;
    for (size_t i = 0u; i < 6u; ++i) {
        if (dest[i] == weights->bf16_weights) return -3;
        for (size_t j = 0u; j < 19u; ++j)
            if (dest[i] == scratch[j]) return -3;
    }
    for (size_t i = 0u; i < 6u; ++i) {
        uint64_t element_count = (uint64_t)elements[i];
        if (ama10_ocl_set_arg(v->decode_bf16, 0u,
                sizeof(weights->bf16_weights), &weights->bf16_weights) != 0 ||
            ama10_ocl_set_arg(v->decode_bf16, 1u,
                sizeof(offsets[i]), &offsets[i]) != 0 ||
            ama10_ocl_set_arg(v->decode_bf16, 2u,
                sizeof(dest[i]), &dest[i]) != 0 ||
            ama10_ocl_set_arg(v->decode_bf16, 3u,
                sizeof(element_count), &element_count) != 0 ||
            ama10_ocl_launch_1d(ctx, v->decode_bf16, elements[i], local) != 0)
            return -4;
    }
    return 0;
}

int ama10_core_synaptic_vjp_compute(
    ama10_core_synaptic_vjp_t *v, uint32_t batch,
    const ama10_core_synaptic_vjp_params_t *p,
    const ama10_core_synaptic_vjp_inputs_t *in,
    const ama10_core_synaptic_vjp_outputs_t *out) {
    ama10_ocl_ctx_t *ctx;
    ama10_cl_mem_t all[26];
    size_t local, node_bytes, edge_bytes, query_bytes, edge_query_bytes;
    size_t edge_elements, node_elements, query_elements;
    if (!v || !v->initialized || !v->ctx || !v->ctx->initialized ||
        !p || !in || !out || !batch || batch > v->batch_capacity ||
        batch > (uint32_t)INT_MAX) return -1;
    ctx = v->ctx;
    if (svjp_mul((size_t)batch, SVJP_N, &node_elements) != 0 ||
        svjp_mul(node_elements, sizeof(float), &node_bytes) != 0 ||
        svjp_mul((size_t)batch, SVJP_E, &edge_elements) != 0 ||
        svjp_mul(edge_elements, sizeof(float), &edge_bytes) != 0 ||
        svjp_mul((size_t)batch, SVJP_Q, &query_elements) != 0 ||
        svjp_mul(query_elements, sizeof(float), &query_bytes) != 0 ||
        svjp_mul((size_t)SVJP_E * SVJP_Q, sizeof(float),
                 &edge_query_bytes) != 0 || svjp_local(ctx, &local) != 0)
        return -2;
    all[0] = p->edge_base; all[1] = p->edge_fast_gain;
    all[2] = p->edge_slow_gain; all[3] = p->edge_query;
    all[4] = p->time_constants; all[5] = p->threshold;
    all[6] = in->z; all[7] = in->query; all[8] = in->previous_activity;
    all[9] = in->fast; all[10] = in->slow; all[11] = in->d_activity;
    all[12] = in->d_next_fast; all[13] = in->d_next_slow;
    all[14] = out->d_z; all[15] = out->d_query;
    all[16] = out->d_previous_activity; all[17] = out->d_fast;
    all[18] = out->d_slow; all[19] = out->d_activity;
    all[20] = out->d_edge_base; all[21] = out->d_edge_fast_gain;
    all[22] = out->d_edge_slow_gain; all[23] = out->d_edge_query;
    all[24] = out->d_time_constants; all[25] = out->d_threshold;
    if (!svjp_unique_buffers(all, 26u) ||
        !svjp_mem_ok(ctx, p->edge_base, (size_t)SVJP_E * sizeof(float)) ||
        !svjp_mem_ok(ctx, p->edge_fast_gain, (size_t)SVJP_E * sizeof(float)) ||
        !svjp_mem_ok(ctx, p->edge_slow_gain, (size_t)SVJP_E * sizeof(float)) ||
        !svjp_mem_ok(ctx, p->edge_query, edge_query_bytes) ||
        !svjp_mem_ok(ctx, p->time_constants, (size_t)2u * SVJP_N * sizeof(float)) ||
        !svjp_mem_ok(ctx, p->threshold, (size_t)SVJP_N * sizeof(float)) ||
        !svjp_mem_ok(ctx, in->z, node_bytes) ||
        !svjp_mem_ok(ctx, in->query, query_bytes) ||
        !svjp_mem_ok(ctx, in->previous_activity, node_bytes) ||
        !svjp_mem_ok(ctx, in->fast, edge_bytes) ||
        !svjp_mem_ok(ctx, in->slow, edge_bytes) ||
        !svjp_mem_ok(ctx, in->d_activity, node_bytes) ||
        !svjp_mem_ok(ctx, in->d_next_fast, edge_bytes) ||
        !svjp_mem_ok(ctx, in->d_next_slow, edge_bytes) ||
        !svjp_mem_ok(ctx, out->d_z, node_bytes) ||
        !svjp_mem_ok(ctx, out->d_query, query_bytes) ||
        !svjp_mem_ok(ctx, out->d_previous_activity, node_bytes) ||
        !svjp_mem_ok(ctx, out->d_fast, edge_bytes) ||
        !svjp_mem_ok(ctx, out->d_slow, edge_bytes) ||
        !svjp_mem_ok(ctx, out->d_activity, node_bytes) ||
        !svjp_mem_ok(ctx, out->d_edge_base, (size_t)SVJP_E * sizeof(float)) ||
        !svjp_mem_ok(ctx, out->d_edge_fast_gain, (size_t)SVJP_E * sizeof(float)) ||
        !svjp_mem_ok(ctx, out->d_edge_slow_gain, (size_t)SVJP_E * sizeof(float)) ||
        !svjp_mem_ok(ctx, out->d_edge_query, edge_query_bytes) ||
        !svjp_mem_ok(ctx, out->d_time_constants,
                     (size_t)2u * SVJP_N * sizeof(float)) ||
        !svjp_mem_ok(ctx, out->d_threshold,
                     (size_t)SVJP_N * sizeof(float))) return -3;

#define SVARG(k, i, x) \
    do { if (ama10_ocl_set_arg((k), (i), sizeof(x), &(x)) != 0) return -4; } while (0)
#define SVBATCH(k, i) \
    do { if (svjp_set_batch((k), (i), batch) != 0) return -4; } while (0)
    /* Recompute the exact forward node state used by the trace transition. */
    SVARG(v->forward, 0, in->z); SVARG(v->forward, 1, in->query);
    SVARG(v->forward, 2, in->previous_activity); SVARG(v->forward, 3, in->fast);
    SVARG(v->forward, 4, in->slow); SVARG(v->forward, 5, p->edge_base);
    SVARG(v->forward, 6, p->edge_fast_gain); SVARG(v->forward, 7, p->edge_slow_gain);
    SVARG(v->forward, 8, p->edge_query); SVARG(v->forward, 9, p->time_constants);
    SVARG(v->forward, 10, p->threshold); SVARG(v->forward, 11, v->source);
    SVARG(v->forward, 12, v->incoming_offsets); SVARG(v->forward, 13, v->incoming_edges);
    SVARG(v->forward, 14, v->activity); SVARG(v->forward, 15, v->probabilities);
    SVBATCH(v->forward, 16);
    if (ama10_ocl_launch_1d(ctx, v->forward, node_elements, local) != 0) return -5;

    SVARG(v->trace_backward, 0, v->source); SVARG(v->trace_backward, 1, v->target);
    SVARG(v->trace_backward, 2, v->activity); SVARG(v->trace_backward, 3, in->fast);
    SVARG(v->trace_backward, 4, in->slow); SVARG(v->trace_backward, 5, in->d_next_fast);
    SVARG(v->trace_backward, 6, in->d_next_slow); SVARG(v->trace_backward, 7, p->edge_base);
    SVARG(v->trace_backward, 8, p->time_constants); SVARG(v->trace_backward, 9, v->trace_dpre);
    SVARG(v->trace_backward, 10, v->trace_dpost); SVARG(v->trace_backward, 11, v->trace_dbase);
    SVARG(v->trace_backward, 12, v->trace_drf); SVARG(v->trace_backward, 13, v->trace_drs);
    SVARG(v->trace_backward, 14, v->trace_dfast); SVARG(v->trace_backward, 15, v->trace_dslow);
    SVBATCH(v->trace_backward, 16);
    if (ama10_ocl_launch_1d(ctx, v->trace_backward, edge_elements, local) != 0) return -6;

    SVARG(v->node_backward, 0, in->z); SVARG(v->node_backward, 1, in->query);
    SVARG(v->node_backward, 2, in->previous_activity); SVARG(v->node_backward, 3, in->fast);
    SVARG(v->node_backward, 4, in->slow); SVARG(v->node_backward, 5, p->edge_base);
    SVARG(v->node_backward, 6, p->edge_fast_gain); SVARG(v->node_backward, 7, p->edge_slow_gain);
    SVARG(v->node_backward, 8, p->edge_query); SVARG(v->node_backward, 9, p->time_constants);
    SVARG(v->node_backward, 10, p->threshold); SVARG(v->node_backward, 11, v->source);
    SVARG(v->node_backward, 12, v->incoming_offsets); SVARG(v->node_backward, 13, v->incoming_edges);
    SVARG(v->node_backward, 14, v->outgoing_offsets); SVARG(v->node_backward, 15, v->outgoing_edges);
    SVARG(v->node_backward, 16, v->probabilities); SVARG(v->node_backward, 17, v->trace_dpre);
    SVARG(v->node_backward, 18, v->trace_dpost); SVARG(v->node_backward, 19, in->d_activity);
    SVARG(v->node_backward, 20, v->activity); SVARG(v->node_backward, 21, out->d_activity);
    SVARG(v->node_backward, 22, out->d_z); SVARG(v->node_backward, 23, v->dmessages);
    SVARG(v->node_backward, 24, v->dlogits); SVARG(v->node_backward, 25, v->dnode_leak);
    SVARG(v->node_backward, 26, v->dnode_threshold); SVBATCH(v->node_backward, 27);
    if (ama10_ocl_launch_1d(ctx, v->node_backward, node_elements, local) != 0) return -7;

    SVARG(v->edge_backward, 0, in->query); SVARG(v->edge_backward, 1, in->fast);
    SVARG(v->edge_backward, 2, in->slow); SVARG(v->edge_backward, 3, p->edge_fast_gain);
    SVARG(v->edge_backward, 4, p->edge_slow_gain); SVARG(v->edge_backward, 5, v->probabilities);
    SVARG(v->edge_backward, 6, v->dlogits); SVARG(v->edge_backward, 7, v->trace_dbase);
    SVARG(v->edge_backward, 8, v->trace_dfast); SVARG(v->edge_backward, 9, v->trace_dslow);
    SVARG(v->edge_backward, 10, out->d_fast); SVARG(v->edge_backward, 11, out->d_slow);
    SVARG(v->edge_backward, 12, out->d_edge_base); SVARG(v->edge_backward, 13, out->d_edge_fast_gain);
    SVARG(v->edge_backward, 14, out->d_edge_slow_gain); SVARG(v->edge_backward, 15, out->d_edge_query);
    SVBATCH(v->edge_backward, 16);
    if (ama10_ocl_launch_1d(ctx, v->edge_backward, SVJP_E, local) != 0) return -8;

    SVARG(v->previous_backward, 0, v->target); SVARG(v->previous_backward, 1, v->outgoing_offsets);
    SVARG(v->previous_backward, 2, v->outgoing_edges); SVARG(v->previous_backward, 3, v->probabilities);
    SVARG(v->previous_backward, 4, v->dmessages); SVARG(v->previous_backward, 5, out->d_previous_activity);
    SVBATCH(v->previous_backward, 6);
    if (ama10_ocl_launch_1d(ctx, v->previous_backward, node_elements, local) != 0) return -9;

    SVARG(v->query_backward, 0, p->edge_query); SVARG(v->query_backward, 1, v->dlogits);
    SVARG(v->query_backward, 2, out->d_query); SVBATCH(v->query_backward, 3);
    if (ama10_ocl_launch_1d(ctx, v->query_backward, query_elements, local) != 0) return -10;

    SVARG(v->parameter_reduce, 0, v->outgoing_offsets);
    SVARG(v->parameter_reduce, 1, v->outgoing_edges); SVARG(v->parameter_reduce, 2, p->time_constants);
    SVARG(v->parameter_reduce, 3, v->trace_drf); SVARG(v->parameter_reduce, 4, v->trace_drs);
    SVARG(v->parameter_reduce, 5, v->dnode_leak); SVARG(v->parameter_reduce, 6, v->dnode_threshold);
    SVARG(v->parameter_reduce, 7, out->d_time_constants); SVARG(v->parameter_reduce, 8, out->d_threshold);
    SVBATCH(v->parameter_reduce, 9);
    if (ama10_ocl_launch_1d(ctx, v->parameter_reduce, SVJP_N, local) != 0) return -11;
#undef SVARG
#undef SVBATCH
    return 0;
}

typedef struct {
    const ama10_core_graph_t *graph;
    uint32_t batch;
    const float *z, *query, *previous, *fast, *slow, *direct;
    const float *dnext_fast, *dnext_slow;
    const float *edge_base, *edge_fast, *edge_slow, *edge_query;
    const float *time_constants, *threshold;
} svjp_host_case_t;

typedef struct {
    float *d_z, *d_query, *d_previous, *d_fast, *d_slow, *d_activity;
    float *d_edge_base, *d_edge_fast, *d_edge_slow, *d_edge_query;
    float *d_time_constants, *d_threshold;
} svjp_host_grads_t;

static double svjp_sigmoid_d(double x) {
    if (x >= 0.0) {
        double z = exp(-x);
        return 1.0 / (1.0 + z);
    }
    {
        double z = exp(x);
        return z / (1.0 + z);
    }
}

static int svjp_host_workspace(uint32_t batch, double **activity,
                              double **prob, double **dpre, double **dpost,
                              double **dbase_trace, double **drf, double **drs,
                              double **dfast_trace, double **dslow_trace,
                              double **dmsg, double **dlogit,
                              double **dleak, double **dthreshold) {
    size_t nodes, edges;
    if (!activity || !prob || !dpre || !dpost || !dbase_trace || !drf ||
        !drs || !dfast_trace || !dslow_trace || !dmsg || !dlogit ||
        !dleak || !dthreshold ||
        svjp_mul((size_t)batch, SVJP_N, &nodes) != 0 ||
        svjp_mul((size_t)batch, SVJP_E, &edges) != 0) return -1;
#define SV_ALLOC(ptr, n) do { *(ptr) = (double *)calloc((n), sizeof(double)); \
    if (!*(ptr)) goto fail; } while (0)
    SV_ALLOC(activity, nodes); SV_ALLOC(prob, edges);
    SV_ALLOC(dpre, edges); SV_ALLOC(dpost, edges);
    SV_ALLOC(dbase_trace, edges); SV_ALLOC(drf, edges); SV_ALLOC(drs, edges);
    SV_ALLOC(dfast_trace, edges); SV_ALLOC(dslow_trace, edges);
    SV_ALLOC(dmsg, nodes); SV_ALLOC(dlogit, edges);
    SV_ALLOC(dleak, nodes); SV_ALLOC(dthreshold, nodes);
#undef SV_ALLOC
    return 0;
fail:
#define SV_FREE(ptr) free(*(ptr)); *(ptr) = NULL
    SV_FREE(activity); SV_FREE(prob); SV_FREE(dpre); SV_FREE(dpost);
    SV_FREE(dbase_trace); SV_FREE(drf); SV_FREE(drs);
    SV_FREE(dfast_trace); SV_FREE(dslow_trace); SV_FREE(dmsg);
    SV_FREE(dlogit); SV_FREE(dleak); SV_FREE(dthreshold);
#undef SV_FREE
    return -2;
}

static void svjp_host_workspace_free(double **activity, double **prob,
                                     double **dpre, double **dpost,
                                     double **dbase_trace, double **drf,
                                     double **drs, double **dfast_trace,
                                     double **dslow_trace, double **dmsg,
                                     double **dlogit, double **dleak,
                                     double **dthreshold) {
#define SV_FREE(ptr) do { if (ptr) { free(*(ptr)); *(ptr) = NULL; } } while (0)
    SV_FREE(activity); SV_FREE(prob); SV_FREE(dpre); SV_FREE(dpost);
    SV_FREE(dbase_trace); SV_FREE(drf); SV_FREE(drs); SV_FREE(dfast_trace);
    SV_FREE(dslow_trace); SV_FREE(dmsg); SV_FREE(dlogit); SV_FREE(dleak);
    SV_FREE(dthreshold);
#undef SV_FREE
}

static int svjp_host_forward(const svjp_host_case_t *c, double *activity,
                             double *prob, double *objective) {
    uint32_t b, i, q, e;
    double loss = 0.0;
    if (!c || !c->graph || !activity || !prob || !objective || !c->batch)
        return -1;
    for (b = 0u; b < c->batch; ++b) {
        for (i = 0u; i < SVJP_N; ++i) {
            uint32_t begin = c->graph->incoming_offsets[i];
            uint32_t end = c->graph->incoming_offsets[i + 1u];
            double max_logit = -DBL_MAX, denom = 0.0, msg = 0.0;
            if (end <= begin || end - begin > 8u) return -2;
            for (uint32_t k = begin; k < end; ++k) {
                e = c->graph->incoming_edges[k];
                double v = (double)c->edge_base[e] +
                    (double)c->edge_fast[e] * c->fast[(size_t)b * SVJP_E + e] +
                    (double)c->edge_slow[e] * c->slow[(size_t)b * SVJP_E + e];
                for (q = 0u; q < SVJP_Q; ++q)
                    v += (double)c->edge_query[(size_t)e * SVJP_Q + q] *
                         c->query[(size_t)b * SVJP_Q + q];
                if (v > max_logit) max_logit = v;
            }
            for (uint32_t k = begin; k < end; ++k) {
                e = c->graph->incoming_edges[k];
                double v = (double)c->edge_base[e] +
                    (double)c->edge_fast[e] * c->fast[(size_t)b * SVJP_E + e] +
                    (double)c->edge_slow[e] * c->slow[(size_t)b * SVJP_E + e];
                for (q = 0u; q < SVJP_Q; ++q)
                    v += (double)c->edge_query[(size_t)e * SVJP_Q + q] *
                         c->query[(size_t)b * SVJP_Q + q];
                double x = exp(v - max_logit);
                prob[(size_t)b * SVJP_E + e] = x;
                denom += x;
            }
            if (!(denom > 0.0) || !isfinite(denom)) return -3;
            for (uint32_t k = begin; k < end; ++k) {
                e = c->graph->incoming_edges[k];
                size_t ix = (size_t)b * SVJP_E + e;
                uint32_t s = c->graph->source[e];
                double p = prob[ix] / denom;
                prob[ix] = p;
                msg += p * (double)c->previous[(size_t)b * SVJP_N + s];
            }
            double rho = svjp_sigmoid_d(c->time_constants[i]);
            double u = (double)c->z[(size_t)b * SVJP_N + i] - c->threshold[i];
            double pos = u > 0.0 ? u : 0.0;
            double drive = pos / (1.0 + pos);
            activity[(size_t)b * SVJP_N + i] = (1.0 - rho) * drive + rho * msg;
            loss += activity[(size_t)b * SVJP_N + i] *
                    (double)c->direct[(size_t)b * SVJP_N + i];
        }
    }
    for (b = 0u; b < c->batch; ++b) {
        for (e = 0u; e < SVJP_E; ++e) {
            uint32_t s = c->graph->source[e], t = c->graph->target[e];
            size_t ix = (size_t)b * SVJP_E + e;
            double pre = activity[(size_t)b * SVJP_N + s];
            double post = activity[(size_t)b * SVJP_N + t];
            double fast = c->fast[ix], slow = c->slow[ix];
            double base = c->edge_base[e];
            double th = tanh(base * pre);
            double elig = pre * (post - th);
            double rf = svjp_sigmoid_d(c->time_constants[s]);
            double rs = svjp_sigmoid_d(c->time_constants[SVJP_N + s]);
            double next_fast = rf * fast + (1.0 - rf) * elig;
            double next_slow = rs * slow + (1.0 - rs) * next_fast;
            loss += next_fast * (double)c->dnext_fast[ix];
            loss += next_slow * (double)c->dnext_slow[ix];
        }
    }
    *objective = loss;
    return 0;
}

static int svjp_host_backward(const svjp_host_case_t *c,
                              svjp_host_grads_t *g) {
    double *activity = NULL, *prob = NULL, *dpre = NULL, *dpost = NULL;
    double *dbase_trace = NULL, *drf = NULL, *drs = NULL;
    double *dfast_trace = NULL, *dslow_trace = NULL, *dmsg = NULL;
    double *dlogit = NULL, *dleak = NULL, *dthreshold = NULL;
    double objective;
    size_t nodes, edges;
    int rc = -1;
    if (!c || !g || !c->graph ||
        svjp_mul((size_t)c->batch, SVJP_N, &nodes) != 0 ||
        svjp_mul((size_t)c->batch, SVJP_E, &edges) != 0 ||
        svjp_host_workspace(c->batch, &activity, &prob, &dpre, &dpost,
            &dbase_trace, &drf, &drs, &dfast_trace, &dslow_trace,
            &dmsg, &dlogit, &dleak, &dthreshold) != 0) return -1;
    memset(g->d_z, 0, nodes * sizeof(float));
    memset(g->d_query, 0, (size_t)c->batch * SVJP_Q * sizeof(float));
    memset(g->d_previous, 0, nodes * sizeof(float));
    memset(g->d_fast, 0, edges * sizeof(float));
    memset(g->d_slow, 0, edges * sizeof(float));
    memset(g->d_activity, 0, nodes * sizeof(float));
    memset(g->d_edge_base, 0, (size_t)SVJP_E * sizeof(float));
    memset(g->d_edge_fast, 0, (size_t)SVJP_E * sizeof(float));
    memset(g->d_edge_slow, 0, (size_t)SVJP_E * sizeof(float));
    memset(g->d_edge_query, 0, (size_t)SVJP_E * SVJP_Q * sizeof(float));
    memset(g->d_time_constants, 0, (size_t)2u * SVJP_N * sizeof(float));
    memset(g->d_threshold, 0, (size_t)SVJP_N * sizeof(float));
    if (svjp_host_forward(c, activity, prob, &objective) != 0) goto cleanup;

    for (uint32_t b = 0u; b < c->batch; ++b) {
        for (uint32_t e = 0u; e < SVJP_E; ++e) {
            uint32_t s = c->graph->source[e], t = c->graph->target[e];
            size_t ix = (size_t)b * SVJP_E + e;
            double pre = activity[(size_t)b * SVJP_N + s];
            double post = activity[(size_t)b * SVJP_N + t];
            double w = c->edge_base[e], fast = c->fast[ix], slow = c->slow[ix];
            double th = tanh(w * pre), err = post - th;
            double elig = pre * err;
            double rf = svjp_sigmoid_d(c->time_constants[s]);
            double rs = svjp_sigmoid_d(c->time_constants[SVJP_N + s]);
            double fn = rf * fast + (1.0 - rf) * elig;
            double gs = c->dnext_slow[ix];
            double gfn = c->dnext_fast[ix] + (1.0 - rs) * gs;
            double gelig = (1.0 - rf) * gfn;
            double one = 1.0 - th * th;
            dpre[ix] = gelig * (err - w * pre * one);
            dpost[ix] = gelig * pre;
            dbase_trace[ix] = -gelig * pre * pre * one;
            drf[ix] = gfn * (fast - elig);
            drs[ix] = gs * (slow - fn);
            dfast_trace[ix] = rf * gfn;
            dslow_trace[ix] = rs * gs;
        }
    }
    for (uint32_t b = 0u; b < c->batch; ++b) {
        for (uint32_t i = 0u; i < SVJP_N; ++i) {
            double da = c->direct[(size_t)b * SVJP_N + i];
            double msg = 0.0;
            for (uint32_t p = c->graph->outgoing_offsets[i];
                 p < c->graph->outgoing_offsets[i + 1u]; ++p)
                da += dpre[(size_t)b * SVJP_E + c->graph->outgoing_edges[p]];
            for (uint32_t p = c->graph->incoming_offsets[i];
                 p < c->graph->incoming_offsets[i + 1u]; ++p) {
                uint32_t e = c->graph->incoming_edges[p];
                uint32_t s = c->graph->source[e];
                da += dpost[(size_t)b * SVJP_E + e];
                msg += prob[(size_t)b * SVJP_E + e] *
                       (double)c->previous[(size_t)b * SVJP_N + s];
            }
            size_t ix = (size_t)b * SVJP_N + i;
            double rho = svjp_sigmoid_d(c->time_constants[i]);
            double u = (double)c->z[ix] - c->threshold[i];
            double pos = u > 0.0 ? u : 0.0;
            double drive = pos / (1.0 + pos);
            double dp = u > 0.0 ? 1.0 / ((1.0 + pos) * (1.0 + pos)) : 0.0;
            double dz = da * (1.0 - rho) * dp;
            dmsg[ix] = rho * da;
            dleak[ix] = da * (msg - drive) * rho * (1.0 - rho);
            dthreshold[ix] = -dz;
            g->d_activity[ix] = (float)da;
            g->d_z[ix] = (float)dz;
        }
    }
    for (uint32_t b = 0u; b < c->batch; ++b) {
        for (uint32_t i = 0u; i < SVJP_N; ++i) {
            double sum = 0.0;
            for (uint32_t p = c->graph->outgoing_offsets[i];
                 p < c->graph->outgoing_offsets[i + 1u]; ++p) {
                uint32_t e = c->graph->outgoing_edges[p];
                uint32_t t = c->graph->target[e];
                sum += prob[(size_t)b * SVJP_E + e] * dmsg[(size_t)b * SVJP_N + t];
            }
            g->d_previous[(size_t)b * SVJP_N + i] = (float)sum;
        }
    }
    for (uint32_t e = 0u; e < SVJP_E; ++e) {
        double gb = 0.0, ggf = 0.0, ggs = 0.0;
        for (uint32_t b = 0u; b < c->batch; ++b) {
            size_t ix = (size_t)b * SVJP_E + e;
            double gl = 0.0;
            uint32_t t = c->graph->target[e];
            for (uint32_t p = c->graph->incoming_offsets[t];
                 p < c->graph->incoming_offsets[t + 1u]; ++p)
                if (c->graph->incoming_edges[p] == e) {
                    uint32_t s = c->graph->source[e];
                    double msg = 0.0;
                    for (uint32_t pp = c->graph->incoming_offsets[t];
                         pp < c->graph->incoming_offsets[t + 1u]; ++pp) {
                        uint32_t ee = c->graph->incoming_edges[pp];
                        msg += prob[(size_t)b * SVJP_E + ee] *
                               (double)c->previous[(size_t)b * SVJP_N +
                                                   c->graph->source[ee]];
                    }
                    gl = prob[ix] * ((double)c->previous[(size_t)b * SVJP_N + s] - msg) *
                         dmsg[(size_t)b * SVJP_N + t];
                    break;
                }
            dlogit[ix] = gl;
            gb += gl + dbase_trace[ix];
            ggf += gl * (double)c->fast[ix];
            ggs += gl * (double)c->slow[ix];
            g->d_fast[ix] = (float)(dfast_trace[ix] + gl * c->edge_fast[e]);
            g->d_slow[ix] = (float)(dslow_trace[ix] + gl * c->edge_slow[e]);
        }
        g->d_edge_base[e] = (float)gb;
        g->d_edge_fast[e] = (float)ggf;
        g->d_edge_slow[e] = (float)ggs;
        for (uint32_t q = 0u; q < SVJP_Q; ++q) {
            double sum = 0.0;
            for (uint32_t b = 0u; b < c->batch; ++b)
                sum += dlogit[(size_t)b * SVJP_E + e] *
                       (double)c->query[(size_t)b * SVJP_Q + q];
            g->d_edge_query[(size_t)e * SVJP_Q + q] = (float)sum;
        }
    }
    for (uint32_t b = 0u; b < c->batch; ++b)
        for (uint32_t q = 0u; q < SVJP_Q; ++q) {
            double sum = 0.0;
            for (uint32_t e = 0u; e < SVJP_E; ++e)
                sum += dlogit[(size_t)b * SVJP_E + e] *
                       (double)c->edge_query[(size_t)e * SVJP_Q + q];
            g->d_query[(size_t)b * SVJP_Q + q] = (float)sum;
        }
    for (uint32_t i = 0u; i < SVJP_N; ++i) {
        double tf = 0.0, ts = 0.0, th = 0.0;
        for (uint32_t b = 0u; b < c->batch; ++b) {
            tf += dleak[(size_t)b * SVJP_N + i];
            th += dthreshold[(size_t)b * SVJP_N + i];
            for (uint32_t p = c->graph->outgoing_offsets[i];
                 p < c->graph->outgoing_offsets[i + 1u]; ++p) {
                uint32_t e = c->graph->outgoing_edges[p];
                size_t ix = (size_t)b * SVJP_E + e;
                double rf = svjp_sigmoid_d(c->time_constants[i]);
                double rs = svjp_sigmoid_d(c->time_constants[SVJP_N + i]);
                tf += drf[ix] * rf * (1.0 - rf);
                ts += drs[ix] * rs * (1.0 - rs);
            }
        }
        g->d_time_constants[i] = (float)tf;
        g->d_time_constants[SVJP_N + i] = (float)ts;
        g->d_threshold[i] = (float)th;
    }
    rc = 0;
cleanup:
    svjp_host_workspace_free(&activity, &prob, &dpre, &dpost, &dbase_trace,
        &drf, &drs, &dfast_trace, &dslow_trace, &dmsg, &dlogit, &dleak,
        &dthreshold);
    return rc;
}

static double svjp_host_objective(const svjp_host_case_t *c) {
    size_t nodes, edges;
    double *activity = NULL, *prob = NULL, objective = NAN;
    if (!c || svjp_mul((size_t)c->batch, SVJP_N, &nodes) != 0 ||
        svjp_mul((size_t)c->batch, SVJP_E, &edges) != 0) return NAN;
    activity = (double *)calloc(nodes, sizeof(double));
    prob = (double *)calloc(edges, sizeof(double));
    if (!activity || !prob || svjp_host_forward(c, activity, prob, &objective) != 0)
        objective = NAN;
    free(activity); free(prob);
    return objective;
}

static int svjp_host_forward_states(const svjp_host_case_t *c,
                                    double *activity, double *prob,
                                    double *next_fast, double *next_slow) {
    double objective;
    if (!c || !activity || !prob || !next_fast || !next_slow ||
        svjp_host_forward(c, activity, prob, &objective) != 0) return -1;
    for (uint32_t b = 0u; b < c->batch; ++b)
        for (uint32_t e = 0u; e < SVJP_E; ++e) {
            uint32_t s = c->graph->source[e], t = c->graph->target[e];
            size_t ix = (size_t)b * SVJP_E + e;
            double pre = activity[(size_t)b * SVJP_N + s];
            double post = activity[(size_t)b * SVJP_N + t];
            double th = tanh((double)c->edge_base[e] * pre);
            double elig = pre * (post - th);
            double rf = svjp_sigmoid_d(c->time_constants[s]);
            double rs = svjp_sigmoid_d(c->time_constants[SVJP_N + s]);
            next_fast[ix] = rf * c->fast[ix] + (1.0 - rf) * elig;
            next_slow[ix] = rs * c->slow[ix] + (1.0 - rs) * next_fast[ix];
        }
    return 0;
}

typedef struct {
    float *values;
    size_t index;
    float analytic;
} svjp_fd_case_t;

static double svjp_fd_one(svjp_host_case_t *c, const svjp_fd_case_t *fd,
                          double epsilon) {
    float *x;
    float original;
    double plus, minus, result;
    if (!c || !fd || !fd->values || !(epsilon > 0.0)) return INFINITY;
    x = fd->values + fd->index;
    original = *x;
    *x = (float)((double)original + epsilon);
    plus = svjp_host_objective(c);
    *x = (float)((double)original - epsilon);
    minus = svjp_host_objective(c);
    *x = original;
    if (!isfinite(plus) || !isfinite(minus)) return INFINITY;
    result = (plus - minus) / (2.0 * epsilon);
    return fabs(result - (double)fd->analytic) /
        fmax(1.0e-4, fmax(fabs(result), fabs((double)fd->analytic)));
}

static void svjp_selftest_fill(float *x, size_t n, double scale,
                               uint32_t phase, int positive_bias) {
    for (size_t i = 0u; i < n; ++i) {
        double angle = 0.017 * (double)(i + 1u) + 0.13 * (double)phase;
        double value = sin(angle) + 0.37 * cos(angle * 0.31 + 0.2 * phase);
        x[i] = (float)(scale * value + (positive_bias ? 0.11 : 0.0));
    }
}

int ama10_core_synaptic_vjp_self_test(ama10_ocl_ctx_t *ctx,
                                     double *out_max_abs_error,
                                     double *out_max_fd_relative_error,
                                     uint64_t *out_peak_extra_bytes) {
    enum { B = 2, INPUT_COUNT = 14, OUTPUT_COUNT = 12, TOTAL = 26 };
    const size_t counts[TOTAL] = {
        SVJP_E, SVJP_E, SVJP_E, (size_t)SVJP_E * SVJP_Q,
        (size_t)2u * SVJP_N, SVJP_N,
        (size_t)B * SVJP_N, (size_t)B * SVJP_Q, (size_t)B * SVJP_N,
        (size_t)B * SVJP_E, (size_t)B * SVJP_E, (size_t)B * SVJP_N,
        (size_t)B * SVJP_E, (size_t)B * SVJP_E,
        (size_t)B * SVJP_N, (size_t)B * SVJP_Q, (size_t)B * SVJP_N,
        (size_t)B * SVJP_E, (size_t)B * SVJP_E, (size_t)B * SVJP_N,
        SVJP_E, SVJP_E, SVJP_E, (size_t)SVJP_E * SVJP_Q,
        (size_t)2u * SVJP_N, SVJP_N
    };
    ama10_core_synaptic_vjp_t vjp;
    ama10_core_graph_t graph;
    ama10_core_synaptic_vjp_params_t params;
    ama10_core_synaptic_vjp_inputs_t inputs;
    ama10_core_synaptic_vjp_outputs_t outputs;
    svjp_host_case_t hc;
    svjp_host_grads_t hg;
    float *host[TOTAL] = { NULL };
    float *reference[OUTPUT_COUNT] = { NULL };
    ama10_cl_mem_t device[TOTAL] = { NULL };
    double *state_activity = NULL, *state_prob = NULL;
    double *state_next_fast = NULL, *state_next_slow = NULL;
    uint64_t live_before = 0u, peak_before = 0u;
    uint64_t measured_peak_extra = 0u;
    double max_abs = 0.0, max_fd = 0.0;
    int initialized = 0, rc = -1;

    if (out_max_abs_error) *out_max_abs_error = 0.0;
    if (out_max_fd_relative_error) *out_max_fd_relative_error = 0.0;
    if (out_peak_extra_bytes) *out_peak_extra_bytes = 0u;
    memset(&vjp, 0, sizeof(vjp));
    memset(&graph, 0, sizeof(graph));
    memset(&params, 0, sizeof(params));
    memset(&inputs, 0, sizeof(inputs));
    memset(&outputs, 0, sizeof(outputs));
    memset(&hc, 0, sizeof(hc));
    memset(&hg, 0, sizeof(hg));
    if (!ctx || !ctx->initialized || ama10_core_graph_build(&graph) != 0)
        return -1;
    live_before = ctx->live_bytes;
    peak_before = ctx->peak_bytes;
    for (size_t i = 0u; i < TOTAL; ++i) {
        host[i] = (float *)calloc(counts[i], sizeof(float));
        if (!host[i]) goto cleanup;
        device[i] = ama10_ocl_alloc(ctx, counts[i] * sizeof(float));
        if (!device[i]) goto cleanup;
    }
    svjp_selftest_fill(host[0], counts[0], 0.025, 1u, 0);
    svjp_selftest_fill(host[1], counts[1], 0.035, 2u, 0);
    svjp_selftest_fill(host[2], counts[2], 0.030, 3u, 0);
    svjp_selftest_fill(host[3], counts[3], 0.012, 4u, 0);
    svjp_selftest_fill(host[4], SVJP_N, 0.12, 5u, 0);
    svjp_selftest_fill(host[4] + SVJP_N, SVJP_N, 0.12, 6u, 0);
    svjp_selftest_fill(host[5], counts[5], 0.012, 7u, 0);
    svjp_selftest_fill(host[6], counts[6], 0.11, 8u, 1);
    svjp_selftest_fill(host[7], counts[7], 0.08, 9u, 0);
    svjp_selftest_fill(host[8], counts[8], 0.10, 10u, 1);
    svjp_selftest_fill(host[9], counts[9], 0.018, 11u, 0);
    svjp_selftest_fill(host[10], counts[10], 0.016, 12u, 0);
    svjp_selftest_fill(host[11], counts[11], 0.04, 13u, 0);
    svjp_selftest_fill(host[12], counts[12], 0.012, 14u, 0);
    svjp_selftest_fill(host[13], counts[13], 0.010, 15u, 0);
    for (size_t i = INPUT_COUNT; i < TOTAL; ++i)
        memset(host[i], 0, counts[i] * sizeof(float));

    params.edge_base = device[0]; params.edge_fast_gain = device[1];
    params.edge_slow_gain = device[2]; params.edge_query = device[3];
    params.time_constants = device[4]; params.threshold = device[5];
    inputs.z = device[6]; inputs.query = device[7];
    inputs.previous_activity = device[8]; inputs.fast = device[9];
    inputs.slow = device[10]; inputs.d_activity = device[11];
    inputs.d_next_fast = device[12]; inputs.d_next_slow = device[13];
    outputs.d_z = device[14]; outputs.d_query = device[15];
    outputs.d_previous_activity = device[16]; outputs.d_fast = device[17];
    outputs.d_slow = device[18]; outputs.d_activity = device[19];
    outputs.d_edge_base = device[20]; outputs.d_edge_fast_gain = device[21];
    outputs.d_edge_slow_gain = device[22]; outputs.d_edge_query = device[23];
    outputs.d_time_constants = device[24]; outputs.d_threshold = device[25];

    hc.graph = &graph; hc.batch = B;
    hc.edge_base = host[0]; hc.edge_fast = host[1]; hc.edge_slow = host[2];
    hc.edge_query = host[3]; hc.time_constants = host[4]; hc.threshold = host[5];
    hc.z = host[6]; hc.query = host[7]; hc.previous = host[8];
    hc.fast = host[9]; hc.slow = host[10]; hc.direct = host[11];
    hc.dnext_fast = host[12]; hc.dnext_slow = host[13];
    hg.d_z = host[14]; hg.d_query = host[15]; hg.d_previous = host[16];
    hg.d_fast = host[17]; hg.d_slow = host[18]; hg.d_activity = host[19];
    hg.d_edge_base = host[20]; hg.d_edge_fast = host[21];
    hg.d_edge_slow = host[22]; hg.d_edge_query = host[23];
    hg.d_time_constants = host[24]; hg.d_threshold = host[25];
    if (svjp_host_backward(&hc, &hg) != 0) goto cleanup;
    for (size_t i = 0u; i < OUTPUT_COUNT; ++i) {
        reference[i] = (float *)malloc(counts[INPUT_COUNT + i] * sizeof(float));
        if (!reference[i]) goto cleanup;
        memcpy(reference[i], host[INPUT_COUNT + i],
               counts[INPUT_COUNT + i] * sizeof(float));
    }
    state_activity = (double *)calloc((size_t)B * SVJP_N, sizeof(double));
    state_prob = (double *)calloc((size_t)B * SVJP_E, sizeof(double));
    state_next_fast = (double *)calloc((size_t)B * SVJP_E, sizeof(double));
    state_next_slow = (double *)calloc((size_t)B * SVJP_E, sizeof(double));
    if (!state_activity || !state_prob || !state_next_fast || !state_next_slow ||
        svjp_host_forward_states(&hc, state_activity, state_prob,
                                 state_next_fast, state_next_slow) != 0)
        goto cleanup;

    for (size_t i = 0u; i < INPUT_COUNT; ++i)
        if (ama10_ocl_h2d(ctx, device[i], 0u, host[i],
                          counts[i] * sizeof(float)) != 0) goto cleanup;
    if (ama10_core_synaptic_vjp_init(&vjp, ctx, B) != 0) goto cleanup;
    initialized = 1;
    if (ama10_core_synaptic_vjp_compute(&vjp, B, &params, &inputs,
                                         &outputs) != 0 ||
        ama10_ocl_finish(ctx) != 0) goto cleanup;
    for (size_t i = INPUT_COUNT; i < TOTAL; ++i) {
        if (ama10_ocl_d2h(ctx, host[i], device[i], 0u,
                          counts[i] * sizeof(float)) != 0) goto cleanup;
        for (size_t j = 0u; j < counts[i]; ++j) {
            double err = fabs((double)host[i][j] -
                              (double)reference[i - INPUT_COUNT][j]);
            if (!isfinite(host[i][j])) goto cleanup;
            if (err > max_abs) max_abs = err;
        }
    }
    if (max_abs > 3.0e-4) goto cleanup;

    {
        svjp_fd_case_t cases[15];
        size_t c = 0u;
        cases[c++] = (svjp_fd_case_t){ host[6], 11u, reference[0][11u] };
        cases[c++] = (svjp_fd_case_t){ host[7], 7u, reference[1][7u] };
        cases[c++] = (svjp_fd_case_t){ host[8], 29u, reference[2][29u] };
        cases[c++] = (svjp_fd_case_t){ host[9], 13u, reference[3][13u] };
        cases[c++] = (svjp_fd_case_t){ host[10], 17u, reference[4][17u] };
        cases[c++] = (svjp_fd_case_t){ host[11], 5u, (float)state_activity[5u] };
        cases[c++] = (svjp_fd_case_t){ host[12], 31u, (float)state_next_fast[31u] };
        cases[c++] = (svjp_fd_case_t){ host[13], 37u, (float)state_next_slow[37u] };
        cases[c++] = (svjp_fd_case_t){ host[0], 19u, reference[6][19u] };
        cases[c++] = (svjp_fd_case_t){ host[1], 23u, reference[7][23u] };
        cases[c++] = (svjp_fd_case_t){ host[2], 29u, reference[8][29u] };
        cases[c++] = (svjp_fd_case_t){ host[3], 41u, reference[9][41u] };
        cases[c++] = (svjp_fd_case_t){ host[4], 23u, reference[10][23u] };
        cases[c++] = (svjp_fd_case_t){ host[4], SVJP_N + 31u,
                                       reference[10][SVJP_N + 31u] };
        cases[c++] = (svjp_fd_case_t){ host[5], 17u, reference[11][17u] };
        for (size_t k = 0u; k < c; ++k) {
            double rel = svjp_fd_one(&hc, &cases[k], 1.0e-3);
            if (!isfinite(rel)) goto cleanup;
            if (rel > max_fd) max_fd = rel;
        }
    }
    if (max_fd > 0.025) goto cleanup;
    rc = 0;
cleanup:
    if (ctx && ctx->initialized && ctx->live_bytes > live_before)
        measured_peak_extra = ctx->live_bytes - live_before;
    if (ctx && ctx->initialized && ctx->peak_bytes > peak_before &&
        ctx->peak_bytes - peak_before > measured_peak_extra)
        measured_peak_extra = ctx->peak_bytes - peak_before;
    if (initialized) ama10_core_synaptic_vjp_destroy(&vjp);
    free(state_activity); free(state_prob);
    free(state_next_fast); free(state_next_slow);
    for (size_t i = 0u; i < TOTAL; ++i) {
        if (device[i]) ama10_ocl_free(ctx, &device[i], counts[i] * sizeof(float));
        free(host[i]);
    }
    for (size_t i = 0u; i < OUTPUT_COUNT; ++i) free(reference[i]);
    if (ctx && ctx->initialized) {
        if (ama10_ocl_finish(ctx) != 0 || ctx->live_bytes != live_before) rc = -20;
    }
    if (out_max_abs_error) *out_max_abs_error = max_abs;
    if (out_max_fd_relative_error) *out_max_fd_relative_error = max_fd;
    if (out_peak_extra_bytes) *out_peak_extra_bytes = measured_peak_extra;
    return rc;
}


int ama10_core_synaptic_vjp_init(ama10_core_synaptic_vjp_t *v,
                                 ama10_ocl_ctx_t *ctx,
                                 uint32_t batch_capacity) {
    const char *source_parts[3] = {
        core_svjp_source_0, core_svjp_source_1, core_svjp_source_2
    };
    char program_source[8192];
    size_t program_source_bytes = 0u;
    ama10_core_graph_t graph;
    size_t local, node_count, edge_count;
    size_t nbytes, ebytes, qbytes, graph_edge_bytes, graph_node_bytes;
    size_t max_alloc;
    if (!v || !ctx || !ctx->initialized || !batch_capacity ||
        batch_capacity > (uint32_t)INT_MAX) return -1;
    memset(v, 0, sizeof(*v));
    v->ctx = ctx;
    v->batch_capacity = batch_capacity;
    if (svjp_local(ctx, &local) != 0 ||
        svjp_mul((size_t)batch_capacity, SVJP_N, &node_count) != 0 ||
        svjp_mul((size_t)batch_capacity, SVJP_E, &edge_count) != 0 ||
        svjp_mul(node_count, sizeof(float), &v->node_batch_bytes) != 0 ||
        svjp_mul(edge_count, sizeof(float), &v->edge_batch_bytes) != 0 ||
        svjp_mul((size_t)batch_capacity * SVJP_Q, sizeof(float),
                 &v->query_batch_bytes) != 0 ||
        svjp_mul(SVJP_E, sizeof(uint32_t), &graph_edge_bytes) != 0 ||
        svjp_mul(SVJP_N + 1u, sizeof(uint32_t), &graph_node_bytes) != 0)
        goto fail;
    nbytes = v->node_batch_bytes;
    ebytes = v->edge_batch_bytes;
    qbytes = v->query_batch_bytes;
    max_alloc = ctx->info.max_mem_alloc_bytes > SIZE_MAX ? SIZE_MAX :
                (size_t)ctx->info.max_mem_alloc_bytes;
    for (size_t i = 0u; i < 3u; ++i) {
        size_t part_bytes = strlen(source_parts[i]);
        if (part_bytes > sizeof(program_source) - 1u - program_source_bytes)
            goto fail;
        memcpy(program_source + program_source_bytes, source_parts[i], part_bytes);
        program_source_bytes += part_bytes;
    }
    program_source[program_source_bytes] = '\0';
    if (nbytes > max_alloc || ebytes > max_alloc || qbytes > max_alloc ||
        graph_edge_bytes > max_alloc || graph_node_bytes > max_alloc ||
        ama10_core_graph_build(&graph) != 0 ||
        ama10_ocl_build_program(ctx, program_source, NULL, &v->program) != 0 ||
        ama10_ocl_create_kernel(v->program, "sv_forward", &v->forward) != 0 ||
        ama10_ocl_create_kernel(v->program, "sv_trace_bwd", &v->trace_backward) != 0 ||
        ama10_ocl_create_kernel(v->program, "sv_node_bwd", &v->node_backward) != 0 ||
        ama10_ocl_create_kernel(v->program, "sv_edge_bwd", &v->edge_backward) != 0 ||
        ama10_ocl_create_kernel(v->program, "sv_prev_bwd", &v->previous_backward) != 0 ||
        ama10_ocl_create_kernel(v->program, "sv_query_bwd", &v->query_backward) != 0 ||
        ama10_ocl_create_kernel(v->program, "sv_param_reduce", &v->parameter_reduce) != 0 ||
        ama10_ocl_create_kernel(v->program, "sv_decode_bf16", &v->decode_bf16) != 0)
        goto fail;
    v->source = ama10_ocl_alloc(ctx, graph_edge_bytes);
    v->target = ama10_ocl_alloc(ctx, graph_edge_bytes);
    v->incoming_offsets = ama10_ocl_alloc(ctx, graph_node_bytes);
    v->incoming_edges = ama10_ocl_alloc(ctx, graph_edge_bytes);
    v->outgoing_offsets = ama10_ocl_alloc(ctx, graph_node_bytes);
    v->outgoing_edges = ama10_ocl_alloc(ctx, graph_edge_bytes);
    v->activity = ama10_ocl_alloc(ctx, nbytes);
    v->probabilities = ama10_ocl_alloc(ctx, ebytes);
    v->dlogits = ama10_ocl_alloc(ctx, ebytes);
    v->dmessages = ama10_ocl_alloc(ctx, nbytes);
    v->trace_dpre = ama10_ocl_alloc(ctx, ebytes);
    v->trace_dpost = ama10_ocl_alloc(ctx, ebytes);
    v->trace_dbase = ama10_ocl_alloc(ctx, ebytes);
    v->trace_drf = ama10_ocl_alloc(ctx, ebytes);
    v->trace_drs = ama10_ocl_alloc(ctx, ebytes);
    v->trace_dfast = ama10_ocl_alloc(ctx, ebytes);
    v->trace_dslow = ama10_ocl_alloc(ctx, ebytes);
    v->dnode_leak = ama10_ocl_alloc(ctx, nbytes);
    v->dnode_threshold = ama10_ocl_alloc(ctx, nbytes);
    if (!v->source || !v->target || !v->incoming_offsets || !v->incoming_edges ||
        !v->outgoing_offsets || !v->outgoing_edges || !v->activity ||
        !v->probabilities || !v->dlogits || !v->dmessages || !v->trace_dpre ||
        !v->trace_dpost || !v->trace_dbase || !v->trace_drf || !v->trace_drs ||
        !v->trace_dfast || !v->trace_dslow || !v->dnode_leak ||
        !v->dnode_threshold ||
        ama10_ocl_h2d(ctx, v->source, 0u, graph.source, graph_edge_bytes) != 0 ||
        ama10_ocl_h2d(ctx, v->target, 0u, graph.target, graph_edge_bytes) != 0 ||
        ama10_ocl_h2d(ctx, v->incoming_offsets, 0u, graph.incoming_offsets,
                      graph_node_bytes) != 0 ||
        ama10_ocl_h2d(ctx, v->incoming_edges, 0u, graph.incoming_edges,
                      graph_edge_bytes) != 0 ||
        ama10_ocl_h2d(ctx, v->outgoing_offsets, 0u, graph.outgoing_offsets,
                      graph_node_bytes) != 0 ||
        ama10_ocl_h2d(ctx, v->outgoing_edges, 0u, graph.outgoing_edges,
                      graph_edge_bytes) != 0) goto fail;
    v->initialized = 1;
    return 0;
fail:
    ama10_core_synaptic_vjp_destroy(v);
    return -2;
}

void ama10_core_synaptic_vjp_destroy(ama10_core_synaptic_vjp_t *v) {
    if (!v) return;
    if (v->ctx) {
#define SV_FREE(field, bytes) ama10_ocl_free(v->ctx, &v->field, (bytes))
        SV_FREE(source, (size_t)SVJP_E * sizeof(uint32_t));
        SV_FREE(target, (size_t)SVJP_E * sizeof(uint32_t));
        SV_FREE(incoming_offsets, ((size_t)SVJP_N + 1u) * sizeof(uint32_t));
        SV_FREE(incoming_edges, (size_t)SVJP_E * sizeof(uint32_t));
        SV_FREE(outgoing_offsets, ((size_t)SVJP_N + 1u) * sizeof(uint32_t));
        SV_FREE(outgoing_edges, (size_t)SVJP_E * sizeof(uint32_t));
        SV_FREE(activity, v->node_batch_bytes);
        SV_FREE(probabilities, v->edge_batch_bytes);
        SV_FREE(dlogits, v->edge_batch_bytes);
        SV_FREE(dmessages, v->node_batch_bytes);
        SV_FREE(trace_dpre, v->edge_batch_bytes);
        SV_FREE(trace_dpost, v->edge_batch_bytes);
        SV_FREE(trace_dbase, v->edge_batch_bytes);
        SV_FREE(trace_drf, v->edge_batch_bytes);
        SV_FREE(trace_drs, v->edge_batch_bytes);
        SV_FREE(trace_dfast, v->edge_batch_bytes);
        SV_FREE(trace_dslow, v->edge_batch_bytes);
        SV_FREE(dnode_leak, v->node_batch_bytes);
        SV_FREE(dnode_threshold, v->node_batch_bytes);
#undef SV_FREE
    }
#define SV_REL(field) if (v->field) ama10_ocl_release_kernel(v->field)
    SV_REL(forward);
    SV_REL(trace_backward);
    SV_REL(node_backward);
    SV_REL(edge_backward);
    SV_REL(previous_backward);
    SV_REL(query_backward);
    SV_REL(parameter_reduce);
    SV_REL(decode_bf16);
#undef SV_REL
    if (v->program) ama10_ocl_release_program(v->program);
    memset(v, 0, sizeof(*v));
}
