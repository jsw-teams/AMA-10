#include "ama10_core_layer.h"

#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const char core_layer_source[] =
"inline float core_l_sigmoid(float x){return 1.0f/(1.0f+exp(-x));}\n"
"inline float core_l_bf16(__global const ushort *w,ulong i){return as_float(((uint)w[i])<<16);}\n"
"__kernel void core_l_rmsnorm(__global const float *x,__global float *y,uint batch,uint width){"
"ulong q=get_global_id(0),n=(ulong)batch*width;if(q>=n)return;uint b=(uint)(q/width),d=(uint)(q%width);"
"float ss=0.0f;for(uint k=0;k<width;k++){float v=x[(ulong)b*width+k];ss=fma(v,v,ss);}"
"float inv=rsqrt(ss/(float)width+1.0e-6f);y[q]=x[(ulong)b*width+d]*inv;}\n"
"__kernel void core_l_node(__global const ushort *w,ulong win,ulong eb,ulong ef,ulong es,ulong eq,ulong tc,ulong th,\n"
" __global const float *input_norm,__global const float *query,__global const float *previous,__global const float *fast,__global const float *slow,\n"
" __global const uint *source,__global const uint *in_offsets,__global const uint *in_edges,__global float *activity,uint batch){\n"
" ulong x=get_global_id(0);if(x>=(ulong)batch*1024UL)return;uint b=(uint)(x/1024UL),i=(uint)(x%1024UL);\n"
" float z=0.0f;for(uint d=0;d<1024u;d++)z=fma(core_l_bf16(w,win+(ulong)i*1024UL+d),input_norm[(ulong)b*1024UL+d],z);\n"
" uint first=in_offsets[i],last=in_offsets[i+1],ne=last-first;float logits[8],mx=-3.402823466e38f;\n"
" for(uint k=0;k<ne;k++){uint e=in_edges[first+k];ulong be=(ulong)b*8192UL+e;float v=core_l_bf16(w,eb+e)+core_l_bf16(w,ef+e)*fast[be]+core_l_bf16(w,es+e)*slow[be];\n"
" for(uint q=0;q<32u;q++)v=fma(core_l_bf16(w,eq+(ulong)e*32UL+q),query[(ulong)b*32UL+q],v);logits[k]=v;mx=fmax(mx,v);}\n"
" float den=0.0f;for(uint k=0;k<ne;k++)den+=exp(logits[k]-mx);float msg=0.0f;\n"
" if(ne>0u&&den>0.0f){for(uint k=0;k<ne;k++){uint e=in_edges[first+k];float prob=exp(logits[k]-mx)/den;msg=fma(prob,previous[(ulong)b*1024UL+source[e]],msg);}}\n"
" float rho=core_l_sigmoid(core_l_bf16(w,tc+i));float u=z-core_l_bf16(w,th+i);float pos=fmax(u,0.0f);"
" float drive=1.0f-1.0f/(1.0f+pos);activity[x]=(1.0f-rho)*drive+rho*msg;}\n"
"__kernel void core_l_trace(__global const ushort *w,ulong eb,ulong tc,__global const float *activity,__global const float *fast,__global const float *slow,\n"
" __global const uint *source,__global const uint *target,__global float *next_fast,__global float *next_slow,uint batch){\n"
" ulong x=get_global_id(0);if(x>=(ulong)batch*8192UL)return;uint b=(uint)(x/8192UL),e=(uint)(x%8192UL),s=source[e],t=target[e];\n"
" float pre=activity[(ulong)b*1024UL+s],post=activity[(ulong)b*1024UL+t];float err=post-tanh(core_l_bf16(w,eb+e)*pre),eligibility=pre*err;\n"
" float rf=core_l_sigmoid(core_l_bf16(w,tc+s)),rs=core_l_sigmoid(core_l_bf16(w,tc+1024UL+s));\n"
" float fn=rf*fast[x]+(1.0f-rf)*eligibility;next_fast[x]=fn;next_slow[x]=rs*slow[x]+(1.0f-rs)*fn;}\n"
"__kernel void core_l_gelu(__global float *x,ulong n){ulong i=get_global_id(0);if(i>=n)return;float v=x[i];x[i]=0.5f*v*(1.0f+tanh(0.7978845608028654f*(v+0.044715f*v*v*v)));}\n"
"__kernel void core_l_tanh_add(__global float *hidden,__global const float *branch,ulong n,float alpha){"
"ulong i=get_global_id(0);if(i<n)hidden[i]=fma(alpha,tanh(branch[i]),hidden[i]);}\n";

static const char core_layer_sequence_source[] =
"inline float core_s_sig(float x){return 1.0f/(1.0f+exp(-x));}\n"
"inline float core_s_bf16(__global const ushort*w,ulong i){return as_float(((uint)w[i])<<16);}\n"
"__kernel void core_l_sequence(__global const ushort*w,ulong win,ulong wout,ulong fup,ulong fdown,"
"ulong eb,ulong ef,ulong es,ulong eq,ulong tc,ulong th,"
"__global const float*input_seq,__global const float*query_seq,__global float*output_seq,"
"__global float*activity,__global float*fast,__global float*slow,"
"__global float*activity_tmp,__global float*fast_tmp,__global float*slow_tmp,"
"__global float*norm_tmp,__global float*hidden_tmp,__global float*branch_tmp,__global float*ffn_tmp,"
"__global const uint*source,__global const uint*target,__global const uint*in_offsets,"
"__global const uint*in_edges,uint sequence_count,float alpha){\n"
"uint lid=get_local_id(0),ls=get_local_size(0);if(get_group_id(0)!=0)return;"
"__local float partial[256];"
"__global float*ai=activity;__global float*ao=activity_tmp;"
"__global float*fi=fast;__global float*fo=fast_tmp;"
"__global float*si=slow;__global float*so=slow_tmp;"
"for(uint t=0;t<sequence_count;t++){ulong row=(ulong)t*1024UL;"
"float ss=0.0f;for(uint d=lid;d<1024u;d+=ls){float v=input_seq[row+d];ss=fma(v,v,ss);}"
"partial[lid]=ss;barrier(CLK_LOCAL_MEM_FENCE);"
"for(uint stride=ls>>1;stride;stride>>=1){if(lid<stride)partial[lid]+=partial[lid+stride];barrier(CLK_LOCAL_MEM_FENCE);}"
"float inv=rsqrt(partial[0]*(1.0f/1024.0f)+1.0e-6f);"
"for(uint d=lid;d<1024u;d+=ls)norm_tmp[d]=input_seq[row+d]*inv;"
"barrier(CLK_GLOBAL_MEM_FENCE);"
"for(uint i=lid;i<1024u;i+=ls){float z=0.0f;for(uint d=0;d<1024u;d++)"
"z=fma(core_s_bf16(w,win+(ulong)i*1024UL+d),norm_tmp[d],z);"
"uint first=in_offsets[i],ne=in_offsets[i+1]-first;float logits[8],mx=-3.402823466e38f;"
"for(uint k=0;k<ne;k++){uint e=in_edges[first+k];float v=core_s_bf16(w,eb+e)+core_s_bf16(w,ef+e)*fi[e]+core_s_bf16(w,es+e)*si[e];"
"for(uint q=0;q<32u;q++)v=fma(core_s_bf16(w,eq+(ulong)e*32UL+q),query_seq[(ulong)t*32UL+q],v);"
"logits[k]=v;mx=fmax(mx,v);}float den=0.0f;for(uint k=0;k<ne;k++)den+=exp(logits[k]-mx);"
"float msg=0.0f;if(ne&&den>0.0f)for(uint k=0;k<ne;k++){uint e=in_edges[first+k];"
"msg=fma(exp(logits[k]-mx)/den,ai[source[e]],msg);}"
"float rho=core_s_sig(core_s_bf16(w,tc+i));float u=z-core_s_bf16(w,th+i);"
"float drive=1.0f-1.0f/(1.0f+fmax(u,0.0f));ao[i]=(1.0f-rho)*drive+rho*msg;}"
"barrier(CLK_GLOBAL_MEM_FENCE);"
"for(uint e=lid;e<8192u;e+=ls){uint s=source[e],d=target[e];float pre=ao[s],post=ao[d];"
"float elig=pre*(post-tanh(core_s_bf16(w,eb+e)*pre));"
"float rf=core_s_sig(core_s_bf16(w,tc+s));"
"float rs=core_s_sig(core_s_bf16(w,tc+1024UL+s));"
"float fn=rf*fi[e]+(1.0f-rf)*elig;fo[e]=fn;so[e]=rs*si[e]+(1.0f-rs)*fn;}"
"barrier(CLK_GLOBAL_MEM_FENCE);"
"for(uint d=lid;d<1024u;d+=ls){float z=0.0f;for(uint i=0;i<1024u;i++)"
"z=fma(ao[i],core_s_bf16(w,wout+(ulong)d*1024UL+i),z);"
"branch_tmp[d]=z;hidden_tmp[d]=input_seq[row+d]+alpha*tanh(z);}"
"barrier(CLK_GLOBAL_MEM_FENCE);"
"ss=0.0f;for(uint d=lid;d<1024u;d+=ls){float v=hidden_tmp[d];ss=fma(v,v,ss);}"
"partial[lid]=ss;barrier(CLK_LOCAL_MEM_FENCE);"
"for(uint stride=ls>>1;stride;stride>>=1){if(lid<stride)partial[lid]+=partial[lid+stride];barrier(CLK_LOCAL_MEM_FENCE);}"
"inv=rsqrt(partial[0]*(1.0f/1024.0f)+1.0e-6f);"
"for(uint d=lid;d<1024u;d+=ls)norm_tmp[d]=hidden_tmp[d]*inv;"
"barrier(CLK_GLOBAL_MEM_FENCE);"
"for(uint f=lid;f<3072u;f+=ls){float z=0.0f;for(uint d=0;d<1024u;d++)"
"z=fma(norm_tmp[d],core_s_bf16(w,fup+(ulong)d*3072UL+f),z);"
"float v=z;ffn_tmp[f]=0.5f*v*(1.0f+tanh(0.7978845608028654f*(v+0.044715f*v*v*v)));}"
"barrier(CLK_GLOBAL_MEM_FENCE);"
"for(uint d=lid;d<1024u;d+=ls){float z=0.0f;for(uint f=0;f<3072u;f++)"
"z=fma(ffn_tmp[f],core_s_bf16(w,fdown+(ulong)f*1024UL+d),z);"
"output_seq[row+d]=hidden_tmp[d]+alpha*tanh(z);}"
"barrier(CLK_GLOBAL_MEM_FENCE);"
"__global float*tmp=ai;ai=ao;ao=tmp;tmp=fi;fi=fo;fo=tmp;tmp=si;si=so;so=tmp;}"
"if(sequence_count&1u){for(uint d=lid;d<1024u;d+=ls)activity[d]=activity_tmp[d];"
"for(uint e=lid;e<8192u;e+=ls){fast[e]=fast_tmp[e];slow[e]=slow_tmp[e];}}}\n";

static int core_l_mul_size(size_t a, size_t b, size_t *out) {
    if (!out || (b && a > SIZE_MAX / b)) return -1;
    *out = a * b;
    return 0;
}

static int core_l_has(ama10_ocl_ctx_t *ctx, ama10_cl_mem_t mem, size_t bytes) {
    size_t actual = 0;
    int status = 0;
    return mem && ama10_ocl_mem_size(ctx, mem, &actual, &status) == 0 &&
           status == 0 && actual >= bytes;
}

static int core_l_local(const ama10_ocl_ctx_t *ctx, size_t *local) {
    if (!ctx || !local || ctx->info.max_wg_size == 0) return -1;
    *local = ctx->info.max_wg_size < 64u ? ctx->info.max_wg_size : 64u;
    return *local ? 0 : -1;
}

int ama10_core_layer_init(ama10_core_layer_t *l, ama10_ocl_ctx_t *ctx,
                          ama10_ocl_kernels_t *gemm) {
    ama10_core_graph_t graph;
    if (!l || !ctx || !ctx->initialized || !gemm) return -1;
    memset(l, 0, sizeof(*l));
    l->ctx = ctx;
    l->gemm = gemm;
    if (ama10_core_graph_build(&graph) != 0 ||
        ama10_ocl_build_program(ctx, core_layer_source, NULL, &l->program) != 0 ||
        ama10_ocl_create_kernel(l->program, "core_l_rmsnorm", &l->rmsnorm) != 0 ||
        ama10_ocl_create_kernel(l->program, "core_l_node", &l->node_step) != 0 ||
        ama10_ocl_create_kernel(l->program, "core_l_trace", &l->trace_step) != 0 ||
        ama10_ocl_create_kernel(l->program, "core_l_gelu", &l->gelu) != 0 ||
        ama10_ocl_create_kernel(l->program, "core_l_tanh_add", &l->tanh_add) != 0) {
        ama10_core_layer_destroy(l);
        return -2;
    }
    if (ama10_ocl_build_program_quiet(ctx, core_layer_sequence_source, NULL,
            &l->sequence_program) != 0 ||
        ama10_ocl_create_kernel(l->sequence_program, "core_l_sequence",
            &l->sequence_step) != 0) {
        ama10_core_layer_destroy(l);
        return -2;
    }
    l->d_source = ama10_ocl_alloc(ctx, (size_t)AMA10_CORE_EDGES * sizeof(uint32_t));
    l->d_target = ama10_ocl_alloc(ctx, (size_t)AMA10_CORE_EDGES * sizeof(uint32_t));
    l->d_incoming_offsets = ama10_ocl_alloc(ctx,
        ((size_t)AMA10_CORE_NODES + 1u) * sizeof(uint32_t));
    l->d_incoming_edges = ama10_ocl_alloc(ctx, (size_t)AMA10_CORE_EDGES * sizeof(uint32_t));
    l->sequence_norm = ama10_ocl_alloc(ctx,
        (size_t)AMA10_CORE_WIDTH * sizeof(float));
    l->sequence_hidden = ama10_ocl_alloc(ctx,
        (size_t)AMA10_CORE_WIDTH * sizeof(float));
    l->sequence_branch = ama10_ocl_alloc(ctx,
        (size_t)AMA10_CORE_WIDTH * sizeof(float));
    l->sequence_ffn = ama10_ocl_alloc(ctx,
        (size_t)AMA10_CORE_FFN * sizeof(float));
    l->sequence_activity = ama10_ocl_alloc(ctx,
        (size_t)AMA10_CORE_NODES * sizeof(float));
    l->sequence_fast = ama10_ocl_alloc(ctx,
        (size_t)AMA10_CORE_EDGES * sizeof(float));
    l->sequence_slow = ama10_ocl_alloc(ctx,
        (size_t)AMA10_CORE_EDGES * sizeof(float));
    if (!l->d_source || !l->d_target || !l->d_incoming_offsets || !l->d_incoming_edges ||
        !l->sequence_norm || !l->sequence_hidden || !l->sequence_branch ||
        !l->sequence_ffn || !l->sequence_activity || !l->sequence_fast ||
        !l->sequence_slow ||
        ama10_ocl_h2d(ctx, l->d_source, 0, graph.source,
                      (size_t)AMA10_CORE_EDGES * sizeof(uint32_t)) != 0 ||
        ama10_ocl_h2d(ctx, l->d_target, 0, graph.target,
                      (size_t)AMA10_CORE_EDGES * sizeof(uint32_t)) != 0 ||
        ama10_ocl_h2d(ctx, l->d_incoming_offsets, 0, graph.incoming_offsets,
                      ((size_t)AMA10_CORE_NODES + 1u) * sizeof(uint32_t)) != 0 ||
        ama10_ocl_h2d(ctx, l->d_incoming_edges, 0, graph.incoming_edges,
                      (size_t)AMA10_CORE_EDGES * sizeof(uint32_t)) != 0) {
        ama10_core_layer_destroy(l);
        return -3;
    }
    l->initialized = 1;
    return 0;
}

void ama10_core_layer_destroy(ama10_core_layer_t *l) {
    if (!l) return;
    if (l->ctx) {
        ama10_ocl_free(l->ctx, &l->d_source, (size_t)AMA10_CORE_EDGES * sizeof(uint32_t));
        ama10_ocl_free(l->ctx, &l->d_target, (size_t)AMA10_CORE_EDGES * sizeof(uint32_t));
        ama10_ocl_free(l->ctx, &l->d_incoming_offsets,
                       ((size_t)AMA10_CORE_NODES + 1u) * sizeof(uint32_t));
        ama10_ocl_free(l->ctx, &l->d_incoming_edges,
                       (size_t)AMA10_CORE_EDGES * sizeof(uint32_t));
        ama10_ocl_free(l->ctx, &l->sequence_norm,
                       (size_t)AMA10_CORE_WIDTH * sizeof(float));
        ama10_ocl_free(l->ctx, &l->sequence_hidden,
                       (size_t)AMA10_CORE_WIDTH * sizeof(float));
        ama10_ocl_free(l->ctx, &l->sequence_branch,
                       (size_t)AMA10_CORE_WIDTH * sizeof(float));
        ama10_ocl_free(l->ctx, &l->sequence_ffn,
                       (size_t)AMA10_CORE_FFN * sizeof(float));
        ama10_ocl_free(l->ctx, &l->sequence_activity,
                       (size_t)AMA10_CORE_NODES * sizeof(float));
        ama10_ocl_free(l->ctx, &l->sequence_fast,
                       (size_t)AMA10_CORE_EDGES * sizeof(float));
        ama10_ocl_free(l->ctx, &l->sequence_slow,
                       (size_t)AMA10_CORE_EDGES * sizeof(float));
    }
    if (l->node_step) ama10_ocl_release_kernel(l->node_step);
    if (l->trace_step) ama10_ocl_release_kernel(l->trace_step);
    if (l->gelu) ama10_ocl_release_kernel(l->gelu);
    if (l->rmsnorm) ama10_ocl_release_kernel(l->rmsnorm);
    if (l->tanh_add) ama10_ocl_release_kernel(l->tanh_add);
    if (l->sequence_step) ama10_ocl_release_kernel(l->sequence_step);
    if (l->sequence_program)
        ama10_ocl_release_program(l->sequence_program);
    if (l->program) ama10_ocl_release_program(l->program);
    memset(l, 0, sizeof(*l));
}

static int core_l_tensor(const ama10_core_device_weights_t *w, uint32_t layer,
                         uint32_t group, uint32_t rank, uint32_t d0,
                         uint32_t d1, uint64_t *offset) {
    const uint32_t id = (uint32_t)AMA10_CORE_T_LAYER_BASE + layer * 16u + group;
    if (!w || !offset || layer >= AMA10_CORE_LAYERS ||
        ama10_core_manifest_validate(&w->manifest) != 0) return -1;
    for (uint32_t i = 0; i < w->manifest.tensor_count; ++i) {
        const ama10_core_tensor_desc_t *d = &w->manifest.tensors[i];
        if (d->tensor_id == id && d->layer == layer) {
            if (d->dtype != AMA10_CORE_DTYPE_BF16 || d->rank != rank ||
                d->dims[0] != d0 || d->dims[1] != d1 ||
                d->offset < w->manifest.metadata_bytes || (d->offset & 1u) ||
                d->bytes != d->elements * 2u ||
                d->offset - w->manifest.metadata_bytes > w->payload_bytes ||
                d->bytes > w->payload_bytes -
                    (d->offset - w->manifest.metadata_bytes)) return -2;
            *offset = (d->offset - w->manifest.metadata_bytes) / 2u;
            return 0;
        }
    }
    return -3;
}

int ama10_core_layer_forward(ama10_core_layer_t *l,
                             const ama10_core_device_weights_t *w,
                             uint32_t layer_index, uint32_t batch_size,
                             ama10_cl_mem_t input_hidden, ama10_cl_mem_t query,
                             ama10_cl_mem_t previous_activity, ama10_cl_mem_t fast_trace,
                             ama10_cl_mem_t slow_trace, ama10_cl_mem_t output_hidden,
                             ama10_cl_mem_t next_activity, ama10_cl_mem_t next_fast_trace,
                             ama10_cl_mem_t next_slow_trace) {
    ama10_ocl_ctx_t *ctx;
    ama10_cl_mem_t ffn = NULL, norm = NULL, branch = NULL;
    uint64_t win, wout, fup, fdown, eb, ef, es, eq, th, tc;
    size_t hidden_bytes, query_bytes, node_bytes, edge_bytes, ffn_bytes;
    size_t local, gx, branch_bytes, normalized_bytes;
    uint32_t batch, width = AMA10_CORE_WIDTH;
    uint64_t ffn_elements;
    float residual_alpha = 1.0f / (2.0f * (float)AMA10_CORE_LAYERS);
    int rc = -1;
    if (!l || !l->initialized || !w || !batch_size || batch_size > (uint32_t)INT_MAX ||
        batch_size > UINT32_MAX / AMA10_CORE_FFN ||
        layer_index >= AMA10_CORE_LAYERS || !input_hidden || !query ||
        !previous_activity || !fast_trace || !slow_trace || !output_hidden ||
        !next_activity || !next_fast_trace || !next_slow_trace) return -1;
    if ((output_hidden != input_hidden &&
         (output_hidden == query || output_hidden == previous_activity ||
          output_hidden == fast_trace || output_hidden == slow_trace)) ||
        output_hidden == next_activity || output_hidden == next_fast_trace ||
        output_hidden == next_slow_trace || next_activity == input_hidden ||
        next_activity == query || next_activity == previous_activity ||
        next_activity == fast_trace || next_activity == slow_trace ||
        next_activity == next_fast_trace || next_activity == next_slow_trace ||
        next_fast_trace == input_hidden || next_fast_trace == query ||
        next_fast_trace == previous_activity || next_fast_trace == fast_trace ||
        next_fast_trace == slow_trace || next_fast_trace == next_slow_trace ||
        next_slow_trace == input_hidden || next_slow_trace == query ||
        next_slow_trace == previous_activity || next_slow_trace == fast_trace ||
        next_slow_trace == slow_trace) return -1;
    ctx = l->ctx;
    if (!ctx || !ctx->initialized || w->payload_bytes != AMA10_CORE_WEIGHT_BYTES ||
        !w->bf16_weights ||
        core_l_tensor(w, layer_index, AMA10_CORE_L_WIN, 2,
                      AMA10_CORE_NODES, AMA10_CORE_WIDTH, &win) != 0 ||
        core_l_tensor(w, layer_index, AMA10_CORE_L_WOUT, 2,
                      AMA10_CORE_WIDTH, AMA10_CORE_NODES, &wout) != 0 ||
        core_l_tensor(w, layer_index, AMA10_CORE_L_FFN_UP, 2,
                      AMA10_CORE_WIDTH, AMA10_CORE_FFN, &fup) != 0 ||
        core_l_tensor(w, layer_index, AMA10_CORE_L_FFN_DOWN, 2,
                      AMA10_CORE_FFN, AMA10_CORE_WIDTH, &fdown) != 0 ||
        core_l_tensor(w, layer_index, AMA10_CORE_L_EDGE_BASE, 1,
                      AMA10_CORE_EDGES, 0, &eb) != 0 ||
        core_l_tensor(w, layer_index, AMA10_CORE_L_EDGE_FAST, 1,
                      AMA10_CORE_EDGES, 0, &ef) != 0 ||
        core_l_tensor(w, layer_index, AMA10_CORE_L_EDGE_SLOW, 1,
                      AMA10_CORE_EDGES, 0, &es) != 0 ||
        core_l_tensor(w, layer_index, AMA10_CORE_L_EDGE_QUERY, 2,
                      AMA10_CORE_EDGES, AMA10_CORE_QUERY, &eq) != 0 ||
        core_l_tensor(w, layer_index, AMA10_CORE_L_THRESHOLD, 1,
                      AMA10_CORE_NODES, 0, &th) != 0 ||
        core_l_tensor(w, layer_index, AMA10_CORE_L_TIME_CONSTANTS, 2,
                      2, AMA10_CORE_NODES, &tc) != 0) return -2;
    if (core_l_mul_size((size_t)batch_size, AMA10_CORE_WIDTH, &hidden_bytes) != 0 ||
        core_l_mul_size(hidden_bytes, sizeof(float), &hidden_bytes) != 0 ||
        core_l_mul_size((size_t)batch_size, AMA10_CORE_QUERY, &query_bytes) != 0 ||
        core_l_mul_size(query_bytes, sizeof(float), &query_bytes) != 0 ||
        core_l_mul_size((size_t)batch_size, AMA10_CORE_NODES, &node_bytes) != 0 ||
        core_l_mul_size(node_bytes, sizeof(float), &node_bytes) != 0 ||
        core_l_mul_size((size_t)batch_size, AMA10_CORE_EDGES, &edge_bytes) != 0 ||
        core_l_mul_size(edge_bytes, sizeof(float), &edge_bytes) != 0 ||
        core_l_mul_size((size_t)batch_size, AMA10_CORE_WIDTH, &normalized_bytes) != 0 ||
        core_l_mul_size(normalized_bytes, sizeof(float), &normalized_bytes) != 0 ||
        core_l_mul_size((size_t)batch_size, AMA10_CORE_FFN, &ffn_bytes) != 0 ||
        core_l_mul_size(ffn_bytes, sizeof(float), &ffn_bytes) != 0 ||
        !core_l_has(ctx, w->bf16_weights, (size_t)w->payload_bytes) ||
        !core_l_has(ctx, input_hidden, hidden_bytes) || !core_l_has(ctx, query, query_bytes) ||
        !core_l_has(ctx, previous_activity, node_bytes) || !core_l_has(ctx, fast_trace, edge_bytes) ||
        !core_l_has(ctx, slow_trace, edge_bytes) || !core_l_has(ctx, output_hidden, hidden_bytes) ||
        !core_l_has(ctx, next_activity, node_bytes) || !core_l_has(ctx, next_fast_trace, edge_bytes) ||
        !core_l_has(ctx, next_slow_trace, edge_bytes) || core_l_local(ctx, &local) != 0)
        return -3;
    branch_bytes = normalized_bytes;
    if (node_bytes > ctx->info.max_mem_alloc_bytes || ffn_bytes > ctx->info.max_mem_alloc_bytes ||
        branch_bytes > ctx->info.max_mem_alloc_bytes)
        return -3;
    ffn = ama10_ocl_alloc(ctx, ffn_bytes);
    norm = ama10_ocl_alloc(ctx, normalized_bytes);
    branch = ama10_ocl_alloc(ctx, branch_bytes);
    if (!ffn || !norm || !branch) { rc = -4; goto cleanup; }
    gx = hidden_bytes / sizeof(float);
    if (ama10_ocl_set_arg(l->rmsnorm, 0, sizeof(input_hidden), &input_hidden) != 0 ||
        ama10_ocl_set_arg(l->rmsnorm, 1, sizeof(norm), &norm) != 0 ||
        ama10_ocl_set_arg(l->rmsnorm, 2, sizeof(batch_size), &batch_size) != 0 ||
        ama10_ocl_set_arg(l->rmsnorm, 3, sizeof(width), &width) != 0 ||
        ama10_ocl_launch_1d(ctx, l->rmsnorm, gx, local) != 0) { rc = -50; goto cleanup; }
    if (ama10_ocl_set_arg(l->node_step, 0, sizeof(w->bf16_weights), &w->bf16_weights) != 0 ||
        ama10_ocl_set_arg(l->node_step, 1, sizeof(win), &win) != 0 ||
        ama10_ocl_set_arg(l->node_step, 2, sizeof(eb), &eb) != 0 ||
        ama10_ocl_set_arg(l->node_step, 3, sizeof(ef), &ef) != 0 ||
        ama10_ocl_set_arg(l->node_step, 4, sizeof(es), &es) != 0 ||
        ama10_ocl_set_arg(l->node_step, 5, sizeof(eq), &eq) != 0 ||
        ama10_ocl_set_arg(l->node_step, 6, sizeof(tc), &tc) != 0 ||
        ama10_ocl_set_arg(l->node_step, 7, sizeof(th), &th) != 0 ||
        ama10_ocl_set_arg(l->node_step, 8, sizeof(norm), &norm) != 0 ||
        ama10_ocl_set_arg(l->node_step, 9, sizeof(query), &query) != 0 ||
        ama10_ocl_set_arg(l->node_step, 10, sizeof(previous_activity), &previous_activity) != 0 ||
        ama10_ocl_set_arg(l->node_step, 11, sizeof(fast_trace), &fast_trace) != 0 ||
        ama10_ocl_set_arg(l->node_step, 12, sizeof(slow_trace), &slow_trace) != 0 ||
        ama10_ocl_set_arg(l->node_step, 13, sizeof(l->d_source), &l->d_source) != 0 ||
        ama10_ocl_set_arg(l->node_step, 14, sizeof(l->d_incoming_offsets), &l->d_incoming_offsets) != 0 ||
        ama10_ocl_set_arg(l->node_step, 15, sizeof(l->d_incoming_edges), &l->d_incoming_edges) != 0 ||
        ama10_ocl_set_arg(l->node_step, 16, sizeof(next_activity), &next_activity) != 0 ||
        ama10_ocl_set_arg(l->node_step, 17, sizeof(batch_size), &batch_size) != 0) {
        rc = -51; goto cleanup;
    }
    gx = node_bytes / sizeof(float);
    if (ama10_ocl_launch_1d(ctx, l->node_step, gx, local) != 0) { rc = -51; goto cleanup; }
    batch = batch_size;
    if (ama10_ocl_set_arg(l->trace_step, 0, sizeof(w->bf16_weights), &w->bf16_weights) != 0 ||
        ama10_ocl_set_arg(l->trace_step, 1, sizeof(eb), &eb) != 0 ||
        ama10_ocl_set_arg(l->trace_step, 2, sizeof(tc), &tc) != 0 ||
        ama10_ocl_set_arg(l->trace_step, 3, sizeof(next_activity), &next_activity) != 0 ||
        ama10_ocl_set_arg(l->trace_step, 4, sizeof(fast_trace), &fast_trace) != 0 ||
        ama10_ocl_set_arg(l->trace_step, 5, sizeof(slow_trace), &slow_trace) != 0 ||
        ama10_ocl_set_arg(l->trace_step, 6, sizeof(l->d_source), &l->d_source) != 0 ||
        ama10_ocl_set_arg(l->trace_step, 7, sizeof(l->d_target), &l->d_target) != 0 ||
        ama10_ocl_set_arg(l->trace_step, 8, sizeof(next_fast_trace), &next_fast_trace) != 0 ||
        ama10_ocl_set_arg(l->trace_step, 9, sizeof(next_slow_trace), &next_slow_trace) != 0 ||
        ama10_ocl_set_arg(l->trace_step, 10, sizeof(batch), &batch) != 0 ||
        ama10_ocl_launch_1d(ctx, l->trace_step, edge_bytes / sizeof(float),
                            local) != 0) { rc = -52; goto cleanup; }

    if ((output_hidden != input_hidden &&
         ama10_ocl_copy_d2d(ctx, output_hidden, 0, input_hidden, 0, hidden_bytes) != 0) ||
        ama10_ocl_bgemm_f32_bf16(ctx, l->gemm, 0, 1, (int)batch_size,
            (int)AMA10_CORE_WIDTH, (int)AMA10_CORE_NODES, 1.0f, next_activity, 0,
            (int)AMA10_CORE_NODES, w->bf16_weights, (size_t)wout, (int)AMA10_CORE_NODES,
            0.0f, branch, 0, (int)AMA10_CORE_WIDTH) != 0) { rc = -53; goto cleanup; }
    {
        uint64_t n = (uint64_t)batch_size * AMA10_CORE_WIDTH;
        if (ama10_ocl_set_arg(l->tanh_add, 0, sizeof(output_hidden), &output_hidden) != 0 ||
            ama10_ocl_set_arg(l->tanh_add, 1, sizeof(branch), &branch) != 0 ||
            ama10_ocl_set_arg(l->tanh_add, 2, sizeof(n), &n) != 0 ||
            ama10_ocl_set_arg(l->tanh_add, 3, sizeof(residual_alpha), &residual_alpha) != 0 ||
            ama10_ocl_launch_1d(ctx, l->tanh_add, (size_t)n, local) != 0) {
            rc = -53; goto cleanup;
        }
    }
    if (ama10_ocl_set_arg(l->rmsnorm, 0, sizeof(output_hidden), &output_hidden) != 0 ||
        ama10_ocl_set_arg(l->rmsnorm, 1, sizeof(norm), &norm) != 0 ||
        ama10_ocl_set_arg(l->rmsnorm, 2, sizeof(batch_size), &batch_size) != 0 ||
        ama10_ocl_set_arg(l->rmsnorm, 3, sizeof(width), &width) != 0 ||
        ama10_ocl_launch_1d(ctx, l->rmsnorm, gx, local) != 0 ||
        ama10_ocl_bgemm_f32_bf16(ctx, l->gemm, 0, 0, (int)batch_size,
            (int)AMA10_CORE_FFN, (int)AMA10_CORE_WIDTH, 1.0f, norm, 0,
            (int)AMA10_CORE_WIDTH, w->bf16_weights, (size_t)fup, (int)AMA10_CORE_FFN,
            0.0f, ffn, 0, (int)AMA10_CORE_FFN) != 0) { rc = -53; goto cleanup; }
    ffn_elements = (uint64_t)batch_size * AMA10_CORE_FFN;
    if (ama10_ocl_set_arg(l->gelu, 0, sizeof(ffn), &ffn) != 0 ||
        ama10_ocl_set_arg(l->gelu, 1, sizeof(ffn_elements), &ffn_elements) != 0 ||
        ama10_ocl_launch_1d(ctx, l->gelu, ffn_bytes / sizeof(float), local) != 0 ||
        ama10_ocl_bgemm_f32_bf16(ctx, l->gemm, 0, 0, (int)batch_size,
            (int)AMA10_CORE_WIDTH, (int)AMA10_CORE_FFN, 1.0f, ffn, 0,
            (int)AMA10_CORE_FFN, w->bf16_weights, (size_t)fdown, (int)AMA10_CORE_WIDTH,
            0.0f, branch, 0, (int)AMA10_CORE_WIDTH) != 0) { rc = -54; goto cleanup; }
    {
        uint64_t n = (uint64_t)batch_size * AMA10_CORE_WIDTH;
        if (ama10_ocl_set_arg(l->tanh_add, 0, sizeof(output_hidden), &output_hidden) != 0 ||
            ama10_ocl_set_arg(l->tanh_add, 1, sizeof(branch), &branch) != 0 ||
            ama10_ocl_set_arg(l->tanh_add, 2, sizeof(n), &n) != 0 ||
            ama10_ocl_set_arg(l->tanh_add, 3, sizeof(residual_alpha), &residual_alpha) != 0 ||
            ama10_ocl_launch_1d(ctx, l->tanh_add, (size_t)n, local) != 0) {
            rc = -54; goto cleanup;
        }
    }
    rc = 0;
cleanup:
    if (ffn) ama10_ocl_free(ctx, &ffn, ffn_bytes);
    if (norm) ama10_ocl_free(ctx, &norm, normalized_bytes);
    if (branch) ama10_ocl_free(ctx, &branch, branch_bytes);
    return rc;
}

int ama10_core_layer_forward_sequence(
    ama10_core_layer_t *l,
    const ama10_core_device_weights_t *w,
    uint32_t layer_index,
    uint32_t sequence_count,
    ama10_cl_mem_t input_sequence,
    ama10_cl_mem_t query_sequence,
    ama10_cl_mem_t output_sequence,
    ama10_cl_mem_t activity_state,
    ama10_cl_mem_t fast_state,
    ama10_cl_mem_t slow_state) {
    uint64_t win, wout, fup, fdown, eb, ef, es, eq, tc, th;
    uint32_t count = sequence_count;
    float alpha = 1.0f / (2.0f * (float)AMA10_CORE_LAYERS);
    size_t input_bytes, query_bytes, local, limit;
    if (!l || !l->initialized || !l->sequence_step || !w ||
        !sequence_count || sequence_count > AMA10_CORE_CAUSAL_SEQUENCE_MAX ||
        layer_index >= AMA10_CORE_LAYERS || !input_sequence ||
        !query_sequence || !output_sequence || !activity_state ||
        !fast_state || !slow_state || input_sequence == output_sequence ||
        core_l_mul_size((size_t)sequence_count,
            AMA10_CORE_WIDTH * sizeof(float), &input_bytes) != 0 ||
        core_l_mul_size((size_t)sequence_count,
            AMA10_CORE_QUERY * sizeof(float), &query_bytes) != 0 ||
        core_l_tensor(w, layer_index, AMA10_CORE_L_WIN, 2,
            AMA10_CORE_NODES, AMA10_CORE_WIDTH, &win) != 0 ||
        core_l_tensor(w, layer_index, AMA10_CORE_L_WOUT, 2,
            AMA10_CORE_WIDTH, AMA10_CORE_NODES, &wout) != 0 ||
        core_l_tensor(w, layer_index, AMA10_CORE_L_FFN_UP, 2,
            AMA10_CORE_WIDTH, AMA10_CORE_FFN, &fup) != 0 ||
        core_l_tensor(w, layer_index, AMA10_CORE_L_FFN_DOWN, 2,
            AMA10_CORE_FFN, AMA10_CORE_WIDTH, &fdown) != 0 ||
        core_l_tensor(w, layer_index, AMA10_CORE_L_EDGE_BASE, 1,
            AMA10_CORE_EDGES, 0u, &eb) != 0 ||
        core_l_tensor(w, layer_index, AMA10_CORE_L_EDGE_FAST, 1,
            AMA10_CORE_EDGES, 0u, &ef) != 0 ||
        core_l_tensor(w, layer_index, AMA10_CORE_L_EDGE_SLOW, 1,
            AMA10_CORE_EDGES, 0u, &es) != 0 ||
        core_l_tensor(w, layer_index, AMA10_CORE_L_EDGE_QUERY, 2,
            AMA10_CORE_EDGES, AMA10_CORE_QUERY, &eq) != 0 ||
        core_l_tensor(w, layer_index, AMA10_CORE_L_THRESHOLD, 1,
            AMA10_CORE_NODES, 0u, &th) != 0 ||
        core_l_tensor(w, layer_index, AMA10_CORE_L_TIME_CONSTANTS, 2,
            2u, AMA10_CORE_NODES, &tc) != 0 ||
        !core_l_has(l->ctx, w->bf16_weights,
            (size_t)w->payload_bytes) ||
        !core_l_has(l->ctx, input_sequence, input_bytes) ||
        !core_l_has(l->ctx, output_sequence, input_bytes) ||
        !core_l_has(l->ctx, query_sequence, query_bytes) ||
        !core_l_has(l->ctx, activity_state,
            (size_t)AMA10_CORE_NODES * sizeof(float)) ||
        !core_l_has(l->ctx, fast_state,
            (size_t)AMA10_CORE_EDGES * sizeof(float)) ||
        !core_l_has(l->ctx, slow_state,
            (size_t)AMA10_CORE_EDGES * sizeof(float))) return -1;
    limit = l->ctx->info.max_wg_size < 256u ?
        (size_t)l->ctx->info.max_wg_size : 256u;
    local = 1u;
    while (local <= limit / 2u) local <<= 1u;
    if (local < 32u) return -2;
#define CORE_L_SEQ_MEM(i, v) \
    do { if (ama10_ocl_set_arg(l->sequence_step, (i), sizeof(v), &(v)) != 0) return -3; } while (0)
#define CORE_L_SEQ_SCALAR(i, v) \
    do { if (ama10_ocl_set_arg(l->sequence_step, (i), sizeof(v), &(v)) != 0) return -3; } while (0)
    CORE_L_SEQ_MEM(0u, w->bf16_weights);
    CORE_L_SEQ_SCALAR(1u, win);
    CORE_L_SEQ_SCALAR(2u, wout);
    CORE_L_SEQ_SCALAR(3u, fup);
    CORE_L_SEQ_SCALAR(4u, fdown);
    CORE_L_SEQ_SCALAR(5u, eb);
    CORE_L_SEQ_SCALAR(6u, ef);
    CORE_L_SEQ_SCALAR(7u, es);
    CORE_L_SEQ_SCALAR(8u, eq);
    CORE_L_SEQ_SCALAR(9u, tc);
    CORE_L_SEQ_SCALAR(10u, th);
    CORE_L_SEQ_MEM(11u, input_sequence);
    CORE_L_SEQ_MEM(12u, query_sequence);
    CORE_L_SEQ_MEM(13u, output_sequence);
    CORE_L_SEQ_MEM(14u, activity_state);
    CORE_L_SEQ_MEM(15u, fast_state);
    CORE_L_SEQ_MEM(16u, slow_state);
    CORE_L_SEQ_MEM(17u, l->sequence_activity);
    CORE_L_SEQ_MEM(18u, l->sequence_fast);
    CORE_L_SEQ_MEM(19u, l->sequence_slow);
    CORE_L_SEQ_MEM(20u, l->sequence_norm);
    CORE_L_SEQ_MEM(21u, l->sequence_hidden);
    CORE_L_SEQ_MEM(22u, l->sequence_branch);
    CORE_L_SEQ_MEM(23u, l->sequence_ffn);
    CORE_L_SEQ_MEM(24u, l->d_source);
    CORE_L_SEQ_MEM(25u, l->d_target);
    CORE_L_SEQ_MEM(26u, l->d_incoming_offsets);
    CORE_L_SEQ_MEM(27u, l->d_incoming_edges);
    CORE_L_SEQ_SCALAR(28u, count);
    CORE_L_SEQ_SCALAR(29u, alpha);
#undef CORE_L_SEQ_MEM
#undef CORE_L_SEQ_SCALAR
    return ama10_ocl_launch_1d(l->ctx, l->sequence_step, local, local);
}

typedef struct { float *p; size_t n; } core_l_host_tensor_t;

static int core_l_read_tensor(ama10_ocl_ctx_t *ctx,
                              const ama10_core_device_weights_t *w,
                              uint32_t layer, uint32_t group,
                              uint32_t rank, uint32_t d0, uint32_t d1,
                              core_l_host_tensor_t *out) {
    const uint32_t id = (uint32_t)AMA10_CORE_T_LAYER_BASE + layer * 16u + group;
    const ama10_core_tensor_desc_t *desc = NULL;
    uint16_t *bf16 = NULL;
    if (!out) return -1;
    memset(out, 0, sizeof(*out));
    for (uint32_t i = 0; i < w->manifest.tensor_count; ++i) {
        if (w->manifest.tensors[i].tensor_id == id && w->manifest.tensors[i].layer == layer) {
            desc = &w->manifest.tensors[i]; break;
        }
    }
    if (!desc || desc->rank != rank || desc->dims[0] != d0 || desc->dims[1] != d1 ||
        desc->offset < w->manifest.metadata_bytes || (desc->offset & 1u)) return -1;
    out->n = (size_t)desc->elements;
    out->p = (float *)malloc(out->n * sizeof(float));
    bf16 = (uint16_t *)malloc((size_t)desc->bytes);
    if (!out->p || !bf16 || ama10_ocl_d2h(ctx, bf16, w->bf16_weights,
        (size_t)(desc->offset - w->manifest.metadata_bytes), (size_t)desc->bytes) != 0) {
        free(out->p); free(bf16); memset(out, 0, sizeof(*out)); return -2;
    }
    for (size_t i = 0; i < out->n; ++i) {
        uint32_t bits = (uint32_t)bf16[i] << 16;
        memcpy(&out->p[i], &bits, sizeof(bits));
    }
    free(bf16);
    return 0;
}

static void core_l_ref(const ama10_core_graph_t *g, uint32_t batch,
                       const core_l_host_tensor_t t[10], const float *input,
                       const float *query, const float *previous, const float *fast,
                       const float *slow, float *hidden_out, float *activity_out,
                       float *fast_out, float *slow_out,
                       ama10_core_layer_diagnostics_t *diag) {
    const float *win=t[0].p,*wout=t[1].p,*up=t[2].p,*down=t[3].p,*eb=t[4].p,
        *ef=t[5].p,*es=t[6].p,*eq=t[7].p,*th=t[8].p,*tc=t[9].p;
    const float alpha=1.0f/(2.0f*(float)AMA10_CORE_LAYERS);
    double win_sq=0.0,msg_sq=0.0,pre_sq=0.0,act_sq=0.0,wout_sq=0.0;
    double gelu_sq=0.0,ffn_sq=0.0,final_sq=0.0,input_sq=0.0;
    double norm_in_sq=0.0,norm_ffn_sq=0.0;
    uint64_t active=0,node_total=(uint64_t)batch*AMA10_CORE_NODES;
    uint64_t wout_sat=0,ffn_sat=0,sat_den=(uint64_t)batch*AMA10_CORE_WIDTH;
    double activity_max=0.0,trace_max=0.0;
    float *ffn=(float *)malloc((size_t)AMA10_CORE_FFN*sizeof(float));
    if(!ffn)return;
    for (uint32_t b=0;b<batch;b++) {
        const float *x=input+(size_t)b*AMA10_CORE_WIDTH;
        const float *q=query+(size_t)b*AMA10_CORE_QUERY;
        const float *prev=previous+(size_t)b*AMA10_CORE_NODES;
        float norm_in[AMA10_CORE_WIDTH],norm_ffn[AMA10_CORE_WIDTH];
        double rms_sq=0.0;
        for(uint32_t d=0;d<AMA10_CORE_WIDTH;d++){
            rms_sq+=(double)x[d]*(double)x[d];input_sq+=(double)x[d]*(double)x[d];
        }
        float inv=1.0f/sqrtf((float)(rms_sq/(double)AMA10_CORE_WIDTH)+1.0e-6f);
        for(uint32_t d=0;d<AMA10_CORE_WIDTH;d++){
            norm_in[d]=x[d]*inv;norm_in_sq+=(double)norm_in[d]*(double)norm_in[d];
        }
        for(uint32_t i=0;i<AMA10_CORE_NODES;i++){
            float z=0.0f,msg=0.0f,logits[8],mx=-INFINITY,den=0.0f;
            uint32_t first=g->incoming_offsets[i],last=g->incoming_offsets[i+1],ne=last-first;
            if(ne>8u){free(ffn);return;}
            for(uint32_t d=0;d<AMA10_CORE_WIDTH;d++)
                z=fmaf(win[(size_t)i*AMA10_CORE_WIDTH+d],norm_in[d],z);
            for(uint32_t k=0;k<ne;k++){
                uint32_t e=g->incoming_edges[first+k];size_t bi=(size_t)b*AMA10_CORE_EDGES+e;
                float logit=eb[e]+ef[e]*fast[bi]+es[e]*slow[bi];
                for(uint32_t j=0;j<AMA10_CORE_QUERY;j++)
                    logit=fmaf(eq[(size_t)e*AMA10_CORE_QUERY+j],q[j],logit);
                logits[k]=logit;if(logit>mx)mx=logit;
            }
            for(uint32_t k=0;k<ne;k++)den+=expf(logits[k]-mx);
            if(ne>0u&&den>0.0f)for(uint32_t k=0;k<ne;k++){
                uint32_t e=g->incoming_edges[first+k];
                float prob=expf(logits[k]-mx)/den;
                msg=fmaf(prob,prev[g->source[e]],msg);
            }
            float rho=1.0f/(1.0f+expf(-tc[i]));
            float pre=z-th[i],positive=fmaxf(pre,0.0f);
            float drive=1.0f-1.0f/(1.0f+positive);
            float act=(1.0f-rho)*drive+rho*msg;
            win_sq+=(double)z*z;msg_sq+=(double)msg*msg;pre_sq+=(double)pre*pre;
            act_sq+=(double)act*act;active+=(uint64_t)(act>0.0f);
            if(fabs((double)act)>activity_max)activity_max=fabs((double)act);
            activity_out[(size_t)b*AMA10_CORE_NODES+i]=act;
        }
        for(uint32_t e=0;e<AMA10_CORE_EDGES;e++){
            uint32_t s=g->source[e],dst=g->target[e];size_t bi=(size_t)b*AMA10_CORE_EDGES+e;
            float pre=activity_out[(size_t)b*AMA10_CORE_NODES+s];
            float post=activity_out[(size_t)b*AMA10_CORE_NODES+dst];
            float eligibility=pre*(post-tanhf(eb[e]*pre));
            float rf=1.0f/(1.0f+expf(-tc[s]));
            float rs=1.0f/(1.0f+expf(-tc[AMA10_CORE_NODES+s]));
            float fn=rf*fast[bi]+(1.0f-rf)*eligibility;
            fast_out[bi]=fn;slow_out[bi]=rs*slow[bi]+(1.0f-rs)*fn;
            if(fabs((double)fast_out[bi])>trace_max)trace_max=fabs((double)fast_out[bi]);
            if(fabs((double)slow_out[bi])>trace_max)trace_max=fabs((double)slow_out[bi]);
        }
        for(uint32_t d=0;d<AMA10_CORE_WIDTH;d++){
            float sum=0.0f;
            for(uint32_t i=0;i<AMA10_CORE_NODES;i++)
                sum=fmaf(activity_out[(size_t)b*AMA10_CORE_NODES+i],wout[(size_t)d*AMA10_CORE_NODES+i],sum);
            float residual=alpha*tanhf(sum);
            wout_sq+=(double)residual*residual;
            wout_sat+=(uint64_t)(fabsf(sum)>=2.6466529369f);
            hidden_out[(size_t)b*AMA10_CORE_WIDTH+d]=x[d]+residual;
        }
        rms_sq=0.0;
        for(uint32_t d=0;d<AMA10_CORE_WIDTH;d++)
            rms_sq+=(double)hidden_out[(size_t)b*AMA10_CORE_WIDTH+d]*
                    (double)hidden_out[(size_t)b*AMA10_CORE_WIDTH+d];
        inv=1.0f/sqrtf((float)(rms_sq/(double)AMA10_CORE_WIDTH)+1.0e-6f);
        for(uint32_t d=0;d<AMA10_CORE_WIDTH;d++){
            norm_ffn[d]=hidden_out[(size_t)b*AMA10_CORE_WIDTH+d]*inv;
            norm_ffn_sq+=(double)norm_ffn[d]*(double)norm_ffn[d];
        }
        for(uint32_t f=0;f<AMA10_CORE_FFN;f++){
            float sum=0.0f;
            for(uint32_t d=0;d<AMA10_CORE_WIDTH;d++)sum=fmaf(norm_ffn[d],up[(size_t)d*AMA10_CORE_FFN+f],sum);
            ffn[f]=0.5f*sum*(1.0f+tanhf(0.7978845608028654f*(sum+0.044715f*sum*sum*sum)));
            gelu_sq+=(double)ffn[f]*ffn[f];
        }
        for(uint32_t d=0;d<AMA10_CORE_WIDTH;d++){
            float sum=0.0f;
            for(uint32_t f=0;f<AMA10_CORE_FFN;f++)sum=fmaf(ffn[f],down[(size_t)f*AMA10_CORE_WIDTH+d],sum);
            float residual=alpha*tanhf(sum);
            ffn_sq+=(double)residual*residual;
            ffn_sat+=(uint64_t)(fabsf(sum)>=2.6466529369f);
            hidden_out[(size_t)b*AMA10_CORE_WIDTH+d]+=residual;
            final_sq+=(double)hidden_out[(size_t)b*AMA10_CORE_WIDTH+d]*
                      hidden_out[(size_t)b*AMA10_CORE_WIDTH+d];
        }
    }
    free(ffn);
    if(diag){
        const double node_den=(double)node_total;
        const double width_den=(double)batch*AMA10_CORE_WIDTH;
        const double ffn_den=(double)batch*AMA10_CORE_FFN;
        diag->win_projection_rms=sqrt(win_sq/node_den);
        diag->gated_message_rms=sqrt(msg_sq/node_den);
        diag->threshold_preactivation_rms=sqrt(pre_sq/node_den);
        diag->active_fraction=(double)active/node_den;
        diag->activity_rms=sqrt(act_sq/node_den);
        diag->wout_residual_rms=sqrt(wout_sq/width_den);
        diag->gelu_hidden_rms=sqrt(gelu_sq/ffn_den);
        diag->ffn_residual_rms=sqrt(ffn_sq/width_den);
        diag->final_hidden_rms=sqrt(final_sq/width_den);
        diag->input_hidden_rms=sqrt(input_sq/width_den);
        diag->normalized_input_rms=sqrt(norm_in_sq/width_den);
        diag->normalized_ffn_input_rms=sqrt(norm_ffn_sq/width_den);
        diag->wout_tanh_saturation_fraction=(double)wout_sat/(double)sat_den;
        diag->ffn_tanh_saturation_fraction=(double)ffn_sat/(double)sat_den;
        diag->activity_max_abs=activity_max;
        diag->trace_max_abs=trace_max;
    }
}

int ama10_core_layer_checkpoint_self_test(ama10_ocl_ctx_t *ctx,
                                          ama10_ocl_kernels_t *gemm,
                                          const char *checkpoint,
                                          double *out_hidden_max_abs,
                                          double *out_activity_max_abs,
                                          double *out_trace_max_abs,
                                          double *out_hidden_rms,
                                          ama10_core_layer_diagnostics_t *out_diagnostics,
                                          uint64_t *out_peak_extra_bytes) {
    enum { BATCH=2 };
    ama10_core_device_weights_t w;
    ama10_core_layer_t layer;
    ama10_core_graph_t graph;
    core_l_host_tensor_t ht[10];
    ama10_cl_mem_t dev[9]={0};
    const size_t hidden_n=(size_t)BATCH*AMA10_CORE_WIDTH;
    const size_t query_n=(size_t)BATCH*AMA10_CORE_QUERY;
    const size_t node_n=(size_t)BATCH*AMA10_CORE_NODES;
    const size_t edge_n=(size_t)BATCH*AMA10_CORE_EDGES;
    float *host[11]={0};
    float *alias_host=NULL;
    double hm=0.0,am=0.0,tm=0.0,sumsq=0.0;
    double alias_max=0.0;
    ama10_core_layer_diagnostics_t diagnostics;
    uint64_t peak0=0;
    int stage=1;
    int result=-1;
    memset(&w,0,sizeof(w));memset(&layer,0,sizeof(layer));memset(ht,0,sizeof(ht));
    memset(&diagnostics,0,sizeof(diagnostics));
    if(!ctx||!ctx->initialized||!gemm||!checkpoint||
       ama10_core_checkpoint_load_device(ctx,checkpoint,&w)!=0)goto done;
    peak0=ctx->peak_bytes;
    stage=2;
    if(ama10_core_layer_init(&layer,ctx,gemm)!=0||ama10_core_graph_build(&graph)!=0)goto done;
    const uint32_t groups[10]={AMA10_CORE_L_WIN,AMA10_CORE_L_WOUT,AMA10_CORE_L_FFN_UP,
        AMA10_CORE_L_FFN_DOWN,AMA10_CORE_L_EDGE_BASE,AMA10_CORE_L_EDGE_FAST,
        AMA10_CORE_L_EDGE_SLOW,AMA10_CORE_L_EDGE_QUERY,AMA10_CORE_L_THRESHOLD,
        AMA10_CORE_L_TIME_CONSTANTS};
    const uint32_t ranks[10]={2,2,2,2,1,1,1,2,1,2};
    const uint32_t d0[10]={AMA10_CORE_NODES,AMA10_CORE_WIDTH,AMA10_CORE_WIDTH,
        AMA10_CORE_FFN,AMA10_CORE_EDGES,AMA10_CORE_EDGES,AMA10_CORE_EDGES,
        AMA10_CORE_EDGES,AMA10_CORE_NODES,2};
    const uint32_t d1[10]={AMA10_CORE_WIDTH,AMA10_CORE_NODES,AMA10_CORE_FFN,
        AMA10_CORE_WIDTH,0,0,0,AMA10_CORE_QUERY,0,AMA10_CORE_NODES};
    for(unsigned i=0;i<10;i++){stage=10+(int)i;if(core_l_read_tensor(ctx,&w,0,groups[i],ranks[i],d0[i],d1[i],&ht[i])!=0)goto done;}
    stage=20;
    for(unsigned i=0;i<11;i++){
        size_t n=(i==0||i==5||i==9)?hidden_n:
            (i==1?query_n:(i==2||i==6||i==10?node_n:edge_n));
        host[i]=(float *)calloc(n,sizeof(float));if(!host[i])goto done;
    }
    for(size_t i=0;i<hidden_n;i++)host[0][i]=8000.0f*sinf((float)(i+1u)*0.017f);
    for(size_t i=0;i<query_n;i++)host[1][i]=300.0f*cosf((float)(i+3u)*0.071f);
    for(size_t i=0;i<node_n;i++)host[2][i]=(i%4u==0u)?0.0f:((i%4u==1u)?1.0f:0.5f);
    for(size_t i=0;i<edge_n;i++){
        host[3][i]=(i&1u)?2.0f:-2.0f;
        host[4][i]=(i%3u)?2.0f:-2.0f;
    }
    dev[0]=ama10_ocl_alloc(ctx,hidden_n*sizeof(float));dev[1]=ama10_ocl_alloc(ctx,query_n*sizeof(float));
    dev[2]=ama10_ocl_alloc(ctx,node_n*sizeof(float));dev[3]=ama10_ocl_alloc(ctx,edge_n*sizeof(float));
    dev[4]=ama10_ocl_alloc(ctx,edge_n*sizeof(float));dev[5]=ama10_ocl_alloc(ctx,hidden_n*sizeof(float));
    dev[6]=ama10_ocl_alloc(ctx,node_n*sizeof(float));dev[7]=ama10_ocl_alloc(ctx,edge_n*sizeof(float));
    dev[8]=ama10_ocl_alloc(ctx,edge_n*sizeof(float));
    stage=21;
    for(unsigned i=0;i<9;i++)if(!dev[i])goto done;
    stage=22;
    if(ama10_ocl_h2d(ctx,dev[0],0,host[0],hidden_n*sizeof(float))!=0||
       ama10_ocl_h2d(ctx,dev[1],0,host[1],query_n*sizeof(float))!=0||
       ama10_ocl_h2d(ctx,dev[2],0,host[2],node_n*sizeof(float))!=0||
       ama10_ocl_h2d(ctx,dev[3],0,host[3],edge_n*sizeof(float))!=0||
       ama10_ocl_h2d(ctx,dev[4],0,host[4],edge_n*sizeof(float))!=0)goto done;
    stage=23;
    { int forward_rc=ama10_core_layer_forward(&layer,&w,0,BATCH,dev[0],dev[1],dev[2],dev[3],dev[4],
                                dev[5],dev[6],dev[7],dev[8]);
      if(forward_rc!=0){fprintf(stderr,"[CORE-LAYER-SELFTEST] forward rc=%d\n",forward_rc);goto done;}
      if(ama10_ocl_finish(ctx)!=0){fprintf(stderr,"[CORE-LAYER-SELFTEST] queue finish failed\n");goto done;} }
    stage=24;
    if(ama10_ocl_d2h(ctx,host[5],dev[5],0,hidden_n*sizeof(float))!=0||
       ama10_ocl_d2h(ctx,host[6],dev[6],0,node_n*sizeof(float))!=0||
       ama10_ocl_d2h(ctx,host[7],dev[7],0,edge_n*sizeof(float))!=0||
       ama10_ocl_d2h(ctx,host[8],dev[8],0,edge_n*sizeof(float))!=0)goto done;
    stage=25;
    {
        float *ref_fast=(float *)malloc(edge_n*sizeof(float));
        float *ref_slow=(float *)malloc(edge_n*sizeof(float));
        if(!ref_fast||!ref_slow){free(ref_fast);free(ref_slow);goto done;}
        core_l_ref(&graph,BATCH,ht,host[0],host[1],host[2],host[3],host[4],
                   host[9],host[10],ref_fast,ref_slow,&diagnostics);
        for(size_t i=0;i<hidden_n;i++){double e=fabs((double)host[5][i]-host[9][i]);if(e>hm)hm=e;sumsq+=e*e;}
        for(size_t i=0;i<node_n;i++){double e=fabs((double)host[6][i]-host[10][i]);if(e>am)am=e;}
        for(size_t i=0;i<edge_n;i++){double e=fabs((double)host[7][i]-ref_fast[i]);if(e>tm)tm=e;e=fabs((double)host[8][i]-ref_slow[i]);if(e>tm)tm=e;}
        free(ref_fast);free(ref_slow);
    }
    for(size_t i=0;i<node_n;i++)
        if(!isfinite(host[6][i])||host[6][i]<-1.0e-6f||host[6][i]>1.0f+1.0e-6f)
            goto done;
    for(size_t i=0;i<edge_n;i++)
        if(!isfinite(host[7][i])||!isfinite(host[8][i])||
           fabsf(host[7][i])>2.0001f||fabsf(host[8][i])>2.0001f)goto done;
    for(size_t i=0;i<hidden_n;i++)
        if(!isfinite(host[5][i])||fabsf(host[5][i]-host[0][i])>0.06251f)goto done;
    stage=26;
    alias_host=(float *)malloc(hidden_n*sizeof(float));
    if(!alias_host)goto done;
    { int alias_rc=ama10_core_layer_forward(&layer,&w,0,BATCH,dev[0],dev[1],dev[2],dev[3],dev[4],
                                dev[0],dev[6],dev[7],dev[8]);
      if(alias_rc!=0){fprintf(stderr,"[CORE-LAYER-SELFTEST] in-place forward rc=%d\n",alias_rc);goto done;}
      if(ama10_ocl_finish(ctx)!=0||ama10_ocl_d2h(ctx,alias_host,dev[0],0,hidden_n*sizeof(float))!=0)goto done; }
    for(size_t i=0;i<hidden_n;i++){
        double e=fabs((double)alias_host[i]-host[5][i]);
        if(e>alias_max)alias_max=e;
    }
    diagnostics.inplace_hidden_max_abs=alias_max;
    if(out_hidden_max_abs)*out_hidden_max_abs=hm;
    if(out_activity_max_abs)*out_activity_max_abs=am;
    if(out_trace_max_abs)*out_trace_max_abs=tm;
    if(out_hidden_rms)*out_hidden_rms=sqrt(sumsq/(double)hidden_n);
    if(out_diagnostics)*out_diagnostics=diagnostics;
    if(out_peak_extra_bytes)*out_peak_extra_bytes=ctx->peak_bytes>=peak0?ctx->peak_bytes-peak0:0;
    fprintf(stdout,"[CORE-LAYER-BOUNDS] input_rms=%.6g normalized_in_rms=%.6g normalized_ffn_rms=%.6g "
        "activity=[0,1] max=%.6g trace_abs_max=%.6g residual_alpha=%.8g "
        "wout_tanh_sat=%.6g ffn_tanh_sat=%.6g final_rms=%.6g\n",
        diagnostics.input_hidden_rms,diagnostics.normalized_input_rms,
        diagnostics.normalized_ffn_input_rms,diagnostics.activity_max_abs,
        diagnostics.trace_max_abs,1.0/(2.0*(double)AMA10_CORE_LAYERS),
        diagnostics.wout_tanh_saturation_fraction,
        diagnostics.ffn_tanh_saturation_fraction,diagnostics.final_hidden_rms);
    result=(hm<=1.0e-4&&am<=1.0e-5&&tm<=1.0e-5&&alias_max<=1.0e-5)?0:-4;
done:
    if(result==-1)fprintf(stderr,"[CORE-LAYER-SELFTEST] failed stage=%d\n",stage);
    free(alias_host);
    for(unsigned i=0;i<9;i++)if(dev[i])ama10_ocl_free(ctx,&dev[i],(i==0||i==5?hidden_n:(i==1?query_n:(i==2||i==6?node_n:edge_n)))*sizeof(float));
    for(unsigned i=0;i<11;i++)free(host[i]);
    for(unsigned i=0;i<10;i++)free(ht[i].p);
    ama10_core_layer_destroy(&layer);
    ama10_core_device_weights_release(ctx,&w);
    return result;
}
