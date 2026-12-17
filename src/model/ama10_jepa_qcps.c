#include "ama10_jepa_qcps.h"

#include "ama10_synaptic_graph.h"

#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

enum {
    QCPS_D = AMA10_QCPS_WIDTH,
    QCPS_V = AMA10_QCPS_NODES,
    QCPS_E = AMA10_QCPS_EDGES,
    QCPS_Q = AMA10_QCPS_QUERY
};

#define QCPS_STRINGIFY_INNER(value) #value
#define QCPS_STRINGIFY(value) QCPS_STRINGIFY_INNER(value)
#define QCPS_QUERY_CL QCPS_STRINGIFY(AMA10_QCPS_QUERY)

struct ama10_jepa_qcps {
    ama10_ocl_ctx_t *ctx;
    ama10_cl_program_t program;
    ama10_cl_kernel_t k_gate, k_seed, k_roll, k_read;
    ama10_cl_kernel_t k_bwd_read, k_bwd_node_pre, k_bwd_edge, k_bwd_node_post;
    ama10_cl_kernel_t k_bwd_initial, k_bwd_seed_params, k_bwd_query_seed_params, k_bwd_read_params;
    ama10_cl_kernel_t k_bwd_edge_params, k_bwd_edge_query_params;
    ama10_cl_kernel_t k_bwd_edge_inputs, k_bwd_query, k_bwd_context, k_bwd_node_params;
    ama10_cl_mem_t d_src, d_dst, d_in_offsets, d_in_edges, d_out_offsets, d_out_edges;
    ama10_cl_mem_t d_gate, d_seed, d_u, d_a, d_message;
    ama10_cl_mem_t d_da, d_du, d_dmessage, d_dseed, d_dtau_row, d_dalpha_row, d_dgate, d_edge_act;
    size_t max_rows;
    int max_horizon;
    size_t bytes_gate, bytes_seed, bytes_state, bytes_message;
    size_t bytes_da, bytes_du, bytes_dmessage, bytes_dseed, bytes_dtau_row, bytes_dalpha_row;
    size_t bytes_dgate, bytes_edge_act;
    ama10_jepa_qcps_params_t last_params;
    ama10_jepa_qcps_device_inputs_t last_inputs;
    ama10_cl_mem_t last_prediction;
    size_t last_rows;
    int last_horizon;
    int has_forward;
};

static int qcps_mul(size_t a, size_t b, size_t *out) {
    if (!out || (b && a > SIZE_MAX / b)) return -1;
    *out = a * b;
    return 0;
}

static int qcps_set(ama10_cl_kernel_t k, unsigned i, size_t n, const void *p) {
    return ama10_ocl_set_arg(k, i, n, p);
}

static float qcps_sigmoid(float x) {
    if (x >= 0.0f) { float z = expf(-x); return 1.0f / (1.0f + z); }
    { float z = expf(x); return z / (1.0f + z); }
}

int ama10_jepa_qcps_query_seed_init(float *w_query_seed) {
    uint32_t state = UINT32_C(0x051a7eed);
    const float scale = sqrtf(3.0f / (float)QCPS_Q);
    if (!w_query_seed) return -1;
    for (size_t i = 0; i < (size_t)QCPS_V * QCPS_Q; ++i) {
        uint32_t x = state;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        state = x;
        float unit = (float)(x >> 8) * (1.0f / 16777215.0f);
        w_query_seed[i] = (2.0f * unit - 1.0f) * scale;
    }
    return 0;
}

static const char *const qcps_opencl_source =
"inline float qsig(float x) { if (x >= 0.0f) { float z=exp(-x); return 1.0f/(1.0f+z); } float z=exp(x); return z/(1.0f+z); }\n"
"__kernel void qcps_gate(__global const float *fast, __global const float *slow, __global const float *q,\n"
" __global const float *eb, __global const float *eaf, __global const float *eas,\n"
" __global const float *eu, __global const float *ev, __global const float *ew,\n"
" __global float *gate, int N) { ulong x=get_global_id(0); if(x>=(ulong)N*4836UL)return;\n"
" int n=(int)(x/4836UL),e=(int)(x%4836UL); float f=tanh(fast[x]),s=tanh(slow[x]);\n"
" float z=eb[e]+eaf[e]*f+eas[e]*s; for(int j=0;j<" QCPS_QUERY_CL ";j++){float qv=q[(ulong)n*" QCPS_QUERY_CL "+j]; ulong t=(ulong)e*" QCPS_QUERY_CL "+j; z=fma(qv,eu[t]+ev[t]*f+ew[t]*s,z);} gate[x]=qsig(z); }\n"
"__kernel void qcps_seed(__global const float *ctx,__global const float *prev,__global const float *q,__global const float *ws,__global const float *wq,\n"
" __global const float *alpha,__global const float *bias,__global float *seed,__global float *u,__global float *a,int N){\n"
" ulong x=get_global_id(0); if(x>=(ulong)N*828UL)return; int n=(int)(x/828UL),i=(int)(x%828UL); float z=0.0f;\n"
" for(int j=0;j<768;j++)z=fma(ws[(ulong)i*768UL+j],ctx[(ulong)n*768UL+j],z);\n"
" for(int j=0;j<" QCPS_QUERY_CL ";j++)z=fma(wq[(ulong)i*" QCPS_QUERY_CL "+(ulong)j],q[(ulong)n*" QCPS_QUERY_CL "+(ulong)j],z); seed[x]=z; float z0=z+alpha[i]*prev[x]+bias[i]; u[(ulong)n*828UL+i]=z0; a[(ulong)n*828UL+i]=tanh(z0); }\n"
"__kernel void qcps_roll(__global const int *src,__global const int *inofs,__global const int *inedges,\n"
" __global const float *gate,__global const float *er,__global const float *seed,__global const float *bias,__global const float *tau,\n"
" __global const float *u,__global const float *a,__global float *un,__global float *an,__global float *msg,\n"
" int N,int K,int step){ ulong x=get_global_id(0); if(x>=(ulong)N*828UL)return; int n=(int)(x/828UL),i=(int)(x%828UL);\n"
" float m=0.0f; int deg=inofs[i+1]-inofs[i]; if(deg>0){float sc=rsqrt((float)deg); for(int p=inofs[i];p<inofs[i+1];p++){int e=inedges[p]; float av=a[((ulong)step*N+(ulong)n)*828UL+(ulong)src[e]]; m=fma(er[e]*gate[(ulong)n*4836UL+(ulong)e]*sc,av,m);}}\n"
" ulong ix=((ulong)(step+1)*N+(ulong)n)*828UL+(ulong)i; ulong ip=((ulong)step*N+(ulong)n)*828UL+(ulong)i; float rho=qsig(tau[i]);\n"
" float z=rho*u[ip]+(1.0f-rho)*(m+seed[(ulong)n*828UL+(ulong)i]+bias[i]); un[ix]=z; an[ix]=tanh(z); msg[((ulong)step*N+(ulong)n)*828UL+(ulong)i]=m; }\n"
"__kernel void qcps_read(__global const float *a,__global const float *wr,__global float *y,int N,int K){\n"
" ulong x=get_global_id(0); if(x>=(ulong)N*768UL)return; int n=(int)(x/768UL),d=(int)(x%768UL); float z=0.0f;\n"
" ulong off=((ulong)K*N+(ulong)n)*828UL; for(int i=0;i<828;i++)z=fma(wr[(ulong)d*828UL+(ulong)i],a[off+(ulong)i],z); y[x]=z; }\n"
"__kernel void qcps_bwd_read(__global const float *dp,__global const float *wr,__global float *da,int N,int K){\n"
" ulong x=get_global_id(0); if(x>=(ulong)N*828UL)return; int n=(int)(x/828UL),i=(int)(x%828UL); float z=0.0f;\n"
" for(int d=0;d<768;d++)z=fma(wr[(ulong)d*828UL+(ulong)i],dp[(ulong)n*768UL+(ulong)d],z); da[((ulong)K*N+(ulong)n)*828UL+(ulong)i]=z; }\n"
"__kernel void qcps_bwd_node_pre(__global const float *da,__global const float *duin,__global float *du,\n"
" __global const float *u,__global const float *a,\n"
" __global const float *msg,__global const float *seed,__global const float *bias,__global const float *tau,__global float *dm,\n"
" __global float *ds,__global float *dt,int N,int K,int step){ ulong x=get_global_id(0); if(x>=(ulong)N*828UL)return;\n"
" int n=(int)(x/828UL),i=(int)(x%828UL); ulong nx=((ulong)(step+1)*N+(ulong)n)*828UL+(ulong)i; ulong ix=((ulong)step*N+(ulong)n)*828UL+(ulong)i;\n"
" float rho=qsig(tau[i]),dut=duin[nx]+da[nx]*(1.0f-a[nx]*a[nx]); float dmi=dut*(1.0f-rho); dm[((ulong)step*N+(ulong)n)*828UL+(ulong)i]=dmi; du[ix]=dut*rho;\n"
" ds[x]+=dmi; dt[x]+=dut*(u[ix]-(msg[((ulong)step*N+(ulong)n)*828UL+(ulong)i]+seed[x]+bias[i]))*rho*(1.0f-rho); }\n"
"__kernel void qcps_bwd_edge(__global const int *src,__global const int *dst,__global const int *inofs,\n"
" __global const float *dm,__global const float *a,__global const float *gate,__global const float *er,\n"
" __global float *dgate,__global float *edgeact,int N,int K,int step){ ulong x=get_global_id(0); if(x>=(ulong)N*4836UL)return;\n"
" int n=(int)(x/4836UL),e=(int)(x%4836UL),t=dst[e],s=src[e],deg=inofs[t+1]-inofs[t]; float sc=deg>0?rsqrt((float)deg):0.0f;\n"
" float mm=dm[((ulong)step*N+(ulong)n)*828UL+(ulong)t]; float av=a[((ulong)step*N+(ulong)n)*828UL+(ulong)s]; float g=gate[x];\n"
" edgeact[x]=mm*er[e]*g*sc; dgate[x]+=mm*er[e]*av*sc*g*(1.0f-g); }\n"
"__kernel void qcps_bwd_node_post(__global const int *outofs,__global const int *outedges,\n"
" __global const float *edgeact,__global float *da,int N,int step){ ulong x=get_global_id(0); if(x>=(ulong)N*828UL)return;\n"
" int n=(int)(x/828UL),i=(int)(x%828UL); ulong ix=((ulong)step*N+(ulong)n)*828UL+(ulong)i;\n"
" float z=0.0f; for(int p=outofs[i];p<outofs[i+1];p++){int e=outedges[p];z+=edgeact[(ulong)n*4836UL+(ulong)e];} da[ix]=z; }\n"
"__kernel void qcps_bwd_initial(__global const float *da,__global const float *du,__global const float *a,__global const float *prev,\n"
" __global const float *alpha,__global float *ds,__global float *daalpha,__global float *dprev,int N){\n"
" ulong x=get_global_id(0); if(x>=(ulong)N*828UL)return; int n=(int)(x/828UL),i=(int)(x%828UL); float v=du[(ulong)n*828UL+(ulong)i]+da[(ulong)n*828UL+(ulong)i]*(1.0f-a[(ulong)n*828UL+(ulong)i]*a[(ulong)n*828UL+(ulong)i]);\n"
" ds[x]+=v; daalpha[x]=v; dprev[x]=v*alpha[i]; (void)prev; }\n"
"__kernel void qcps_bwd_seed_params(__global const float *ctx,__global const float *ds,\n"
" __global float *dws,int N){ ulong x=get_global_id(0); if(x>=828UL*768UL)return; int i=(int)(x/768UL),j=(int)(x%768UL); float z=0.0f;\n"
" for(int n=0;n<N;n++)z=fma(ds[(ulong)n*828UL+(ulong)i],ctx[(ulong)n*768UL+(ulong)j],z); dws[x]=z; }\n"
"__kernel void qcps_bwd_query_seed_params(__global const float *q,__global const float *ds,__global float *dwq,int N){\n"
" ulong x=get_global_id(0);if(x>=828UL*" QCPS_QUERY_CL ")return;int i=(int)(x/" QCPS_QUERY_CL "),j=(int)(x%" QCPS_QUERY_CL ");float z=0.0f;\n"
" for(int n=0;n<N;n++)z=fma(ds[(ulong)n*828UL+(ulong)i],q[(ulong)n*" QCPS_QUERY_CL "+(ulong)j],z);dwq[x]=z;}\n"
"__kernel void qcps_bwd_context(__global const float *ws,__global const float *ds,__global float *dctx,int N){\n"
" ulong x=get_global_id(0); if(x>=(ulong)N*768UL)return; int n=(int)(x/768UL),j=(int)(x%768UL); float z=0.0f;\n"
" for(int i=0;i<828;i++)z=fma(ws[(ulong)i*768UL+(ulong)j],ds[(ulong)n*828UL+(ulong)i],z); dctx[x]=z; }\n"
"__kernel void qcps_bwd_read_params(__global const float *dp,__global const float *a,__global float *dwr,int N,int K){\n"
" ulong x=get_global_id(0); if(x>=768UL*828UL)return; int d=(int)(x/828UL),i=(int)(x%828UL); float z=0.0f;\n"
" for(int n=0;n<N;n++)z=fma(dp[(ulong)n*768UL+(ulong)d],a[((ulong)K*N+(ulong)n)*828UL+(ulong)i],z); dwr[x]=z; }\n"
"__kernel void qcps_bwd_edge_params(__global const int *src,__global const int *dst,__global const int *inofs,\n"
" __global const float *fast,__global const float *slow,__global const float *gate,\n"
" __global const float *dgate,__global const float *dm,__global const float *a,__global const float *er,\n"
" __global float *dr,__global float *db,__global float *daf,__global float *das,int N,int K){ ulong x=get_global_id(0); if(x>=4836UL)return; int e=(int)x,s=src[e],t=dst[e],deg=inofs[t+1]-inofs[t]; float sc=deg>0?rsqrt((float)deg):0.0f;\n"
" float gr=0.0f,gb=0.0f,gf=0.0f,gs=0.0f;\n"
" for(int n=0;n<N;n++){ulong ix=(ulong)n*4836UL+x; float f=tanh(fast[ix]),l=tanh(slow[ix]),g=gate[ix]; float logg=dgate[ix];\n"
" gb+=logg;gf+=logg*f;gs+=logg*l;\n"
" for(int k=0;k<K;k++){ulong mi=((ulong)k*N+(ulong)n)*828UL+(ulong)t; ulong ai=((ulong)k*N+(ulong)n)*828UL+(ulong)s; gr+=dm[mi]*g*a[ai]*sc;} }\n"
" dr[e]=gr;db[e]=gb;daf[e]=gf;das[e]=gs;(void)er; }\n"
"__kernel void qcps_bwd_edge_query_params(__global const float *q,__global const float *fast,__global const float *slow,\n"
" __global const float *dgate,__global float *du,__global float *dv,__global float *dw,int N){\n"
" ulong x=get_global_id(0);if(x>=4836UL*" QCPS_QUERY_CL ")return;int e=(int)(x/" QCPS_QUERY_CL "),j=(int)(x%" QCPS_QUERY_CL ");float gu=0.0f,gv=0.0f,gw=0.0f;\n"
" for(int n=0;n<N;n++){ulong ix=(ulong)n*4836UL+(ulong)e;float qv=q[(ulong)n*" QCPS_QUERY_CL "+(ulong)j],f=tanh(fast[ix]),s=tanh(slow[ix]),dl=dgate[ix];gu+=dl*qv;gv+=dl*qv*f;gw+=dl*qv*s;}\n"
" du[x]=gu;dv[x]=gv;dw[x]=gw;}\n"
"__kernel void qcps_bwd_edge_inputs(__global const float *q,__global const float *fast,__global const float *slow,\n"
" __global const float *gate,__global const float *dgate,__global const float *af,__global const float *as,\n"
" __global const float *eu,__global const float *ev,__global const float *ew,__global float *df,__global float *ds,\n"
" __global float *dq,int N){ ulong x=get_global_id(0); if(x>=(ulong)N*4836UL)return; int n=(int)(x/4836UL),e=(int)(x%4836UL);\n"
" float f=tanh(fast[x]),s=tanh(slow[x]),g=gate[x],dl=dgate[x],cf=af[e],cs=as[e];\n"
" for(int j=0;j<" QCPS_QUERY_CL ";j++){ulong t=(ulong)e*" QCPS_QUERY_CL "+(ulong)j;float qv=q[(ulong)n*" QCPS_QUERY_CL "+(ulong)j];cf=fma(qv,ev[t],cf);cs=fma(qv,ew[t],cs);} df[x]=dl*cf*(1.0f-f*f);ds[x]=dl*cs*(1.0f-s*s); }\n"
"__kernel void qcps_bwd_query(__global const float *q,__global const float *fast,__global const float *slow,__global const float *ds,__global const float *wq,\n"
" __global const float *gate,__global const float *dgate,__global const float *eu,__global const float *ev,__global const float *ew,\n"
" __global float *dq,int N){ ulong x=get_global_id(0);if(x>=(ulong)N*" QCPS_QUERY_CL ")return;int n=(int)(x/" QCPS_QUERY_CL "),j=(int)(x%" QCPS_QUERY_CL ");float sum=0.0f;\n"
" for(int i=0;i<828;i++)sum+=ds[(ulong)n*828UL+(ulong)i]*wq[(ulong)i*" QCPS_QUERY_CL "+(ulong)j];\n"
" for(int e=0;e<4836;e++){ulong ix=(ulong)n*4836UL+(ulong)e,t=(ulong)e*" QCPS_QUERY_CL "+(ulong)j;float f=tanh(fast[ix]),s=tanh(slow[ix]);sum+=dgate[ix]*(eu[t]+ev[t]*f+ew[t]*s);}dq[x]=sum;(void)q;(void)gate;}\n"
"__kernel void qcps_bwd_node_params(__global const float *prev,__global const float *dseed,\n"
" __global const float *dt,__global const float *dinit,__global float *dalpha,__global float *dbias,__global float *dtau,int N){\n"
" int i=(int)get_global_id(0);if(i>=828)return;float aa=0.0f,bb=0.0f,tt=0.0f;for(int n=0;n<N;n++){ulong x=(ulong)n*828UL+(ulong)i;aa+=dinit[x]*prev[x];bb+=dseed[x];tt+=dt[x];}dalpha[i]=aa;dbias[i]=bb;dtau[i]=tt;}\n";

static void qcps_release_kernel(ama10_cl_kernel_t *k) {
    if (k && *k) { ama10_ocl_release_kernel(*k); *k = NULL; }
}

static void qcps_release_buffer(ama10_jepa_qcps_t *q, ama10_cl_mem_t *b, size_t bytes) {
    if (q && b && *b) ama10_ocl_free(q->ctx, b, bytes);
}

static int qcps_make_kernel(ama10_jepa_qcps_t *q, const char *name, ama10_cl_kernel_t *out) {
    return ama10_ocl_create_kernel(q->program, name, out);
}

int ama10_jepa_qcps_init(ama10_jepa_qcps_t **out, ama10_ocl_ctx_t *ctx,
                         size_t max_rows, int max_horizon) {
    ama10_jepa_qcps_t *q = NULL;
    ama10_synaptic_graph_t graph;
    int32_t *out_offsets = NULL, *out_edges = NULL, *cursor = NULL;
    size_t row_e, row_v, state_n, message_n;
    int rc = -1;
    if (!out || !ctx || !ctx->initialized || max_rows == 0 ||
        max_rows > (size_t)INT_MAX || max_horizon < 1 || max_horizon > 64) return -1;
    *out = NULL;
    memset(&graph, 0, sizeof(graph));
    q = (ama10_jepa_qcps_t *)calloc(1, sizeof(*q));
    if (!q) return -2;
    q->ctx = ctx; q->max_rows = max_rows; q->max_horizon = max_horizon;
    if (ama10_synaptic_graph_build(&graph) != 0 ||
        graph.node_count != QCPS_V || graph.edge_count != QCPS_E) { rc = -3; goto cleanup; }
    out_offsets = (int32_t *)calloc((size_t)QCPS_V + 1, sizeof(int32_t));
    out_edges = (int32_t *)malloc((size_t)QCPS_E * sizeof(int32_t));
    cursor = (int32_t *)malloc((size_t)QCPS_V * sizeof(int32_t));
    if (!out_offsets || !out_edges || !cursor) { rc = -4; goto cleanup; }
    for (int e = 0; e < QCPS_E; ++e) out_offsets[graph.source[e] + 1]++;
    for (int i = 0; i < QCPS_V; ++i) out_offsets[i + 1] += out_offsets[i];
    memcpy(cursor, out_offsets, (size_t)QCPS_V * sizeof(int32_t));
    for (int e = 0; e < QCPS_E; ++e) out_edges[cursor[graph.source[e]]++] = e;
    if (qcps_mul(max_rows, QCPS_E, &row_e) != 0 ||
        qcps_mul(max_rows, QCPS_V, &row_v) != 0 ||
        qcps_mul(row_v, (size_t)max_horizon + 1, &state_n) != 0 ||
        qcps_mul(row_v, (size_t)max_horizon, &message_n) != 0 ||
        qcps_mul(row_e, sizeof(float), &q->bytes_gate) != 0 ||
        qcps_mul(row_v, sizeof(float), &q->bytes_seed) != 0 ||
        qcps_mul(state_n, sizeof(float), &q->bytes_state) != 0 ||
        qcps_mul(message_n, sizeof(float), &q->bytes_message) != 0) { rc = -5; goto cleanup; }
    q->bytes_da = q->bytes_state; q->bytes_du = q->bytes_state; q->bytes_dmessage = q->bytes_message;
    q->bytes_dseed = q->bytes_seed; q->bytes_dtau_row = q->bytes_seed;
    q->bytes_dalpha_row = q->bytes_seed; q->bytes_dgate = q->bytes_gate;
    q->bytes_edge_act = q->bytes_gate;
    /* Keep the driver build log for this authored kernel set: the build result
       is otherwise only the opaque QCPS_INIT=-6 code on device failures. */
    if (ama10_ocl_build_program(ctx, qcps_opencl_source, NULL, &q->program) != 0) { rc = -6; goto cleanup; }
#define QCPS_KERNEL(field, name) do { if (qcps_make_kernel(q, name, &q->field) != 0) { rc = -7; goto cleanup; } } while (0)
    QCPS_KERNEL(k_gate, "qcps_gate");
    QCPS_KERNEL(k_seed, "qcps_seed");
    QCPS_KERNEL(k_roll, "qcps_roll");
    QCPS_KERNEL(k_read, "qcps_read");
    QCPS_KERNEL(k_bwd_read, "qcps_bwd_read");
    QCPS_KERNEL(k_bwd_node_pre, "qcps_bwd_node_pre");
    QCPS_KERNEL(k_bwd_edge, "qcps_bwd_edge");
    QCPS_KERNEL(k_bwd_node_post, "qcps_bwd_node_post");
    QCPS_KERNEL(k_bwd_initial, "qcps_bwd_initial");
    QCPS_KERNEL(k_bwd_seed_params, "qcps_bwd_seed_params");
    QCPS_KERNEL(k_bwd_query_seed_params, "qcps_bwd_query_seed_params");
    QCPS_KERNEL(k_bwd_context, "qcps_bwd_context");
    QCPS_KERNEL(k_bwd_read_params, "qcps_bwd_read_params");
    QCPS_KERNEL(k_bwd_edge_params, "qcps_bwd_edge_params");
    QCPS_KERNEL(k_bwd_edge_query_params, "qcps_bwd_edge_query_params");
    QCPS_KERNEL(k_bwd_edge_inputs, "qcps_bwd_edge_inputs");
    QCPS_KERNEL(k_bwd_query, "qcps_bwd_query");
    QCPS_KERNEL(k_bwd_node_params, "qcps_bwd_node_params");
#undef QCPS_KERNEL
#define QCPS_ALLOC(field, bytes, count) do { \
    if (qcps_mul((count), sizeof(float), &q->bytes) != 0) { rc = -8; goto cleanup; } \
    q->field = ama10_ocl_alloc(ctx, q->bytes); if (!q->field) { rc = -8; goto cleanup; } \
} while (0)
    QCPS_ALLOC(d_gate, bytes_gate, row_e);
    QCPS_ALLOC(d_seed, bytes_seed, row_v);
    QCPS_ALLOC(d_u, bytes_state, state_n);
    QCPS_ALLOC(d_a, bytes_state, state_n);
    QCPS_ALLOC(d_message, bytes_message, message_n);
    QCPS_ALLOC(d_da, bytes_da, state_n);
    QCPS_ALLOC(d_du, bytes_du, state_n);
    QCPS_ALLOC(d_dmessage, bytes_dmessage, message_n);
    QCPS_ALLOC(d_dseed, bytes_dseed, row_v);
    QCPS_ALLOC(d_dtau_row, bytes_dtau_row, row_v);
    QCPS_ALLOC(d_dalpha_row, bytes_dalpha_row, row_v);
    QCPS_ALLOC(d_dgate, bytes_dgate, row_e);
    QCPS_ALLOC(d_edge_act, bytes_edge_act, row_e);
#undef QCPS_ALLOC
#define QCPS_GRAPH_ALLOC(field, count) do { q->field = ama10_ocl_alloc(ctx, (size_t)(count) * sizeof(int32_t)); if (!q->field) { rc = -9; goto cleanup; } } while (0)
    QCPS_GRAPH_ALLOC(d_src, QCPS_E);
    QCPS_GRAPH_ALLOC(d_dst, QCPS_E);
    QCPS_GRAPH_ALLOC(d_in_offsets, QCPS_V + 1);
    QCPS_GRAPH_ALLOC(d_in_edges, QCPS_E);
    QCPS_GRAPH_ALLOC(d_out_offsets, QCPS_V + 1);
    QCPS_GRAPH_ALLOC(d_out_edges, QCPS_E);
#undef QCPS_GRAPH_ALLOC
    if (ama10_ocl_h2d(ctx, q->d_src, 0, graph.source, (size_t)QCPS_E * sizeof(int32_t)) != 0 ||
        ama10_ocl_h2d(ctx, q->d_dst, 0, graph.target, (size_t)QCPS_E * sizeof(int32_t)) != 0 ||
        ama10_ocl_h2d(ctx, q->d_in_offsets, 0, graph.incoming_offsets, ((size_t)QCPS_V + 1) * sizeof(int32_t)) != 0 ||
        ama10_ocl_h2d(ctx, q->d_in_edges, 0, graph.incoming_edges, (size_t)QCPS_E * sizeof(int32_t)) != 0 ||
        ama10_ocl_h2d(ctx, q->d_out_offsets, 0, out_offsets, ((size_t)QCPS_V + 1) * sizeof(int32_t)) != 0 ||
        ama10_ocl_h2d(ctx, q->d_out_edges, 0, out_edges, (size_t)QCPS_E * sizeof(int32_t)) != 0) { rc = -10; goto cleanup; }
    rc = 0; *out = q; q = NULL;
cleanup:
    free(out_offsets); free(out_edges); free(cursor);
    ama10_synaptic_graph_destroy(&graph);
    if (q) ama10_jepa_qcps_destroy(&q);
    return rc;
}

void ama10_jepa_qcps_destroy(ama10_jepa_qcps_t **qptr) {
    if (!qptr || !*qptr) return;
    ama10_jepa_qcps_t *q = *qptr;
    ama10_ocl_ctx_t *ctx = q->ctx;
    qcps_release_kernel(&q->k_gate); qcps_release_kernel(&q->k_seed);
    qcps_release_kernel(&q->k_roll); qcps_release_kernel(&q->k_read);
    qcps_release_kernel(&q->k_bwd_read); qcps_release_kernel(&q->k_bwd_node_pre);
    qcps_release_kernel(&q->k_bwd_edge); qcps_release_kernel(&q->k_bwd_node_post);
    qcps_release_kernel(&q->k_bwd_initial); qcps_release_kernel(&q->k_bwd_seed_params);
    qcps_release_kernel(&q->k_bwd_query_seed_params);
    qcps_release_kernel(&q->k_bwd_read_params); qcps_release_kernel(&q->k_bwd_edge_params);
    qcps_release_kernel(&q->k_bwd_edge_query_params);
    qcps_release_kernel(&q->k_bwd_edge_inputs); qcps_release_kernel(&q->k_bwd_query);
    qcps_release_kernel(&q->k_bwd_context); qcps_release_kernel(&q->k_bwd_node_params);
    if (q->program) ama10_ocl_release_program(q->program);
    qcps_release_buffer(q, &q->d_src, (size_t)QCPS_E * sizeof(int32_t));
    qcps_release_buffer(q, &q->d_dst, (size_t)QCPS_E * sizeof(int32_t));
    qcps_release_buffer(q, &q->d_in_offsets, ((size_t)QCPS_V + 1) * sizeof(int32_t));
    qcps_release_buffer(q, &q->d_in_edges, (size_t)QCPS_E * sizeof(int32_t));
    qcps_release_buffer(q, &q->d_out_offsets, ((size_t)QCPS_V + 1) * sizeof(int32_t));
    qcps_release_buffer(q, &q->d_out_edges, (size_t)QCPS_E * sizeof(int32_t));
    qcps_release_buffer(q, &q->d_gate, q->bytes_gate);
    qcps_release_buffer(q, &q->d_seed, q->bytes_seed);
    qcps_release_buffer(q, &q->d_u, q->bytes_state);
    qcps_release_buffer(q, &q->d_a, q->bytes_state);
    qcps_release_buffer(q, &q->d_message, q->bytes_message);
    qcps_release_buffer(q, &q->d_da, q->bytes_da);
    qcps_release_buffer(q, &q->d_du, q->bytes_du);
    qcps_release_buffer(q, &q->d_dmessage, q->bytes_dmessage);
    qcps_release_buffer(q, &q->d_dseed, q->bytes_dseed);
    qcps_release_buffer(q, &q->d_dtau_row, q->bytes_dtau_row);
    qcps_release_buffer(q, &q->d_dalpha_row, q->bytes_dalpha_row);
    qcps_release_buffer(q, &q->d_dgate, q->bytes_dgate);
    qcps_release_buffer(q, &q->d_edge_act, q->bytes_edge_act);
    if (ctx) (void)ama10_ocl_finish(ctx);
    memset(q, 0, sizeof(*q)); free(q); *qptr = NULL;
}

static int qcps_check_buffer(ama10_ocl_ctx_t *ctx, ama10_cl_mem_t b, size_t bytes) {
    size_t actual = 0; int status = 0;
    if (!b || ama10_ocl_mem_size(ctx, b, &actual, &status) != 0 || status != 0) return -1;
    return actual >= bytes ? 0 : -2;
}

#define QCPS_SET(k, i, x) do { if (qcps_set((k), (i), sizeof(x), &(x)) != 0) return -20; } while (0)

int ama10_jepa_qcps_forward(ama10_jepa_qcps_t *q, size_t rows, int horizon,
                            const ama10_jepa_qcps_params_t *p,
                            const ama10_jepa_qcps_device_inputs_t *in,
                            ama10_cl_mem_t prediction) {
    if (q) q->has_forward = 0;
    if (!q || !p || !in || !prediction || rows == 0 || rows > q->max_rows ||
        rows > (size_t)INT_MAX || horizon < 1 || horizon > q->max_horizon) return -1;
    size_t re = rows * (size_t)QCPS_E, rv = rows * (size_t)QCPS_V;
    size_t state = rv * ((size_t)horizon + 1), msg = rv * (size_t)horizon;
    size_t matrix = (size_t)QCPS_V * QCPS_D, edgeq = (size_t)QCPS_E * QCPS_Q;
    if (qcps_check_buffer(q->ctx, p->w_seed, matrix * sizeof(float)) ||
        qcps_check_buffer(q->ctx, p->w_query_seed, (size_t)QCPS_V * QCPS_Q * sizeof(float)) ||
        qcps_check_buffer(q->ctx, p->w_read, matrix * sizeof(float)) ||
        qcps_check_buffer(q->ctx, p->edge_r, QCPS_E * sizeof(float)) ||
        qcps_check_buffer(q->ctx, p->edge_b, QCPS_E * sizeof(float)) ||
        qcps_check_buffer(q->ctx, p->edge_af, QCPS_E * sizeof(float)) ||
        qcps_check_buffer(q->ctx, p->edge_as, QCPS_E * sizeof(float)) ||
        qcps_check_buffer(q->ctx, p->edge_u, edgeq * sizeof(float)) ||
        qcps_check_buffer(q->ctx, p->edge_v, edgeq * sizeof(float)) ||
        qcps_check_buffer(q->ctx, p->edge_w, edgeq * sizeof(float)) ||
        qcps_check_buffer(q->ctx, p->node_alpha, QCPS_V * sizeof(float)) ||
        qcps_check_buffer(q->ctx, p->node_bias, QCPS_V * sizeof(float)) ||
        qcps_check_buffer(q->ctx, p->node_tau, QCPS_V * sizeof(float)) ||
        qcps_check_buffer(q->ctx, in->context, rows * QCPS_D * sizeof(float)) ||
        qcps_check_buffer(q->ctx, in->fast_state, re * sizeof(float)) ||
        qcps_check_buffer(q->ctx, in->slow_state, re * sizeof(float)) ||
        qcps_check_buffer(q->ctx, in->previous_activity, rv * sizeof(float)) ||
        qcps_check_buffer(q->ctx, in->query, rows * QCPS_Q * sizeof(float)) ||
        qcps_check_buffer(q->ctx, prediction, rows * QCPS_D * sizeof(float))) return -2;
    int n = (int)rows, ksteps = horizon, step;
    ama10_cl_kernel_t k = q->k_gate;
    QCPS_SET(k,0,in->fast_state); QCPS_SET(k,1,in->slow_state); QCPS_SET(k,2,in->query);
    QCPS_SET(k,3,p->edge_b); QCPS_SET(k,4,p->edge_af); QCPS_SET(k,5,p->edge_as);
    QCPS_SET(k,6,p->edge_u); QCPS_SET(k,7,p->edge_v); QCPS_SET(k,8,p->edge_w);
    QCPS_SET(k,9,q->d_gate); QCPS_SET(k,10,n);
    if (ama10_ocl_launch_1d(q->ctx,k,re,64)!=0) return -3;
    k=q->k_seed;
    QCPS_SET(k,0,in->context); QCPS_SET(k,1,in->previous_activity); QCPS_SET(k,2,in->query);
    QCPS_SET(k,3,p->w_seed); QCPS_SET(k,4,p->w_query_seed); QCPS_SET(k,5,p->node_alpha);
    QCPS_SET(k,6,p->node_bias); QCPS_SET(k,7,q->d_seed); QCPS_SET(k,8,q->d_u);
    QCPS_SET(k,9,q->d_a); QCPS_SET(k,10,n);
    if (ama10_ocl_launch_1d(q->ctx,k,rv,64)!=0) return -4;
    for (step=0;step<horizon;step++) {
        k=q->k_roll;
        QCPS_SET(k,0,q->d_src); QCPS_SET(k,1,q->d_in_offsets); QCPS_SET(k,2,q->d_in_edges);
        QCPS_SET(k,3,q->d_gate); QCPS_SET(k,4,p->edge_r); QCPS_SET(k,5,q->d_seed); QCPS_SET(k,6,p->node_bias); QCPS_SET(k,7,p->node_tau);
        QCPS_SET(k,8,q->d_u); QCPS_SET(k,9,q->d_a); QCPS_SET(k,10,q->d_u); QCPS_SET(k,11,q->d_a); QCPS_SET(k,12,q->d_message);
        QCPS_SET(k,13,n); QCPS_SET(k,14,ksteps); QCPS_SET(k,15,step);
        if (ama10_ocl_launch_1d(q->ctx,k,rv,64)!=0) return -5;
    }
    k=q->k_read; QCPS_SET(k,0,q->d_a); QCPS_SET(k,1,p->w_read); QCPS_SET(k,2,prediction);
    QCPS_SET(k,3,n); QCPS_SET(k,4,ksteps);
    if (ama10_ocl_launch_1d(q->ctx,k,rows*QCPS_D,64)!=0) return -6;
    q->last_params=*p; q->last_inputs=*in; q->last_prediction=prediction;
    q->last_rows=rows; q->last_horizon=horizon; q->has_forward=1;
    (void)state; (void)msg;
    return 0;
}

int ama10_jepa_qcps_backward(ama10_jepa_qcps_t *q, ama10_cl_mem_t d_prediction,
                             const ama10_jepa_qcps_grads_t *g) {
    if (!q || !q->has_forward || !d_prediction || !g) return -1;
    size_t nrow=q->last_rows, n=(size_t)(int)q->last_rows, ksteps=(size_t)q->last_horizon;
    size_t rv=n*QCPS_V,re=n*QCPS_E,state=rv*(ksteps+1),msg=rv*ksteps;
#define QCPS_NEED(x,bytes) do { if (qcps_check_buffer(q->ctx,(x),(bytes))!=0) return -2; } while (0)
    QCPS_NEED(d_prediction,n*QCPS_D*sizeof(float));
    QCPS_NEED(g->w_seed,(size_t)QCPS_V*QCPS_D*sizeof(float));
    QCPS_NEED(g->w_query_seed,(size_t)QCPS_V*QCPS_Q*sizeof(float));
    QCPS_NEED(g->w_read,(size_t)QCPS_D*QCPS_V*sizeof(float));
    QCPS_NEED(g->edge_r,(size_t)QCPS_E*sizeof(float)); QCPS_NEED(g->edge_b,(size_t)QCPS_E*sizeof(float));
    QCPS_NEED(g->edge_af,(size_t)QCPS_E*sizeof(float)); QCPS_NEED(g->edge_as,(size_t)QCPS_E*sizeof(float));
    QCPS_NEED(g->edge_u,(size_t)QCPS_E*QCPS_Q*sizeof(float)); QCPS_NEED(g->edge_v,(size_t)QCPS_E*QCPS_Q*sizeof(float));
    QCPS_NEED(g->edge_w,(size_t)QCPS_E*QCPS_Q*sizeof(float)); QCPS_NEED(g->node_alpha,(size_t)QCPS_V*sizeof(float));
    QCPS_NEED(g->node_bias,(size_t)QCPS_V*sizeof(float)); QCPS_NEED(g->node_tau,(size_t)QCPS_V*sizeof(float));
    QCPS_NEED(g->context,n*QCPS_D*sizeof(float)); QCPS_NEED(g->fast_state,re*sizeof(float));
    QCPS_NEED(g->slow_state,re*sizeof(float)); QCPS_NEED(g->previous_activity,rv*sizeof(float)); QCPS_NEED(g->query,n*QCPS_Q*sizeof(float));
#undef QCPS_NEED
    if (ama10_ocl_zero(q->ctx,q->d_da,0,state*sizeof(float))!=0 ||
        ama10_ocl_zero(q->ctx,q->d_du,0,state*sizeof(float))!=0 ||
        ama10_ocl_zero(q->ctx,q->d_dseed,0,rv*sizeof(float))!=0 ||
        ama10_ocl_zero(q->ctx,q->d_dtau_row,0,rv*sizeof(float))!=0 ||
        ama10_ocl_zero(q->ctx,q->d_dalpha_row,0,rv*sizeof(float))!=0 ||
        ama10_ocl_zero(q->ctx,q->d_dgate,0,re*sizeof(float))!=0) return -3;
    int ni=(int)nrow, K=(int)ksteps, step;
    ama10_cl_kernel_t k=q->k_bwd_read;
    QCPS_SET(k,0,d_prediction); QCPS_SET(k,1,q->last_params.w_read); QCPS_SET(k,2,q->d_da); QCPS_SET(k,3,ni); QCPS_SET(k,4,K);
    if(ama10_ocl_launch_1d(q->ctx,k,rv,64)!=0)return -4;
    for(step=K-1;step>=0;--step){
        k=q->k_bwd_node_pre; QCPS_SET(k,0,q->d_da); QCPS_SET(k,1,q->d_du); QCPS_SET(k,2,q->d_du);
        QCPS_SET(k,3,q->d_u); QCPS_SET(k,4,q->d_a); QCPS_SET(k,5,q->d_message); QCPS_SET(k,6,q->d_seed);
        QCPS_SET(k,7,q->last_params.node_bias); QCPS_SET(k,8,q->last_params.node_tau);
        QCPS_SET(k,9,q->d_dmessage); QCPS_SET(k,10,q->d_dseed); QCPS_SET(k,11,q->d_dtau_row);
        QCPS_SET(k,12,ni); QCPS_SET(k,13,K); QCPS_SET(k,14,step);
        if(ama10_ocl_launch_1d(q->ctx,k,rv,64)!=0)return -5;
        k=q->k_bwd_edge; QCPS_SET(k,0,q->d_src); QCPS_SET(k,1,q->d_dst); QCPS_SET(k,2,q->d_in_offsets);
        QCPS_SET(k,3,q->d_dmessage); QCPS_SET(k,4,q->d_a); QCPS_SET(k,5,q->d_gate); QCPS_SET(k,6,q->last_params.edge_r);
        QCPS_SET(k,7,q->d_dgate); QCPS_SET(k,8,q->d_edge_act); QCPS_SET(k,9,ni); QCPS_SET(k,10,K); QCPS_SET(k,11,step);
        if(ama10_ocl_launch_1d(q->ctx,k,re,64)!=0)return -6;
        k=q->k_bwd_node_post; QCPS_SET(k,0,q->d_out_offsets); QCPS_SET(k,1,q->d_out_edges);
        QCPS_SET(k,2,q->d_edge_act); QCPS_SET(k,3,q->d_da); QCPS_SET(k,4,ni); QCPS_SET(k,5,step);
        if(ama10_ocl_launch_1d(q->ctx,k,rv,64)!=0)return -7;
    }
    k=q->k_bwd_initial; QCPS_SET(k,0,q->d_da); QCPS_SET(k,1,q->d_du); QCPS_SET(k,2,q->d_a);
    QCPS_SET(k,3,q->last_inputs.previous_activity); QCPS_SET(k,4,q->last_params.node_alpha);
    QCPS_SET(k,5,q->d_dseed); QCPS_SET(k,6,q->d_dalpha_row); QCPS_SET(k,7,g->previous_activity); QCPS_SET(k,8,ni);
    if(ama10_ocl_launch_1d(q->ctx,k,rv,64)!=0)return -8;
    k=q->k_bwd_seed_params; QCPS_SET(k,0,q->last_inputs.context); QCPS_SET(k,1,q->d_dseed); QCPS_SET(k,2,g->w_seed);
    QCPS_SET(k,3,ni);
    if(ama10_ocl_launch_1d(q->ctx,k,(size_t)QCPS_V*QCPS_D,64)!=0)return -9;
    k=q->k_bwd_query_seed_params; QCPS_SET(k,0,q->last_inputs.query);
    QCPS_SET(k,1,q->d_dseed); QCPS_SET(k,2,g->w_query_seed); QCPS_SET(k,3,ni);
    if(ama10_ocl_launch_1d(q->ctx,k,(size_t)QCPS_V*QCPS_Q,64)!=0)return -17;
    k=q->k_bwd_context; QCPS_SET(k,0,q->last_params.w_seed); QCPS_SET(k,1,q->d_dseed); QCPS_SET(k,2,g->context); QCPS_SET(k,3,ni);
    if(ama10_ocl_launch_1d(q->ctx,k,n*QCPS_D,64)!=0)return -10;
    k=q->k_bwd_read_params; QCPS_SET(k,0,d_prediction); QCPS_SET(k,1,q->d_a); QCPS_SET(k,2,g->w_read); QCPS_SET(k,3,ni); QCPS_SET(k,4,K);
    if(ama10_ocl_launch_1d(q->ctx,k,(size_t)QCPS_D*QCPS_V,64)!=0)return -11;
    k=q->k_bwd_edge_params; QCPS_SET(k,0,q->d_src); QCPS_SET(k,1,q->d_dst); QCPS_SET(k,2,q->d_in_offsets);
    QCPS_SET(k,3,q->last_inputs.fast_state); QCPS_SET(k,4,q->last_inputs.slow_state);
    QCPS_SET(k,5,q->d_gate); QCPS_SET(k,6,q->d_dgate); QCPS_SET(k,7,q->d_dmessage); QCPS_SET(k,8,q->d_a);
    QCPS_SET(k,9,q->last_params.edge_r); QCPS_SET(k,10,g->edge_r); QCPS_SET(k,11,g->edge_b);
    QCPS_SET(k,12,g->edge_af); QCPS_SET(k,13,g->edge_as); QCPS_SET(k,14,ni); QCPS_SET(k,15,K);
    if(ama10_ocl_launch_1d(q->ctx,k,QCPS_E,64)!=0)return -12;
    k=q->k_bwd_edge_query_params; QCPS_SET(k,0,q->last_inputs.query);
    QCPS_SET(k,1,q->last_inputs.fast_state); QCPS_SET(k,2,q->last_inputs.slow_state);
    QCPS_SET(k,3,q->d_dgate); QCPS_SET(k,4,g->edge_u); QCPS_SET(k,5,g->edge_v);
    QCPS_SET(k,6,g->edge_w); QCPS_SET(k,7,ni);
    if(ama10_ocl_launch_1d(q->ctx,k,(size_t)QCPS_E*QCPS_Q,64)!=0)return -16;
    k=q->k_bwd_edge_inputs; QCPS_SET(k,0,q->last_inputs.query); QCPS_SET(k,1,q->last_inputs.fast_state);
    QCPS_SET(k,2,q->last_inputs.slow_state); QCPS_SET(k,3,q->d_gate); QCPS_SET(k,4,q->d_dgate);
    QCPS_SET(k,5,q->last_params.edge_af); QCPS_SET(k,6,q->last_params.edge_as); QCPS_SET(k,7,q->last_params.edge_u);
    QCPS_SET(k,8,q->last_params.edge_v); QCPS_SET(k,9,q->last_params.edge_w); QCPS_SET(k,10,g->fast_state);
    QCPS_SET(k,11,g->slow_state); QCPS_SET(k,12,g->query); QCPS_SET(k,13,ni);
    if(ama10_ocl_launch_1d(q->ctx,k,re,64)!=0)return -13;
    k=q->k_bwd_query; QCPS_SET(k,0,q->last_inputs.query); QCPS_SET(k,1,q->last_inputs.fast_state);
    QCPS_SET(k,2,q->last_inputs.slow_state); QCPS_SET(k,3,q->d_dseed);
    QCPS_SET(k,4,q->last_params.w_query_seed); QCPS_SET(k,5,q->d_gate); QCPS_SET(k,6,q->d_dgate);
    QCPS_SET(k,7,q->last_params.edge_u); QCPS_SET(k,8,q->last_params.edge_v); QCPS_SET(k,9,q->last_params.edge_w);
    QCPS_SET(k,10,g->query); QCPS_SET(k,11,ni);
    if(ama10_ocl_launch_1d(q->ctx,k,n*QCPS_Q,64)!=0)return -14;
    k=q->k_bwd_node_params; QCPS_SET(k,0,q->last_inputs.previous_activity); QCPS_SET(k,1,q->d_dseed);
    QCPS_SET(k,2,q->d_dtau_row); QCPS_SET(k,3,q->d_dalpha_row); QCPS_SET(k,4,g->node_alpha);
    QCPS_SET(k,5,g->node_bias); QCPS_SET(k,6,g->node_tau); QCPS_SET(k,7,ni);
    if(ama10_ocl_launch_1d(q->ctx,k,QCPS_V,64)!=0)return -15;
    q->has_forward=0;
    (void)msg;
    return 0;
}

#undef QCPS_SET

static int qcps_cpu_args_valid(size_t rows, int horizon,
                               const ama10_jepa_qcps_cpu_params_t *p,
                               const ama10_jepa_qcps_cpu_inputs_t *in) {
    return rows > 0 && rows <= (size_t)INT_MAX && horizon > 0 && horizon <= 64 && p && in &&
        p->w_seed && p->w_query_seed && p->w_read && p->edge_r && p->edge_b && p->edge_af && p->edge_as &&
        p->edge_u && p->edge_v && p->edge_w && p->node_alpha && p->node_bias && p->node_tau &&
        in->context && in->fast_state && in->slow_state && in->previous_activity && in->query;
}

int ama10_jepa_qcps_cpu_forward(size_t rows, int horizon,
                                const ama10_jepa_qcps_cpu_params_t *p,
                                const ama10_jepa_qcps_cpu_inputs_t *in,
                                float *prediction, float *u, float *a,
                                float *message, float *gate) {
    ama10_synaptic_graph_t graph;
    size_t rv, re, state_n, message_n;
    if (!qcps_cpu_args_valid(rows,horizon,p,in) || !prediction || !u || !a || !message || !gate) return -1;
    if (qcps_mul(rows,QCPS_V,&rv)!=0 || qcps_mul(rows,QCPS_E,&re)!=0 ||
        qcps_mul(rv,(size_t)horizon+1,&state_n)!=0 || qcps_mul(rv,(size_t)horizon,&message_n)!=0) return -2;
    memset(&graph,0,sizeof(graph));
    if (ama10_synaptic_graph_build(&graph)!=0) return -3;
    for (size_t n=0;n<rows;n++) {
        const float *qv=in->query+n*QCPS_Q;
        for (int e=0;e<QCPS_E;e++) {
            float f=tanhf(in->fast_state[n*QCPS_E+(size_t)e]);
            float s=tanhf(in->slow_state[n*QCPS_E+(size_t)e]);
            float z=p->edge_b[e]+p->edge_af[e]*f+p->edge_as[e]*s;
            for(int j=0;j<QCPS_Q;j++) {
                size_t x=(size_t)e*QCPS_Q+(size_t)j;
                z+=qv[j]*(p->edge_u[x]+p->edge_v[x]*f+p->edge_w[x]*s);
            }
            gate[n*QCPS_E+(size_t)e]=qcps_sigmoid(z);
        }
        for(int i=0;i<QCPS_V;i++) {
            float seed=0.0f;
            for(int j=0;j<QCPS_D;j++) seed+=p->w_seed[(size_t)i*QCPS_D+(size_t)j]*in->context[n*QCPS_D+(size_t)j];
            for(int j=0;j<QCPS_Q;j++) seed+=p->w_query_seed[(size_t)i*QCPS_Q+(size_t)j]*qv[j];
            size_t x=n*QCPS_V+(size_t)i;
            float z0=seed+p->node_alpha[i]*in->previous_activity[x]+p->node_bias[i];
            u[n*QCPS_V+(size_t)i]=z0;
            a[n*QCPS_V+(size_t)i]=tanhf(z0);
        }
        for(int k=0;k<horizon;k++) {
            for(int i=0;i<QCPS_V;i++) {
                float m=0.0f;
                int deg=graph.incoming_offsets[i+1]-graph.incoming_offsets[i];
                if(deg>0) {
                    float scale=1.0f/sqrtf((float)deg);
                    for(int t=graph.incoming_offsets[i];t<graph.incoming_offsets[i+1];t++) {
                        int e=graph.incoming_edges[t],s=graph.source[e];
                        float av=a[((size_t)k*rows+n)*QCPS_V+(size_t)s];
                        m+=p->edge_r[e]*gate[n*QCPS_E+(size_t)e]*scale*av;
                    }
                }
                size_t ix=((size_t)k*rows+n)*QCPS_V+(size_t)i;
                size_t ip=((size_t)k*rows+n)*QCPS_V+(size_t)i;
                size_t inx=((size_t)(k+1)*rows+n)*QCPS_V+(size_t)i;
                float rho=qcps_sigmoid(p->node_tau[i]);
                float seed=0.0f;
                for(int j=0;j<QCPS_D;j++) seed+=p->w_seed[(size_t)i*QCPS_D+(size_t)j]*in->context[n*QCPS_D+(size_t)j];
                for(int j=0;j<QCPS_Q;j++) seed+=p->w_query_seed[(size_t)i*QCPS_Q+(size_t)j]*qv[j];
                float z=rho*u[ip]+(1.0f-rho)*(m+seed+p->node_bias[i]);
                message[ix]=m; u[inx]=z; a[inx]=tanhf(z);
            }
        }
        for(int d=0;d<QCPS_D;d++) {
            float z=0.0f;
            for(int i=0;i<QCPS_V;i++)
                z+=p->w_read[(size_t)d*QCPS_V+(size_t)i]*
                   a[((size_t)horizon*rows+n)*QCPS_V+(size_t)i];
            prediction[n*QCPS_D+(size_t)d]=z;
        }
    }
    ama10_synaptic_graph_destroy(&graph);
    (void)re;(void)state_n;(void)message_n;
    return 0;
}

int ama10_jepa_qcps_cpu_backward(size_t rows, int horizon,
                                 const ama10_jepa_qcps_cpu_params_t *p,
                                 const ama10_jepa_qcps_cpu_inputs_t *in,
                                 const float *d_prediction,
                                 const float *u, const float *a,
                                 const float *message, const float *gate,
                                 ama10_jepa_qcps_cpu_grads_t *g) {
    ama10_synaptic_graph_t graph;
    int32_t *out_offsets=NULL,*out_edges=NULL,*cursor=NULL;
    float *da=NULL,*du=NULL,*dm=NULL,*dseed=NULL,*dtau=NULL,*dinit=NULL,*dgate=NULL,*edgeact=NULL;
    size_t rv,re,state_n,message_n;
    int rc=-1;
    if(!qcps_cpu_args_valid(rows,horizon,p,in)||!d_prediction||!u||!a||!message||!gate||!g) return -1;
#define REQ(x) if(!(g->x)) return -1
    REQ(w_seed);REQ(w_query_seed);REQ(w_read);REQ(edge_r);REQ(edge_b);REQ(edge_af);REQ(edge_as);REQ(edge_u);REQ(edge_v);REQ(edge_w);
    REQ(node_alpha);REQ(node_bias);REQ(node_tau);REQ(context);REQ(fast_state);REQ(slow_state);REQ(previous_activity);REQ(query);
#undef REQ
    if(qcps_mul(rows,QCPS_V,&rv)!=0||qcps_mul(rows,QCPS_E,&re)!=0||
       qcps_mul(rv,(size_t)horizon+1,&state_n)!=0||qcps_mul(rv,(size_t)horizon,&message_n)!=0) return -2;
    memset(&graph,0,sizeof(graph));
    if(ama10_synaptic_graph_build(&graph)!=0) return -3;
    out_offsets=(int32_t*)calloc((size_t)QCPS_V+1,sizeof(int32_t));
    out_edges=(int32_t*)malloc((size_t)QCPS_E*sizeof(int32_t));
    cursor=(int32_t*)malloc((size_t)QCPS_V*sizeof(int32_t));
    da=(float*)calloc(state_n,sizeof(float)); du=(float*)calloc(state_n,sizeof(float)); dm=(float*)calloc(message_n,sizeof(float));
    dseed=(float*)calloc(rv,sizeof(float)); dtau=(float*)calloc(rv,sizeof(float));
    dinit=(float*)calloc(rv,sizeof(float)); dgate=(float*)calloc(re,sizeof(float)); edgeact=(float*)calloc(re,sizeof(float));
    if(!out_offsets||!out_edges||!cursor||!da||!du||!dm||!dseed||!dtau||!dinit||!dgate||!edgeact){rc=-4;goto cleanup;}
    for(int e=0;e<QCPS_E;e++)out_offsets[graph.source[e]+1]++;
    for(int i=0;i<QCPS_V;i++)out_offsets[i+1]+=out_offsets[i];
    memcpy(cursor,out_offsets,(size_t)QCPS_V*sizeof(int32_t));
    for(int e=0;e<QCPS_E;e++)out_edges[cursor[graph.source[e]]++]=e;
#define ZERO_GRAD(field,count) memset(g->field,0,(count)*sizeof(float))
    ZERO_GRAD(w_seed,(size_t)QCPS_V*QCPS_D); ZERO_GRAD(w_query_seed,(size_t)QCPS_V*QCPS_Q);
    ZERO_GRAD(w_read,(size_t)QCPS_D*QCPS_V);
    ZERO_GRAD(edge_r,QCPS_E);ZERO_GRAD(edge_b,QCPS_E);ZERO_GRAD(edge_af,QCPS_E);ZERO_GRAD(edge_as,QCPS_E);
    ZERO_GRAD(edge_u,(size_t)QCPS_E*QCPS_Q);ZERO_GRAD(edge_v,(size_t)QCPS_E*QCPS_Q);ZERO_GRAD(edge_w,(size_t)QCPS_E*QCPS_Q);
    ZERO_GRAD(node_alpha,QCPS_V);ZERO_GRAD(node_bias,QCPS_V);ZERO_GRAD(node_tau,QCPS_V);
    ZERO_GRAD(context,rows*QCPS_D);ZERO_GRAD(fast_state,re);ZERO_GRAD(slow_state,re);
    ZERO_GRAD(previous_activity,rv);ZERO_GRAD(query,rows*QCPS_Q);
#undef ZERO_GRAD
    for(size_t n=0;n<rows;n++)for(int i=0;i<QCPS_V;i++) {
        float z=0.0f; for(int d=0;d<QCPS_D;d++)z+=p->w_read[(size_t)d*QCPS_V+(size_t)i]*d_prediction[n*QCPS_D+(size_t)d];
        da[((size_t)horizon*rows+n)*QCPS_V+(size_t)i]=z;
    }
    for(int k=horizon-1;k>=0;k--) {
        for(size_t n=0;n<rows;n++)for(int i=0;i<QCPS_V;i++) {
            size_t nx=((size_t)(k+1)*rows+n)*QCPS_V+(size_t)i;
            size_t ix=((size_t)k*rows+n)*QCPS_V+(size_t)i;
            size_t mi=((size_t)k*rows+n)*QCPS_V+(size_t)i;
            float rho=qcps_sigmoid(p->node_tau[i]);
            float dut=du[nx]+da[nx]*(1.0f-a[nx]*a[nx]);
            float dmi=dut*(1.0f-rho);
            dm[mi]=dmi; dseed[n*QCPS_V+(size_t)i]+=dmi;
            float seed=0.0f;for(int j=0;j<QCPS_D;j++)seed+=p->w_seed[(size_t)i*QCPS_D+(size_t)j]*in->context[n*QCPS_D+(size_t)j];
            for(int j=0;j<QCPS_Q;j++)seed+=p->w_query_seed[(size_t)i*QCPS_Q+(size_t)j]*in->query[n*QCPS_Q+(size_t)j];
            dtau[n*QCPS_V+(size_t)i]+=dut*(u[ix]-(message[mi]+seed+p->node_bias[i]))*rho*(1.0f-rho);
        }
        for(size_t n=0;n<rows;n++)for(int e=0;e<QCPS_E;e++) {
            int t=graph.target[e],s=graph.source[e],deg=graph.incoming_offsets[t+1]-graph.incoming_offsets[t];
            float sc=deg>0?1.0f/sqrtf((float)deg):0.0f;
            size_t ix=n*(size_t)QCPS_E+(size_t)e,mi=((size_t)k*rows+n)*QCPS_V+(size_t)t;
            size_t ai=((size_t)k*rows+n)*QCPS_V+(size_t)s;
            float av=a[ai],gv=gate[ix],r=p->edge_r[e],dmi=dm[mi];
            edgeact[ix]=dmi*r*gv*sc;
            dgate[ix]+=dmi*r*av*sc*gv*(1.0f-gv);
        }
        for(size_t n=0;n<rows;n++)for(int i=0;i<QCPS_V;i++) {
            size_t nx=((size_t)(k+1)*rows+n)*QCPS_V+(size_t)i;
            size_t ix=((size_t)k*rows+n)*QCPS_V+(size_t)i;
            float rho=qcps_sigmoid(p->node_tau[i]);
            float dut=du[nx]+da[nx]*(1.0f-a[nx]*a[nx]);
            float z=0.0f;
            for(int t=out_offsets[i];t<out_offsets[i+1];t++)z+=edgeact[n*(size_t)QCPS_E+(size_t)out_edges[t]];
            du[ix]=dut*rho; da[ix]=z;
        }
    }
    for(size_t n=0;n<rows;n++)for(int i=0;i<QCPS_V;i++) {
        size_t x=n*QCPS_V+(size_t)i;
        float v=du[x]+da[x]*(1.0f-a[x]*a[x]);
        dseed[x]+=v;dinit[x]=v;
        g->previous_activity[x]=v*p->node_alpha[i];
    }
    for(int i=0;i<QCPS_V;i++)for(int j=0;j<QCPS_D;j++) {
        float z=0.0f;for(size_t n=0;n<rows;n++)z+=dseed[n*QCPS_V+(size_t)i]*in->context[n*QCPS_D+(size_t)j];
        g->w_seed[(size_t)i*QCPS_D+(size_t)j]=z;
    }
    for(int i=0;i<QCPS_V;i++)for(int j=0;j<QCPS_Q;j++) {
        float z=0.0f;for(size_t n=0;n<rows;n++)z+=dseed[n*QCPS_V+(size_t)i]*in->query[n*QCPS_Q+(size_t)j];
        g->w_query_seed[(size_t)i*QCPS_Q+(size_t)j]=z;
    }
    for(size_t n=0;n<rows;n++)for(int j=0;j<QCPS_D;j++) {
        float z=0.0f;for(int i=0;i<QCPS_V;i++)z+=p->w_seed[(size_t)i*QCPS_D+(size_t)j]*dseed[n*QCPS_V+(size_t)i];
        g->context[n*QCPS_D+(size_t)j]=z;
    }
    for(int d=0;d<QCPS_D;d++)for(int i=0;i<QCPS_V;i++) {
        float z=0.0f;for(size_t n=0;n<rows;n++)z+=d_prediction[n*QCPS_D+(size_t)d]*a[((size_t)horizon*rows+n)*QCPS_V+(size_t)i];
        g->w_read[(size_t)d*QCPS_V+(size_t)i]=z;
    }
    for(int e=0;e<QCPS_E;e++) {
        int s=graph.source[e],t=graph.target[e],deg=graph.incoming_offsets[t+1]-graph.incoming_offsets[t];
        float sc=deg>0?1.0f/sqrtf((float)deg):0.0f;
        for(size_t n=0;n<rows;n++) {
            size_t ix=n*(size_t)QCPS_E+(size_t)e;
            float f=tanhf(in->fast_state[ix]),l=tanhf(in->slow_state[ix]),dl=dgate[ix];
            g->edge_b[e]+=dl;g->edge_af[e]+=dl*f;g->edge_as[e]+=dl*l;
            for(int j=0;j<QCPS_Q;j++) {
                size_t x=(size_t)e*QCPS_Q+(size_t)j;float qv=in->query[n*QCPS_Q+(size_t)j];
                g->edge_u[x]+=dl*qv;g->edge_v[x]+=dl*qv*f;g->edge_w[x]+=dl*qv*l;
            }
            float df=p->edge_af[e],ds=p->edge_as[e];
            for(int j=0;j<QCPS_Q;j++) {size_t x=(size_t)e*QCPS_Q+(size_t)j;df+=in->query[n*QCPS_Q+(size_t)j]*p->edge_v[x];ds+=in->query[n*QCPS_Q+(size_t)j]*p->edge_w[x];}
            g->fast_state[ix]=dl*df*(1.0f-f*f);g->slow_state[ix]=dl*ds*(1.0f-l*l);
            float gr=0.0f;
            for(int k=0;k<horizon;k++) {
                size_t mi=((size_t)k*rows+n)*QCPS_V+(size_t)t;
                size_t ai=((size_t)k*rows+n)*QCPS_V+(size_t)s;
                gr+=dm[mi]*gate[ix]*a[ai]*sc;
            }
            g->edge_r[e]+=gr;
        }
    }
    for(size_t n=0;n<rows;n++)for(int j=0;j<QCPS_Q;j++) {
        float z=0.0f;
        for(int i=0;i<QCPS_V;i++)z+=dseed[n*QCPS_V+(size_t)i]*p->w_query_seed[(size_t)i*QCPS_Q+(size_t)j];
        for(int e=0;e<QCPS_E;e++) {
            size_t ix=n*(size_t)QCPS_E+(size_t)e,x=(size_t)e*QCPS_Q+(size_t)j;
            float f=tanhf(in->fast_state[ix]),l=tanhf(in->slow_state[ix]);
            z+=dgate[ix]*(p->edge_u[x]+p->edge_v[x]*f+p->edge_w[x]*l);
        }
        g->query[n*QCPS_Q+(size_t)j]=z;
    }
    for(int i=0;i<QCPS_V;i++)for(size_t n=0;n<rows;n++) {
        size_t x=n*QCPS_V+(size_t)i;
        g->node_alpha[i]+=dinit[x]*in->previous_activity[x];
        g->node_bias[i]+=dseed[x];
        g->node_tau[i]+=dtau[x];
    }
    rc=0;
cleanup:
    free(out_offsets);free(out_edges);free(cursor);free(da);free(du);free(dm);free(dseed);free(dtau);free(dinit);free(dgate);free(edgeact);
    ama10_synaptic_graph_destroy(&graph);
    return rc;
}

static uint32_t qcps_test_next(uint32_t *s) {
    *s = *s * 1664525u + 1013904223u;
    return *s;
}

static float qcps_test_rand(uint32_t *s, float scale) {
    float u=(float)(qcps_test_next(s)>>8)*(1.0f/16777215.0f);
    return (2.0f*u-1.0f)*scale;
}

static double qcps_test_objective(size_t n, const float *y, const float *dy) {
    double z=0.0;
    for(size_t i=0;i<n;i++)z+=(double)y[i]*(double)dy[i];
    return z;
}

static void qcps_assign_cpu_params(ama10_jepa_qcps_cpu_params_t *p, float **a) {
    p->w_seed=a[0];p->w_query_seed=a[1];p->w_read=a[2];p->edge_r=a[3];p->edge_b=a[4];
    p->edge_af=a[5];p->edge_as=a[6];p->edge_u=a[7];p->edge_v=a[8];p->edge_w=a[9];
    p->node_alpha=a[10];p->node_bias=a[11];p->node_tau=a[12];
}

static void qcps_assign_cpu_inputs(ama10_jepa_qcps_cpu_inputs_t *p, float **a) {
    p->context=a[0];p->fast_state=a[1];p->slow_state=a[2];p->previous_activity=a[3];p->query=a[4];
}

static void qcps_assign_cpu_grads(ama10_jepa_qcps_cpu_grads_t *p, float **a) {
    p->w_seed=a[0];p->w_query_seed=a[1];p->w_read=a[2];p->edge_r=a[3];p->edge_b=a[4];
    p->edge_af=a[5];p->edge_as=a[6];p->edge_u=a[7];p->edge_v=a[8];p->edge_w=a[9];
    p->node_alpha=a[10];p->node_bias=a[11];p->node_tau=a[12];
    p->context=a[13];p->fast_state=a[14];p->slow_state=a[15];p->previous_activity=a[16];p->query=a[17];
}

static void qcps_assign_device_params(ama10_jepa_qcps_params_t *p, ama10_cl_mem_t *a) {
    p->w_seed=a[0];p->w_query_seed=a[1];p->w_read=a[2];p->edge_r=a[3];p->edge_b=a[4];
    p->edge_af=a[5];p->edge_as=a[6];p->edge_u=a[7];p->edge_v=a[8];p->edge_w=a[9];
    p->node_alpha=a[10];p->node_bias=a[11];p->node_tau=a[12];
}

static void qcps_assign_device_inputs(ama10_jepa_qcps_device_inputs_t *p, ama10_cl_mem_t *a) {
    p->context=a[0];p->fast_state=a[1];p->slow_state=a[2];p->previous_activity=a[3];p->query=a[4];
}

static void qcps_assign_device_grads(ama10_jepa_qcps_grads_t *p, ama10_cl_mem_t *a) {
    p->w_seed=a[0];p->w_query_seed=a[1];p->w_read=a[2];p->edge_r=a[3];p->edge_b=a[4];
    p->edge_af=a[5];p->edge_as=a[6];p->edge_u=a[7];p->edge_v=a[8];p->edge_w=a[9];
    p->node_alpha=a[10];p->node_bias=a[11];p->node_tau=a[12];
    p->context=a[13];p->fast_state=a[14];p->slow_state=a[15];p->previous_activity=a[16];p->query=a[17];
}

/* Maximum coordinate error normalized as |a-b|/(1+|b|). This remains finite
 * near zero while retaining a relative scale for large reference values. */
static int qcps_compare_float_arrays(const float *a, const float *b, size_t n, double *maxerr) {
    double e=0.0;
    for(size_t i=0;i<n;i++) {
        if(!isfinite(a[i])||!isfinite(b[i])) return -1;
        double d=fabs((double)a[i]-(double)b[i])/(1.0+fabs((double)b[i]));
        if(d>e)e=d;
    }
    if(maxerr)*maxerr=e;
    return 0;
}

int ama10_jepa_qcps_self_test(ama10_ocl_ctx_t *ctx, double *out_forward_norm_error,
                              double *out_gradient_norm_error, double *out_fd_norm_error,
                              double *out_replay_norm_error) {
    enum { N=2, K=3, PARAM_FAMILIES=13, INPUT_FAMILIES=5, FAMILIES=18 };
    static const size_t pcount[PARAM_FAMILIES]={
        (size_t)QCPS_V*QCPS_D,(size_t)QCPS_V*QCPS_Q,(size_t)QCPS_D*QCPS_V,
        QCPS_E,QCPS_E,QCPS_E,QCPS_E,
        (size_t)QCPS_E*QCPS_Q,(size_t)QCPS_E*QCPS_Q,(size_t)QCPS_E*QCPS_Q,
        QCPS_V,QCPS_V,QCPS_V};
    static const size_t icount[5]={(size_t)N*QCPS_D,(size_t)N*QCPS_E,(size_t)N*QCPS_E,(size_t)N*QCPS_V,(size_t)N*QCPS_Q};
    size_t gcount[FAMILIES];
    float *hp[PARAM_FAMILIES]={0},*hi[INPUT_FAMILIES]={0},*hg[FAMILIES]={0},*hgpu[FAMILIES]={0};
    float *prediction=NULL,*cpu_prediction=NULL,*dyp=NULL,*u=NULL,*a=NULL,*message=NULL,*gate=NULL;
    float *gpu_gate=NULL,*gpu_activity=NULL,*input_copy=NULL,*query_changed=NULL;
    ama10_cl_mem_t dp[PARAM_FAMILIES]={0},di[INPUT_FAMILIES]={0},dg[FAMILIES]={0},dybuf=NULL,ybuf=NULL;
    ama10_jepa_qcps_t *q=NULL;
    ama10_jepa_qcps_cpu_params_t cp;
    ama10_jepa_qcps_cpu_inputs_t ci;
    ama10_jepa_qcps_cpu_grads_t cg;
    ama10_jepa_qcps_params_t pdev;
    ama10_jepa_qcps_device_inputs_t idev;
    ama10_jepa_qcps_grads_t gdev;
    size_t rowe=(size_t)N*QCPS_E;
    size_t state_count=(size_t)(K+1)*N*QCPS_V,msg_count=(size_t)K*N*QCPS_V;
    size_t pred_count=(size_t)N*QCPS_D;
    size_t chosen[FAMILIES]={17u*QCPS_D+23u,17u*QCPS_Q+23u,13u*QCPS_V+7u,
        31,29,32,33,34u*QCPS_Q+(QCPS_Q-1u),35u*QCPS_Q+(QCPS_Q-1u),36u*QCPS_Q+(QCPS_Q-1u),
        47,48,49,QCPS_D+7u,11,12,13,QCPS_Q-1u};
    double fwd_err=0.0,grad_err=0.0,fd_err=0.0,nonint_err=0.0;
    uint32_t rng=0x51435053u;
    float edge_query_scale=0.06f*sqrtf(8.0f/(float)QCPS_Q);
    int rc=-1;
    if(out_forward_norm_error)*out_forward_norm_error=INFINITY;
    if(out_gradient_norm_error)*out_gradient_norm_error=INFINITY;
    if(out_fd_norm_error)*out_fd_norm_error=INFINITY;
    if(out_replay_norm_error)*out_replay_norm_error=INFINITY;
    if(!ctx||!ctx->initialized)return -1;
    for(int i=0;i<PARAM_FAMILIES;i++)gcount[i]=pcount[i];
    for(int i=0;i<INPUT_FAMILIES;i++)gcount[PARAM_FAMILIES+i]=icount[i];
    for(int i=0;i<PARAM_FAMILIES;i++) {
        hp[i]=(float*)calloc(pcount[i],sizeof(float));
        dp[i]=ama10_ocl_alloc(ctx,pcount[i]*sizeof(float));
        if(!hp[i]||!dp[i])goto cleanup;
    }
    for(int i=0;i<INPUT_FAMILIES;i++) {
        hi[i]=(float*)calloc(icount[i],sizeof(float));
        di[i]=ama10_ocl_alloc(ctx,icount[i]*sizeof(float));
        if(!hi[i]||!di[i])goto cleanup;
    }
    for(int i=0;i<FAMILIES;i++) {
        hg[i]=(float*)calloc(gcount[i],sizeof(float));
        hgpu[i]=(float*)calloc(gcount[i],sizeof(float));
        dg[i]=ama10_ocl_alloc(ctx,gcount[i]*sizeof(float));
        if(!hg[i]||!hgpu[i]||!dg[i])goto cleanup;
    }
    prediction=(float*)calloc(pred_count,sizeof(float));
    cpu_prediction=(float*)calloc(pred_count,sizeof(float));
    dyp=(float*)calloc(pred_count,sizeof(float));
    u=(float*)calloc(state_count,sizeof(float)); a=(float*)calloc(state_count,sizeof(float));
    message=(float*)calloc(msg_count,sizeof(float)); gate=(float*)calloc(rowe,sizeof(float));
    gpu_gate=(float*)calloc(rowe,sizeof(float));gpu_activity=(float*)calloc(state_count,sizeof(float));
    input_copy=(float*)calloc(rowe,sizeof(float));
    query_changed=(float*)calloc(pred_count,sizeof(float));
    if(!prediction||!cpu_prediction||!dyp||!u||!a||!message||!gate||!gpu_gate||!gpu_activity||!input_copy||!query_changed)goto cleanup;
    for(size_t i=0;i<pcount[0];i++)hp[0][i]=qcps_test_rand(&rng,0.0025f);
    if(ama10_jepa_qcps_query_seed_init(hp[1])!=0)goto cleanup;
    {
        float *repeat=(float*)malloc(pcount[1]*sizeof(float));
        double mean=0.0,variance=0.0;
        if(!repeat||ama10_jepa_qcps_query_seed_init(repeat)!=0||
           memcmp(hp[1],repeat,pcount[1]*sizeof(float))!=0) { free(repeat); goto cleanup; }
        for(size_t i=0;i<pcount[1];i++)mean+=(double)hp[1][i];
        mean/=(double)pcount[1];
        for(size_t i=0;i<pcount[1];i++) {
            double d=(double)hp[1][i]-mean;
            variance+=d*d;
        }
        variance/=(double)pcount[1];
        free(repeat);
        if(!isfinite(mean)||!isfinite(variance)||variance<0.8/64.0||variance>1.2/64.0)goto cleanup;
    }
    for(size_t i=0;i<pcount[2];i++)hp[2][i]=qcps_test_rand(&rng,0.0040f);
    for(size_t i=0;i<pcount[3];i++)hp[3][i]=qcps_test_rand(&rng,0.15f);
    for(int f=4;f<=6;f++)for(size_t i=0;i<pcount[f];i++)hp[f][i]=qcps_test_rand(&rng,0.08f);
    for(int f=7;f<=9;f++)for(size_t i=0;i<pcount[f];i++)hp[f][i]=qcps_test_rand(&rng,edge_query_scale);
    for(size_t i=0;i<pcount[10];i++)hp[10][i]=0.20f+qcps_test_rand(&rng,0.05f);
    for(size_t i=0;i<pcount[11];i++)hp[11][i]=qcps_test_rand(&rng,0.025f);
    for(size_t i=0;i<pcount[12];i++)hp[12][i]=qcps_test_rand(&rng,0.20f);
    for(size_t i=0;i<icount[0];i++)hi[0][i]=qcps_test_rand(&rng,0.5f);
    for(int f=1;f<=2;f++)for(size_t i=0;i<icount[f];i++)hi[f][i]=qcps_test_rand(&rng,0.5f);
    for(size_t i=0;i<icount[3];i++)hi[3][i]=qcps_test_rand(&rng,0.5f);
    for(size_t i=0;i<icount[4];i++)hi[4][i]=qcps_test_rand(&rng,1.0f);
    for(size_t i=0;i<pred_count;i++)dyp[i]=qcps_test_rand(&rng,0.7f);
    for(int i=0;i<PARAM_FAMILIES;i++)if(ama10_ocl_h2d(ctx,dp[i],0,hp[i],pcount[i]*sizeof(float))!=0)goto cleanup;
    for(int i=0;i<INPUT_FAMILIES;i++)if(ama10_ocl_h2d(ctx,di[i],0,hi[i],icount[i]*sizeof(float))!=0)goto cleanup;
    dybuf=ama10_ocl_alloc(ctx,pred_count*sizeof(float)); ybuf=ama10_ocl_alloc(ctx,pred_count*sizeof(float));
    if(!dybuf||!ybuf||ama10_ocl_h2d(ctx,dybuf,0,dyp,pred_count*sizeof(float))!=0)goto cleanup;
    qcps_assign_cpu_params(&cp,hp);qcps_assign_cpu_inputs(&ci,hi);qcps_assign_cpu_grads(&cg,hg);
    qcps_assign_device_params(&pdev,dp);qcps_assign_device_inputs(&idev,di);qcps_assign_device_grads(&gdev,dg);
    if(ama10_jepa_qcps_init(&q,ctx,N,K)!=0)goto cleanup;
    if(ama10_jepa_qcps_cpu_forward(N,K,&cp,&ci,cpu_prediction,u,a,message,gate)!=0)goto cleanup;
    if(ama10_jepa_qcps_forward(q,N,K,&pdev,&idev,ybuf)!=0||
       ama10_ocl_d2h(ctx,prediction,ybuf,0,pred_count*sizeof(float))!=0)goto cleanup;
    if(qcps_compare_float_arrays(prediction,cpu_prediction,pred_count,&fwd_err)!=0||fwd_err>2.0e-4)goto cleanup;
    if(ama10_ocl_d2h(ctx,gpu_gate,q->d_gate,0,rowe*sizeof(float))!=0||
       ama10_ocl_d2h(ctx,gpu_activity,q->d_a,0,state_count*sizeof(float))!=0)goto cleanup;
    for(size_t i=0;i<rowe;i++)if(!isfinite(gpu_gate[i])||gpu_gate[i]<=0.0f||gpu_gate[i]>=1.0f)goto cleanup;
    for(size_t i=0;i<state_count;i++)if(!isfinite(gpu_activity[i])||fabsf(gpu_activity[i])>1.000001f)goto cleanup;
    /* Structural noninterference: forward accepts no target view and leaves all
       caller-owned context/query state untouched. A deterministic replay must match. */
    if(ama10_jepa_qcps_forward(q,N,K,&pdev,&idev,ybuf)!=0||
       ama10_ocl_d2h(ctx,query_changed,ybuf,0,pred_count*sizeof(float))!=0||
       qcps_compare_float_arrays(prediction,query_changed,pred_count,&nonint_err)!=0||
       nonint_err>1.0e-7)goto cleanup;
    for(int i=0;i<5;i++) {
        size_t nb=icount[i]*sizeof(float);
        if(ama10_ocl_d2h(ctx,input_copy,di[i],0,nb)!=0||memcmp(input_copy,hi[i],nb)!=0)goto cleanup;
    }
    hi[4][QCPS_Q-1u]+=0.75f;
    if(ama10_ocl_h2d(ctx,di[4],0,hi[4],icount[4]*sizeof(float))!=0||
       ama10_jepa_qcps_forward(q,N,K,&pdev,&idev,ybuf)!=0||
       ama10_ocl_d2h(ctx,query_changed,ybuf,0,pred_count*sizeof(float))!=0)goto cleanup;
    {
        double sensitivity=0.0;
        for(size_t i=0;i<pred_count;i++){double d=fabs((double)query_changed[i]-(double)prediction[i]);if(d>sensitivity)sensitivity=d;}
        if(sensitivity<1.0e-10)goto cleanup;
    }
    hi[4][QCPS_Q-1u]-=0.75f;
    if(ama10_ocl_h2d(ctx,di[4],0,hi[4],icount[4]*sizeof(float))!=0||
       ama10_jepa_qcps_forward(q,N,K+1,&pdev,&idev,ybuf)!=-1||q->has_forward!=0||
       ama10_jepa_qcps_backward(q,dybuf,&gdev)!=-1)goto cleanup;
    if(ama10_ocl_h2d(ctx,di[4],0,hi[4],icount[4]*sizeof(float))!=0||
       ama10_jepa_qcps_forward(q,N,K,&pdev,&idev,ybuf)!=0||
       ama10_jepa_qcps_cpu_forward(N,K,&cp,&ci,cpu_prediction,u,a,message,gate)!=0||
       ama10_jepa_qcps_cpu_backward(N,K,&cp,&ci,dyp,u,a,message,gate,&cg)!=0||
       ama10_jepa_qcps_backward(q,dybuf,&gdev)!=0)goto cleanup;
    for(int f=0;f<FAMILIES;f++) {
        double e=0.0;
        if(ama10_ocl_d2h(ctx,hgpu[f],dg[f],0,gcount[f]*sizeof(float))!=0||
           qcps_compare_float_arrays(hgpu[f],hg[f],gcount[f],&e)!=0)goto cleanup;
        if(e>grad_err)grad_err=e;
    }
    if(grad_err>5.0e-3)goto cleanup;
    {
        float *family[FAMILIES];
        for(int i=0;i<PARAM_FAMILIES;i++)family[i]=hp[i];
        for(int i=0;i<INPUT_FAMILIES;i++)family[PARAM_FAMILIES+i]=hi[i];
        for(int f=0;f<FAMILIES;f++) {
            float original=family[f][chosen[f]],plus,minus;
            const float eps=1.0e-3f;
            family[f][chosen[f]]=original+eps;
            if(ama10_jepa_qcps_cpu_forward(N,K,&cp,&ci,cpu_prediction,u,a,message,gate)!=0)goto cleanup;
            plus=(float)qcps_test_objective(pred_count,cpu_prediction,dyp);
            family[f][chosen[f]]=original-eps;
            if(ama10_jepa_qcps_cpu_forward(N,K,&cp,&ci,cpu_prediction,u,a,message,gate)!=0)goto cleanup;
            minus=(float)qcps_test_objective(pred_count,cpu_prediction,dyp);
            family[f][chosen[f]]=original;
            double fd=((double)plus-(double)minus)/(2.0*(double)eps);
            double analytic=(double)hg[f][chosen[f]];
            if(f==1&&fabs(fd)+fabs(analytic)<1.0e-9)goto cleanup;
            double e=fabs(fd-analytic)/(1.0+fmax(fabs(fd),fabs(analytic)));
            if(e>fd_err)fd_err=e;
        }
    }
    if(fd_err>2.0e-2)goto cleanup;
    /* New-candidate architecture acceptance: isolate the learned query seed
       from edge-gate query paths, encode two real Q64 spatial queries, and
       verify identical context/state produces position-dependent predictions
       before any optimizer update. */
    {
        ama10_jepa_target_query_t query_desc;
        double cpu_err=0.0, cpu_state_err=0.0;
        double prediction_sensitivity=0.0, state_sensitivity=0.0;
        memset(&query_desc,0,sizeof(query_desc));
        query_desc.schema_version=AMA10_JEPA_QUERY_SCHEMA_VERSION;
        query_desc.source_modality_mask=AMA10_JEPA_QUERY_MODALITY_BIT(AMA10_JEPA_QUERY_TEXT);
        query_desc.target_modality=AMA10_JEPA_QUERY_IMAGE;
        query_desc.target_rank=2u;
        query_desc.target_extent[0]=7u; query_desc.target_extent[1]=7u;
        query_desc.target_size[0]=1u; query_desc.target_size[1]=1u;
        query_desc.source_extent[AMA10_JEPA_QUERY_TEXT][0]=32u;
        query_desc.target_origin[0]=0u; query_desc.target_origin[1]=0u;
        if(ama10_jepa_target_query_encode(&query_desc,hi[4])!=AMA10_JEPA_QUERY_OK)goto cleanup;
        query_desc.target_origin[0]=6u; query_desc.target_origin[1]=6u;
        if(ama10_jepa_target_query_encode(&query_desc,hi[4]+QCPS_Q)!=AMA10_JEPA_QUERY_OK)goto cleanup;
        memcpy(hi[0]+QCPS_D,hi[0],QCPS_D*sizeof(float));
        memcpy(hi[1]+QCPS_E,hi[1],QCPS_E*sizeof(float));
        memcpy(hi[2]+QCPS_E,hi[2],QCPS_E*sizeof(float));
        memcpy(hi[3]+QCPS_V,hi[3],QCPS_V*sizeof(float));
        for(int f=7;f<=9;f++) {
            memset(hp[f],0,pcount[f]*sizeof(float));
            if(ama10_ocl_h2d(ctx,dp[f],0,hp[f],pcount[f]*sizeof(float))!=0)goto cleanup;
        }
        if(ama10_ocl_h2d(ctx,di[0],0,hi[0],icount[0]*sizeof(float))!=0||
           ama10_ocl_h2d(ctx,di[1],0,hi[1],icount[1]*sizeof(float))!=0||
           ama10_ocl_h2d(ctx,di[2],0,hi[2],icount[2]*sizeof(float))!=0||
           ama10_ocl_h2d(ctx,di[3],0,hi[3],icount[3]*sizeof(float))!=0||
           ama10_ocl_h2d(ctx,di[4],0,hi[4],icount[4]*sizeof(float))!=0||
           ama10_jepa_qcps_forward(q,N,K,&pdev,&idev,ybuf)!=0||
           ama10_ocl_d2h(ctx,query_changed,ybuf,0,pred_count*sizeof(float))!=0||
           ama10_ocl_d2h(ctx,gpu_activity,q->d_a,0,state_count*sizeof(float))!=0||
           ama10_jepa_qcps_cpu_forward(N,K,&cp,&ci,cpu_prediction,u,a,message,gate)!=0||
           qcps_compare_float_arrays(query_changed,cpu_prediction,pred_count,&cpu_err)!=0||
           qcps_compare_float_arrays(gpu_activity,a,state_count,&cpu_state_err)!=0||
           cpu_err>2.0e-4||cpu_state_err>2.0e-4)goto cleanup;
        for(size_t d=0;d<QCPS_D;d++) {
            double delta=fabs((double)query_changed[QCPS_D+d]-(double)query_changed[d]);
            if(delta>prediction_sensitivity)prediction_sensitivity=delta;
        }
        for(size_t i=0;i<QCPS_V;i++) {
            double delta=fabs((double)gpu_activity[QCPS_V+i]-(double)gpu_activity[i]);
            if(delta>state_sensitivity)state_sensitivity=delta;
        }
        if(!isfinite(prediction_sensitivity)||!isfinite(state_sensitivity)||
           prediction_sensitivity<1.0e-8||state_sensitivity<1.0e-8)goto cleanup;
    }
    rc=0;
cleanup:
    if(q)ama10_jepa_qcps_destroy(&q);
    if(dybuf)ama10_ocl_free(ctx,&dybuf,pred_count*sizeof(float));
    if(ybuf)ama10_ocl_free(ctx,&ybuf,pred_count*sizeof(float));
    for(int i=0;i<PARAM_FAMILIES;i++){free(hp[i]);if(dp[i])ama10_ocl_free(ctx,&dp[i],pcount[i]*sizeof(float));}
    for(int i=0;i<INPUT_FAMILIES;i++){free(hi[i]);if(di[i])ama10_ocl_free(ctx,&di[i],icount[i]*sizeof(float));}
    for(int i=0;i<FAMILIES;i++){free(hg[i]);free(hgpu[i]);if(dg[i])ama10_ocl_free(ctx,&dg[i],gcount[i]*sizeof(float));}
    free(prediction);free(cpu_prediction);free(dyp);free(u);free(a);free(message);free(gate);
    free(gpu_gate);free(gpu_activity);free(input_copy);free(query_changed);
    if(out_forward_norm_error)*out_forward_norm_error=fwd_err;
    if(out_gradient_norm_error)*out_gradient_norm_error=grad_err;
    if(out_fd_norm_error)*out_fd_norm_error=fd_err;
    if(out_replay_norm_error)*out_replay_norm_error=nonint_err;
    return rc;
}
