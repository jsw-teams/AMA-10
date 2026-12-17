#include "ama10_core_dynamic_cells.h"

#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#define DC_H AMA10_CORE_DYNAMIC_ROUTER_HIDDEN
#define DC_I AMA10_CORE_DYNAMIC_ROUTER_INPUT_WIDTH
#define DC_M AMA10_CORE_DYNAMIC_MODALITY_COUNT
#define DC_D AMA10_CORE_WIDTH
#define DC_NO_CELL UINT32_MAX

static const char dynamic_cells_source[] =
"#define D 1024u\n#define I 2048u\n#define H 16u\n#define M 4u\n"
"inline float dc_sigmoid(float z){return z>=0.0f?1.0f/(1.0f+exp(-z)):exp(z)/(1.0f+exp(z));}\n"
"__kernel void dc_hidden(__global const float*x,__global const float*w,__global const float*b,__global float*h,uint n){uint t=(uint)get_global_id(0),j=(uint)get_global_id(1);if(t>=n||j>=H)return;float z=b[j];ulong off=(ulong)t*I;for(uint k=0;k<I;k++)z=fma(w[(ulong)j*I+k],x[off+k],z);h[(ulong)t*H+j]=tanh(z);}\n"
"__kernel void dc_route(__global const float*h,__global const float*v,__global const float*bias,__global const uint*role,__global const uint*mod,__global const uint*mask,__global float*p,__global uint*boundary_after,__global uint*forced_before,uint n,float threshold,uint prev_valid,uint prev_role,uint prev_mod,uint prev_mask){uint t=(uint)get_global_id(0);if(t>=n)return;uint m=mod[t];float z=bias[m];for(uint j=0;j<H;j++)z=fma(v[(ulong)m*H+j],h[(ulong)t*H+j],z);float q=dc_sigmoid(z);uint f=0u;if(t==0u){if(!prev_valid||role[t]!=prev_role||m!=prev_mod||mask[t]!=prev_mask)f=1u;}else if(role[t]!=role[t-1u]||m!=mod[t-1u]||mask[t]!=mask[t-1u])f=1u;p[t]=q;forced_before[t]=f;boundary_after[t]=(q>=threshold)?1u:0u;}\n"
"__kernel void dc_accumulate(__global const float*x,__global const float*r,__global const uint*reset,__global const uint*before,__global const uint*after,__global float*acc,__global float*out,__global const float*decay,__global const float*gp,__global const float*gn,uint n,uint capacity){uint d=(uint)get_global_id(0);if(d>=D)return;float a=acc[d],alpha=dc_sigmoid(decay[d]),p=gp[d],q=gn[d];for(uint t=0;t<n;t++){uint id=before[t];if(id!=0xffffffffu&&id<capacity){out[(ulong)id*D+d]=a;a=0.0f;}if(reset[t])a=0.0f;ulong xo=(ulong)t*D+d,ro=(ulong)t*I;a=alpha*a+(1.0f-alpha)*(x[xo]+p*r[ro+d]+q*r[ro+D+d]);id=after[t];if(id!=0xffffffffu&&id<capacity){out[(ulong)id*D+d]=a;a=0.0f;}}acc[d]=a;}\n"
"__kernel void dc_route_vjp(__global const float*x,__global const float*h,__global const float*w,__global const float*v,__global const uint*mod,__global const float*p,__global const float*dbound,__global float*dx,__global float*dg,uint n,uint total){ulong g=get_global_id(0);ulong ni=(ulong)n*I;ulong nw=(ulong)H*I;ulong nb=nw+H;ulong nv=nb+(ulong)M*H;if(g<ni){uint t=(uint)(g/I),k=(uint)(g%I),m=mod[t];float dz=dbound[t]*p[t]*(1.0f-p[t]),sum=0.0f;for(uint j=0;j<H;j++){float hj=h[(ulong)t*H+j];float da=dz*v[(ulong)m*H+j]*(1.0f-hj*hj);sum=fma(da,w[(ulong)j*I+k],sum);}dx[g]=sum;return;}ulong q=g-ni;if(q>=total)return;float sum=0.0f;if(q<nw){uint j=(uint)(q/I),k=(uint)(q%I);for(uint t=0;t<n;t++){uint m=mod[t];float dz=dbound[t]*p[t]*(1.0f-p[t]);float hj=h[(ulong)t*H+j];float da=dz*v[(ulong)m*H+j]*(1.0f-hj*hj);sum=fma(da,x[(ulong)t*I+k],sum);}}else if(q<nb){uint j=(uint)(q-nw);for(uint t=0;t<n;t++){uint m=mod[t];float dz=dbound[t]*p[t]*(1.0f-p[t]);float hj=h[(ulong)t*H+j];sum+=dz*v[(ulong)m*H+j]*(1.0f-hj*hj);}}else if(q<nv){uint z=(uint)(q-nb),m=z/H,j=z%H;for(uint t=0;t<n;t++)if(mod[t]==m)sum+=dbound[t]*p[t]*(1.0f-p[t])*h[(ulong)t*H+j];}else{uint m=(uint)(q-nv);for(uint t=0;t<n;t++)if(mod[t]==m)sum+=dbound[t]*p[t]*(1.0f-p[t]);}dg[q]=sum;}\n"
"__kernel void dc_rate(__global const float*p,__global float*db,__global float*loss,uint n,float lambda){if(get_global_id(0)!=0)return;float sum=0.0f;for(uint t=0;t<n;t++)sum+=p[t];loss[0]=lambda*sum/(float)n;float g=lambda/(float)n;for(uint t=0;t<n;t++)db[t]=g;}\n"
"__kernel void dc_ratio(__global const float*p,__global const uint*b,__global const uint*eligible,__global float*db,__global float*loss,uint n,uint valid,float span,float weight){if(get_global_id(0)!=0)return;float sf=0.0f,sg=0.0f;for(uint t=0;t<n;t++)if(eligible[t]){sf+=(float)(b[t]!=0u);sg+=p[t];}float f=sf/(float)valid,g=sg/(float)valid,e=g-1.0f/span;loss[0]=weight*e*e;float grad=2.0f*weight*e/(float)valid;for(uint t=0;t<n;t++)db[t]=eligible[t]?grad:0.0f;}\n"
"__kernel void dc_pool_scan_vjp(__global const float*x,__global const uint*bnd_after,__global const uint*forced_before,__global const uint*cell,__global const float*inv,__global const float*dc,__global const float*initial,__global const float*open_after,__global float*dx,__global float*parts,uint n,uint cells){uint d=(uint)get_global_id(0);if(d>=D)return;float a=initial[d];for(uint t=0;t<n;t++){if(forced_before[t])a=0.0f;a+=x[(ulong)t*D+d];uint ci=cell[t];float q;if(ci!=0xffffffffu&&ci<cells){dx[(ulong)t*D+d]=dc[(ulong)ci*D+d]*inv[t];q=dc[(ulong)ci*D+d]*inv[t]*a;}else{dx[(ulong)t*D+d]=open_after[d];q=open_after[d]*a;}parts[(ulong)t*D+d]=q;if(bnd_after[t])a=0.0f;}}\n"
"__kernel void dc_pool_reduce_vjp(__global const float*parts,__global float*db,uint n){uint t=(uint)get_global_id(0);if(t>=n)return;float s=0.0f;for(uint d=0;d<D;d++)s+=parts[(ulong)t*D+d];db[t]=s;}\n"
"__kernel void dc_scan_tape(__global const float*x,__global const float*r,__global const uint*b,__global const uint*f,__global const float*initial,__global const float*decay,__global const float*gp,__global const float*gn,__global float*tape,uint n,uint has_initial){uint d=(uint)get_global_id(0);if(d>=D)return;float a=dc_sigmoid(decay[d]),p=gp[d],q=gn[d],s=has_initial?initial[d]:0.0f;for(uint t=0;t<n;t++){if(f[t])s=0.0f;ulong xo=(ulong)t*D+d,ro=(ulong)t*I;s=a*s+(1.0f-a)*(x[xo]+p*r[ro+d]+q*r[ro+D+d]);tape[xo]=s;if(b[t])s=0.0f;}}\n"
"__kernel void dc_scan_vjp(__global const float*x,__global const float*r,__global const uint*b,__global const uint*f,__global const uint*ci,__global const uint*close,__global const float*tape,__global const float*dc,__global const float*initial,__global const float*open_after,__global const float*decay,__global const float*gp,__global const float*gn,__global float*dx,__global float*dr,__global float*parts,__global float*scan_g,uint n,uint cells,uint has_initial,uint tail_open){uint d=(uint)get_global_id(0);if(d>=D)return;float a=dc_sigmoid(decay[d]),p=gp[d],q=gn[d],g=tail_open?open_after[d]:0.0f,gd=0.0f,gp0=0.0f,gn0=0.0f;for(int ti=(int)n-1;ti>=0;--ti){uint t=(uint)ti;if(t+1u<n&&(b[t]||f[t+1u]))g=0.0f;uint c=ci[t];if(close[t]&&c<cells)g+=dc[(ulong)c*D+d];float s=tape[(ulong)t*D+d],sp;if(f[t])sp=0.0f;else if(t==0u)sp=has_initial?initial[d]:0.0f;else sp=(b[t-1u]||f[t])?0.0f:tape[(ulong)(t-1u)*D+d];ulong xo=(ulong)t*D+d,ro=(ulong)t*I;float z=x[xo]+p*r[ro+d]+q*r[ro+D+d],dz=(1.0f-a)*g;dx[xo]=dz;dr[ro+d]=p*dz;dr[ro+D+d]=q*dz;gd+=g*(sp-z)*a*(1.0f-a);gp0+=dz*r[ro+d];gn0+=dz*r[ro+D+d];parts[xo]=(b[t]&&close[t]&&c<cells)?dc[(ulong)c*D+d]*s:0.0f;g=a*g;if(f[t])g=0.0f;if(t==0u){scan_g[d]=gd;scan_g[3u*D+d]=(has_initial&&!f[0])?g:0.0f;}}scan_g[D+d]=gp0;scan_g[2u*D+d]=gn0;}\n"
"__kernel void dc_add_router(__global const float*a,__global const float*b,__global float*out,ulong n){ulong i=(ulong)get_global_id(0);if(i<n)out[i]=a[i]+b[i];}\n";

static int dc_mul_size(size_t a, size_t b, size_t *out) {
    if (!out || (b != 0u && a > SIZE_MAX / b)) return -1;
    *out = a * b;
    return 0;
}

static int dc_local(ama10_ocl_ctx_t *ctx, size_t *out) {
    size_t n;
    if (!ctx || !out || !ctx->info.max_wg_size) return -1;
    n = ctx->info.max_wg_size < 64u ? ctx->info.max_wg_size : 64u;
    while (n && (n & (n - 1u))) n &= n - 1u;
    if (!n) return -1;
    *out = n;
    return 0;
}

static int dc_round(ama10_ocl_ctx_t *ctx, size_t count,
                    size_t *local, size_t *global) {
    size_t rem;
    if (!count || !local || !global || dc_local(ctx, local) != 0 ||
        count > SIZE_MAX - (*local - 1u)) return -1;
    rem = count % *local;
    *global = rem ? count + *local - rem : count;
    return 0;
}

static int dc_set_mem(ama10_cl_kernel_t k, uint32_t i, ama10_cl_mem_t mem) {
    return ama10_ocl_set_arg(k, i, sizeof(mem), &mem);
}

static int dc_set_u32(ama10_cl_kernel_t k, uint32_t i, uint32_t v) {
    return ama10_ocl_set_arg(k, i, sizeof(v), &v);
}

static int dc_set_f32(ama10_cl_kernel_t k, uint32_t i, float v) {
    return ama10_ocl_set_arg(k, i, sizeof(v), &v);
}

static int dc_buffer_ok(ama10_ocl_ctx_t *ctx, ama10_cl_mem_t mem,
                        size_t need) {
    size_t actual = 0u;
    int status = 0;
    return mem && ama10_ocl_mem_size(ctx, mem, &actual, &status) == 0 &&
           status == 0 && actual >= need;
}

static float dc_sigmoid(float z) {
    if (z >= 0.0f) return 1.0f / (1.0f + expf(-z));
    {
        float e = expf(z);
        return e / (1.0f + e);
    }
}

static uint64_t dc_rng(uint64_t *state) {
    uint64_t x = *state;
    if (!x) x = UINT64_C(0x9e3779b97f4a7c15);
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    return x * UINT64_C(0x2545f4914f6cdd1d);
}

void ama10_core_dynamic_router_default(
    ama10_core_dynamic_router_params_t *p, uint64_t seed) {
    double scale_in, scale_out;
    if (!p) return;
    memset(p, 0, sizeof(*p));
    scale_in = sqrt(2.0 / (double)DC_I);
    scale_out = sqrt(2.0 / (double)DC_H);
    for (uint32_t j = 0u; j < DC_H; ++j) {
        for (uint32_t k = 0u; k < DC_I; ++k) {
            double unit = (double)(dc_rng(&seed) >> 11) /
                          9007199254740992.0;
            p->input_weights[j][k] = (float)((2.0 * unit - 1.0) * scale_in);
        }
    }
    for (uint32_t m = 0u; m < DC_M; ++m) {
        p->modality_bias[m] = -2.2f;
        for (uint32_t j = 0u; j < DC_H; ++j) {
            double unit = (double)(dc_rng(&seed) >> 11) /
                          9007199254740992.0;
            p->modality_weights[m][j] =
                (float)((2.0 * unit - 1.0) * scale_out);
        }
    }
    p->threshold = 0.5f;
    for (uint32_t d = 0u; d < DC_D; ++d) {
        p->cell_scan_decay_logit[d] = 1.734601f;
        p->cell_prediction_gain[d] = 0.1f;
        p->cell_novelty_gain[d] = 0.1f;
    }
}

static int dc_params_valid(const ama10_core_dynamic_router_params_t *p) {
    if (!p || !isfinite(p->threshold) || p->threshold <= 0.0f ||
        p->threshold >= 1.0f) return 0;
    for (uint32_t j = 0u; j < DC_H; ++j) {
        if (!isfinite(p->hidden_bias[j])) return 0;
        for (uint32_t k = 0u; k < DC_I; ++k)
            if (!isfinite(p->input_weights[j][k])) return 0;
    }
    for (uint32_t m = 0u; m < DC_M; ++m) {
        if (!isfinite(p->modality_bias[m])) return 0;
        for (uint32_t j = 0u; j < DC_H; ++j)
            if (!isfinite(p->modality_weights[m][j])) return 0;
    }
    for (uint32_t d = 0u; d < DC_D; ++d)
        if (!isfinite(p->cell_scan_decay_logit[d]) ||
            !isfinite(p->cell_prediction_gain[d]) ||
            !isfinite(p->cell_novelty_gain[d])) return 0;
    return 1;
}

static int dc_input_metadata_valid(const ama10_core_dynamic_cell_state_t *s,
                                  const ama10_core_dynamic_cell_input_t *in) {
    if (!s || !in || !in->event_count || !in->symbols || !in->byte_values ||
        !in->byte_present || !in->role_ids || !in->modality_ids ||
        !in->assistant_target_mask || in->event_offset != s->next_event_offset ||
        in->byte_offset != s->next_byte_offset ||
        in->event_count > UINT64_MAX - in->event_offset) return -1;
    for (uint32_t t = 0u; t < in->event_count; ++t) {
        if (in->modality_ids[t] >= DC_M || in->byte_present[t] > 1u ||
            in->assistant_target_mask[t] > 1u ||
            (in->record_boundary && in->record_boundary[t] > 1u) ||
            (in->byte_present[t] &&
             (in->symbols[t] >= 256u ||
              (uint8_t)in->symbols[t] != in->byte_values[t]))) return -3;
    }
    if (in->event_count > UINT64_MAX - s->next_event_offset) return -4;
    {
        uint64_t bytes = 0u;
        for (uint32_t t = 0u; t < in->event_count; ++t)
            bytes += in->byte_present[t] != 0u;
        if (bytes > UINT64_MAX - s->next_byte_offset) return -4;
    }
    return 0;
}

static int dc_input_valid(const ama10_core_dynamic_cell_state_t *s,
                          const ama10_core_dynamic_cell_input_t *in) {
    size_t feature_values;
    if (!in || !in->features || !in->router_inputs ||
        dc_input_metadata_valid(s, in) != 0 ||
        dc_mul_size((size_t)in->event_count, s->feature_width,
                    &feature_values) != 0) return -1;
    for (size_t i = 0u; i < feature_values; ++i)
        if (!isfinite(in->features[i])) return -2;
    for (uint64_t i = 0u; i < (uint64_t)in->event_count * DC_I; ++i)
        if (!isfinite(in->router_inputs[i])) return -2;
    return 0;
}

int ama10_core_dynamic_cells_init(ama10_core_dynamic_cells_t *c,
                                 ama10_ocl_ctx_t *ctx,
                                 uint32_t feature_width,
                                 uint32_t max_events) {
    size_t input_values, input_bytes, feature_values, feature_bytes;
    size_t cell_values, cell_bytes, event_u32_bytes, event_f32_bytes;
    size_t max_alloc;
    if (!c || !ctx || !ctx->initialized || feature_width != DC_D ||
        !max_events || max_events > (uint32_t)INT_MAX ||
        dc_mul_size((size_t)max_events, DC_I, &input_values) != 0 ||
        dc_mul_size(input_values, sizeof(float), &input_bytes) != 0 ||
        dc_mul_size((size_t)max_events, feature_width, &feature_values) != 0 ||
        dc_mul_size(feature_values, sizeof(float), &feature_bytes) != 0 ||
        dc_mul_size((size_t)max_events + 1u, feature_width,
                    &cell_values) != 0 ||
        dc_mul_size(cell_values, sizeof(float), &cell_bytes) != 0 ||
        dc_mul_size((size_t)max_events, sizeof(uint32_t),
                    &event_u32_bytes) != 0 ||
        dc_mul_size((size_t)max_events, sizeof(float),
                    &event_f32_bytes) != 0) return -1;
    max_alloc = ctx->info.max_mem_alloc_bytes > SIZE_MAX ? SIZE_MAX :
                (size_t)ctx->info.max_mem_alloc_bytes;
    if (input_bytes > max_alloc || feature_bytes > max_alloc ||
        cell_bytes > max_alloc || event_u32_bytes > max_alloc) return -2;
    memset(c, 0, sizeof(*c));
    c->ctx = ctx;
    c->max_events = max_events;
    c->feature_width = feature_width;
    c->router_inputs_bytes = input_bytes;
    c->router_hidden_bytes = (size_t)max_events * DC_H * sizeof(float);
    c->router_input_weights_bytes = (size_t)DC_H * DC_I * sizeof(float);
    c->router_modality_weights_bytes = (size_t)DC_M * DC_H * sizeof(float);
    c->router_parameter_gradient_bytes =
        (size_t)AMA10_CORE_DYNAMIC_ROUTER_PARAM_COUNT * sizeof(float);
    c->features_bytes = feature_bytes;
    c->event_u32_bytes = event_u32_bytes;
    c->event_f32_bytes = event_f32_bytes;
    c->cell_features_bytes = cell_bytes;
    c->host_scratch_bytes = (size_t)max_events;
    c->host_roles = (uint32_t *)calloc(max_events, sizeof(uint32_t));
    c->host_modalities = (uint32_t *)calloc(max_events, sizeof(uint32_t));
    c->host_masks = (uint32_t *)calloc(max_events, sizeof(uint32_t));
    c->host_boundaries = (uint32_t *)calloc(max_events, sizeof(uint32_t));
    c->host_forced = (uint32_t *)calloc(max_events, sizeof(uint32_t));
    c->host_reset = (uint32_t *)calloc(max_events, sizeof(uint32_t));
    c->host_close_before = (uint32_t *)calloc(max_events, sizeof(uint32_t));
    c->host_close_after = (uint32_t *)calloc(max_events, sizeof(uint32_t));
    c->host_probabilities = (float *)calloc(max_events, sizeof(float));
    c->host_inverse_before = (float *)calloc(max_events, sizeof(float));
    c->host_inverse_after = (float *)calloc(max_events, sizeof(float));
    if (!c->host_roles || !c->host_modalities || !c->host_masks ||
        !c->host_boundaries || !c->host_forced || !c->host_reset ||
        !c->host_close_before || !c->host_close_after ||
        !c->host_probabilities || !c->host_inverse_before ||
        !c->host_inverse_after) goto fail;
    if (ama10_ocl_build_program(ctx, dynamic_cells_source, NULL,
                                &c->program) != 0 ||
        ama10_ocl_create_kernel(c->program, "dc_hidden", &c->route) != 0 ||
        ama10_ocl_create_kernel(c->program, "dc_route",
                                &c->route_probability) != 0 ||
        ama10_ocl_create_kernel(c->program, "dc_accumulate",
                                &c->accumulate) != 0 ||
        ama10_ocl_create_kernel(c->program, "dc_route_vjp",
                                &c->route_vjp) != 0 ||
        ama10_ocl_create_kernel(c->program, "dc_rate",
                                &c->rate_penalty) != 0 ||
        ama10_ocl_create_kernel(c->program, "dc_ratio",
                                &c->ratio_penalty) != 0 ||
        ama10_ocl_create_kernel(c->program, "dc_pool_scan_vjp",
                                &c->pool_scan_vjp) != 0 ||
        ama10_ocl_create_kernel(c->program, "dc_pool_reduce_vjp",
                                &c->pool_reduce_vjp) != 0 ||
        ama10_ocl_create_kernel(c->program, "dc_scan_tape",
                                &c->scan_tape_forward) != 0 ||
        ama10_ocl_create_kernel(c->program, "dc_scan_vjp",
                                &c->scan_reverse_vjp) != 0 ||
        ama10_ocl_create_kernel(c->program, "dc_add_router",
                                &c->add_router_gradient) != 0) goto fail;
#define DC_ALLOC(member, bytes) do { \
    c->member = ama10_ocl_alloc(ctx, (bytes)); \
    if (!c->member) goto fail; \
} while (0)
    DC_ALLOC(router_inputs, c->router_inputs_bytes);
    DC_ALLOC(router_hidden, c->router_hidden_bytes);
    DC_ALLOC(router_input_weights, c->router_input_weights_bytes);
    DC_ALLOC(router_hidden_bias, DC_H * sizeof(float));
    DC_ALLOC(router_modality_weights, c->router_modality_weights_bytes);
    DC_ALLOC(router_modality_bias, DC_M * sizeof(float));
    DC_ALLOC(cell_scan_decay_logit, DC_D * sizeof(float));
    DC_ALLOC(cell_prediction_gain, DC_D * sizeof(float));
    DC_ALLOC(cell_novelty_gain, DC_D * sizeof(float));
    DC_ALLOC(features, c->features_bytes);
    DC_ALLOC(roles, c->event_u32_bytes);
    DC_ALLOC(modalities, c->event_u32_bytes);
    DC_ALLOC(target_masks, c->event_u32_bytes);
    DC_ALLOC(probabilities, c->event_f32_bytes);
    DC_ALLOC(boundaries, c->event_u32_bytes);
    DC_ALLOC(forced_boundaries, c->event_u32_bytes);
    DC_ALLOC(reset_before, c->event_u32_bytes);
    DC_ALLOC(close_before, c->event_u32_bytes);
    DC_ALLOC(close_after, c->event_u32_bytes);
    DC_ALLOC(inverse_before, c->event_f32_bytes);
    DC_ALLOC(inverse_after, c->event_f32_bytes);
    DC_ALLOC(cell_features, c->cell_features_bytes);
    DC_ALLOC(vjp_boundary_cotangent, c->event_f32_bytes);
    DC_ALLOC(vjp_input_gradient, c->router_inputs_bytes);
    DC_ALLOC(vjp_parameter_gradient, c->router_parameter_gradient_bytes);
    DC_ALLOC(rate_loss, sizeof(float));
    DC_ALLOC(pool_cell_index, c->event_u32_bytes);
    DC_ALLOC(pool_inverse_span, c->event_f32_bytes);
    DC_ALLOC(pool_gate_parts, c->features_bytes);
    DC_ALLOC(pool_boundary_gradient, c->event_f32_bytes);
    DC_ALLOC(pool_feature_gradient, c->features_bytes);
    DC_ALLOC(pool_cell_gradient, c->cell_features_bytes);
    DC_ALLOC(scan_tape, c->features_bytes);
    DC_ALLOC(scan_cell_index, c->event_u32_bytes);
    DC_ALLOC(scan_close_event, c->event_u32_bytes);
    DC_ALLOC(scan_router_gradient, c->router_inputs_bytes);
    DC_ALLOC(scan_router_sum, c->router_inputs_bytes);
    DC_ALLOC(scan_parameter_gradient, 4u * DC_D * sizeof(float));
    DC_ALLOC(pool_initial_accumulator, feature_width * sizeof(float));
    DC_ALLOC(pool_open_cotangent, feature_width * sizeof(float));
#undef DC_ALLOC
    c->initialized = 1u;
    return 0;
fail:
    ama10_core_dynamic_cells_destroy(c);
    return -3;
}

void ama10_core_dynamic_cells_destroy(ama10_core_dynamic_cells_t *c) {
    if (!c) return;
    if (c->ctx && c->ctx->initialized) {
#define DC_FREE(member, bytes) do { \
    if (c->member) ama10_ocl_free(c->ctx, &c->member, (bytes)); \
} while (0)
        DC_FREE(router_inputs, c->router_inputs_bytes);
        DC_FREE(router_hidden, c->router_hidden_bytes);
        DC_FREE(router_input_weights, c->router_input_weights_bytes);
        DC_FREE(router_hidden_bias, DC_H * sizeof(float));
        DC_FREE(router_modality_weights, c->router_modality_weights_bytes);
        DC_FREE(router_modality_bias, DC_M * sizeof(float));
        DC_FREE(cell_scan_decay_logit, DC_D * sizeof(float));
        DC_FREE(cell_prediction_gain, DC_D * sizeof(float));
        DC_FREE(cell_novelty_gain, DC_D * sizeof(float));
        DC_FREE(features, c->features_bytes);
        DC_FREE(roles, c->event_u32_bytes);
        DC_FREE(modalities, c->event_u32_bytes);
        DC_FREE(target_masks, c->event_u32_bytes);
        DC_FREE(probabilities, c->event_f32_bytes);
        DC_FREE(boundaries, c->event_u32_bytes);
        DC_FREE(forced_boundaries, c->event_u32_bytes);
        DC_FREE(reset_before, c->event_u32_bytes);
        DC_FREE(close_before, c->event_u32_bytes);
        DC_FREE(close_after, c->event_u32_bytes);
        DC_FREE(inverse_before, c->event_f32_bytes);
        DC_FREE(inverse_after, c->event_f32_bytes);
        DC_FREE(cell_features, c->cell_features_bytes);
        DC_FREE(vjp_boundary_cotangent, c->event_f32_bytes);
        DC_FREE(vjp_input_gradient, c->router_inputs_bytes);
        DC_FREE(vjp_parameter_gradient, c->router_parameter_gradient_bytes);
        DC_FREE(rate_loss, sizeof(float));
        DC_FREE(pool_cell_index, c->event_u32_bytes);
        DC_FREE(pool_inverse_span, c->event_f32_bytes);
        DC_FREE(pool_gate_parts, c->features_bytes);
        DC_FREE(pool_boundary_gradient, c->event_f32_bytes);
        DC_FREE(pool_feature_gradient, c->features_bytes);
        DC_FREE(pool_cell_gradient, c->cell_features_bytes);
        DC_FREE(scan_tape, c->features_bytes);
        DC_FREE(scan_cell_index, c->event_u32_bytes);
        DC_FREE(scan_close_event, c->event_u32_bytes);
        DC_FREE(scan_router_gradient, c->router_inputs_bytes);
        DC_FREE(scan_router_sum, c->router_inputs_bytes);
        DC_FREE(scan_parameter_gradient, 4u * DC_D * sizeof(float));
        DC_FREE(pool_initial_accumulator, c->feature_width * sizeof(float));
        DC_FREE(pool_open_cotangent, c->feature_width * sizeof(float));
#undef DC_FREE
    }
    if (c->route) ama10_ocl_release_kernel(c->route);
    if (c->route_probability) ama10_ocl_release_kernel(c->route_probability);
    if (c->accumulate) ama10_ocl_release_kernel(c->accumulate);
    if (c->route_vjp) ama10_ocl_release_kernel(c->route_vjp);
    if (c->rate_penalty) ama10_ocl_release_kernel(c->rate_penalty);
    if (c->ratio_penalty) ama10_ocl_release_kernel(c->ratio_penalty);
    if (c->pool_scan_vjp) ama10_ocl_release_kernel(c->pool_scan_vjp);
    if (c->pool_reduce_vjp) ama10_ocl_release_kernel(c->pool_reduce_vjp);
    if (c->scan_tape_forward) ama10_ocl_release_kernel(c->scan_tape_forward);
    if (c->scan_reverse_vjp) ama10_ocl_release_kernel(c->scan_reverse_vjp);
    if (c->add_router_gradient) ama10_ocl_release_kernel(c->add_router_gradient);
    if (c->program) ama10_ocl_release_program(c->program);
    free(c->host_roles); free(c->host_modalities); free(c->host_masks);
    free(c->host_boundaries); free(c->host_forced); free(c->host_reset);
    free(c->host_close_before); free(c->host_close_after);
    free(c->host_probabilities); free(c->host_inverse_before);
    free(c->host_inverse_after);
    memset(c, 0, sizeof(*c));
}

int ama10_core_dynamic_cell_state_init_cpu(
    ama10_core_dynamic_cell_state_t *s, uint32_t width,
    uint64_t event_offset, uint64_t byte_offset, uint64_t cell_id) {
    if (!s || width != DC_D) return -1;
    memset(s, 0, sizeof(*s));
    s->host_accumulator = (float *)calloc(width, sizeof(float));
    if (!s->host_accumulator) return -2;
    s->next_event_offset = event_offset;
    s->next_byte_offset = byte_offset;
    s->next_cell_id = cell_id;
    s->feature_width = width;
    return 0;
}

int ama10_core_dynamic_cell_state_init_opencl(
    ama10_core_dynamic_cell_state_t *s,
    const ama10_core_dynamic_cells_t *c,
    uint64_t event_offset, uint64_t byte_offset, uint64_t cell_id) {
    int rc;
    if (!c || !c->initialized || !s) return -1;
    rc = ama10_core_dynamic_cell_state_init_cpu(s, c->feature_width,
        event_offset, byte_offset, cell_id);
    if (rc != 0) return rc;
    s->ctx = c->ctx;
    s->device_accumulator = ama10_ocl_alloc(c->ctx,
        (size_t)c->feature_width * sizeof(float));
    if (!s->device_accumulator || ama10_ocl_zero(c->ctx,
            s->device_accumulator, 0u,
            (size_t)c->feature_width * sizeof(float)) != 0) {
        ama10_core_dynamic_cell_state_destroy(s);
        return -2;
    }
    return 0;
}

int ama10_core_dynamic_cell_state_reset(
    ama10_core_dynamic_cell_state_t *s,
    uint64_t event_offset, uint64_t byte_offset, uint64_t cell_id) {
    if (!s || !s->host_accumulator || !s->feature_width) return -1;
    memset(s->host_accumulator, 0,
           (size_t)s->feature_width * sizeof(float));
    if (s->device_accumulator && s->ctx && ama10_ocl_zero(s->ctx,
            s->device_accumulator, 0u,
            (size_t)s->feature_width * sizeof(float)) != 0) return -2;
    s->next_event_offset = event_offset;
    s->next_byte_offset = byte_offset;
    s->next_cell_id = cell_id;
    s->open_first_event_offset = 0u;
    s->open_first_byte_offset = 0u;
    s->open_event_count = 0u;
    s->open_byte_count = 0u;
    s->open_role_id = 0u;
    s->open_modality_id = 0u;
    s->open_assistant_target_mask = 0u;
    s->previous_role_id = 0u;
    s->previous_modality_id = 0u;
    s->previous_assistant_target_mask = 0u;
    s->has_previous = 0u;
    return 0;
}

void ama10_core_dynamic_cell_state_destroy(
    ama10_core_dynamic_cell_state_t *s) {
    if (!s) return;
    if (s->device_accumulator && s->ctx && s->ctx->initialized)
        ama10_ocl_free(s->ctx, &s->device_accumulator,
                       (size_t)s->feature_width * sizeof(float));
    free(s->host_accumulator);
    memset(s, 0, sizeof(*s));
}

static float dc_route_cpu(const float *x,
                          const ama10_core_dynamic_router_params_t *p,
                          uint32_t modality, float hidden[DC_H]) {
    float z = p->modality_bias[modality];
    const float *xrow = x;
    for (uint32_t j = 0u; j < DC_H; ++j) {
        float h = p->hidden_bias[j];
        const float *w = p->input_weights[j];
        for (uint32_t k = 0u; k < DC_I; ++k) h = fmaf(w[k], xrow[k], h);
        hidden[j] = tanhf(h);
        z = fmaf(p->modality_weights[modality][j], hidden[j], z);
    }
    return dc_sigmoid(z);
}

typedef struct {
    uint64_t next_event_offset;
    uint64_t next_byte_offset;
    uint64_t next_cell_id;
    uint64_t open_first_event_offset;
    uint64_t open_first_byte_offset;
    uint64_t open_event_count;
    uint64_t open_byte_count;
    uint32_t open_role_id;
    uint32_t open_modality_id;
    uint32_t open_assistant_target_mask;
    uint32_t previous_role_id;
    uint32_t previous_modality_id;
    uint32_t previous_assistant_target_mask;
    uint32_t has_previous;
} dc_scalar_state_t;

static void dc_state_to_scalar(const ama10_core_dynamic_cell_state_t *s,
                               dc_scalar_state_t *d) {
    d->next_event_offset = s->next_event_offset;
    d->next_byte_offset = s->next_byte_offset;
    d->next_cell_id = s->next_cell_id;
    d->open_first_event_offset = s->open_first_event_offset;
    d->open_first_byte_offset = s->open_first_byte_offset;
    d->open_event_count = s->open_event_count;
    d->open_byte_count = s->open_byte_count;
    d->open_role_id = s->open_role_id;
    d->open_modality_id = s->open_modality_id;
    d->open_assistant_target_mask = s->open_assistant_target_mask;
    d->previous_role_id = s->previous_role_id;
    d->previous_modality_id = s->previous_modality_id;
    d->previous_assistant_target_mask = s->previous_assistant_target_mask;
    d->has_previous = s->has_previous;
}

static void dc_scalar_to_state(const dc_scalar_state_t *d,
                               ama10_core_dynamic_cell_state_t *s) {
    s->next_event_offset = d->next_event_offset;
    s->next_byte_offset = d->next_byte_offset;
    s->next_cell_id = d->next_cell_id;
    s->open_first_event_offset = d->open_first_event_offset;
    s->open_first_byte_offset = d->open_first_byte_offset;
    s->open_event_count = d->open_event_count;
    s->open_byte_count = d->open_byte_count;
    s->open_role_id = d->open_role_id;
    s->open_modality_id = d->open_modality_id;
    s->open_assistant_target_mask = d->open_assistant_target_mask;
    s->previous_role_id = d->previous_role_id;
    s->previous_modality_id = d->previous_modality_id;
    s->previous_assistant_target_mask = d->previous_assistant_target_mask;
    s->has_previous = d->has_previous;
}

static int dc_emit_span(dc_scalar_state_t *s,
                        ama10_core_dynamic_cell_span_t *spans,
                        uint32_t *cell_count) {
    ama10_core_dynamic_cell_span_t *span;
    if (!s || !spans || !cell_count || !s->open_event_count ||
        *cell_count == UINT32_MAX || s->next_cell_id == UINT64_MAX)
        return -1;
    span = &spans[*cell_count];
    span->cell_id = s->next_cell_id++;
    span->first_event_offset = s->open_first_event_offset;
    span->event_count = s->open_event_count;
    span->first_byte_offset = s->open_first_byte_offset;
    span->byte_count = s->open_byte_count;
    span->role_id = s->open_role_id;
    span->modality_id = s->open_modality_id;
    span->assistant_target_mask = s->open_assistant_target_mask;
    span->reserved = 0u;
    ++*cell_count;
    s->open_event_count = 0u;
    s->open_byte_count = 0u;
    return 0;
}

/* CPU builds exact span metadata. Forced transitions close before the current
 * event; learned decisions close after adding the current event. */
static int dc_scan_boundaries(const ama10_core_dynamic_cell_state_t *state,
                              const ama10_core_dynamic_cell_input_t *in,
                              const uint32_t *learned_after,
                              const uint32_t *forced_before,
                              int finalize,
                              ama10_core_dynamic_cell_span_t *spans,
                              size_t span_capacity,
                              uint32_t *reset, uint32_t *before,
                              uint32_t *after, float *inverse_before,
                              float *inverse_after, uint32_t *out_count,
                              dc_scalar_state_t *out_scalar) {
    dc_scalar_state_t s;
    uint32_t closed = 0u;
    uint64_t byte_cursor;
    if (!state || !in || !learned_after || !forced_before || !spans || !reset || !before ||
        !after || !inverse_before || !inverse_after || !out_count ||
        !out_scalar) return -1;
    dc_state_to_scalar(state, &s);
    memset(reset, 0, (size_t)in->event_count * sizeof(uint32_t));
    for (uint32_t i = 0u; i < in->event_count; ++i) {
        before[i] = DC_NO_CELL;
        after[i] = DC_NO_CELL;
        inverse_before[i] = 0.0f;
        inverse_after[i] = 0.0f;
    }
    byte_cursor = s.next_byte_offset;
    for (uint32_t i = 0u; i < in->event_count; ++i) {
        if (learned_after[i] > 1u || forced_before[i] > 1u) return -2;
        if (forced_before[i]) {
            if (s.open_event_count) {
                if ((size_t)closed >= span_capacity ||
                    dc_emit_span(&s, spans, &closed) != 0) return -3;
                before[i] = closed - 1u;
                inverse_before[i] =
                    1.0f / (float)spans[closed - 1u].event_count;
            }
            reset[i] = 1u;
        }
        if (!s.open_event_count) {
            s.open_first_event_offset = s.next_event_offset + i;
            s.open_first_byte_offset = byte_cursor;
            s.open_role_id = in->role_ids[i];
            s.open_modality_id = in->modality_ids[i];
            s.open_assistant_target_mask = in->assistant_target_mask[i];
        } else if (s.open_role_id != in->role_ids[i] ||
                   s.open_modality_id != in->modality_ids[i] ||
                   s.open_assistant_target_mask !=
                       in->assistant_target_mask[i]) {
            return -4;
        }
        if (s.open_event_count == UINT64_MAX) return -5;
        ++s.open_event_count;
        if (in->byte_present[i]) {
            if (s.open_byte_count == UINT64_MAX || byte_cursor == UINT64_MAX)
                return -5;
            ++s.open_byte_count;
            ++byte_cursor;
        }
        s.previous_role_id = in->role_ids[i];
        s.previous_modality_id = in->modality_ids[i];
        s.previous_assistant_target_mask = in->assistant_target_mask[i];
        s.has_previous = 1u;
        if (learned_after[i]) {
            if ((size_t)closed >= span_capacity ||
                dc_emit_span(&s, spans, &closed) != 0) return -6;
            after[i] = closed - 1u;
            inverse_after[i] = 1.0f / (float)spans[closed - 1u].event_count;
        }
    }
    if (finalize && s.open_event_count) {
        uint32_t last = in->event_count - 1u;
        if ((size_t)closed >= span_capacity ||
            dc_emit_span(&s, spans, &closed) != 0) return -6;
        after[last] = closed - 1u;
        inverse_after[last] = 1.0f / (float)spans[closed - 1u].event_count;
    }
    if (finalize) s.has_previous = 0u;
    s.next_event_offset += in->event_count;
    s.next_byte_offset = byte_cursor;
    *out_count = closed;
    *out_scalar = s;
    return 0;
}

static void dc_write_route_outputs(uint32_t n, const float *p,
                                   const uint32_t *learned_after,
                                   const uint32_t *forced_before,
                                   float *out_p, uint8_t *out_learned_after,
                                   uint8_t *out_forced_before) {
    for (uint32_t i = 0u; i < n; ++i) {
        if (out_p) out_p[i] = p[i];
        if (out_learned_after)
            out_learned_after[i] = (uint8_t)(learned_after[i] != 0u);
        if (out_forced_before)
            out_forced_before[i] = (uint8_t)(forced_before[i] != 0u);
    }
}

int ama10_core_dynamic_cells_forward_cpu(
    ama10_core_dynamic_cell_state_t *state,
    const ama10_core_dynamic_router_params_t *params,
    const ama10_core_dynamic_cell_input_t *in,
    int finalize, float *cell_features, size_t cell_capacity,
    ama10_core_dynamic_cell_span_t *spans, size_t span_capacity,
    float *probabilities, uint8_t *boundaries_after,
    uint8_t *forced_boundaries_before, uint32_t *out_cell_count) {
    uint32_t *learned_after = NULL, *forced_before = NULL, *reset = NULL, *before = NULL,
             *after = NULL;
    float *p = NULL, *inv_before = NULL, *inv_after = NULL, *acc = NULL;
    size_t n, scalar_bytes, feature_values;
    uint32_t cell_count = 0u;
    dc_scalar_state_t next;
    int rc = -1;
    if (!state || state->ctx || state->device_accumulator || !params ||
        !dc_params_valid(params) || !out_cell_count || finalize < 0 ||
        finalize > 1 || dc_input_valid(state, in) != 0 || !cell_features ||
        !spans) return -1;
    n = in->event_count;
    if (cell_capacity < n + 1u || span_capacity < n + 1u ||
        dc_mul_size(n, sizeof(uint32_t), &scalar_bytes) != 0 ||
        dc_mul_size(n, state->feature_width, &feature_values) != 0 ||
        feature_values > SIZE_MAX / sizeof(float)) return -2;
    learned_after = (uint32_t *)calloc(n, sizeof(uint32_t));
    forced_before = (uint32_t *)calloc(n, sizeof(uint32_t));
    reset = (uint32_t *)calloc(n, sizeof(uint32_t));
    before = (uint32_t *)malloc(scalar_bytes);
    after = (uint32_t *)malloc(scalar_bytes);
    p = (float *)malloc(n * sizeof(float));
    inv_before = (float *)calloc(n, sizeof(float));
    inv_after = (float *)calloc(n, sizeof(float));
    acc = (float *)malloc((size_t)state->feature_width * sizeof(float));
    if (!learned_after || !forced_before || !reset || !before || !after || !p ||
        !inv_before || !inv_after || !acc) goto cleanup;
    for (uint32_t i = 0u; i < in->event_count; ++i) {
        float hidden[DC_H];
        uint32_t mod = in->modality_ids[i];
        uint32_t f = 0u;
        p[i] = dc_route_cpu(in->router_inputs + (size_t)i * DC_I,
                            params, mod, hidden);
        if (!state->has_previous && i == 0u) f = 1u;
        else if (i == 0u) {
            f = state->previous_role_id != in->role_ids[i] ||
                state->previous_modality_id != mod ||
                state->previous_assistant_target_mask !=
                    in->assistant_target_mask[i];
        } else {
            f = in->role_ids[i] != in->role_ids[i - 1u] ||
                mod != in->modality_ids[i - 1u] ||
                in->assistant_target_mask[i] !=
                    in->assistant_target_mask[i - 1u];
        }
        if (in->record_boundary && in->record_boundary[i]) f = 1u;
        forced_before[i] = f;
        learned_after[i] = p[i] >= params->threshold;
    }
    rc = dc_scan_boundaries(state, in, learned_after, forced_before, finalize, spans,
        span_capacity, reset, before, after, inv_before, inv_after,
        &cell_count, &next);
    if (rc != 0) goto cleanup;
    memcpy(acc, state->host_accumulator,
           (size_t)state->feature_width * sizeof(float));
    for (uint32_t t = 0u; t < in->event_count; ++t) {
        if (before[t] != DC_NO_CELL) {
            uint32_t cell = before[t];
            for (uint32_t d = 0u; d < state->feature_width; ++d)
                cell_features[(size_t)cell * state->feature_width + d] =
                    acc[d];
            memset(acc, 0, (size_t)state->feature_width * sizeof(float));
        }
        if (reset[t])
            memset(acc, 0, (size_t)state->feature_width * sizeof(float));
        for (uint32_t d = 0u; d < state->feature_width; ++d) {
            const size_t x = (size_t)t * state->feature_width + d;
            const size_t r = (size_t)t * DC_I;
            float alpha = dc_sigmoid(params->cell_scan_decay_logit[d]);
            float z = in->features[x] +
                params->cell_prediction_gain[d] * in->router_inputs[r + d] +
                params->cell_novelty_gain[d] * in->router_inputs[r + DC_D + d];
            acc[d] = alpha * acc[d] + (1.0f - alpha) * z;
        }
        if (after[t] != DC_NO_CELL) {
            uint32_t cell = after[t];
            for (uint32_t d = 0u; d < state->feature_width; ++d)
                cell_features[(size_t)cell * state->feature_width + d] =
                    acc[d];
            memset(acc, 0, (size_t)state->feature_width * sizeof(float));
        }
    }
    memcpy(state->host_accumulator, acc,
           (size_t)state->feature_width * sizeof(float));
    dc_scalar_to_state(&next, state);
    dc_write_route_outputs(in->event_count, p, learned_after, forced_before,
                           probabilities, boundaries_after,
                           forced_boundaries_before);
    *out_cell_count = cell_count;
    rc = 0;
cleanup:
    free(learned_after); free(forced_before); free(reset); free(before); free(after); free(p);
    free(inv_before); free(inv_after); free(acc);
    return rc;
}

static int dc_upload_params(ama10_core_dynamic_cells_t *c,
                            const ama10_core_dynamic_router_params_t *p) {
    if (c && c->parameters_bound) return 0;
    return ama10_ocl_h2d(c->ctx, c->router_input_weights, 0u,
               p->input_weights, c->router_input_weights_bytes) == 0 &&
           ama10_ocl_h2d(c->ctx, c->router_hidden_bias, 0u,
               p->hidden_bias, DC_H * sizeof(float)) == 0 &&
           ama10_ocl_h2d(c->ctx, c->router_modality_weights, 0u,
               p->modality_weights, c->router_modality_weights_bytes) == 0 &&
           ama10_ocl_h2d(c->ctx, c->router_modality_bias, 0u,
               p->modality_bias, DC_M * sizeof(float)) == 0 &&
           ama10_ocl_h2d(c->ctx, c->cell_scan_decay_logit, 0u,
               p->cell_scan_decay_logit, DC_D * sizeof(float)) == 0 &&
           ama10_ocl_h2d(c->ctx, c->cell_prediction_gain, 0u,
               p->cell_prediction_gain, DC_D * sizeof(float)) == 0 &&
           ama10_ocl_h2d(c->ctx, c->cell_novelty_gain, 0u,
               p->cell_novelty_gain, DC_D * sizeof(float)) == 0 ? 0 : -1;
}

int ama10_core_dynamic_cells_bind_params(
    ama10_core_dynamic_cells_t *c,
    const ama10_core_dynamic_router_params_t *p) {
    if (!c || !c->initialized || !p || !dc_params_valid(p) ||
        ama10_ocl_h2d(c->ctx, c->router_input_weights, 0u,
            p->input_weights, c->router_input_weights_bytes) != 0 ||
        ama10_ocl_h2d(c->ctx, c->router_hidden_bias, 0u,
            p->hidden_bias, DC_H * sizeof(float)) != 0 ||
        ama10_ocl_h2d(c->ctx, c->router_modality_weights, 0u,
            p->modality_weights, c->router_modality_weights_bytes) != 0 ||
        ama10_ocl_h2d(c->ctx, c->router_modality_bias, 0u,
            p->modality_bias, DC_M * sizeof(float)) != 0 ||
        ama10_ocl_h2d(c->ctx, c->cell_scan_decay_logit, 0u,
            p->cell_scan_decay_logit, DC_D * sizeof(float)) != 0 ||
        ama10_ocl_h2d(c->ctx, c->cell_prediction_gain, 0u,
            p->cell_prediction_gain, DC_D * sizeof(float)) != 0 ||
        ama10_ocl_h2d(c->ctx, c->cell_novelty_gain, 0u,
            p->cell_novelty_gain, DC_D * sizeof(float)) != 0) return -1;
    c->parameters_bound = 1;
    return 0;
}

void ama10_core_dynamic_cells_unbind_params(ama10_core_dynamic_cells_t *c) {
    if (c) c->parameters_bound = 0;
}

static int dc_forward_opencl_buffers(
    ama10_core_dynamic_cells_t *c,
    ama10_core_dynamic_cell_state_t *state,
    const ama10_core_dynamic_router_params_t *params,
    const ama10_core_dynamic_cell_input_t *in,
    ama10_cl_mem_t features_device,
    ama10_cl_mem_t router_inputs_device,
    int upload_host_vectors,
    const uint8_t *partition_after,
    const uint8_t *partition_forced_before,
    int finalize,
    float *host_cell_features, size_t cell_capacity,
    ama10_cl_mem_t *out_cell_features_device,
    ama10_core_dynamic_cell_span_t *spans, size_t span_capacity,
    float *probabilities, uint8_t *boundaries_after,
    uint8_t *forced_boundaries_before, uint32_t *out_cell_count) {
    uint32_t n, prev_valid, prev_role, prev_mod, prev_mask;
    uint32_t *learned_after = NULL, *forced_before = NULL, *reset = NULL, *before = NULL,
             *after = NULL;
    float *p = NULL, *inv_before = NULL, *inv_after = NULL;
    size_t local, global, cells_out_values;
    uint32_t cell_count = 0u;
    dc_scalar_state_t next;
    int rc = -1, input_rc;
    size_t feature_bytes, router_bytes;
    if (upload_host_vectors)
        input_rc = dc_input_valid(state, in);
    else input_rc = dc_input_metadata_valid(state, in);
    if (!c || !c->initialized || !state || state->ctx != c->ctx ||
        !state->device_accumulator || !params || !dc_params_valid(params) ||
        !out_cell_count || finalize < 0 || finalize > 1 ||
        input_rc != 0 || in->event_count > c->max_events ||
        cell_capacity < (size_t)in->event_count + 1u ||
        span_capacity < (size_t)in->event_count + 1u ||
        !spans || ((!partition_after) &&
            (!probabilities || !boundaries_after ||
             !forced_boundaries_before)) ||
        (upload_host_vectors && !host_cell_features) ||
        (!upload_host_vectors && (!features_device || !router_inputs_device)) ||
        dc_mul_size((size_t)in->event_count, c->feature_width,
                    &feature_bytes) != 0 ||
        dc_mul_size((size_t)in->event_count, DC_I, &router_bytes) != 0 ||
        dc_mul_size(feature_bytes, sizeof(float), &feature_bytes) != 0 ||
        dc_mul_size(router_bytes, sizeof(float), &router_bytes) != 0)
        return -1;
    n = in->event_count;
    if (upload_host_vectors) {
        features_device = c->features;
        router_inputs_device = c->router_inputs;
    } else if (!dc_buffer_ok(c->ctx, features_device, feature_bytes) ||
               !dc_buffer_ok(c->ctx, router_inputs_device, router_bytes)) {
        return -2;
    }
    learned_after = c->host_boundaries;
    forced_before = c->host_forced;
    reset = c->host_reset;
    before = c->host_close_before;
    after = c->host_close_after;
    p = c->host_probabilities;
    inv_before = c->host_inverse_before;
    inv_after = c->host_inverse_after;
    for (uint32_t i = 0u; i < n; ++i) {
        c->host_roles[i] = in->role_ids[i];
        c->host_modalities[i] = in->modality_ids[i];
        c->host_masks[i] = in->assistant_target_mask[i];
    }
    if (dc_upload_params(c, params) != 0 ||
        (upload_host_vectors &&
         (ama10_ocl_h2d(c->ctx, router_inputs_device, 0u, in->router_inputs,
             router_bytes) != 0 ||
          ama10_ocl_h2d(c->ctx, features_device, 0u, in->features,
             feature_bytes) != 0)) ||
        ama10_ocl_h2d(c->ctx, c->roles, 0u, c->host_roles,
            (size_t)n * sizeof(uint32_t)) != 0 ||
        ama10_ocl_h2d(c->ctx, c->modalities, 0u, c->host_modalities,
            (size_t)n * sizeof(uint32_t)) != 0 ||
        ama10_ocl_h2d(c->ctx, c->target_masks, 0u, c->host_masks,
            (size_t)n * sizeof(uint32_t)) != 0) return -2;
    if (dc_set_mem(c->route, 0u, router_inputs_device) != 0 ||
        dc_set_mem(c->route, 1u, c->router_input_weights) != 0 ||
        dc_set_mem(c->route, 2u, c->router_hidden_bias) != 0 ||
        dc_set_mem(c->route, 3u, c->router_hidden) != 0 ||
        dc_set_u32(c->route, 4u, n) != 0 ||
        ama10_ocl_launch_2d(c->ctx, c->route, n, DC_H, 1u, 1u) != 0)
        return -3;
    prev_valid = state->has_previous;
    prev_role = state->previous_role_id;
    prev_mod = state->previous_modality_id;
    prev_mask = state->previous_assistant_target_mask;
    if (dc_set_mem(c->route_probability, 0u, c->router_hidden) != 0 ||
        dc_set_mem(c->route_probability, 1u, c->router_modality_weights) != 0 ||
        dc_set_mem(c->route_probability, 2u, c->router_modality_bias) != 0 ||
        dc_set_mem(c->route_probability, 3u, c->roles) != 0 ||
        dc_set_mem(c->route_probability, 4u, c->modalities) != 0 ||
        dc_set_mem(c->route_probability, 5u, c->target_masks) != 0 ||
        dc_set_mem(c->route_probability, 6u, c->probabilities) != 0 ||
        dc_set_mem(c->route_probability, 7u, c->boundaries) != 0 ||
        dc_set_mem(c->route_probability, 8u, c->forced_boundaries) != 0 ||
        dc_set_u32(c->route_probability, 9u, n) != 0 ||
        dc_set_f32(c->route_probability, 10u, params->threshold) != 0 ||
        dc_set_u32(c->route_probability, 11u, prev_valid) != 0 ||
        dc_set_u32(c->route_probability, 12u, prev_role) != 0 ||
        dc_set_u32(c->route_probability, 13u, prev_mod) != 0 ||
        dc_set_u32(c->route_probability, 14u, prev_mask) != 0 ||
        dc_round(c->ctx, n, &local, &global) != 0 ||
        ama10_ocl_launch_1d(c->ctx, c->route_probability, global, local) != 0 ||
        ama10_ocl_finish(c->ctx) != 0 ||
        ama10_ocl_d2h(c->ctx, p, c->probabilities, 0u,
            (size_t)n * sizeof(float)) != 0 ||
        ama10_ocl_d2h(c->ctx, learned_after, c->boundaries, 0u,
            (size_t)n * sizeof(uint32_t)) != 0 ||
        ama10_ocl_d2h(c->ctx, forced_before, c->forced_boundaries, 0u,
            (size_t)n * sizeof(uint32_t)) != 0) return -4;
    if (in->record_boundary) {
        for (uint32_t i = 0u; i < n; ++i)
            if (in->record_boundary[i]) forced_before[i] = 1u;
    }
    if (partition_after || partition_forced_before) {
        if (!partition_after || !partition_forced_before) return -5;
        for (uint32_t i = 0u; i < n; ++i) {
            if (partition_after[i] > 1u ||
                partition_forced_before[i] > 1u) return -5;
            learned_after[i] = partition_after[i];
            forced_before[i] = partition_forced_before[i];
            if (in->record_boundary && in->record_boundary[i])
                forced_before[i] = 1u;
        }
    }
    rc = dc_scan_boundaries(state, in, learned_after, forced_before, finalize, spans,
        span_capacity, reset, before, after, inv_before, inv_after,
        &cell_count, &next);
    if (rc != 0) return -5;
    if (ama10_ocl_h2d(c->ctx, c->reset_before, 0u, reset,
            (size_t)n * sizeof(uint32_t)) != 0 ||
        ama10_ocl_h2d(c->ctx, c->close_before, 0u, before,
            (size_t)n * sizeof(uint32_t)) != 0 ||
        ama10_ocl_h2d(c->ctx, c->close_after, 0u, after,
            (size_t)n * sizeof(uint32_t)) != 0 ||
        ama10_ocl_h2d(c->ctx, c->inverse_before, 0u, inv_before,
            (size_t)n * sizeof(float)) != 0 ||
        ama10_ocl_h2d(c->ctx, c->inverse_after, 0u, inv_after,
            (size_t)n * sizeof(float)) != 0) return -6;
    cells_out_values = (size_t)cell_count * c->feature_width;
    if (dc_set_mem(c->accumulate, 0u, features_device) != 0 ||
        dc_set_mem(c->accumulate, 1u, router_inputs_device) != 0 ||
        dc_set_mem(c->accumulate, 2u, c->reset_before) != 0 ||
        dc_set_mem(c->accumulate, 3u, c->close_before) != 0 ||
        dc_set_mem(c->accumulate, 4u, c->close_after) != 0 ||
        dc_set_mem(c->accumulate, 5u, state->device_accumulator) != 0 ||
        dc_set_mem(c->accumulate, 6u, c->cell_features) != 0 ||
        dc_set_mem(c->accumulate, 7u, c->cell_scan_decay_logit) != 0 ||
        dc_set_mem(c->accumulate, 8u, c->cell_prediction_gain) != 0 ||
        dc_set_mem(c->accumulate, 9u, c->cell_novelty_gain) != 0 ||
        dc_set_u32(c->accumulate, 10u, n) != 0 ||
        dc_set_u32(c->accumulate, 11u, (uint32_t)cell_capacity) != 0 ||
        dc_round(c->ctx, c->feature_width, &local, &global) != 0 ||
        ama10_ocl_launch_1d(c->ctx, c->accumulate, global, local) != 0 ||
        ama10_ocl_finish(c->ctx) != 0) return -7;
    if (cells_out_values && host_cell_features &&
            ama10_ocl_d2h(c->ctx, host_cell_features,
            c->cell_features, 0u,
            cells_out_values * sizeof(float)) != 0) return -8;
    dc_scalar_to_state(&next, state);
    if (out_cell_features_device) *out_cell_features_device = c->cell_features;
    dc_write_route_outputs(n, p, learned_after, forced_before, probabilities,
                           boundaries_after, forced_boundaries_before);
    *out_cell_count = cell_count;
    return 0;
}

int ama10_core_dynamic_cells_forward_opencl(
    ama10_core_dynamic_cells_t *c,
    ama10_core_dynamic_cell_state_t *state,
    const ama10_core_dynamic_router_params_t *params,
    const ama10_core_dynamic_cell_input_t *in,
    int finalize, float *cell_features, size_t cell_capacity,
    ama10_core_dynamic_cell_span_t *spans, size_t span_capacity,
    float *probabilities, uint8_t *boundaries_after,
    uint8_t *forced_boundaries_before, uint32_t *out_cell_count) {
    if (!in) return -1;
    return dc_forward_opencl_buffers(c, state, params, in, NULL, NULL, 1,
        NULL, NULL, finalize, cell_features, cell_capacity, NULL, spans, span_capacity,
        probabilities, boundaries_after, forced_boundaries_before,
        out_cell_count);
}

int ama10_core_dynamic_cells_forward_opencl_device(
    ama10_core_dynamic_cells_t *c,
    ama10_core_dynamic_cell_state_t *state,
    const ama10_core_dynamic_router_params_t *params,
    const ama10_core_dynamic_cell_input_t *in,
    ama10_cl_mem_t features_device,
    ama10_cl_mem_t router_inputs_device,
    int finalize, ama10_cl_mem_t *cell_features_device,
    ama10_core_dynamic_cell_span_t *spans, size_t span_capacity,
    float *probabilities, uint8_t *boundaries_after,
    uint8_t *forced_boundaries_before, uint32_t *out_cell_count) {
    if (!cell_features_device || !in) return -1;
    *cell_features_device = NULL;
    return dc_forward_opencl_buffers(c, state, params, in, features_device,
        router_inputs_device, 0, NULL, NULL, finalize, NULL,
        c && c->initialized ? (size_t)c->max_events + 1u : 0u,
        cell_features_device, spans, span_capacity, probabilities,
        boundaries_after, forced_boundaries_before, out_cell_count);
}

int ama10_core_dynamic_cells_forward_partition_opencl_device(
    ama10_core_dynamic_cells_t *c,
    ama10_core_dynamic_cell_state_t *state,
    const ama10_core_dynamic_router_params_t *params,
    const ama10_core_dynamic_cell_input_t *in,
    ama10_cl_mem_t features_device,
    ama10_cl_mem_t router_inputs_device,
    const uint8_t *partition_after,
    const uint8_t *partition_forced_before,
    int finalize,
    ama10_cl_mem_t *cell_features_device,
    ama10_core_dynamic_cell_span_t *spans,
    size_t span_capacity,
    uint32_t *out_cell_count) {
    if (!c || !c->initialized || !in || !partition_after ||
        !partition_forced_before || !out_cell_count ||
        in->event_count > c->max_events) return -1;
    if (!cell_features_device) return -1;
    *cell_features_device = NULL;
    return dc_forward_opencl_buffers(c, state, params, in, features_device,
        router_inputs_device, 0, partition_after, partition_forced_before,
        finalize, NULL, (size_t)c->max_events + 1u,
        cell_features_device, spans, span_capacity, NULL, NULL, NULL,
        out_cell_count);
}

static int dc_pool_prepare(
    uint32_t n, uint64_t event_offset, const uint8_t *boundaries_after,
    const uint8_t *forced_before, const ama10_core_dynamic_cell_span_t *spans,
    uint32_t cell_count, uint64_t initial_open_count, uint32_t *cell_index,
    float *inverse_span,
    float *initial_cotangent, const float *d_cell_features,
    const float *d_open_after, uint32_t *initial_cell_index) {
    uint64_t event_end;
    int saw_open_suffix = 0;
    if (!n || !boundaries_after || !forced_before || (cell_count && !spans) ||
        !d_open_after || !cell_index ||
        !inverse_span || !initial_cotangent ||
        n > UINT64_MAX - event_offset) return -1;
    if (initial_cell_index) *initial_cell_index = DC_NO_CELL;
    event_end = event_offset + n;
    for (uint32_t t = 0u; t < n; ++t) {
        cell_index[t] = DC_NO_CELL;
        inverse_span[t] = 0.0f;
        if (boundaries_after[t] > 1u || forced_before[t] > 1u) return -2;
    }
    for (uint32_t c = 0u; c < cell_count; ++c) {
        uint64_t span_end;
        uint64_t lo, hi;
        if (!spans[c].event_count ||
            spans[c].event_count > UINT64_MAX - spans[c].first_event_offset ||
            (c && (spans[c].first_event_offset <
                   spans[c - 1u].first_event_offset +
                   spans[c - 1u].event_count))) return -3;
        span_end = spans[c].first_event_offset + spans[c].event_count;
        if (c && spans[c].cell_id <= spans[c - 1u].cell_id) return -3;
        if (d_cell_features) {
            for (uint32_t d = 0u; d < DC_D; ++d)
                if (!isfinite(d_cell_features[(size_t)c * DC_D + d]))
                    return -4;
        }
        if (span_end <= event_offset || spans[c].first_event_offset >= event_end)
            continue;
        lo = spans[c].first_event_offset > event_offset ?
             spans[c].first_event_offset : event_offset;
        hi = span_end < event_end ? span_end : event_end;
        for (uint64_t e = lo; e < hi; ++e) {
            uint32_t t = (uint32_t)(e - event_offset);
            if (cell_index[t] != DC_NO_CELL) return -3;
            if (saw_open_suffix) return -3;
            cell_index[t] = c;
            inverse_span[t] = 1.0f / (float)spans[c].event_count;
        }
    }
    for (uint32_t t = 0u; t < n; ++t) {
        if (cell_index[t] == DC_NO_CELL) saw_open_suffix = 1;
        else if (saw_open_suffix) return -3;
    }
    for (uint32_t d = 0u; d < DC_D; ++d) initial_cotangent[d] = 0.0f;
    if (initial_open_count) {
        int found = 0;
        for (uint32_t c = 0u; c < cell_count; ++c) {
            uint64_t end = spans[c].first_event_offset + spans[c].event_count;
            if (spans[c].first_event_offset < event_offset &&
                end >= event_offset) {
                found = 1;
                if (end <= event_end) {
                    if (d_cell_features) {
                        float inv = 1.0f / (float)spans[c].event_count;
                        for (uint32_t d = 0u; d < DC_D; ++d)
                            initial_cotangent[d] =
                                d_cell_features[(size_t)c * DC_D + d] * inv;
                    } else if (initial_cell_index) {
                        *initial_cell_index = c;
                    }
                } else {
                    memcpy(initial_cotangent, d_open_after,
                           DC_D * sizeof(float));
                }
                break;
            }
        }
        if (!found) memcpy(initial_cotangent, d_open_after,
                           DC_D * sizeof(float));
    }
    for (uint32_t d = 0u; d < DC_D; ++d)
        if (!isfinite(d_open_after[d]) || !isfinite(initial_cotangent[d]))
            return -4;
    return 0;
}

int ama10_core_dynamic_cells_pool_vjp_cpu(
    uint32_t n, uint64_t event_offset, const float *features,
    const uint8_t *boundaries_after, const uint8_t *forced_before,
    const ama10_core_dynamic_cell_span_t *spans, uint32_t cell_count,
    const float *d_cell_features,
    const float *initial_open_sum, uint64_t initial_open_count,
    const float *d_open_after, float *d_features, float *d_boundary_after,
    float *d_open_before) {
    uint32_t *cell_index = NULL;
    float *inverse_span = NULL;
    size_t event_values;
    int rc = -1;
    if (!n || !features || !boundaries_after || !forced_before || !d_open_after ||
        !d_features || !d_boundary_after || !d_open_before ||
        (cell_count && (!spans || !d_cell_features)) ||
        (initial_open_count && !initial_open_sum) ||
        dc_mul_size(n, DC_D, &event_values) != 0 ||
        event_values > SIZE_MAX / sizeof(float)) return -1;
    cell_index = (uint32_t *)malloc((size_t)n * sizeof(uint32_t));
    inverse_span = (float *)malloc((size_t)n * sizeof(float));
    if (!cell_index || !inverse_span) goto cleanup;
    if (dc_pool_prepare(n, event_offset, boundaries_after, forced_before,
            spans, cell_count, initial_open_count, cell_index, inverse_span,
            d_open_before, d_cell_features, d_open_after, NULL) != 0)
        goto cleanup;
    for (size_t i = 0u; i < event_values; ++i)
        if (!isfinite(features[i])) goto cleanup;
    if (initial_open_count) {
        for (uint32_t d = 0u; d < DC_D; ++d)
            if (!isfinite(initial_open_sum[d])) goto cleanup;
    } else {
        memset(d_open_before, 0, DC_D * sizeof(float));
    }
    {
        float acc[DC_D];
        if (initial_open_count) memcpy(acc, initial_open_sum, sizeof(acc));
        else memset(acc, 0, sizeof(acc));
        for (uint32_t t = 0u; t < n; ++t) {
            uint32_t ci = cell_index[t];
            double gate = 0.0;
            if (forced_before[t]) memset(acc, 0, sizeof(acc));
            for (uint32_t d = 0u; d < DC_D; ++d) {
                size_t out_ix = (size_t)t * DC_D + d;
                float g = ci != DC_NO_CELL ?
                    d_cell_features[(size_t)ci * DC_D + d] * inverse_span[t] :
                    d_open_after[d];
                d_features[out_ix] = g;
                acc[d] += features[out_ix];
                gate += (double)g * acc[d];
            }
            d_boundary_after[t] = (float)gate;
            if (boundaries_after[t]) memset(acc, 0, sizeof(acc));
        }
    }
    rc = 0;
cleanup:
    free(cell_index); free(inverse_span);
    return rc;
}

int ama10_core_dynamic_cells_pool_vjp_opencl(
    ama10_core_dynamic_cells_t *c, uint32_t n, uint64_t event_offset,
    const float *features, const uint8_t *boundaries_after,
    const uint8_t *forced_before,
    const ama10_core_dynamic_cell_span_t *spans, uint32_t cell_count,
    const float *d_cell_features,
    const float *initial_open_sum, uint64_t initial_open_count,
    const float *d_open_after, float *d_features, float *d_boundary_after,
    float *d_open_before) {
    uint32_t *cell_index = NULL, *boundaries_u32 = NULL, *forced_u32 = NULL;
    float *inverse_span = NULL, *initial_cotangent = NULL;
    size_t local, global, local_reduce, global_reduce, values;
    int rc = -1;
    if (!c || !c->initialized || !n || n > c->max_events || !features ||
        !boundaries_after || !forced_before || !d_open_after || !d_features ||
        !d_boundary_after || !d_open_before ||
        (cell_count && (!spans || !d_cell_features)) ||
        (initial_open_count && !initial_open_sum) ||
        cell_count > c->max_events + 1u ||
        dc_mul_size(n, DC_D, &values) != 0) return -1;
    cell_index = (uint32_t *)malloc((size_t)n * sizeof(uint32_t));
    boundaries_u32 = (uint32_t *)malloc((size_t)n * sizeof(uint32_t));
    forced_u32 = (uint32_t *)malloc((size_t)n * sizeof(uint32_t));
    inverse_span = (float *)malloc((size_t)n * sizeof(float));
    initial_cotangent = (float *)malloc(DC_D * sizeof(float));
    if (!cell_index || !boundaries_u32 || !forced_u32 ||
        !inverse_span || !initial_cotangent) goto cleanup;
    if (dc_pool_prepare(n, event_offset, boundaries_after, forced_before,
            spans, cell_count, initial_open_count, cell_index, inverse_span,
            initial_cotangent, d_cell_features, d_open_after, NULL) != 0)
        goto cleanup;
    for (uint32_t t = 0u; t < n; ++t) {
        boundaries_u32[t] = boundaries_after[t];
        forced_u32[t] = forced_before[t];
    }
    for (size_t i = 0u; i < values; ++i)
        if (!isfinite(features[i])) goto cleanup;
    for (uint32_t d = 0u; d < DC_D; ++d) {
        if (!isfinite(d_open_after[d]) ||
            (initial_open_count && !isfinite(initial_open_sum[d]))) goto cleanup;
    }
    if (!initial_open_count) memset(initial_cotangent, 0, DC_D * sizeof(float));
    memcpy(d_open_before, initial_cotangent, DC_D * sizeof(float));
    if (ama10_ocl_h2d(c->ctx, c->features, 0u, features,
            values * sizeof(float)) != 0 ||
        ama10_ocl_h2d(c->ctx, c->boundaries, 0u, boundaries_u32,
            (size_t)n * sizeof(uint32_t)) != 0 ||
        ama10_ocl_h2d(c->ctx, c->forced_boundaries, 0u, forced_u32,
            (size_t)n * sizeof(uint32_t)) != 0 ||
        ama10_ocl_h2d(c->ctx, c->pool_cell_index, 0u, cell_index,
            (size_t)n * sizeof(uint32_t)) != 0 ||
        ama10_ocl_h2d(c->ctx, c->pool_inverse_span, 0u, inverse_span,
            (size_t)n * sizeof(float)) != 0 ||
        (cell_count &&
         (ama10_ocl_h2d(c->ctx, c->pool_cell_gradient, 0u, d_cell_features,
              (size_t)cell_count * DC_D * sizeof(float)) != 0)) ||
        ama10_ocl_h2d(c->ctx, c->pool_initial_accumulator, 0u,
            initial_open_count ? initial_open_sum : initial_cotangent,
            DC_D * sizeof(float)) != 0 ||
        ama10_ocl_h2d(c->ctx, c->pool_open_cotangent, 0u, d_open_after,
            DC_D * sizeof(float)) != 0) goto cleanup;
    if (dc_set_mem(c->pool_scan_vjp, 0u, c->features) != 0 ||
        dc_set_mem(c->pool_scan_vjp, 1u, c->boundaries) != 0 ||
        dc_set_mem(c->pool_scan_vjp, 2u, c->forced_boundaries) != 0 ||
        dc_set_mem(c->pool_scan_vjp, 3u, c->pool_cell_index) != 0 ||
        dc_set_mem(c->pool_scan_vjp, 4u, c->pool_inverse_span) != 0 ||
        dc_set_mem(c->pool_scan_vjp, 5u, c->pool_cell_gradient) != 0 ||
        dc_set_mem(c->pool_scan_vjp, 6u, c->pool_initial_accumulator) != 0 ||
        dc_set_mem(c->pool_scan_vjp, 7u, c->pool_open_cotangent) != 0 ||
        dc_set_mem(c->pool_scan_vjp, 8u, c->pool_feature_gradient) != 0 ||
        dc_set_mem(c->pool_scan_vjp, 9u, c->pool_gate_parts) != 0 ||
        dc_set_u32(c->pool_scan_vjp, 10u, n) != 0 ||
        dc_set_u32(c->pool_scan_vjp, 11u, cell_count) != 0 ||
        dc_round(c->ctx, DC_D, &local, &global) != 0 ||
        ama10_ocl_launch_1d(c->ctx, c->pool_scan_vjp, global, local) != 0 ||
        dc_set_mem(c->pool_reduce_vjp, 0u, c->pool_gate_parts) != 0 ||
        dc_set_mem(c->pool_reduce_vjp, 1u, c->pool_boundary_gradient) != 0 ||
        dc_set_u32(c->pool_reduce_vjp, 2u, n) != 0 ||
        dc_round(c->ctx, n, &local_reduce, &global_reduce) != 0 ||
        ama10_ocl_launch_1d(c->ctx, c->pool_reduce_vjp,
                            global_reduce, local_reduce) != 0 ||
        ama10_ocl_finish(c->ctx) != 0 ||
        ama10_ocl_d2h(c->ctx, d_features, c->pool_feature_gradient, 0u,
            values * sizeof(float)) != 0 ||
        ama10_ocl_d2h(c->ctx, d_boundary_after, c->pool_boundary_gradient, 0u,
            (size_t)n * sizeof(float)) != 0) goto cleanup;
    rc = 0;
cleanup:
    free(cell_index); free(boundaries_u32);
    free(forced_u32); free(inverse_span); free(initial_cotangent);
    return rc;
}

int ama10_core_dynamic_cells_pool_vjp_opencl_device(
    ama10_core_dynamic_cells_t *c, uint32_t n, uint64_t event_offset,
    ama10_cl_mem_t features_device, const uint8_t *boundaries_after,
    const uint8_t *forced_before,
    const ama10_core_dynamic_cell_span_t *spans, uint32_t cell_count,
    ama10_cl_mem_t d_cell_features_device,
    const float *initial_open_sum, uint64_t initial_open_count,
    const float *d_open_after, ama10_cl_mem_t *d_features_device,
    float *d_boundary_after, float *d_open_before) {
    uint32_t *cell_index = NULL, *boundaries_u32 = NULL, *forced_u32 = NULL;
    float *inverse_span = NULL, *initial_cotangent = NULL;
    size_t local, global, local_reduce, global_reduce, values, value_bytes;
    size_t cell_values, cell_bytes;
    uint32_t initial_cell_index = DC_NO_CELL;
    ama10_cl_mem_t cell_gradient_device;
    int rc = -1;
    if (d_features_device) *d_features_device = NULL;
    if (!c || !c->initialized || !n || n > c->max_events ||
        !features_device || !boundaries_after || !forced_before ||
        !d_open_after || !d_features_device || !d_boundary_after ||
        !d_open_before || (cell_count && (!spans || !d_cell_features_device)) ||
        (initial_open_count && !initial_open_sum) ||
        cell_count > c->max_events + 1u ||
        dc_mul_size((size_t)n, DC_D, &values) != 0 ||
        dc_mul_size(values, sizeof(float), &value_bytes) != 0 ||
        dc_mul_size((size_t)cell_count, DC_D, &cell_values) != 0 ||
        dc_mul_size(cell_values, sizeof(float), &cell_bytes) != 0 ||
        !dc_buffer_ok(c->ctx, features_device, value_bytes) ||
        (cell_count && !dc_buffer_ok(c->ctx, d_cell_features_device,
                                     cell_bytes))) return -1;
    cell_gradient_device = cell_count ? d_cell_features_device :
                                       c->pool_cell_gradient;
    cell_index = (uint32_t *)malloc((size_t)n * sizeof(uint32_t));
    boundaries_u32 = (uint32_t *)malloc((size_t)n * sizeof(uint32_t));
    forced_u32 = (uint32_t *)malloc((size_t)n * sizeof(uint32_t));
    inverse_span = (float *)malloc((size_t)n * sizeof(float));
    initial_cotangent = (float *)malloc(DC_D * sizeof(float));
    if (!cell_index || !boundaries_u32 || !forced_u32 ||
        !inverse_span || !initial_cotangent) goto cleanup;
    if (dc_pool_prepare(n, event_offset, boundaries_after, forced_before,
            spans, cell_count, initial_open_count, cell_index, inverse_span,
            initial_cotangent, NULL, d_open_after,
            &initial_cell_index) != 0) goto cleanup;
    for (uint32_t t = 0u; t < n; ++t) {
        boundaries_u32[t] = boundaries_after[t];
        forced_u32[t] = forced_before[t];
    }
    for (uint32_t d = 0u; d < DC_D; ++d) {
        if (!isfinite(d_open_after[d]) ||
            (initial_open_count && !isfinite(initial_open_sum[d])))
            goto cleanup;
    }
    if (initial_cell_index == DC_NO_CELL)
        memcpy(d_open_before, initial_cotangent, DC_D * sizeof(float));
    if (ama10_ocl_h2d(c->ctx, c->boundaries, 0u, boundaries_u32,
            (size_t)n * sizeof(uint32_t)) != 0 ||
        ama10_ocl_h2d(c->ctx, c->forced_boundaries, 0u, forced_u32,
            (size_t)n * sizeof(uint32_t)) != 0 ||
        ama10_ocl_h2d(c->ctx, c->pool_cell_index, 0u, cell_index,
            (size_t)n * sizeof(uint32_t)) != 0 ||
        ama10_ocl_h2d(c->ctx, c->pool_inverse_span, 0u, inverse_span,
            (size_t)n * sizeof(float)) != 0 ||
        ama10_ocl_h2d(c->ctx, c->pool_initial_accumulator, 0u,
            initial_open_count ? initial_open_sum : initial_cotangent,
            DC_D * sizeof(float)) != 0 ||
        ama10_ocl_h2d(c->ctx, c->pool_open_cotangent, 0u, d_open_after,
            DC_D * sizeof(float)) != 0) goto cleanup;
    if (dc_set_mem(c->pool_scan_vjp, 0u, features_device) != 0 ||
        dc_set_mem(c->pool_scan_vjp, 1u, c->boundaries) != 0 ||
        dc_set_mem(c->pool_scan_vjp, 2u, c->forced_boundaries) != 0 ||
        dc_set_mem(c->pool_scan_vjp, 3u, c->pool_cell_index) != 0 ||
        dc_set_mem(c->pool_scan_vjp, 4u, c->pool_inverse_span) != 0 ||
        dc_set_mem(c->pool_scan_vjp, 5u, cell_gradient_device) != 0 ||
        dc_set_mem(c->pool_scan_vjp, 6u, c->pool_initial_accumulator) != 0 ||
        dc_set_mem(c->pool_scan_vjp, 7u, c->pool_open_cotangent) != 0 ||
        dc_set_mem(c->pool_scan_vjp, 8u, c->pool_feature_gradient) != 0 ||
        dc_set_mem(c->pool_scan_vjp, 9u, c->pool_gate_parts) != 0 ||
        dc_set_u32(c->pool_scan_vjp, 10u, n) != 0 ||
        dc_set_u32(c->pool_scan_vjp, 11u, cell_count) != 0 ||
        dc_round(c->ctx, DC_D, &local, &global) != 0 ||
        ama10_ocl_launch_1d(c->ctx, c->pool_scan_vjp, global, local) != 0 ||
        dc_set_mem(c->pool_reduce_vjp, 0u, c->pool_gate_parts) != 0 ||
        dc_set_mem(c->pool_reduce_vjp, 1u, c->pool_boundary_gradient) != 0 ||
        dc_set_u32(c->pool_reduce_vjp, 2u, n) != 0 ||
        dc_round(c->ctx, n, &local_reduce, &global_reduce) != 0 ||
        ama10_ocl_launch_1d(c->ctx, c->pool_reduce_vjp, global_reduce,
                            local_reduce) != 0 ||
        ama10_ocl_finish(c->ctx) != 0 ||
        ama10_ocl_d2h(c->ctx, d_boundary_after, c->pool_boundary_gradient,
            0u, (size_t)n * sizeof(float)) != 0) goto cleanup;
    if (initial_cell_index != DC_NO_CELL) {
        size_t row_offset;
        if (dc_mul_size((size_t)initial_cell_index, DC_D, &row_offset) != 0 ||
            dc_mul_size(row_offset, sizeof(float), &row_offset) != 0 ||
            ama10_ocl_d2h(c->ctx, d_open_before, d_cell_features_device,
                row_offset, DC_D * sizeof(float)) != 0) goto cleanup;
        {
            float inv = 1.0f / (float)spans[initial_cell_index].event_count;
            for (uint32_t d = 0u; d < DC_D; ++d) {
                d_open_before[d] *= inv;
                if (!isfinite(d_open_before[d])) goto cleanup;
            }
        }
    }
    *d_features_device = c->pool_feature_gradient;
    rc = 0;
cleanup:
    free(cell_index); free(boundaries_u32); free(forced_u32);
    free(inverse_span); free(initial_cotangent);
    return rc;
}

static int dc_scan_prepare(uint32_t n, uint64_t event_offset,
    const uint8_t *boundaries, const uint8_t *forced,
    const ama10_core_dynamic_cell_span_t *spans, uint32_t cells,
    uint64_t initial_count, uint32_t *cell_index, uint32_t *close_event,
    uint32_t *pending_initial_cell) {
    uint64_t event_end;
    if (!n || !boundaries || !forced || (cells && !spans) || !cell_index ||
        !close_event || !pending_initial_cell || n > UINT64_MAX - event_offset)
        return -1;
    *pending_initial_cell = DC_NO_CELL;
    event_end = event_offset + n;
    for (uint32_t t = 0u; t < n; ++t) {
        cell_index[t] = DC_NO_CELL;
        close_event[t] = 0u;
        if (boundaries[t] > 1u || forced[t] > 1u) return -2;
    }
    for (uint32_t c = 0u; c < cells; ++c) {
        const ama10_core_dynamic_cell_span_t *s = &spans[c];
        uint64_t end, lo, hi;
        if (!s->event_count || s->event_count > UINT64_MAX-s->first_event_offset ||
            (c && (s->first_event_offset < spans[c-1u].first_event_offset +
                    spans[c-1u].event_count || s->cell_id <= spans[c-1u].cell_id)) ||
            (s->first_event_offset < event_offset &&
             s->first_event_offset + s->event_count > event_offset && !initial_count))
            return -3;
        end = s->first_event_offset + s->event_count;
        if (initial_count && s->first_event_offset < event_offset &&
            end <= event_offset && *pending_initial_cell == DC_NO_CELL)
            *pending_initial_cell = c;
        if (end <= event_offset || s->first_event_offset >= event_end) continue;
        lo = s->first_event_offset > event_offset ? s->first_event_offset : event_offset;
        hi = end < event_end ? end : event_end;
        for (uint64_t e = lo; e < hi; ++e) {
            uint32_t t = (uint32_t)(e - event_offset);
            if (cell_index[t] != DC_NO_CELL) return -4;
            cell_index[t] = c;
        }
        if (end > event_offset && end <= event_end)
            close_event[(uint32_t)(end - event_offset - 1u)] = 1u;
    }
    return 0;
}

int ama10_core_dynamic_cells_scan_vjp_cpu(
    uint32_t n, uint64_t event_offset, const float *features,
    const float *router_inputs,
    const ama10_core_dynamic_router_params_t *params,
    const uint8_t *boundaries, const uint8_t *forced,
    const ama10_core_dynamic_cell_span_t *spans, uint32_t cell_count,
    const float *d_cell, const float *initial_open_state,
    uint64_t initial_open_count, const float *d_open_after,
    float *d_features, float *d_router_inputs, float *d_boundary,
    float *d_open_before,
    ama10_core_dynamic_router_gradient_t *parameter_gradient) {
    uint32_t *cell_index = NULL, *close_event = NULL, pending_cell;
    float *tape = NULL;
    size_t values;
    int rc = -1;
    if (!n || !features || !router_inputs || !dc_params_valid(params) ||
        !boundaries || !forced || (cell_count && (!spans || !d_cell)) ||
        (initial_open_count && !initial_open_state) || !d_open_after ||
        !d_features || !d_router_inputs || !d_boundary || !d_open_before ||
        !parameter_gradient || dc_mul_size(n, DC_D, &values) != 0 ||
        values > SIZE_MAX / sizeof(float)) return -1;
    cell_index = (uint32_t *)malloc((size_t)n * sizeof(uint32_t));
    close_event = (uint32_t *)malloc((size_t)n * sizeof(uint32_t));
    tape = (float *)malloc(values * sizeof(float));
    if (!cell_index || !close_event || !tape ||
        dc_scan_prepare(n, event_offset, boundaries, forced, spans, cell_count,
            initial_open_count, cell_index, close_event, &pending_cell) != 0)
        goto cleanup;
    memset(d_boundary, 0, (size_t)n * sizeof(float));
    memset(d_open_before, 0, DC_D * sizeof(float));
    for (size_t i = 0u; i < values; ++i)
        if (!isfinite(features[i])) goto cleanup;
    for (size_t i = 0u; i < (size_t)n * DC_I; ++i)
        if (!isfinite(router_inputs[i])) goto cleanup;
    for (uint32_t d = 0u; d < DC_D; ++d) {
        float alpha = dc_sigmoid(params->cell_scan_decay_logit[d]);
        float state = initial_open_count ? initial_open_state[d] : 0.0f;
        if (!isfinite(d_open_after[d]) ||
            (initial_open_count && !isfinite(state))) goto cleanup;
        for (uint32_t t = 0u; t < n; ++t) {
            size_t xo = (size_t)t * DC_D + d;
            size_t ro = (size_t)t * DC_I;
            float z;
            if (forced[t]) state = 0.0f;
            z = features[xo] +
                params->cell_prediction_gain[d] * router_inputs[ro + d] +
                params->cell_novelty_gain[d] * router_inputs[ro + DC_D + d];
            state = alpha * state + (1.0f - alpha) * z;
            tape[xo] = state;
            if (boundaries[t]) state = 0.0f;
        }
    }
    {
        const int tail_open = cell_index[n - 1u] == DC_NO_CELL;
        for (uint32_t d = 0u; d < DC_D; ++d) {
            float alpha = dc_sigmoid(params->cell_scan_decay_logit[d]);
            float gp = params->cell_prediction_gain[d];
            float gn = params->cell_novelty_gain[d];
            float g = tail_open ? d_open_after[d] : 0.0f;
            double gd = 0.0, ggp = 0.0, ggn = 0.0;
            for (uint32_t rev = n; rev > 0u; --rev) {
                uint32_t t = rev - 1u;
                size_t xo = (size_t)t * DC_D + d;
                size_t ro = (size_t)t * DC_I;
                uint32_t ci = cell_index[t];
                float prev, z, dz, q = tape[xo];
                if (t + 1u < n && (boundaries[t] || forced[t + 1u])) g = 0.0f;
                if (close_event[t] && ci < cell_count)
                    g += d_cell[(size_t)ci * DC_D + d];
                if (forced[t]) prev = 0.0f;
                else if (t == 0u) prev = initial_open_count ? initial_open_state[d] : 0.0f;
                else prev = (boundaries[t - 1u] ? 0.0f : tape[xo - DC_D]);
                z = features[xo] + gp * router_inputs[ro + d] +
                    gn * router_inputs[ro + DC_D + d];
                dz = (1.0f - alpha) * g;
                d_features[xo] = dz;
                d_router_inputs[ro + d] = gp * dz;
                d_router_inputs[ro + DC_D + d] = gn * dz;
                gd += (double)g * (double)(prev - z) * alpha * (1.0f - alpha);
                ggp += (double)dz * router_inputs[ro + d];
                ggn += (double)dz * router_inputs[ro + DC_D + d];
                if (boundaries[t] && close_event[t] && ci < cell_count)
                    d_boundary[t] += d_cell[(size_t)ci * DC_D + d] * q;
                g *= alpha;
                if (forced[t]) g = 0.0f;
                if (t == 0u && initial_open_count) d_open_before[d] = g;
            }
            parameter_gradient->cell_scan_decay_logit[d] += (float)gd;
            parameter_gradient->cell_prediction_gain[d] += (float)ggp;
            parameter_gradient->cell_novelty_gain[d] += (float)ggn;
        }
        if (pending_cell != DC_NO_CELL && initial_open_count) {
            for (uint32_t d = 0u; d < DC_D; ++d)
                d_open_before[d] += d_cell[(size_t)pending_cell * DC_D + d];
        }
    }
    rc = 0;
cleanup:
    free(cell_index); free(close_event); free(tape);
    return rc;
}

int ama10_core_dynamic_cells_scan_vjp_opencl_device(
    ama10_core_dynamic_cells_t *c, uint32_t n, uint64_t event_offset,
    ama10_cl_mem_t features_device, ama10_cl_mem_t router_inputs_device,
    const ama10_core_dynamic_router_params_t *params,
    const uint8_t *boundaries, const uint8_t *forced,
    const ama10_core_dynamic_cell_span_t *spans, uint32_t cell_count,
    ama10_cl_mem_t d_cell_device, const float *initial_open_state,
    uint64_t initial_open_count, const float *d_open_after,
    ama10_cl_mem_t *d_features_device, ama10_cl_mem_t *d_router_device,
    float *d_boundary, float *d_open_before,
    ama10_core_dynamic_router_gradient_t *parameter_gradient) {
    uint32_t *cell_index = NULL, *close_event = NULL;
    uint32_t *b32 = NULL, *f32 = NULL, pending_cell = DC_NO_CELL;
    float initial[DC_D], scan_gradient[4u * DC_D];
    size_t nfeat, feature_bytes, router_bytes, cell_bytes;
    size_t local, global, reduce_local, reduce_global;
    int tail_open, rc = -1;
    if (d_features_device) *d_features_device = NULL;
    if (d_router_device) *d_router_device = NULL;
    if (!c || !c->initialized || !n || n > c->max_events ||
        !features_device || !router_inputs_device || !params ||
        !dc_params_valid(params) || !boundaries || !forced ||
        (cell_count && (!spans || !d_cell_device)) ||
        (initial_open_count && !initial_open_state) || !d_open_after ||
        !d_features_device || !d_router_device || !d_boundary ||
        !d_open_before || !parameter_gradient ||
        dc_mul_size((size_t)n, DC_D, &nfeat) != 0 ||
        dc_mul_size(nfeat, sizeof(float), &feature_bytes) != 0 ||
        dc_mul_size((size_t)n, DC_I * sizeof(float), &router_bytes) != 0 ||
        dc_mul_size((size_t)cell_count, DC_D * sizeof(float), &cell_bytes) != 0 ||
        !dc_buffer_ok(c->ctx, features_device, feature_bytes) ||
        !dc_buffer_ok(c->ctx, router_inputs_device, router_bytes) ||
        (cell_count && !dc_buffer_ok(c->ctx, d_cell_device, cell_bytes))) return -1;
    cell_index = (uint32_t *)malloc((size_t)n * sizeof(uint32_t));
    close_event = (uint32_t *)malloc((size_t)n * sizeof(uint32_t));
    b32 = (uint32_t *)malloc((size_t)n * sizeof(uint32_t));
    f32 = (uint32_t *)malloc((size_t)n * sizeof(uint32_t));
    if (!cell_index || !close_event || !b32 || !f32 ||
        dc_scan_prepare(n, event_offset, boundaries, forced, spans, cell_count,
            initial_open_count, cell_index, close_event, &pending_cell) != 0)
        goto cleanup;
    tail_open = cell_index[n - 1u] == DC_NO_CELL;
    for (uint32_t t = 0u; t < n; ++t) {
        b32[t] = boundaries[t];
        f32[t] = forced[t];
    }
    if (initial_open_count) memcpy(initial, initial_open_state, sizeof(initial));
    else memset(initial, 0, sizeof(initial));
    if (dc_upload_params(c, params) != 0 ||
        ama10_ocl_h2d(c->ctx, c->boundaries, 0u, b32,
            (size_t)n * sizeof(uint32_t)) != 0 ||
        ama10_ocl_h2d(c->ctx, c->forced_boundaries, 0u, f32,
            (size_t)n * sizeof(uint32_t)) != 0 ||
        ama10_ocl_h2d(c->ctx, c->scan_cell_index, 0u, cell_index,
            (size_t)n * sizeof(uint32_t)) != 0 ||
        ama10_ocl_h2d(c->ctx, c->scan_close_event, 0u, close_event,
            (size_t)n * sizeof(uint32_t)) != 0 ||
        ama10_ocl_h2d(c->ctx, c->pool_initial_accumulator, 0u, initial,
            sizeof(initial)) != 0 ||
        ama10_ocl_h2d(c->ctx, c->pool_open_cotangent, 0u, d_open_after,
            sizeof(initial)) != 0 ||
        dc_round(c->ctx, DC_D, &local, &global) != 0) goto cleanup;
    if (dc_set_mem(c->scan_tape_forward, 0u, features_device) != 0 ||
        dc_set_mem(c->scan_tape_forward, 1u, router_inputs_device) != 0 ||
        dc_set_mem(c->scan_tape_forward, 2u, c->boundaries) != 0 ||
        dc_set_mem(c->scan_tape_forward, 3u, c->forced_boundaries) != 0 ||
        dc_set_mem(c->scan_tape_forward, 4u, c->pool_initial_accumulator) != 0 ||
        dc_set_mem(c->scan_tape_forward, 5u, c->cell_scan_decay_logit) != 0 ||
        dc_set_mem(c->scan_tape_forward, 6u, c->cell_prediction_gain) != 0 ||
        dc_set_mem(c->scan_tape_forward, 7u, c->cell_novelty_gain) != 0 ||
        dc_set_mem(c->scan_tape_forward, 8u, c->scan_tape) != 0 ||
        dc_set_u32(c->scan_tape_forward, 9u, n) != 0 ||
        dc_set_u32(c->scan_tape_forward, 10u, initial_open_count != 0u) != 0 ||
        ama10_ocl_launch_1d(c->ctx, c->scan_tape_forward, global, local) != 0)
        goto cleanup;
    if (dc_set_mem(c->scan_reverse_vjp, 0u, features_device) != 0 ||
        dc_set_mem(c->scan_reverse_vjp, 1u, router_inputs_device) != 0 ||
        dc_set_mem(c->scan_reverse_vjp, 2u, c->boundaries) != 0 ||
        dc_set_mem(c->scan_reverse_vjp, 3u, c->forced_boundaries) != 0 ||
        dc_set_mem(c->scan_reverse_vjp, 4u, c->scan_cell_index) != 0 ||
        dc_set_mem(c->scan_reverse_vjp, 5u, c->scan_close_event) != 0 ||
        dc_set_mem(c->scan_reverse_vjp, 6u, c->scan_tape) != 0 ||
        dc_set_mem(c->scan_reverse_vjp, 7u,
            cell_count ? d_cell_device : c->pool_cell_gradient) != 0 ||
        dc_set_mem(c->scan_reverse_vjp, 8u, c->pool_initial_accumulator) != 0 ||
        dc_set_mem(c->scan_reverse_vjp, 9u, c->pool_open_cotangent) != 0 ||
        dc_set_mem(c->scan_reverse_vjp, 10u, c->cell_scan_decay_logit) != 0 ||
        dc_set_mem(c->scan_reverse_vjp, 11u, c->cell_prediction_gain) != 0 ||
        dc_set_mem(c->scan_reverse_vjp, 12u, c->cell_novelty_gain) != 0 ||
        dc_set_mem(c->scan_reverse_vjp, 13u, c->pool_feature_gradient) != 0 ||
        dc_set_mem(c->scan_reverse_vjp, 14u, c->scan_router_gradient) != 0 ||
        dc_set_mem(c->scan_reverse_vjp, 15u, c->pool_gate_parts) != 0 ||
        dc_set_mem(c->scan_reverse_vjp, 16u, c->scan_parameter_gradient) != 0 ||
        dc_set_u32(c->scan_reverse_vjp, 17u, n) != 0 ||
        dc_set_u32(c->scan_reverse_vjp, 18u, cell_count) != 0 ||
        dc_set_u32(c->scan_reverse_vjp, 19u, initial_open_count != 0u) != 0 ||
        dc_set_u32(c->scan_reverse_vjp, 20u, tail_open != 0) != 0 ||
        ama10_ocl_launch_1d(c->ctx, c->scan_reverse_vjp, global, local) != 0 ||
        dc_set_mem(c->pool_reduce_vjp, 0u, c->pool_gate_parts) != 0 ||
        dc_set_mem(c->pool_reduce_vjp, 1u, c->pool_boundary_gradient) != 0 ||
        dc_set_u32(c->pool_reduce_vjp, 2u, n) != 0 ||
        dc_round(c->ctx, n, &reduce_local, &reduce_global) != 0 ||
        ama10_ocl_launch_1d(c->ctx, c->pool_reduce_vjp, reduce_global,
                            reduce_local) != 0 ||
        ama10_ocl_finish(c->ctx) != 0 ||
        ama10_ocl_d2h(c->ctx, d_boundary, c->pool_boundary_gradient, 0u,
            (size_t)n * sizeof(float)) != 0 ||
        ama10_ocl_d2h(c->ctx, scan_gradient, c->scan_parameter_gradient, 0u,
            sizeof(scan_gradient)) != 0) goto cleanup;
    for (uint32_t d = 0u; d < DC_D; ++d) {
        parameter_gradient->cell_scan_decay_logit[d] += scan_gradient[d];
        parameter_gradient->cell_prediction_gain[d] += scan_gradient[DC_D + d];
        parameter_gradient->cell_novelty_gain[d] += scan_gradient[2u * DC_D + d];
        d_open_before[d] = scan_gradient[3u * DC_D + d];
    }
    if (pending_cell != DC_NO_CELL && initial_open_count) {
        float pending[DC_D];
        if (ama10_ocl_d2h(c->ctx, pending,
                cell_count ? d_cell_device : c->pool_cell_gradient,
                (size_t)pending_cell * DC_D * sizeof(float), sizeof(pending)) != 0)
            goto cleanup;
        for (uint32_t d = 0u; d < DC_D; ++d) d_open_before[d] += pending[d];
    }
    *d_features_device = c->pool_feature_gradient;
    *d_router_device = c->scan_router_gradient;
    rc = 0;
cleanup:
    free(cell_index); free(close_event); free(b32); free(f32);
    return rc;
}

int ama10_core_dynamic_cells_add_router_input_gradients(
    ama10_core_dynamic_cells_t *c, uint32_t event_count,
    ama10_cl_mem_t route_gradient, ama10_cl_mem_t scan_gradient,
    ama10_cl_mem_t *out_sum) {
    size_t values, bytes, local, global;
    uint64_t n;
    if (out_sum) *out_sum = NULL;
    if (!c || !c->initialized || !event_count || event_count > c->max_events ||
        !route_gradient || !scan_gradient || !out_sum ||
        dc_mul_size((size_t)event_count, DC_I, &values) != 0 ||
        dc_mul_size(values, sizeof(float), &bytes) != 0 ||
        !dc_buffer_ok(c->ctx, route_gradient, bytes) ||
        !dc_buffer_ok(c->ctx, scan_gradient, bytes) ||
        dc_round(c->ctx, values, &local, &global) != 0) return -1;
    n = (uint64_t)values;
    if (dc_set_mem(c->add_router_gradient, 0u, route_gradient) != 0 ||
        dc_set_mem(c->add_router_gradient, 1u, scan_gradient) != 0 ||
        dc_set_mem(c->add_router_gradient, 2u, c->scan_router_sum) != 0 ||
        ama10_ocl_set_arg(c->add_router_gradient, 3u, sizeof(n), &n) != 0 ||
        ama10_ocl_launch_1d(c->ctx, c->add_router_gradient, global, local) != 0)
        return -2;
    *out_sum = c->scan_router_sum;
    return 0;
}

int ama10_core_dynamic_cells_route_vjp_cpu(
    uint32_t n, const float *x, const uint32_t *modalities,
    const float *probabilities, const float *boundary_after_cotangent,
    const ama10_core_dynamic_router_params_t *p,
    float *dx, ama10_core_dynamic_router_gradient_t *dg) {
    size_t values;
    if (!n || !x || !modalities || !probabilities ||
        !boundary_after_cotangent || !dc_params_valid(p) || !dx || !dg ||
        dc_mul_size((size_t)n, DC_I, &values) != 0 ||
        values > SIZE_MAX / sizeof(float)) return -1;
    memset(dx, 0, values * sizeof(float));
    memset(dg, 0, offsetof(ama10_core_dynamic_router_gradient_t,
                           cell_scan_decay_logit));
    for (uint32_t t = 0u; t < n; ++t) {
        uint32_t m = modalities[t];
        float h[DC_H], z;
        float dz;
        if (m >= DC_M || !isfinite(probabilities[t]) ||
            probabilities[t] < 0.0f || probabilities[t] > 1.0f ||
            !isfinite(boundary_after_cotangent[t])) return -2;
        z = p->modality_bias[m];
        for (uint32_t j = 0u; j < DC_H; ++j) {
            float a = p->hidden_bias[j];
            const float *w = p->input_weights[j];
            for (uint32_t k = 0u; k < DC_I; ++k) {
                float v = x[(size_t)t * DC_I + k];
                if (!isfinite(v)) return -2;
                a = fmaf(w[k], v, a);
            }
            h[j] = tanhf(a);
            z = fmaf(p->modality_weights[m][j], h[j], z);
        }
        dz = boundary_after_cotangent[t] * probabilities[t] *
             (1.0f - probabilities[t]);
        dg->modality_bias[m] += dz;
        for (uint32_t j = 0u; j < DC_H; ++j) {
            float da = dz * p->modality_weights[m][j] *
                       (1.0f - h[j] * h[j]);
            dg->modality_weights[m][j] += dz * h[j];
            dg->hidden_bias[j] += da;
            for (uint32_t k = 0u; k < DC_I; ++k) {
                size_t ix = (size_t)t * DC_I + k;
                dg->input_weights[j][k] += da * x[ix];
                dx[ix] += da * p->input_weights[j][k];
            }
        }
    }
    return 0;
}

int ama10_core_dynamic_cells_route_vjp_opencl(
    ama10_core_dynamic_cells_t *c,
    uint32_t n, const float *x, const uint32_t *modalities,
    const float *probabilities, const float *boundary_after_cotangent,
    const ama10_core_dynamic_router_params_t *p,
    float *dx, ama10_core_dynamic_router_gradient_t *dg) {
    size_t local, global, input_values, total_params, total_work;
    int rc = -1;
    if (!c || !c->initialized || !n || n > c->max_events || !x ||
        !modalities || !probabilities || !boundary_after_cotangent ||
        !dc_params_valid(p) || !dx || !dg ||
        dc_mul_size((size_t)n, DC_I, &input_values) != 0 ||
        input_values > SIZE_MAX / sizeof(float)) return -1;
    total_params = AMA10_CORE_DYNAMIC_ROUTER_PARAM_COUNT;
    if (input_values > SIZE_MAX - total_params) return -1;
    total_work = input_values + total_params;
    for (uint32_t t = 0u; t < n; ++t) {
        if (modalities[t] >= DC_M ||
            !isfinite(probabilities[t]) || probabilities[t] < 0.0f ||
            probabilities[t] > 1.0f ||
            !isfinite(boundary_after_cotangent[t])) goto cleanup;
    }
    if (dc_upload_params(c, p) != 0 ||
        ama10_ocl_h2d(c->ctx, c->router_inputs, 0u, x,
            input_values * sizeof(float)) != 0 ||
        ama10_ocl_h2d(c->ctx, c->modalities, 0u, modalities,
            (size_t)n * sizeof(uint32_t)) != 0 ||
        ama10_ocl_h2d(c->ctx, c->probabilities, 0u, probabilities,
            (size_t)n * sizeof(float)) != 0 ||
        ama10_ocl_h2d(c->ctx, c->vjp_boundary_cotangent, 0u,
            boundary_after_cotangent,
            (size_t)n * sizeof(float)) != 0) goto cleanup;
    if (dc_set_mem(c->route, 0u, c->router_inputs) != 0 ||
        dc_set_mem(c->route, 1u, c->router_input_weights) != 0 ||
        dc_set_mem(c->route, 2u, c->router_hidden_bias) != 0 ||
        dc_set_mem(c->route, 3u, c->router_hidden) != 0 ||
        dc_set_u32(c->route, 4u, n) != 0 ||
        ama10_ocl_launch_2d(c->ctx, c->route, n, DC_H, 1u, 1u) != 0)
        goto cleanup;
    if (dc_set_mem(c->route_vjp, 0u, c->router_inputs) != 0 ||
        dc_set_mem(c->route_vjp, 1u, c->router_hidden) != 0 ||
        dc_set_mem(c->route_vjp, 2u, c->router_input_weights) != 0 ||
        dc_set_mem(c->route_vjp, 3u, c->router_modality_weights) != 0 ||
        dc_set_mem(c->route_vjp, 4u, c->modalities) != 0 ||
        dc_set_mem(c->route_vjp, 5u, c->probabilities) != 0 ||
        dc_set_mem(c->route_vjp, 6u, c->vjp_boundary_cotangent) != 0 ||
        dc_set_mem(c->route_vjp, 7u, c->vjp_input_gradient) != 0 ||
        dc_set_mem(c->route_vjp, 8u, c->vjp_parameter_gradient) != 0 ||
        dc_set_u32(c->route_vjp, 9u, n) != 0 ||
        dc_set_u32(c->route_vjp, 10u, (uint32_t)total_params) != 0 ||
        dc_round(c->ctx, total_work, &local, &global) != 0 ||
        ama10_ocl_launch_1d(c->ctx, c->route_vjp, global, local) != 0 ||
        ama10_ocl_finish(c->ctx) != 0 ||
        ama10_ocl_d2h(c->ctx, dx, c->vjp_input_gradient, 0u,
            input_values * sizeof(float)) != 0 ||
        ama10_ocl_d2h(c->ctx, dg, c->vjp_parameter_gradient, 0u,
            c->router_parameter_gradient_bytes) != 0) goto cleanup;
    rc = 0;
cleanup:
    return rc;
}

int ama10_core_dynamic_cells_route_vjp_opencl_device(
    ama10_core_dynamic_cells_t *c, uint32_t n,
    ama10_cl_mem_t router_inputs_device, const uint32_t *modalities,
    const float *probabilities, const float *boundary_after_cotangent,
    const ama10_core_dynamic_router_params_t *p,
    ama10_cl_mem_t *router_input_gradient_device,
    ama10_core_dynamic_router_gradient_t *dg) {
    size_t local, global, input_values, input_bytes, total_params, total_work;
    int rc = -1;
    if (router_input_gradient_device) *router_input_gradient_device = NULL;
    if (!c || !c->initialized || !n || n > c->max_events ||
        !router_inputs_device || !modalities || !probabilities ||
        !boundary_after_cotangent || !dc_params_valid(p) ||
        !router_input_gradient_device || !dg ||
        dc_mul_size((size_t)n, DC_I, &input_values) != 0 ||
        dc_mul_size(input_values, sizeof(float), &input_bytes) != 0 ||
        input_values > SIZE_MAX - AMA10_CORE_DYNAMIC_ROUTER_PARAM_COUNT ||
        !dc_buffer_ok(c->ctx, router_inputs_device, input_bytes)) return -1;
    total_params = AMA10_CORE_DYNAMIC_ROUTER_PARAM_COUNT;
    total_work = input_values + total_params;
    for (uint32_t t = 0u; t < n; ++t) {
        if (modalities[t] >= DC_M || !isfinite(probabilities[t]) ||
            probabilities[t] < 0.0f || probabilities[t] > 1.0f ||
            !isfinite(boundary_after_cotangent[t])) return -2;
    }
    if (dc_upload_params(c, p) != 0 ||
        ama10_ocl_h2d(c->ctx, c->modalities, 0u, modalities,
            (size_t)n * sizeof(uint32_t)) != 0 ||
        ama10_ocl_h2d(c->ctx, c->probabilities, 0u, probabilities,
            (size_t)n * sizeof(float)) != 0 ||
        ama10_ocl_h2d(c->ctx, c->vjp_boundary_cotangent, 0u,
            boundary_after_cotangent,
            (size_t)n * sizeof(float)) != 0) goto cleanup;
    if (dc_set_mem(c->route, 0u, router_inputs_device) != 0 ||
        dc_set_mem(c->route, 1u, c->router_input_weights) != 0 ||
        dc_set_mem(c->route, 2u, c->router_hidden_bias) != 0 ||
        dc_set_mem(c->route, 3u, c->router_hidden) != 0 ||
        dc_set_u32(c->route, 4u, n) != 0 ||
        ama10_ocl_launch_2d(c->ctx, c->route, n, DC_H, 1u, 1u) != 0)
        goto cleanup;
    if (dc_set_mem(c->route_vjp, 0u, router_inputs_device) != 0 ||
        dc_set_mem(c->route_vjp, 1u, c->router_hidden) != 0 ||
        dc_set_mem(c->route_vjp, 2u, c->router_input_weights) != 0 ||
        dc_set_mem(c->route_vjp, 3u, c->router_modality_weights) != 0 ||
        dc_set_mem(c->route_vjp, 4u, c->modalities) != 0 ||
        dc_set_mem(c->route_vjp, 5u, c->probabilities) != 0 ||
        dc_set_mem(c->route_vjp, 6u, c->vjp_boundary_cotangent) != 0 ||
        dc_set_mem(c->route_vjp, 7u, c->vjp_input_gradient) != 0 ||
        dc_set_mem(c->route_vjp, 8u, c->vjp_parameter_gradient) != 0 ||
        dc_set_u32(c->route_vjp, 9u, n) != 0 ||
        dc_set_u32(c->route_vjp, 10u, (uint32_t)total_params) != 0 ||
        dc_round(c->ctx, total_work, &local, &global) != 0 ||
        ama10_ocl_launch_1d(c->ctx, c->route_vjp, global, local) != 0 ||
        ama10_ocl_finish(c->ctx) != 0 ||
        ama10_ocl_d2h(c->ctx, dg, c->vjp_parameter_gradient, 0u,
            c->router_parameter_gradient_bytes) != 0) goto cleanup;
    *router_input_gradient_device = c->vjp_input_gradient;
    rc = 0;
cleanup:
    return rc;
}

int ama10_core_dynamic_cells_rate_penalty_cpu(
    uint32_t n, const float *p, float lambda,
    float *out_loss, float *out_boundary_after_cotangent) {
    double sum = 0.0;
    if (!n || !p || !isfinite(lambda) || lambda < 0.0f ||
        !out_loss || !out_boundary_after_cotangent) return -1;
    for (uint32_t i = 0u; i < n; ++i) {
        if (!isfinite(p[i]) || p[i] < 0.0f || p[i] > 1.0f) return -2;
        sum += p[i];
    }
    *out_loss = lambda * (float)(sum / (double)n);
    for (uint32_t i = 0u; i < n; ++i)
        out_boundary_after_cotangent[i] = lambda / (float)n;
    return 0;
}

int ama10_core_dynamic_cells_rate_penalty_opencl(
    ama10_core_dynamic_cells_t *c, uint32_t n, const float *p,
    float lambda, float *out_loss,
    float *out_boundary_after_cotangent) {
    size_t local = 1u, global = 1u;
    if (!c || !c->initialized || !n || n > c->max_events || !p ||
        !isfinite(lambda) || lambda < 0.0f || !out_loss ||
        !out_boundary_after_cotangent) return -1;
    for (uint32_t i = 0u; i < n; ++i) {
        if (!isfinite(p[i]) || p[i] < 0.0f || p[i] > 1.0f) return -2;
    }
    if (ama10_ocl_h2d(c->ctx, c->probabilities, 0u, p,
            (size_t)n * sizeof(float)) != 0 ||
        dc_set_mem(c->rate_penalty, 0u, c->probabilities) != 0 ||
        dc_set_mem(c->rate_penalty, 1u, c->vjp_boundary_cotangent) != 0 ||
        dc_set_mem(c->rate_penalty, 2u, c->rate_loss) != 0 ||
        dc_set_u32(c->rate_penalty, 3u, n) != 0 ||
        dc_set_f32(c->rate_penalty, 4u, lambda) != 0 ||
        ama10_ocl_launch_1d(c->ctx, c->rate_penalty, global, local) != 0 ||
        ama10_ocl_finish(c->ctx) != 0 ||
        ama10_ocl_d2h(c->ctx, out_loss, c->rate_loss, 0u,
            sizeof(float)) != 0 ||
        ama10_ocl_d2h(c->ctx, out_boundary_after_cotangent,
            c->vjp_boundary_cotangent, 0u,
            (size_t)n * sizeof(float)) != 0) return -3;
    return 0;
}

int ama10_core_dynamic_cells_ratio_objective_from_rates(
    uint64_t n, float hard_rate, float soft_rate, float target_span,
    float weight, float *out_loss, float *out_dp) {
    double target, error, loss, gradient;
    if (!n || !isfinite(hard_rate) || hard_rate < 0.0f || hard_rate > 1.0f ||
        !isfinite(soft_rate) || soft_rate < 0.0f || soft_rate > 1.0f ||
        !isfinite(target_span) || target_span <= 1.0f ||
        !isfinite(weight) || weight < 0.0f || !out_loss || !out_dp) return -1;
    target = 1.0 / (double)target_span;
    error = (double)soft_rate - target;
    loss = (double)weight * error * error;
    gradient = 2.0 * (double)weight * error / (double)n;
    if (!isfinite(loss) || !isfinite(gradient) ||
        fabs(loss) > (double)FLT_MAX || fabs(gradient) > (double)FLT_MAX)
        return -2;
    *out_loss = (float)loss;
    *out_dp = (float)gradient;
    return 0;
}

int ama10_core_dynamic_cells_ratio_objective_cpu(
    uint32_t n, const float *p, const uint8_t *boundaries,
    float target_span, float weight, float *out_loss,
    float *out_hard_rate, float *out_soft_rate, float *out_dp) {
    uint8_t *eligible;
    uint32_t count = 0u;
    int rc;
    if (!n) return -1;
    eligible = (uint8_t *)malloc(n);
    if (!eligible) return -2;
    memset(eligible, 1, n);
    rc = ama10_core_dynamic_cells_ratio_objective_eligible_cpu(n, p,
        boundaries, eligible, target_span, weight, out_loss, out_hard_rate,
        out_soft_rate, &count, out_dp);
    free(eligible);
    return rc;
}

int ama10_core_dynamic_cells_ratio_objective_eligible_cpu(
    uint32_t n, const float *p, const uint8_t *boundaries,
    const uint8_t *eligible, float target_span, float weight,
    float *out_loss, float *out_hard_rate, float *out_soft_rate,
    uint32_t *out_eligible_count, float *out_dp) {
    double hard_sum = 0.0, soft_sum = 0.0;
    uint32_t count = 0u;
    float grad;
    if (!n || !p || !boundaries || !eligible || !isfinite(target_span) ||
        target_span <= 1.0f || !isfinite(weight) || weight < 0.0f ||
        !out_loss || !out_hard_rate || !out_soft_rate ||
        !out_eligible_count || !out_dp) return -1;
    for (uint32_t t = 0u; t < n; ++t) {
        if (!isfinite(p[t]) || p[t] < 0.0f || p[t] > 1.0f ||
            boundaries[t] > 1u || eligible[t] > 1u) return -2;
        if (eligible[t]) {
            hard_sum += boundaries[t];
            soft_sum += p[t];
            ++count;
        }
    }
    if (!count) return -3;
    *out_hard_rate = (float)(hard_sum / (double)count);
    *out_soft_rate = (float)(soft_sum / (double)count);
    *out_eligible_count = count;
    if (ama10_core_dynamic_cells_ratio_objective_from_rates(count,
            *out_hard_rate, *out_soft_rate, target_span, weight,
            out_loss, &grad) != 0) return -4;
    for (uint32_t t = 0u; t < n; ++t)
        out_dp[t] = eligible[t] ? grad : 0.0f;
    return 0;
}

int ama10_core_dynamic_cells_ratio_objective_opencl(
    ama10_core_dynamic_cells_t *c, uint32_t n, const float *p,
    const uint8_t *boundaries, float target_span, float weight,
    float *out_loss, float *out_hard_rate, float *out_soft_rate,
    float *out_dp) {
    uint8_t *eligible;
    uint32_t count = 0u;
    int rc;
    if (!n) return -1;
    eligible = (uint8_t *)malloc(n);
    if (!eligible) return -2;
    memset(eligible, 1, n);
    rc = ama10_core_dynamic_cells_ratio_objective_eligible_opencl(c, n, p,
        boundaries, eligible, target_span, weight, out_loss, out_hard_rate,
        out_soft_rate, &count, out_dp);
    free(eligible);
    return rc;
}

int ama10_core_dynamic_cells_ratio_objective_eligible_opencl(
    ama10_core_dynamic_cells_t *c, uint32_t n, const float *p,
    const uint8_t *boundaries, const uint8_t *eligible, float target_span,
    float weight, float *out_loss, float *out_hard_rate, float *out_soft_rate,
    uint32_t *out_eligible_count, float *out_dp) {
    uint32_t count = 0u;
    double hard_sum = 0.0, soft_sum = 0.0;
    float loss = 0.0f;
    size_t local = 1u, global = 1u;
    if (!c || !c->initialized || !n || n > c->max_events || !p ||
        !boundaries || !eligible || !isfinite(target_span) ||
        target_span <= 1.0f || !isfinite(weight) || weight < 0.0f ||
        !out_loss || !out_hard_rate || !out_soft_rate ||
        !out_eligible_count || !out_dp) return -1;
    for (uint32_t t = 0u; t < n; ++t) {
        if (!isfinite(p[t]) || p[t] < 0.0f || p[t] > 1.0f ||
            boundaries[t] > 1u || eligible[t] > 1u) return -2;
        c->host_boundaries[t] = boundaries[t];
        c->host_forced[t] = eligible[t];
        if (eligible[t]) {
            hard_sum += boundaries[t];
            soft_sum += p[t];
            ++count;
        }
    }
    if (!count || ama10_ocl_h2d(c->ctx, c->probabilities, 0u, p,
            (size_t)n * sizeof(float)) != 0 ||
        ama10_ocl_h2d(c->ctx, c->boundaries, 0u, c->host_boundaries,
            (size_t)n * sizeof(uint32_t)) != 0 ||
        ama10_ocl_h2d(c->ctx, c->forced_boundaries, 0u, c->host_forced,
            (size_t)n * sizeof(uint32_t)) != 0 ||
        dc_set_mem(c->ratio_penalty, 0u, c->probabilities) != 0 ||
        dc_set_mem(c->ratio_penalty, 1u, c->boundaries) != 0 ||
        dc_set_mem(c->ratio_penalty, 2u, c->forced_boundaries) != 0 ||
        dc_set_mem(c->ratio_penalty, 3u, c->vjp_boundary_cotangent) != 0 ||
        dc_set_mem(c->ratio_penalty, 4u, c->rate_loss) != 0 ||
        dc_set_u32(c->ratio_penalty, 5u, n) != 0 ||
        dc_set_u32(c->ratio_penalty, 6u, count) != 0 ||
        dc_set_f32(c->ratio_penalty, 7u, target_span) != 0 ||
        dc_set_f32(c->ratio_penalty, 8u, weight) != 0 ||
        ama10_ocl_launch_1d(c->ctx, c->ratio_penalty, global, local) != 0 ||
        ama10_ocl_finish(c->ctx) != 0 ||
        ama10_ocl_d2h(c->ctx, &loss, c->rate_loss, 0u, sizeof(loss)) != 0 ||
        ama10_ocl_d2h(c->ctx, out_dp, c->vjp_boundary_cotangent, 0u,
            (size_t)n * sizeof(float)) != 0) return -3;
    *out_loss = loss;
    *out_hard_rate = (float)(hard_sum / count);
    *out_soft_rate = (float)(soft_sum / count);
    *out_eligible_count = count;
    return isfinite(loss) ? 0 : -4;
}

int ama10_core_dynamic_cells_sidecar_roundtrip(
    uint64_t first_event_offset, uint32_t event_count,
    const ama10_core_dynamic_cell_span_t *spans, uint32_t span_count,
    const uint16_t *symbols, const uint8_t *byte_values,
    const uint8_t *byte_present, const uint32_t *roles,
    const uint32_t *modalities, const uint8_t *assistant_mask,
    uint16_t *out_symbols, uint8_t *out_byte_values,
    uint8_t *out_byte_present, uint8_t *out_assistant_mask) {
    uint64_t cursor = first_event_offset, byte_cursor;
    uint32_t event_cursor = 0u;
    if (!event_count || !spans || !span_count || !symbols || !byte_values ||
        !byte_present || !roles || !modalities || !assistant_mask || !out_symbols ||
        !out_byte_values || !out_byte_present || !out_assistant_mask ||
        spans[0].first_event_offset != first_event_offset) return -1;
    byte_cursor = spans[0].first_byte_offset;
    for (uint32_t s = 0u; s < span_count; ++s) {
        uint64_t bytes = 0u;
        const ama10_core_dynamic_cell_span_t *span = &spans[s];
        if (!span->event_count || span->first_event_offset != cursor ||
            span->first_byte_offset != byte_cursor ||
            span->event_count > UINT64_MAX - cursor ||
            span->byte_count > UINT64_MAX - byte_cursor) return -2;
        for (uint64_t j = 0u; j < span->event_count; ++j) {
            uint32_t i;
            if (event_cursor >= event_count) return -3;
            i = event_cursor++;
            if (byte_present[i] > 1u || assistant_mask[i] > 1u ||
                (byte_present[i] &&
                 (symbols[i] >= 256u ||
                  (uint8_t)symbols[i] != byte_values[i]))) return -3;
            if (span->modality_id >= DC_M ||
                span->assistant_target_mask > 1u ||
                roles[i] != span->role_id ||
                modalities[i] != span->modality_id ||
                assistant_mask[i] != span->assistant_target_mask) return -3;
            out_symbols[i] = symbols[i];
            out_byte_values[i] = byte_values[i];
            out_byte_present[i] = byte_present[i];
            out_assistant_mask[i] = assistant_mask[i];
            bytes += byte_present[i] != 0u;
        }
        if (bytes != span->byte_count) return -4;
        cursor += span->event_count;
        byte_cursor += span->byte_count;
    }
    return event_cursor == event_count ? 0 : -5;
}

static int dc_spans_equal(const ama10_core_dynamic_cell_span_t *a,
                          const ama10_core_dynamic_cell_span_t *b,
                          uint32_t n) {
    for (uint32_t i = 0u; i < n; ++i)
        if (a[i].cell_id != b[i].cell_id ||
            a[i].first_event_offset != b[i].first_event_offset ||
            a[i].event_count != b[i].event_count ||
            a[i].first_byte_offset != b[i].first_byte_offset ||
            a[i].byte_count != b[i].byte_count ||
            a[i].role_id != b[i].role_id ||
            a[i].modality_id != b[i].modality_id ||
            a[i].assistant_target_mask != b[i].assistant_target_mask)
            return 0;
    return 1;
}

static double dc_proxy_objective(uint32_t n, const float *x,
                                 const uint32_t *modalities,
                                 const float *d_boundary,
                                 const ama10_core_dynamic_router_params_t *p) {
    double loss = 0.0;
    for (uint32_t t = 0u; t < n; ++t) {
        float hidden[DC_H];
        loss += (double)d_boundary[t] *
            dc_route_cpu(x + (size_t)t * DC_I, p, modalities[t], hidden);
    }
    return loss;
}

static int dc_make_test_input(uint32_t start, uint32_t count,
                              uint64_t event_offset, uint64_t byte_offset,
                              const float *features, const float *router_inputs,
                              const uint16_t *symbols,
                              const uint8_t *byte_values,
                              const uint8_t *byte_present,
                              const uint32_t *roles,
                              const uint32_t *modalities,
                              const uint8_t *masks,
                              const uint8_t *record_boundary,
                              ama10_core_dynamic_cell_input_t *out) {
    if (!out) return -1;
    memset(out, 0, sizeof(*out));
    out->event_count = count;
    out->event_offset = event_offset + start;
    out->byte_offset = byte_offset;
    for (uint32_t i = 0u; i < start; ++i)
        out->byte_offset += byte_present[i] != 0u;
    out->features = features + (size_t)start * DC_D;
    out->router_inputs = router_inputs + (size_t)start * DC_I;
    out->symbols = symbols + start;
    out->byte_values = byte_values + start;
    out->byte_present = byte_present + start;
    out->role_ids = roles + start;
    out->modality_ids = modalities + start;
    out->assistant_target_mask = masks + start;
    out->record_boundary = record_boundary ? record_boundary + start : NULL;
    return 0;
}

static int dc_append_chunk_output(
    uint32_t *total, uint32_t count,
    const float *chunk_features,
    const ama10_core_dynamic_cell_span_t *chunk_spans,
    uint32_t *out_count,
    float *features,
    ama10_core_dynamic_cell_span_t *spans) {
    if (!total || !out_count || (!chunk_features && count) ||
        (!chunk_spans && count) || *total > UINT32_MAX - count) return -1;
    memcpy(features + (size_t)*total * DC_D, chunk_features,
           (size_t)count * DC_D * sizeof(float));
    memcpy(spans + *total, chunk_spans,
           (size_t)count * sizeof(*spans));
    *total += count;
    *out_count = *total;
    return 0;
}

static void dc_test_make_params(ama10_core_dynamic_router_params_t *p) {
    memset(p, 0, sizeof(*p));
    p->input_weights[0][0] = 1.0f;
    p->input_weights[1][1] = 0.7f;
    p->input_weights[2][DC_D] = 0.8f;
    p->input_weights[3][DC_D + 1u] = -0.4f;
    for (uint32_t m = 0u; m < DC_M; ++m) {
        p->modality_weights[m][0] = 4.5f;
        p->modality_weights[m][1] = 1.5f;
        p->modality_weights[m][2] = 1.2f;
        p->modality_weights[m][3] = 0.6f;
        p->modality_bias[m] = -2.0f - (float)m * 0.1f;
    }
    p->threshold = 0.5f;
    for (uint32_t d = 0u; d < DC_D; ++d) {
        p->cell_scan_decay_logit[d] = 0.2f + 0.03f * (float)(d % 4u);
        p->cell_prediction_gain[d] = 0.07f + 0.01f * (float)(d % 3u);
        p->cell_novelty_gain[d] = -0.05f + 0.01f * (float)(d % 5u);
    }
}

int ama10_core_dynamic_cells_self_test(
    ama10_ocl_ctx_t *ctx, double *out_max_forward_abs_error,
    double *out_max_vjp_abs_error) {
    enum { N = 24, START = 5000, SPLIT1 = 7, SPLIT2 = 16 };
    ama10_core_dynamic_cells_t cells;
    ama10_core_dynamic_cell_state_t cpu_state, cpu_split_state;
    ama10_core_dynamic_cell_state_t gpu_state, gpu_split_state;
    ama10_core_dynamic_cell_state_t gpu_device_state;
    ama10_core_dynamic_cell_state_t timing_state;
    ama10_core_dynamic_router_params_t *params = NULL;
    ama10_core_dynamic_router_gradient_t *cpu_dparams = NULL;
    ama10_core_dynamic_router_gradient_t *gpu_dparams = NULL;
    ama10_cl_mem_t gpu_input_features_device = NULL;
    ama10_cl_mem_t gpu_input_router_device = NULL;
    ama10_cl_mem_t gpu_cell_features_device = NULL;
    ama10_cl_mem_t gpu_pool_dcell_device = NULL;
    ama10_cl_mem_t gpu_pool_dfeatures_device = NULL;
    ama10_cl_mem_t gpu_pool_two_features_device = NULL;
    ama10_cl_mem_t gpu_pool_one_cell_device = NULL;
    ama10_cl_mem_t gpu_route_dinputs_device = NULL;
    float *features = NULL, *router_inputs = NULL, *cpu_cells = NULL;
    float *cpu_split_cells = NULL, *gpu_cells = NULL, *gpu_split_cells = NULL;
    float *cpu_prob = NULL, *gpu_prob = NULL, *split_prob = NULL;
    float *d_boundary = NULL, *rate_d_cpu = NULL, *rate_d_gpu = NULL;
    float *cpu_dx = NULL, *gpu_dx = NULL;
    float *pool_dcell = NULL, *pool_dfeatures_cpu = NULL;
    float *pool_dfeatures_gpu = NULL, *pool_db_cpu = NULL, *pool_db_gpu = NULL;
    float *scan_cpu_dx = NULL, *scan_gpu_dx = NULL;
    float *scan_cpu_dr = NULL, *scan_gpu_dr = NULL;
    float *scan_db_cpu = NULL, *scan_db_gpu = NULL;
    float *pool_open_sum = NULL, *pool_open_after = NULL;
    float *pool_open_before_cpu = NULL, *pool_open_before_gpu = NULL;
    uint16_t *symbols = NULL, *out_symbols = NULL;
    uint8_t *bytes = NULL, *byte_present = NULL, *masks = NULL;
    uint8_t *record_boundary = NULL;
    uint8_t *out_bytes = NULL, *out_byte_present = NULL, *out_masks = NULL;
    uint32_t *roles = NULL, *modalities = NULL;
    uint8_t *cpu_hard = NULL, *cpu_forced = NULL, *gpu_hard = NULL,
            *gpu_forced = NULL, *split_hard = NULL, *split_forced = NULL;
    ama10_core_dynamic_cell_span_t *cpu_spans = NULL, *cpu_split_spans = NULL,
        *gpu_spans = NULL, *gpu_split_spans = NULL, *chunk_spans = NULL;
    uint32_t cpu_count = 0u, cpu_split_count = 0u, gpu_count = 0u,
             gpu_split_count = 0u;
    uint32_t state_count = 0u;
    double max_forward = 0.0, max_vjp = 0.0;
    float rate_loss_cpu = 0.0f, rate_loss_gpu = 0.0f;
    int cells_ready = 0, cpu_state_ready = 0, cpu_split_ready = 0;
    int timing_state_ready = 0;
    int gpu_state_ready = 0, gpu_split_ready = 0, rc = -1;
    int gpu_device_state_ready = 0;
    size_t nfeat = (size_t)N * DC_D, nrouter = (size_t)N * DC_I;
    size_t outfeat = (size_t)(N + 1u) * DC_D;
    if (out_max_forward_abs_error) *out_max_forward_abs_error = 0.0;
    if (out_max_vjp_abs_error) *out_max_vjp_abs_error = 0.0;
    if (ctx && !ctx->initialized) return -1;
#define DC_TEST_ALLOC(ptr, count, type) do { \
    ptr = (type *)calloc((count), sizeof(type)); \
    if (!(ptr)) goto cleanup; \
} while (0)
    params = (ama10_core_dynamic_router_params_t *)calloc(1u, sizeof(*params));
    cpu_dparams = (ama10_core_dynamic_router_gradient_t *)calloc(
        1u, sizeof(*cpu_dparams));
    if (ctx) gpu_dparams = (ama10_core_dynamic_router_gradient_t *)calloc(
        1u, sizeof(*gpu_dparams));
    DC_TEST_ALLOC(features, nfeat, float);
    DC_TEST_ALLOC(router_inputs, nrouter, float);
    DC_TEST_ALLOC(cpu_cells, outfeat, float);
    DC_TEST_ALLOC(cpu_split_cells, outfeat, float);
    if (ctx) {
        DC_TEST_ALLOC(gpu_cells, outfeat, float);
        DC_TEST_ALLOC(gpu_split_cells, outfeat, float);
        DC_TEST_ALLOC(gpu_prob, N, float);
        DC_TEST_ALLOC(gpu_spans, N + 1u, ama10_core_dynamic_cell_span_t);
        DC_TEST_ALLOC(gpu_split_spans, N + 1u,
                      ama10_core_dynamic_cell_span_t);
        DC_TEST_ALLOC(gpu_hard, N, uint8_t);
        DC_TEST_ALLOC(gpu_forced, N, uint8_t);
    }
    DC_TEST_ALLOC(cpu_prob, N, float);
    DC_TEST_ALLOC(split_prob, N, float);
    DC_TEST_ALLOC(d_boundary, N, float);
    DC_TEST_ALLOC(rate_d_cpu, N, float);
    if (ctx) DC_TEST_ALLOC(rate_d_gpu, N, float);
    DC_TEST_ALLOC(cpu_dx, nrouter, float);
    if (ctx) DC_TEST_ALLOC(gpu_dx, nrouter, float);
    DC_TEST_ALLOC(pool_dcell, outfeat, float);
    DC_TEST_ALLOC(pool_dfeatures_cpu, nfeat, float);
    if (ctx) DC_TEST_ALLOC(pool_dfeatures_gpu, nfeat, float);
    DC_TEST_ALLOC(scan_cpu_dx, nfeat, float);
    DC_TEST_ALLOC(scan_cpu_dr, nrouter, float);
    DC_TEST_ALLOC(scan_db_cpu, N, float);
    if (ctx) {
        DC_TEST_ALLOC(scan_gpu_dx, nfeat, float);
        DC_TEST_ALLOC(scan_gpu_dr, nrouter, float);
        DC_TEST_ALLOC(scan_db_gpu, N, float);
    }
    DC_TEST_ALLOC(pool_db_cpu, N, float);
    if (ctx) DC_TEST_ALLOC(pool_db_gpu, N, float);
    DC_TEST_ALLOC(pool_open_sum, DC_D, float);
    DC_TEST_ALLOC(pool_open_after, DC_D, float);
    DC_TEST_ALLOC(pool_open_before_cpu, DC_D, float);
    if (ctx) DC_TEST_ALLOC(pool_open_before_gpu, DC_D, float);
    DC_TEST_ALLOC(symbols, N, uint16_t);
    DC_TEST_ALLOC(bytes, N, uint8_t);
    DC_TEST_ALLOC(byte_present, N, uint8_t);
    DC_TEST_ALLOC(record_boundary, N, uint8_t);
    DC_TEST_ALLOC(roles, N, uint32_t);
    DC_TEST_ALLOC(modalities, N, uint32_t);
    DC_TEST_ALLOC(masks, N, uint8_t);
    DC_TEST_ALLOC(out_symbols, N, uint16_t);
    DC_TEST_ALLOC(out_bytes, N, uint8_t);
    DC_TEST_ALLOC(out_byte_present, N, uint8_t);
    DC_TEST_ALLOC(out_masks, N, uint8_t);
    DC_TEST_ALLOC(cpu_hard, N, uint8_t);
    DC_TEST_ALLOC(cpu_forced, N, uint8_t);
    DC_TEST_ALLOC(split_hard, N, uint8_t);
    DC_TEST_ALLOC(split_forced, N, uint8_t);
    DC_TEST_ALLOC(cpu_spans, N + 1u, ama10_core_dynamic_cell_span_t);
    DC_TEST_ALLOC(cpu_split_spans, N + 1u,
                  ama10_core_dynamic_cell_span_t);
    DC_TEST_ALLOC(chunk_spans, N + 1u,
                  ama10_core_dynamic_cell_span_t);
    if (!params || !cpu_dparams || (ctx && !gpu_dparams)) goto cleanup;
    dc_test_make_params(params);
    for (uint32_t i = 0u; i < N; ++i) {
        float magnitude = (float)((int)(i % 5u) - 2) * 1.5f;
        roles[i] = i < 12u ? 1u : 2u;
        modalities[i] = i < 10u ? AMA10_CORE_DYNAMIC_MODALITY_TOKEN :
                        i < 18u ? AMA10_CORE_DYNAMIC_MODALITY_IMAGE :
                                  AMA10_CORE_DYNAMIC_MODALITY_AUDIO;
        masks[i] = i < 4u ? 0u : i < 13u ? 1u : 0u;
        record_boundary[i] = (uint8_t)(i == 6u);
        byte_present[i] = modalities[i] == AMA10_CORE_DYNAMIC_MODALITY_TOKEN;
        bytes[i] = (uint8_t)(i == 2u ? 0u : 33u + i * 7u);
        symbols[i] = byte_present[i] ? (uint16_t)bytes[i] :
                     (uint16_t)(256u + (i % 64u));
        d_boundary[i] = (float)((int)(i % 7u) - 3) * 0.2f;
        for (uint32_t d = 0u; d < DC_D; ++d)
            features[(size_t)i * DC_D + d] =
                (float)((int)((i * 13u + d * 7u) % 29u) - 14) * 0.003f;
        for (uint32_t k = 0u; k < DC_I; ++k)
            router_inputs[(size_t)i * DC_I + k] = 0.0f;
        router_inputs[(size_t)i * DC_I] = magnitude;
        router_inputs[(size_t)i * DC_I + 1u] = magnitude * 0.25f;
        router_inputs[(size_t)i * DC_I + DC_D] =
            (float)((int)(i % 3u) - 1) * 0.5f;
        router_inputs[(size_t)i * DC_I + DC_D + 1u] = 0.15f;
    }
    {
        ama10_core_dynamic_router_params_t timing_params;
        float timing_router[2u * DC_I] = { 0.0f };
        float timing_cells[3u * DC_D] = { 0.0f };
        float timing_prob[2];
        uint8_t timing_after[2], timing_forced_before[2];
        uint16_t timing_symbols[2] = { 65u, 66u };
        uint8_t timing_bytes[2] = { 65u, 66u };
        uint8_t timing_present[2] = { 1u, 1u };
        uint32_t timing_roles[2] = { 1u, 1u };
        uint32_t timing_modalities[2] = { 0u, 0u };
        uint8_t timing_masks[2] = { 1u, 1u };
        uint8_t timing_record_boundary[2] = { 1u, 1u };
        ama10_core_dynamic_cell_span_t timing_spans[3];
        uint32_t timing_count = 0u;
        memset(&timing_params, 0, sizeof(timing_params));
        timing_params.input_weights[0][0] = 1.0f;
        timing_params.modality_weights[0][0] = 4.0f;
        timing_params.modality_bias[0] = -2.0f;
        timing_params.threshold = 0.5f;
        timing_router[DC_I] = 1.0f;
        if (ama10_core_dynamic_cell_state_init_cpu(&timing_state, DC_D,
                7700u, 12000u, 0u) != 0) goto cleanup;
        timing_state_ready = 1;
        if (ama10_core_dynamic_cells_forward_cpu(&timing_state,
                &timing_params, &(ama10_core_dynamic_cell_input_t){
                    2u, 7700u, 12000u, features, timing_router,
                    timing_symbols, timing_bytes, timing_present,
                    timing_roles, timing_modalities, timing_masks,
                    timing_record_boundary },
                1, timing_cells, 3u, timing_spans, 3u, timing_prob,
                timing_after, timing_forced_before, &timing_count) != 0 ||
            timing_count != 2u || timing_after[0] != 0u ||
            timing_after[1] != 1u || timing_forced_before[0] != 1u ||
            timing_forced_before[1] != 1u || timing_prob[0] >= 0.5f ||
            timing_prob[1] <= 0.5f || timing_spans[0].first_event_offset != 7700u ||
            timing_spans[0].event_count != 1u ||
            timing_spans[1].first_event_offset != 7701u ||
            timing_spans[1].event_count != 1u) goto cleanup;
        for (uint32_t d = 0u; d < DC_D; ++d)
            if (fabsf(timing_cells[d] - 0.5f * features[d]) > 1.0e-7f ||
                fabsf(timing_cells[DC_D + d] -
                      0.5f * features[DC_D + d]) > 1.0e-7f) goto cleanup;
        ama10_core_dynamic_cell_state_destroy(&timing_state);
        timing_state_ready = 0;
    }
    if (ama10_core_dynamic_cell_state_init_cpu(&cpu_state, DC_D,
            START, 9000u, 20u) != 0) goto cleanup;
    cpu_state_ready = 1;
    if (ama10_core_dynamic_cells_forward_cpu(&cpu_state, params,
            &(ama10_core_dynamic_cell_input_t){
                N, START, 9000u, features, router_inputs, symbols, bytes,
                byte_present, roles, modalities, masks, record_boundary },
            1, cpu_cells, N + 1u, cpu_spans, N + 1u, cpu_prob,
            cpu_hard, cpu_forced, &cpu_count) != 0 || !cpu_count ||
        ama10_core_dynamic_cells_sidecar_roundtrip(START, N, cpu_spans,
            cpu_count, symbols, bytes, byte_present, roles, modalities, masks,
            out_symbols, out_bytes, out_byte_present, out_masks) != 0)
        goto cleanup;
    for (uint32_t i = 0u; i < N; ++i) {
        uint32_t expected_forced = i == 0u ||
            roles[i] != roles[i - 1u] || modalities[i] != modalities[i - 1u] ||
            masks[i] != masks[i - 1u] || record_boundary[i];
        if ((i == 0u && cpu_forced[i] != 1u) ||
            (i && cpu_forced[i] != expected_forced) ||
            cpu_hard[i] != (uint8_t)(cpu_prob[i] >= params->threshold))
            goto cleanup;
        if (cpu_hard[i]) {
            uint64_t expected_end = START + i + 1u;
            int contains_current = 0;
            for (uint32_t c = 0u; c < cpu_count; ++c)
                if (cpu_spans[c].first_event_offset <= START + i &&
                    cpu_spans[c].first_event_offset +
                        cpu_spans[c].event_count == expected_end)
                    contains_current = 1;
            if (!contains_current) goto cleanup;
        }
    }
    for (uint32_t c = 0u; c < cpu_count; ++c) {
        if (cpu_spans[c].first_event_offset < START ||
            cpu_spans[c].first_event_offset + cpu_spans[c].event_count >
                START + N) goto cleanup;
        for (uint32_t d = 0u; d < DC_D; ++d) {
            {
                float alpha = dc_sigmoid(params->cell_scan_decay_logit[d]);
                float state = 0.0f;
                for (uint64_t j = 0u; j < cpu_spans[c].event_count; ++j) {
                    uint64_t t = cpu_spans[c].first_event_offset - START + j;
                    size_t r = (size_t)t * DC_I;
                    float z = features[(size_t)t * DC_D + d] +
                        params->cell_prediction_gain[d] * router_inputs[r + d] +
                        params->cell_novelty_gain[d] * router_inputs[r + DC_D + d];
                    state = alpha * state + (1.0f - alpha) * z;
                }
                if (fabs((double)state - cpu_cells[(size_t)c * DC_D + d]) > 1.0e-6)
                    goto cleanup;
            }
        }
    }
    for (uint32_t c = 0u; c < cpu_count; ++c)
        for (uint32_t d = 0u; d < DC_D; ++d)
            pool_dcell[(size_t)c * DC_D + d] =
                (float)((int)((c * 17u + d * 11u) % 23u) - 11) * 0.007f;
    if (ama10_core_dynamic_cells_pool_vjp_cpu(N, START, features, cpu_hard,
            cpu_forced, cpu_spans, cpu_count, pool_dcell,
            pool_open_sum, 0u, pool_open_after, pool_dfeatures_cpu,
            pool_db_cpu, pool_open_before_cpu) != 0) goto cleanup;
    {
        float cell_grad[DC_D], open_sum[DC_D];
        float open_cotangent[DC_D], open_before[DC_D];
        float full_dx[4u * DC_D], split_dx[4u * DC_D];
        float full_db[4], split_db[4];
        uint8_t bfull[4] = { 0u, 0u, 0u, 0u };
        uint8_t ffull[4] = { 1u, 0u, 0u, 0u };
        uint8_t bfirst[2] = { 0u, 0u }, ffirst[2] = { 1u, 0u };
        uint8_t bsecond[2] = { 0u, 0u }, fsecond[2] = { 0u, 0u };
        ama10_core_dynamic_cell_span_t one_span;
        memset(&one_span, 0, sizeof(one_span));
        one_span.cell_id = 40u;
        one_span.first_event_offset = START;
        one_span.event_count = 4u;
        for (uint32_t d = 0u; d < DC_D; ++d) {
            cell_grad[d] = (float)((int)(d % 13u) - 6) * 0.01f;
            open_sum[d] = features[d] + features[DC_D + d];
            open_cotangent[d] = cell_grad[d] * 0.25f;
        }
        if (ama10_core_dynamic_cells_pool_vjp_cpu(4u, START, features,
                bfull, ffull, &one_span, 1u, cell_grad,
                pool_open_sum, 0u, pool_open_sum, full_dx, full_db,
                open_before) != 0 ||
            ama10_core_dynamic_cells_pool_vjp_cpu(2u, START, features,
                bfirst, ffirst, NULL, 0u, NULL, pool_open_sum, 0u,
                open_cotangent, split_dx, split_db, open_before) != 0 ||
            ama10_core_dynamic_cells_pool_vjp_cpu(2u, START + 2u,
                features + 2u * DC_D, bsecond, fsecond, &one_span, 1u,
                cell_grad, open_sum, 2u, pool_open_sum,
                split_dx + 2u * DC_D, split_db + 2u, open_before) != 0)
            goto cleanup;
        for (uint32_t d = 0u; d < DC_D; ++d) {
            double error = fabs((double)open_before[d] - open_cotangent[d]);
            if (error > max_vjp) max_vjp = error;
            if (error > 1.0e-7) goto cleanup;
        }
        for (uint32_t t = 0u; t < 4u; ++t) {
            double error = fabs((double)full_db[t] - split_db[t]);
            if (error > max_vjp) max_vjp = error;
            if (error > 1.0e-6) goto cleanup;
            for (uint32_t d = 0u; d < DC_D; ++d) {
                error = fabs((double)full_dx[(size_t)t * DC_D + d] -
                             split_dx[(size_t)t * DC_D + d]);
                if (error > max_vjp) max_vjp = error;
                if (error > 1.0e-7) goto cleanup;
            }
        }
    }
    for (uint32_t d = 0u; d < DC_D; ++d)
        if (pool_open_before_cpu[d] != 0.0f) goto cleanup;
    {
        double plus, minus, numeric, analytic;
        float old = params->modality_weights[0][0];
        double eps = 1.0e-3;
        if (ama10_core_dynamic_cells_route_vjp_cpu(N, router_inputs,
                modalities, cpu_prob, pool_db_cpu, params,
                cpu_dx, cpu_dparams) != 0) goto cleanup;
        params->modality_weights[0][0] = old + (float)eps;
        plus = dc_proxy_objective(N, router_inputs, modalities,
            pool_db_cpu, params);
        params->modality_weights[0][0] = old - (float)eps;
        minus = dc_proxy_objective(N, router_inputs, modalities,
            pool_db_cpu, params);
        params->modality_weights[0][0] = old;
        numeric = (plus - minus) / (2.0 * eps);
        analytic = cpu_dparams->modality_weights[0][0];
        if (fabs(numeric - analytic) > 3.0e-3) goto cleanup;
    }
    for (uint32_t i = 0u; i < N; ++i)
        if (out_symbols[i] != symbols[i] || out_bytes[i] != bytes[i] ||
            out_byte_present[i] != byte_present[i] || out_masks[i] != masks[i])
            goto cleanup;

    if (ama10_core_dynamic_cell_state_init_cpu(&cpu_split_state, DC_D,
            START, 9000u, 20u) != 0) goto cleanup;
    cpu_split_ready = 1;
    {
        const uint32_t starts[3] = { 0u, SPLIT1, SPLIT2 };
        const uint32_t ends[3] = { SPLIT1, SPLIT2, N };
        for (uint32_t ch = 0u; ch < 3u; ++ch) {
            ama10_core_dynamic_cell_input_t in;
            uint32_t cc = 0u;
            float *tmp_features = (float *)calloc(
                (size_t)(ends[ch] - starts[ch] + 1u) * DC_D, sizeof(float));
            ama10_core_dynamic_cell_span_t *tmp_spans =
                (ama10_core_dynamic_cell_span_t *)calloc(
                    (size_t)(ends[ch] - starts[ch] + 1u), sizeof(*tmp_spans));
            if (!tmp_features || !tmp_spans || dc_make_test_input(
                    starts[ch], ends[ch] - starts[ch], START, 9000u,
                    features, router_inputs, symbols, bytes, byte_present,
                    roles, modalities, masks, record_boundary, &in) != 0 ||
                ama10_core_dynamic_cells_forward_cpu(&cpu_split_state, params,
                    &in, ch == 2u, tmp_features,
                    (size_t)(ends[ch] - starts[ch] + 1u), tmp_spans,
                    (size_t)(ends[ch] - starts[ch] + 1u),
                    split_prob + starts[ch], split_hard + starts[ch],
                    split_forced + starts[ch], &cc) != 0 ||
                dc_append_chunk_output(&cpu_split_count, cc, tmp_features,
                    tmp_spans, &cpu_split_count, cpu_split_cells,
                    cpu_split_spans) != 0) {
                free(tmp_features); free(tmp_spans); goto cleanup;
            }
            free(tmp_features); free(tmp_spans);
        }
    }
    if (cpu_split_count != cpu_count ||
        !dc_spans_equal(cpu_spans, cpu_split_spans, cpu_count)) goto cleanup;
    for (size_t i = 0u; i < (size_t)cpu_count * DC_D; ++i) {
        double error = fabs((double)cpu_cells[i] - cpu_split_cells[i]);
        if (error > max_forward) max_forward = error;
        if (error > 2.0e-6) goto cleanup;
    }
    for (uint32_t i = 0u; i < N; ++i) {
        double error = fabs((double)cpu_prob[i] - split_prob[i]);
        if (error > max_forward) max_forward = error;
        if (error > 1.0e-6 || cpu_hard[i] != split_hard[i] ||
            cpu_forced[i] != split_forced[i]) goto cleanup;
        if (cpu_hard[i] != (uint8_t)(cpu_prob[i] >= params->threshold))
            goto cleanup;
    }

        if (ama10_core_dynamic_cells_route_vjp_cpu(N, router_inputs,
            modalities, cpu_prob, d_boundary, params,
            cpu_dx, cpu_dparams) != 0) goto cleanup;
    {
        uint32_t check_t = 3u;
        double plus, minus, numeric, analytic;
        float old = params->modality_weights[0][0];
        double eps = 1.0e-3;
        params->modality_weights[0][0] = old + (float)eps;
        plus = dc_proxy_objective(N, router_inputs, modalities,
            d_boundary, params);
        params->modality_weights[0][0] = old - (float)eps;
        minus = dc_proxy_objective(N, router_inputs, modalities,
            d_boundary, params);
        params->modality_weights[0][0] = old;
        numeric = (plus - minus) / (2.0 * eps);
        analytic = cpu_dparams->modality_weights[0][0];
        if (fabs(numeric - analytic) > 2.0e-3) goto cleanup;
        old = router_inputs[(size_t)check_t * DC_I];
        router_inputs[(size_t)check_t * DC_I] = old + (float)eps;
        plus = dc_proxy_objective(N, router_inputs, modalities,
            d_boundary, params);
        router_inputs[(size_t)check_t * DC_I] = old - (float)eps;
        minus = dc_proxy_objective(N, router_inputs, modalities,
            d_boundary, params);
        router_inputs[(size_t)check_t * DC_I] = old;
        numeric = (plus - minus) / (2.0 * eps);
        analytic = cpu_dx[(size_t)check_t * DC_I];
        if (fabs(numeric - analytic) > 2.0e-3) goto cleanup;
    }

    if (ctx) {
        if (ama10_core_dynamic_cells_init(&cells, ctx, DC_D, N) != 0)
            goto cleanup;
        cells_ready = 1;
        if (ama10_core_dynamic_cell_state_init_opencl(&gpu_state, &cells,
                START, 9000u, 20u) != 0) goto cleanup;
        gpu_state_ready = 1;
        if (ama10_core_dynamic_cells_forward_opencl(&cells, &gpu_state,
                params, &(ama10_core_dynamic_cell_input_t){
                    N, START, 9000u, features, router_inputs, symbols, bytes,
                    byte_present, roles, modalities, masks, record_boundary }, 1,
                gpu_cells, N + 1u, gpu_spans, N + 1u, gpu_prob, gpu_hard,
                gpu_forced, &gpu_count) != 0 || gpu_count != cpu_count ||
            !dc_spans_equal(cpu_spans, gpu_spans, cpu_count)) goto cleanup;
        for (uint32_t i = 0u; i < N; ++i) {
            double error = fabs((double)cpu_prob[i] - gpu_prob[i]);
            if (error > max_forward) max_forward = error;
            if (error > 3.0e-5 || cpu_hard[i] != gpu_hard[i] ||
                cpu_forced[i] != gpu_forced[i]) goto cleanup;
        }
        for (size_t i = 0u; i < (size_t)cpu_count * DC_D; ++i) {
            double error = fabs((double)cpu_cells[i] - gpu_cells[i]);
            if (error > max_forward) max_forward = error;
            if (error > 3.0e-5) goto cleanup;
        }
        gpu_input_features_device = ama10_ocl_alloc(ctx, nfeat * sizeof(float));
        gpu_input_router_device = ama10_ocl_alloc(ctx, nrouter * sizeof(float));
        if (!gpu_input_features_device || !gpu_input_router_device ||
            ama10_ocl_h2d(ctx, gpu_input_features_device, 0u, features,
                nfeat * sizeof(float)) != 0 ||
            ama10_ocl_h2d(ctx, gpu_input_router_device, 0u, router_inputs,
                nrouter * sizeof(float)) != 0 ||
            !(gpu_pool_dcell_device = ama10_ocl_alloc(ctx,
                (size_t)cpu_count * DC_D * sizeof(float))) ||
            ama10_ocl_h2d(ctx, gpu_pool_dcell_device, 0u, pool_dcell,
                (size_t)cpu_count * DC_D * sizeof(float)) != 0 ||
            ama10_core_dynamic_cell_state_init_opencl(&gpu_device_state,
                &cells, START, 9000u, 20u) != 0) goto cleanup;
        gpu_device_state_ready = 1;
        {
            uint32_t device_count = 0u;
            ama10_core_dynamic_cell_input_t device_input = {
                N, START, 9000u, NULL, NULL, symbols, bytes, byte_present,
                roles, modalities, masks, record_boundary
            };
            if (ama10_core_dynamic_cells_forward_opencl_device(&cells,
                    &gpu_device_state, params, &device_input,
                    gpu_input_features_device, gpu_input_router_device, 1,
                    &gpu_cell_features_device, gpu_split_spans, N + 1u,
                    gpu_prob, gpu_hard, gpu_forced, &device_count) != 0 ||
                device_count != cpu_count || !gpu_cell_features_device ||
                !dc_spans_equal(cpu_spans, gpu_split_spans, cpu_count) ||
                ama10_ocl_d2h(ctx, gpu_split_cells, gpu_cell_features_device,
                    0u, (size_t)device_count * DC_D * sizeof(float)) != 0)
                goto cleanup;
            for (uint32_t i = 0u; i < N; ++i) {
                double error = fabs((double)cpu_prob[i] - gpu_prob[i]);
                if (error > max_forward) max_forward = error;
                if (error > 3.0e-5 || cpu_hard[i] != gpu_hard[i] ||
                    cpu_forced[i] != gpu_forced[i]) goto cleanup;
            }
            for (size_t i = 0u; i < (size_t)device_count * DC_D; ++i) {
                double error = fabs((double)cpu_cells[i] - gpu_split_cells[i]);
                if (error > max_forward) max_forward = error;
                if (error > 3.0e-5) goto cleanup;
            }
        }
        if (ama10_core_dynamic_cells_pool_vjp_opencl(&cells, N, START,
                features, gpu_hard, gpu_forced, gpu_spans, gpu_count,
                pool_dcell, pool_open_sum, 0u, pool_open_after,
                pool_dfeatures_gpu, pool_db_gpu,
                pool_open_before_gpu) != 0) goto cleanup;
        for (size_t i = 0u; i < nfeat; ++i) {
            double error = fabs((double)pool_dfeatures_cpu[i] -
                                pool_dfeatures_gpu[i]);
            if (error > max_vjp) max_vjp = error;
            if (error > 3.0e-5) goto cleanup;
        }
        for (uint32_t i = 0u; i < N; ++i) {
            double error = fabs((double)pool_db_cpu[i] - pool_db_gpu[i]);
            if (error > max_vjp) max_vjp = error;
            if (error > 5.0e-4) goto cleanup;
        }
        for (uint32_t d = 0u; d < DC_D; ++d) {
            double error = fabs((double)pool_open_before_cpu[d] -
                                pool_open_before_gpu[d]);
            if (error > max_vjp) max_vjp = error;
            if (error > 3.0e-5) goto cleanup;
        }
        if (ama10_core_dynamic_cells_pool_vjp_opencl_device(&cells, N,
                START, gpu_input_features_device, gpu_hard, gpu_forced,
                gpu_spans, gpu_count, gpu_pool_dcell_device, pool_open_sum,
                0u, pool_open_after, &gpu_pool_dfeatures_device, pool_db_gpu,
                pool_open_before_gpu) != 0 || !gpu_pool_dfeatures_device ||
            ama10_ocl_d2h(ctx, pool_dfeatures_gpu,
                gpu_pool_dfeatures_device, 0u, nfeat * sizeof(float)) != 0)
            goto cleanup;
        for (size_t i = 0u; i < nfeat; ++i) {
            double error = fabs((double)pool_dfeatures_cpu[i] -
                                pool_dfeatures_gpu[i]);
            if (error > max_vjp) max_vjp = error;
            if (error > 3.0e-5) goto cleanup;
        }
        for (uint32_t i = 0u; i < N; ++i) {
            double error = fabs((double)pool_db_cpu[i] - pool_db_gpu[i]);
            if (error > max_vjp) max_vjp = error;
            if (error > 5.0e-4) goto cleanup;
        }
        for (uint32_t d = 0u; d < DC_D; ++d) {
            double error = fabs((double)pool_open_before_cpu[d] -
                                pool_open_before_gpu[d]);
            if (error > max_vjp) max_vjp = error;
            if (error > 3.0e-5) goto cleanup;
        }
        gpu_pool_two_features_device = ama10_ocl_alloc(ctx,
            2u * DC_D * sizeof(float));
        gpu_pool_one_cell_device = ama10_ocl_alloc(ctx,
            DC_D * sizeof(float));
        if (!gpu_pool_two_features_device || !gpu_pool_one_cell_device ||
            ama10_ocl_h2d(ctx, gpu_pool_two_features_device, 0u,
                features + 2u * DC_D, 2u * DC_D * sizeof(float)) != 0)
            goto cleanup;
        {
            float cell_grad[DC_D], initial_sum[DC_D], open_after[DC_D];
            float cpu_dx_two[2u * DC_D], device_dx_two[2u * DC_D];
            float cpu_db_two[2], device_db_two[2];
            float cpu_open_before[DC_D], device_open_before[DC_D];
            uint8_t b_after[2] = { 0u, 1u };
            uint8_t forced_before[2] = { 0u, 0u };
            ama10_core_dynamic_cell_span_t open_span;
            memset(&open_span, 0, sizeof(open_span));
            open_span.cell_id = 40u;
            open_span.first_event_offset = START;
            open_span.event_count = 4u;
            for (uint32_t d = 0u; d < DC_D; ++d) {
                cell_grad[d] = (float)((int)(d % 13u) - 6) * 0.01f;
                initial_sum[d] = features[d] + features[DC_D + d];
                open_after[d] = (float)((int)(d % 7u) - 3) * 0.004f;
            }
            if (ama10_ocl_h2d(ctx, gpu_pool_one_cell_device, 0u, cell_grad,
                    DC_D * sizeof(float)) != 0 ||
                ama10_core_dynamic_cells_pool_vjp_cpu(2u, START + 2u,
                    features + 2u * DC_D, b_after, forced_before,
                    &open_span, 1u, cell_grad, initial_sum, 2u, open_after,
                    cpu_dx_two, cpu_db_two, cpu_open_before) != 0 ||
                ama10_core_dynamic_cells_pool_vjp_opencl_device(&cells, 2u,
                    START + 2u, gpu_pool_two_features_device, b_after,
                    forced_before, &open_span, 1u, gpu_pool_one_cell_device,
                    initial_sum, 2u, open_after, &gpu_pool_dfeatures_device,
                    device_db_two, device_open_before) != 0 ||
                ama10_ocl_d2h(ctx, device_dx_two,
                    gpu_pool_dfeatures_device, 0u,
                    2u * DC_D * sizeof(float)) != 0) goto cleanup;
            for (uint32_t i = 0u; i < 2u * DC_D; ++i) {
                double error = fabs((double)cpu_dx_two[i] - device_dx_two[i]);
                if (error > max_vjp) max_vjp = error;
                if (error > 3.0e-5) goto cleanup;
            }
            for (uint32_t t = 0u; t < 2u; ++t) {
                double error = fabs((double)cpu_db_two[t] - device_db_two[t]);
                if (error > max_vjp) max_vjp = error;
                if (error > 5.0e-4) goto cleanup;
            }
            for (uint32_t d = 0u; d < DC_D; ++d) {
                double error = fabs((double)cpu_open_before[d] -
                                    device_open_before[d]);
                if (error > max_vjp) max_vjp = error;
                if (error > 3.0e-5) goto cleanup;
            }
            b_after[1] = 0u;
            forced_before[0] = 1u;
            if (ama10_core_dynamic_cells_pool_vjp_cpu(2u, START + 2u,
                    features + 2u * DC_D, b_after, forced_before,
                    NULL, 0u, NULL, NULL, 0u, open_after, cpu_dx_two,
                    cpu_db_two, cpu_open_before) != 0 ||
                ama10_core_dynamic_cells_pool_vjp_opencl_device(&cells, 2u,
                    START + 2u, gpu_pool_two_features_device, b_after,
                    forced_before, NULL, 0u, NULL, NULL, 0u, open_after,
                    &gpu_pool_dfeatures_device, device_db_two,
                    device_open_before) != 0 ||
                ama10_ocl_d2h(ctx, device_dx_two,
                    gpu_pool_dfeatures_device, 0u,
                    2u * DC_D * sizeof(float)) != 0) goto cleanup;
            for (uint32_t i = 0u; i < 2u * DC_D; ++i) {
                double error = fabs((double)cpu_dx_two[i] - device_dx_two[i]);
                if (error > max_vjp) max_vjp = error;
                if (error > 3.0e-5) goto cleanup;
            }
            for (uint32_t t = 0u; t < 2u; ++t) {
                double error = fabs((double)cpu_db_two[t] - device_db_two[t]);
                if (error > max_vjp) max_vjp = error;
                if (error > 5.0e-4) goto cleanup;
            }
            for (uint32_t d = 0u; d < DC_D; ++d) {
                double error = fabs((double)cpu_open_before[d] -
                                    device_open_before[d]);
                if (error > max_vjp) max_vjp = error;
                if (error > 3.0e-5) goto cleanup;
            }
        }
        if (ama10_core_dynamic_cells_route_vjp_opencl(&cells, N,
                router_inputs, modalities, gpu_prob, d_boundary,
                params, gpu_dx, gpu_dparams) != 0) goto cleanup;
        for (size_t i = 0u; i < nrouter; ++i) {
            double error = fabs((double)cpu_dx[i] - gpu_dx[i]);
            if (error > max_vjp) max_vjp = error;
            if (error > 2.0e-4) goto cleanup;
        }
        {
            const float *cg = (const float *)cpu_dparams;
            const float *gg = (const float *)gpu_dparams;
            size_t ngrad = sizeof(*cpu_dparams) / sizeof(float);
            for (size_t i = 0u; i < ngrad; ++i) {
                double error = fabs((double)cg[i] - gg[i]);
                if (error > max_vjp) max_vjp = error;
                if (error > 2.0e-4) goto cleanup;
            }
        }
        if (ama10_core_dynamic_cells_route_vjp_opencl_device(&cells, N,
                gpu_input_router_device, modalities, gpu_prob, d_boundary,
                params, &gpu_route_dinputs_device, gpu_dparams) != 0 ||
            !gpu_route_dinputs_device ||
            ama10_ocl_d2h(ctx, gpu_dx, gpu_route_dinputs_device, 0u,
                nrouter * sizeof(float)) != 0) goto cleanup;
        for (size_t i = 0u; i < nrouter; ++i) {
            double error = fabs((double)cpu_dx[i] - gpu_dx[i]);
            if (error > max_vjp) max_vjp = error;
            if (error > 2.0e-4) goto cleanup;
        }
        {
            const float *cg = (const float *)cpu_dparams;
            const float *gg = (const float *)gpu_dparams;
            size_t ngrad = sizeof(*cpu_dparams) / sizeof(float);
            for (size_t i = 0u; i < ngrad; ++i) {
                double error = fabs((double)cg[i] - gg[i]);
                if (error > max_vjp) max_vjp = error;
                if (error > 2.0e-4) goto cleanup;
            }
        }
        if (ama10_core_dynamic_cells_rate_penalty_cpu(N, cpu_prob,
                0.3f, &rate_loss_cpu, rate_d_cpu) != 0 ||
            ama10_core_dynamic_cells_rate_penalty_opencl(&cells, N,
                gpu_prob, 0.3f, &rate_loss_gpu,
                rate_d_gpu) != 0) goto cleanup;
        {
            double err = fabs((double)rate_loss_cpu - rate_loss_gpu);
            if (err > max_vjp) max_vjp = err;
            if (err > 2.0e-5) goto cleanup;
            for (uint32_t i = 0u; i < N; ++i) {
                err = fabs((double)rate_d_cpu[i] - rate_d_gpu[i]);
                if (err > max_vjp) max_vjp = err;
                if (err > 2.0e-6 || rate_d_cpu[i] != 0.3f / (float)N)
                    goto cleanup;
            }
        }
        if (ama10_core_dynamic_cells_route_vjp_cpu(N, router_inputs,
                modalities, cpu_prob, rate_d_cpu, params,
                cpu_dx, cpu_dparams) != 0 ||
            ama10_core_dynamic_cells_route_vjp_opencl(&cells, N,
                router_inputs, modalities, gpu_prob, rate_d_gpu,
                params, gpu_dx, gpu_dparams) != 0) goto cleanup;
        {
            const float *cg = (const float *)cpu_dparams;
            const float *gg = (const float *)gpu_dparams;
            size_t ngrad = sizeof(*cpu_dparams) / sizeof(float);
            for (size_t i = 0u; i < ngrad; ++i) {
                double err = fabs((double)cg[i] - gg[i]);
                if (err > max_vjp) max_vjp = err;
                if (err > 2.0e-4) goto cleanup;
            }
        }
        {
            double plus, minus, numeric, analytic;
            float old = params->modality_weights[0][0];
            double eps = 1.0e-3;
            params->modality_weights[0][0] = old + (float)eps;
            plus = dc_proxy_objective(N, router_inputs, modalities,
                rate_d_cpu, params);
            params->modality_weights[0][0] = old - (float)eps;
            minus = dc_proxy_objective(N, router_inputs, modalities,
                rate_d_cpu, params);
            params->modality_weights[0][0] = old;
            numeric = (plus - minus) / (2.0 * eps);
            analytic = cpu_dparams->modality_weights[0][0];
            if (fabs(numeric - analytic) > 2.0e-3) goto cleanup;
        }
        {
            float ratio_loss_cpu = 0.0f, ratio_loss_gpu = 0.0f;
            float hard_rate_cpu = 0.0f, hard_rate_gpu = 0.0f;
            float soft_rate_cpu = 0.0f, soft_rate_gpu = 0.0f;
            float plus_loss, minus_loss, per_event_dp;
            double numeric, analytic;
            const float target_span = 4.5f, weight = 0.03f;
            if (ama10_core_dynamic_cells_ratio_objective_cpu(N, cpu_prob,
                    cpu_hard, target_span, weight, &ratio_loss_cpu,
                    &hard_rate_cpu, &soft_rate_cpu, rate_d_cpu) != 0 ||
                ama10_core_dynamic_cells_ratio_objective_opencl(&cells, N,
                    gpu_prob, gpu_hard, target_span, weight,
                    &ratio_loss_gpu, &hard_rate_gpu, &soft_rate_gpu,
                    rate_d_gpu) != 0)
                goto cleanup;
            {
                double err = fabs((double)ratio_loss_cpu - ratio_loss_gpu);
                if (err > max_vjp) max_vjp = err;
                if (err > 3.0e-5 || hard_rate_cpu != hard_rate_gpu ||
                    fabs((double)soft_rate_cpu - soft_rate_gpu) > 2.0e-6 ||
                    hard_rate_cpu <= 0.0f || soft_rate_cpu <= 0.0f) {
                    goto cleanup;
                }
                for (uint32_t i = 0u; i < N; ++i) {
                    err = fabs((double)rate_d_cpu[i] - rate_d_gpu[i]);
                    if (err > max_vjp) max_vjp = err;
                    if (err > 3.0e-7 || rate_d_cpu[i] != rate_d_cpu[0])
                        goto cleanup;
                }
            }
            if (ama10_core_dynamic_cells_ratio_objective_from_rates(N,
                    hard_rate_cpu, soft_rate_cpu + 1.0e-4f, target_span,
                    weight, &plus_loss, &per_event_dp) != 0 ||
                ama10_core_dynamic_cells_ratio_objective_from_rates(N,
                    hard_rate_cpu, soft_rate_cpu - 1.0e-4f, target_span,
                    weight, &minus_loss, &per_event_dp) != 0 ||
                ama10_core_dynamic_cells_ratio_objective_from_rates(N,
                    hard_rate_cpu, soft_rate_cpu, target_span, weight,
                    &ratio_loss_gpu, &per_event_dp) != 0) goto cleanup;
            numeric = ((double)plus_loss - (double)minus_loss) / 2.0e-4;
            analytic = (double)per_event_dp * (double)N;
            if (fabs(numeric - analytic) > 2.0e-5) goto cleanup;
        }
        if (ama10_core_dynamic_cell_state_init_opencl(&gpu_split_state,
                &cells, START, 9000u, 20u) != 0) goto cleanup;
        gpu_split_ready = 1;
        {
            const uint32_t starts[3] = { 0u, SPLIT1, SPLIT2 };
            const uint32_t ends[3] = { SPLIT1, SPLIT2, N };
            for (uint32_t ch = 0u; ch < 3u; ++ch) {
                ama10_core_dynamic_cell_input_t in;
                uint32_t cc = 0u;
                float *tmp_features = (float *)calloc(
                    (size_t)(ends[ch] - starts[ch] + 1u) * DC_D,
                    sizeof(float));
                if (!tmp_features) goto cleanup;
                if (!gpu_split_spans) goto cleanup;
                if (dc_make_test_input(starts[ch], ends[ch] - starts[ch],
                        START, 9000u, features, router_inputs, symbols, bytes,
                        byte_present, roles, modalities, masks,
                        record_boundary, &in) != 0 ||
                    ama10_core_dynamic_cells_forward_opencl(&cells,
                        &gpu_split_state, params, &in, ch == 2u,
                        tmp_features,
                        (size_t)(ends[ch] - starts[ch] + 1u), chunk_spans,
                        (size_t)(ends[ch] - starts[ch] + 1u),
                        split_prob + starts[ch], split_hard + starts[ch],
                        split_forced + starts[ch], &cc) != 0 ||
                    dc_append_chunk_output(&gpu_split_count, cc,
                        tmp_features, chunk_spans, &gpu_split_count,
                        gpu_split_cells, gpu_split_spans) != 0) {
                    free(tmp_features); goto cleanup;
                }
                free(tmp_features);
            }
        }
        if (gpu_split_count != gpu_count ||
            !dc_spans_equal(gpu_spans, gpu_split_spans, gpu_count)) goto cleanup;
        for (size_t i = 0u; i < (size_t)gpu_count * DC_D; ++i) {
            double error = fabs((double)gpu_cells[i] - gpu_split_cells[i]);
            if (error > max_forward) max_forward = error;
            if (error > 3.0e-5) goto cleanup;
        }
        for (uint32_t i = 0u; i < N; ++i)
            if (fabs((double)gpu_prob[i] - split_prob[i]) > 3.0e-5 ||
                gpu_hard[i] != split_hard[i] ||
                gpu_forced[i] != split_forced[i]) goto cleanup;
    }
    state_count = cpu_count;
    if (!state_count) goto cleanup;
    if (out_max_forward_abs_error) *out_max_forward_abs_error = max_forward;
    if (out_max_vjp_abs_error) *out_max_vjp_abs_error = max_vjp;
    rc = 0;
cleanup:
    if (gpu_device_state_ready)
        ama10_core_dynamic_cell_state_destroy(&gpu_device_state);
    if (timing_state_ready) ama10_core_dynamic_cell_state_destroy(&timing_state);
    if (gpu_split_ready) ama10_core_dynamic_cell_state_destroy(&gpu_split_state);
    if (gpu_state_ready) ama10_core_dynamic_cell_state_destroy(&gpu_state);
    if (cells_ready) ama10_core_dynamic_cells_destroy(&cells);
    if (ctx && gpu_input_features_device)
        ama10_ocl_free(ctx, &gpu_input_features_device, nfeat * sizeof(float));
    if (ctx && gpu_input_router_device)
        ama10_ocl_free(ctx, &gpu_input_router_device, nrouter * sizeof(float));
    if (ctx && gpu_pool_dcell_device)
        ama10_ocl_free(ctx, &gpu_pool_dcell_device,
            (size_t)cpu_count * DC_D * sizeof(float));
    if (ctx && gpu_pool_two_features_device)
        ama10_ocl_free(ctx, &gpu_pool_two_features_device,
            2u * DC_D * sizeof(float));
    if (ctx && gpu_pool_one_cell_device)
        ama10_ocl_free(ctx, &gpu_pool_one_cell_device,
            DC_D * sizeof(float));
    if (cpu_split_ready) ama10_core_dynamic_cell_state_destroy(&cpu_split_state);
    if (cpu_state_ready) ama10_core_dynamic_cell_state_destroy(&cpu_state);
    free(params); free(cpu_dparams); free(gpu_dparams);
    free(features); free(router_inputs); free(cpu_cells); free(cpu_split_cells);
    free(gpu_cells); free(gpu_split_cells); free(cpu_prob); free(gpu_prob);
    free(split_prob); free(d_boundary); free(rate_d_cpu); free(rate_d_gpu);
    free(cpu_dx); free(gpu_dx);
    free(pool_dcell); free(pool_dfeatures_cpu); free(pool_dfeatures_gpu);
    free(pool_db_cpu); free(pool_db_gpu); free(pool_open_sum);
    free(pool_open_after); free(pool_open_before_cpu);
    free(pool_open_before_gpu);
    free(symbols); free(out_symbols); free(bytes); free(byte_present);
    free(record_boundary);
    free(masks); free(out_bytes); free(out_byte_present); free(out_masks);
    free(roles); free(modalities); free(cpu_hard); free(cpu_forced);
    free(gpu_hard); free(gpu_forced); free(split_hard); free(split_forced);
    free(cpu_spans); free(cpu_split_spans); free(gpu_spans);
    free(gpu_split_spans); free(chunk_spans);
#undef DC_TEST_ALLOC
    return rc;
}
