#include "ama10_core_predictive_trace.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#define PT_W AMA10_CORE_WIDTH
#define PT_R (2u * AMA10_CORE_WIDTH)

static const char pt_source[] =
"#define W 1024u\n#define R 2048u\n"
"inline float pt_sigmoid(float x){return x>=0.0f?1.0f/(1.0f+exp(-x)):exp(x)/(1.0f+exp(x));}\n"
"__kernel void pt_forward(__global const float*x,__global const float*lf,__global const float*ls,__global float*ft,__global float*st,__global float*r,uint n){uint d=(uint)get_global_id(0);if(d>=W)return;float af=pt_sigmoid(lf[d]),as=pt_sigmoid(ls[d]);for(uint t=0;t<n;t++){ulong so=(ulong)t*W+d,ro=(ulong)t*R+d;float f=ft[so],s=st[so],v=x[so];r[ro]=v-f;r[ro+W]=f-s;ft[so+W]=af*f+(1.0f-af)*v;st[so+W]=as*s+(1.0f-as)*f;}}\n"
"__kernel void pt_backward(__global const float*x,__global const float*lf,__global const float*ls,__global const float*ft,__global const float*st,__global const float*dr,__global const float*tf,__global const float*ts,__global float*dx,__global float*ifg,__global float*isg,__global float*glf,__global float*gls,uint n){uint d=(uint)get_global_id(0);if(d>=W)return;float af=pt_sigmoid(lf[d]),as=pt_sigmoid(ls[d]),df=tf[d],ds=ts[d],gf=0.0f,gs=0.0f;for(uint k=n;k>0u;k--){uint t=k-1u;ulong so=(ulong)t*W+d,ro=(ulong)t*R+d;float f=ft[so],s=st[so],v=x[so],g0=dr[ro],g1=dr[ro+W];dx[so]=g0+(1.0f-af)*df;gf+=df*(f-v)*af*(1.0f-af);gs+=ds*(s-f)*as*(1.0f-as);float dprevf=-g0+g1+af*df+(1.0f-as)*ds;float dprevs=-g1+as*ds;df=dprevf;ds=dprevs;}ifg[d]=df;isg[d]=ds;glf[d]=gf;gls[d]=gs;}\n";

static int pt_mul_size(size_t a, size_t b, size_t *out) {
    if (!out || (b != 0u && a > SIZE_MAX / b)) return -1;
    *out = a * b;
    return 0;
}

static int pt_finite_vector(const float *x, size_t n) {
    if (!x) return 0;
    for (size_t i = 0u; i < n; ++i)
        if (!isfinite(x[i])) return 0;
    return 1;
}

static float pt_sigmoid(float x) {
    if (x >= 0.0f) return 1.0f / (1.0f + expf(-x));
    {
        float e = expf(x);
        return e / (1.0f + e);
    }
}

static int pt_params_valid(const ama10_core_predictive_trace_params_t *p) {
    return p && pt_finite_vector(p->fast_logit, PT_W) &&
           pt_finite_vector(p->slow_logit, PT_W);
}

static int pt_state_valid(const ama10_core_predictive_trace_state_t *s) {
    return s && pt_finite_vector(s->fast, PT_W) &&
           pt_finite_vector(s->slow, PT_W);
}

static int pt_host_args_valid(const ama10_core_predictive_trace_params_t *p,
                              const ama10_core_predictive_trace_state_t *s,
                              const float *x, uint32_t n, const float *r) {
    size_t values;
    return pt_params_valid(p) && pt_state_valid(s) && x && r && n &&
           pt_mul_size((size_t)n, PT_W, &values) == 0 &&
           values <= SIZE_MAX / sizeof(float) &&
           pt_finite_vector(x, values);
}

void ama10_core_predictive_trace_params_default(
    ama10_core_predictive_trace_params_t *params) {
    if (!params) return;
    for (uint32_t d = 0u; d < PT_W; ++d) {
        params->fast_logit[d] = 0.0f;       /* a_fast=0.5 */
        params->slow_logit[d] = 4.59511985f; /* a_slow=0.99 */
    }
}

void ama10_core_predictive_trace_state_reset(
    ama10_core_predictive_trace_state_t *state) {
    if (state) memset(state, 0, sizeof(*state));
}

int ama10_core_predictive_trace_forward_cpu(
    const ama10_core_predictive_trace_params_t *params,
    ama10_core_predictive_trace_state_t *state,
    const float *features, uint32_t event_count, float *router_inputs) {
    if (!pt_host_args_valid(params, state, features, event_count,
                            router_inputs)) return -1;
    for (uint32_t t = 0u; t < event_count; ++t) {
        const size_t in = (size_t)t * PT_W;
        const size_t out = (size_t)t * PT_R;
        for (uint32_t d = 0u; d < PT_W; ++d) {
            float f = state->fast[d], s = state->slow[d];
            float x = features[in + d];
            float af = pt_sigmoid(params->fast_logit[d]);
            float as = pt_sigmoid(params->slow_logit[d]);
            router_inputs[out + d] = x - f;
            router_inputs[out + PT_W + d] = f - s;
            state->fast[d] = af * f + (1.0f - af) * x;
            state->slow[d] = as * s + (1.0f - as) * f;
        }
    }
    return pt_state_valid(state) &&
           pt_finite_vector(router_inputs, (size_t)event_count * PT_R) ? 0 : -2;
}

int ama10_core_predictive_trace_backward_cpu(
    const ama10_core_predictive_trace_params_t *params,
    const ama10_core_predictive_trace_state_t *initial_state,
    const float *features, uint32_t event_count,
    const float *d_router_inputs,
    const ama10_core_predictive_trace_state_t *terminal_state_gradient,
    float *d_features,
    ama10_core_predictive_trace_state_t *initial_state_gradient,
    ama10_core_predictive_trace_gradient_t *parameter_gradient) {
    float *tape = NULL;
    float *fast_tape, *slow_tape;
    size_t states, tape_values, feature_values, route_values;
    int rc = -1;
    if (!pt_params_valid(params) || !pt_state_valid(initial_state) ||
        !pt_state_valid(terminal_state_gradient) || !features ||
        !d_router_inputs || !d_features || !initial_state_gradient ||
        !parameter_gradient || !event_count ||
        pt_mul_size((size_t)event_count + 1u, PT_W, &states) != 0 ||
        pt_mul_size(states, 2u, &tape_values) != 0 ||
        pt_mul_size((size_t)event_count, PT_W, &feature_values) != 0 ||
        pt_mul_size((size_t)event_count, PT_R, &route_values) != 0 ||
        tape_values > SIZE_MAX / sizeof(float) ||
        feature_values > SIZE_MAX / sizeof(float) ||
        route_values > SIZE_MAX / sizeof(float) ||
        !pt_finite_vector(features, feature_values) ||
        !pt_finite_vector(d_router_inputs, route_values)) return -1;
    tape = (float *)malloc(tape_values * sizeof(float));
    if (!tape) return -2;
    fast_tape = tape;
    slow_tape = tape + states;
    memcpy(fast_tape, initial_state->fast, PT_W * sizeof(float));
    memcpy(slow_tape, initial_state->slow, PT_W * sizeof(float));
    for (uint32_t t = 0u; t < event_count; ++t) {
        size_t o = (size_t)t * PT_W;
        for (uint32_t d = 0u; d < PT_W; ++d) {
            float af = pt_sigmoid(params->fast_logit[d]);
            float as = pt_sigmoid(params->slow_logit[d]);
            float f = fast_tape[o + d], s = slow_tape[o + d];
            float x = features[o + d];
            fast_tape[o + PT_W + d] = af * f + (1.0f - af) * x;
            slow_tape[o + PT_W + d] = as * s + (1.0f - as) * f;
        }
    }
    memset(parameter_gradient, 0, sizeof(*parameter_gradient));
    for (uint32_t d = 0u; d < PT_W; ++d) {
        float af = pt_sigmoid(params->fast_logit[d]);
        float as = pt_sigmoid(params->slow_logit[d]);
        float df = terminal_state_gradient->fast[d];
        float ds = terminal_state_gradient->slow[d];
        float dlf = 0.0f, dls = 0.0f;
        for (uint32_t k = event_count; k > 0u; --k) {
            uint32_t t = k - 1u;
            size_t xo = (size_t)t * PT_W + d;
            size_t ro = (size_t)t * PT_R + d;
            float f = fast_tape[(size_t)t * PT_W + d];
            float s = slow_tape[(size_t)t * PT_W + d];
            float x = features[xo];
            float g0 = d_router_inputs[ro];
            float g1 = d_router_inputs[ro + PT_W];
            float previous_df, previous_ds;
            d_features[xo] = g0 + (1.0f - af) * df;
            dlf += df * (f - x) * af * (1.0f - af);
            dls += ds * (s - f) * as * (1.0f - as);
            previous_df = -g0 + g1 + af * df + (1.0f - as) * ds;
            previous_ds = -g1 + as * ds;
            df = previous_df;
            ds = previous_ds;
        }
        initial_state_gradient->fast[d] = df;
        initial_state_gradient->slow[d] = ds;
        parameter_gradient->fast_logit[d] = dlf;
        parameter_gradient->slow_logit[d] = dls;
    }
    rc = pt_finite_vector(d_features, feature_values) &&
         pt_state_valid(initial_state_gradient) &&
         pt_finite_vector(parameter_gradient->fast_logit, PT_W) &&
         pt_finite_vector(parameter_gradient->slow_logit, PT_W) ? 0 : -3;
    free(tape);
    return rc;
}

static int pt_round(ama10_ocl_ctx_t *ctx, size_t n,
                    size_t *global, size_t *local) {
    size_t l, rem;
    if (!ctx || !n || !global || !local || !ctx->info.max_wg_size) return -1;
    l = ctx->info.max_wg_size < 64u ? ctx->info.max_wg_size : 64u;
    while (l && (l & (l - 1u)) != 0u) l &= l - 1u;
    if (!l || n > SIZE_MAX - (l - 1u)) return -1;
    rem = n % l;
    *global = rem ? n + l - rem : n;
    *local = l;
    return 0;
}

static int pt_set_mem(ama10_cl_kernel_t k, uint32_t i, ama10_cl_mem_t m) {
    return ama10_ocl_set_arg(k, i, sizeof(m), &m);
}

static int pt_set_u32(ama10_cl_kernel_t k, uint32_t i, uint32_t v) {
    return ama10_ocl_set_arg(k, i, sizeof(v), &v);
}

static int pt_buffer_has(ama10_ocl_ctx_t *ctx, ama10_cl_mem_t mem,
                         size_t needed) {
    size_t actual = 0u;
    int status = 0;
    return ctx && mem && ama10_ocl_mem_size(ctx, mem, &actual, &status) == 0 &&
           status == 0 && actual >= needed;
}

static void pt_release_mem(ama10_core_predictive_trace_t *t,
                           ama10_cl_mem_t *m, size_t bytes) {
    if (t && t->ctx && t->ctx->initialized && m && *m)
        ama10_ocl_free(t->ctx, m, bytes);
}

int ama10_core_predictive_trace_init(
    ama10_core_predictive_trace_t *t,
    ama10_ocl_ctx_t *ctx, uint32_t max_events) {
    size_t route_values, tape_values, feature_values;
    if (!t || !ctx || !ctx->initialized || !max_events ||
        pt_mul_size((size_t)max_events, PT_R, &route_values) != 0 ||
        pt_mul_size((size_t)max_events, PT_W, &feature_values) != 0 ||
        pt_mul_size((size_t)max_events + 1u, PT_W, &tape_values) != 0 ||
        route_values > SIZE_MAX / sizeof(float) ||
        feature_values > SIZE_MAX / sizeof(float) ||
        tape_values > SIZE_MAX / sizeof(float)) return -1;
    memset(t, 0, sizeof(*t));
    t->ctx = ctx;
    t->max_events = max_events;
    t->vector_bytes = (size_t)PT_W * sizeof(float);
    t->router_bytes = route_values * sizeof(float);
    t->tape_bytes = tape_values * sizeof(float);
    if (t->vector_bytes > ctx->info.max_mem_alloc_bytes ||
        t->router_bytes > ctx->info.max_mem_alloc_bytes ||
        t->tape_bytes > ctx->info.max_mem_alloc_bytes ||
        ama10_ocl_build_program_quiet(ctx, pt_source, NULL,
                                      &t->program) != 0 ||
        ama10_ocl_create_kernel(t->program, "pt_forward", &t->forward) != 0 ||
        ama10_ocl_create_kernel(t->program, "pt_backward", &t->backward) != 0)
        goto fail;
#define PT_ALLOC(field, bytes) do { t->field = ama10_ocl_alloc(ctx, (bytes)); \
    if (!t->field) goto fail; } while (0)
    PT_ALLOC(fast_logits, t->vector_bytes);
    PT_ALLOC(slow_logits, t->vector_bytes);
    PT_ALLOC(router_inputs, t->router_bytes);
    PT_ALLOC(fast_tape, t->tape_bytes);
    PT_ALLOC(slow_tape, t->tape_bytes);
    PT_ALLOC(d_router_inputs, t->router_bytes);
    PT_ALLOC(d_features, feature_values * sizeof(float));
    PT_ALLOC(terminal_fast_cotangent, t->vector_bytes);
    PT_ALLOC(terminal_slow_cotangent, t->vector_bytes);
    PT_ALLOC(initial_fast_cotangent, t->vector_bytes);
    PT_ALLOC(initial_slow_cotangent, t->vector_bytes);
    PT_ALLOC(fast_logit_gradient, t->vector_bytes);
    PT_ALLOC(slow_logit_gradient, t->vector_bytes);
#undef PT_ALLOC
    t->initialized = 1u;
    return 0;
fail:
    ama10_core_predictive_trace_destroy(t);
    return -2;
}

void ama10_core_predictive_trace_destroy(
    ama10_core_predictive_trace_t *t) {
    if (!t) return;
    if (t->ctx && t->ctx->initialized) {
        size_t feature_bytes = (size_t)t->max_events * t->vector_bytes;
        pt_release_mem(t, &t->fast_logits, t->vector_bytes);
        pt_release_mem(t, &t->slow_logits, t->vector_bytes);
        pt_release_mem(t, &t->router_inputs, t->router_bytes);
        pt_release_mem(t, &t->fast_tape, t->tape_bytes);
        pt_release_mem(t, &t->slow_tape, t->tape_bytes);
        pt_release_mem(t, &t->d_router_inputs, t->router_bytes);
        pt_release_mem(t, &t->d_features, feature_bytes);
        pt_release_mem(t, &t->terminal_fast_cotangent, t->vector_bytes);
        pt_release_mem(t, &t->terminal_slow_cotangent, t->vector_bytes);
        pt_release_mem(t, &t->initial_fast_cotangent, t->vector_bytes);
        pt_release_mem(t, &t->initial_slow_cotangent, t->vector_bytes);
        pt_release_mem(t, &t->fast_logit_gradient, t->vector_bytes);
        pt_release_mem(t, &t->slow_logit_gradient, t->vector_bytes);
        if (t->forward) ama10_ocl_release_kernel(t->forward);
        if (t->backward) ama10_ocl_release_kernel(t->backward);
        if (t->program) ama10_ocl_release_program(t->program);
    }
    memset(t, 0, sizeof(*t));
}

int ama10_core_predictive_trace_bind_params(
    ama10_core_predictive_trace_t *t,
    const ama10_core_predictive_trace_params_t *params) {
    if (!t || !t->initialized || !pt_params_valid(params) ||
        ama10_ocl_h2d(t->ctx, t->fast_logits, 0u, params->fast_logit,
                      t->vector_bytes) != 0 ||
        ama10_ocl_h2d(t->ctx, t->slow_logits, 0u, params->slow_logit,
                      t->vector_bytes) != 0) return -1;
    memcpy(t->forward_fast_logit, params->fast_logit, t->vector_bytes);
    memcpy(t->forward_slow_logit, params->slow_logit, t->vector_bytes);
    t->parameters_bound = 1;
    return 0;
}

void ama10_core_predictive_trace_unbind_params(
    ama10_core_predictive_trace_t *t) {
    if (t) t->parameters_bound = 0;
}

int ama10_core_predictive_trace_forward_opencl(
    ama10_core_predictive_trace_t *t,
    const ama10_core_predictive_trace_params_t *params,
    ama10_core_predictive_trace_state_t *state,
    ama10_cl_mem_t features, uint32_t event_count,
    ama10_cl_mem_t *out_router_inputs) {
    size_t global, local, feature_bytes;
    if (!t || !t->initialized || !pt_params_valid(params) ||
        !pt_state_valid(state) || !event_count || event_count > t->max_events ||
        !out_router_inputs ||
        pt_mul_size((size_t)event_count, t->vector_bytes, &feature_bytes) != 0 ||
        !pt_buffer_has(t->ctx, features, feature_bytes) ||
        pt_round(t->ctx, PT_W, &global, &local) != 0 ||
        (!t->parameters_bound &&
         (ama10_ocl_h2d(t->ctx, t->fast_logits, 0u, params->fast_logit,
                        t->vector_bytes) != 0 ||
          ama10_ocl_h2d(t->ctx, t->slow_logits, 0u, params->slow_logit,
                        t->vector_bytes) != 0)) ||
        ama10_ocl_h2d(t->ctx, t->fast_tape, 0u, state->fast,
                      t->vector_bytes) != 0 ||
        ama10_ocl_h2d(t->ctx, t->slow_tape, 0u, state->slow,
                      t->vector_bytes) != 0 ||
        pt_set_mem(t->forward, 0u, features) != 0 ||
        pt_set_mem(t->forward, 1u, t->fast_logits) != 0 ||
        pt_set_mem(t->forward, 2u, t->slow_logits) != 0 ||
        pt_set_mem(t->forward, 3u, t->fast_tape) != 0 ||
        pt_set_mem(t->forward, 4u, t->slow_tape) != 0 ||
        pt_set_mem(t->forward, 5u, t->router_inputs) != 0 ||
        pt_set_u32(t->forward, 6u, event_count) != 0 ||
        ama10_ocl_launch_1d(t->ctx, t->forward, global, local) != 0 ||
        ama10_ocl_d2h(t->ctx, state->fast, t->fast_tape,
                      (size_t)event_count * t->vector_bytes,
                      t->vector_bytes) != 0 ||
        ama10_ocl_d2h(t->ctx, state->slow, t->slow_tape,
                      (size_t)event_count * t->vector_bytes,
                      t->vector_bytes) != 0) return -1;
    t->forward_length = event_count;
    t->forward_features = features;
    memcpy(t->forward_fast_logit, params->fast_logit, t->vector_bytes);
    memcpy(t->forward_slow_logit, params->slow_logit, t->vector_bytes);
    *out_router_inputs = t->router_inputs;
    return 0;
}

int ama10_core_predictive_trace_backward_device(
    ama10_core_predictive_trace_t *t,
    const ama10_core_predictive_trace_params_t *params,
    ama10_cl_mem_t features_device,
    ama10_cl_mem_t d_router_inputs_device,
    uint32_t event_count,
    const ama10_core_predictive_trace_state_t *terminal_state_gradient,
    ama10_cl_mem_t *out_d_features_device,
    ama10_core_predictive_trace_state_t *initial_state_gradient,
    ama10_core_predictive_trace_gradient_t *parameter_gradient) {
    size_t global, local, feature_bytes, router_bytes;
    int rc = -1;
    if (out_d_features_device) *out_d_features_device = NULL;
    if (!t || !t->initialized || !pt_params_valid(params) ||
        !features_device || !d_router_inputs_device ||
        !event_count || event_count != t->forward_length ||
        features_device != t->forward_features || !out_d_features_device ||
        memcmp(params->fast_logit, t->forward_fast_logit,
               t->vector_bytes) != 0 ||
        memcmp(params->slow_logit, t->forward_slow_logit,
               t->vector_bytes) != 0 ||
        !pt_state_valid(terminal_state_gradient) ||
        !initial_state_gradient || !parameter_gradient ||
        pt_mul_size((size_t)event_count, PT_W * sizeof(float),
                    &feature_bytes) != 0 ||
        pt_mul_size((size_t)event_count, PT_R * sizeof(float),
                    &router_bytes) != 0 ||
        !pt_buffer_has(t->ctx, features_device, feature_bytes) ||
        !pt_buffer_has(t->ctx, d_router_inputs_device, router_bytes) ||
        pt_round(t->ctx, PT_W, &global, &local) != 0 ||
        ama10_ocl_h2d(t->ctx, t->terminal_fast_cotangent, 0u,
            terminal_state_gradient->fast, t->vector_bytes) != 0 ||
        ama10_ocl_h2d(t->ctx, t->terminal_slow_cotangent, 0u,
            terminal_state_gradient->slow, t->vector_bytes) != 0 ||
        pt_set_mem(t->backward, 0u, features_device) != 0 ||
        pt_set_mem(t->backward, 1u, t->fast_logits) != 0 ||
        pt_set_mem(t->backward, 2u, t->slow_logits) != 0 ||
        pt_set_mem(t->backward, 3u, t->fast_tape) != 0 ||
        pt_set_mem(t->backward, 4u, t->slow_tape) != 0 ||
        pt_set_mem(t->backward, 5u, d_router_inputs_device) != 0 ||
        pt_set_mem(t->backward, 6u, t->terminal_fast_cotangent) != 0 ||
        pt_set_mem(t->backward, 7u, t->terminal_slow_cotangent) != 0 ||
        pt_set_mem(t->backward, 8u, t->d_features) != 0 ||
        pt_set_mem(t->backward, 9u, t->initial_fast_cotangent) != 0 ||
        pt_set_mem(t->backward, 10u, t->initial_slow_cotangent) != 0 ||
        pt_set_mem(t->backward, 11u, t->fast_logit_gradient) != 0 ||
        pt_set_mem(t->backward, 12u, t->slow_logit_gradient) != 0 ||
        pt_set_u32(t->backward, 13u, event_count) != 0 ||
        ama10_ocl_launch_1d(t->ctx, t->backward, global, local) != 0 ||
        ama10_ocl_d2h(t->ctx, initial_state_gradient->fast,
            t->initial_fast_cotangent, 0u, t->vector_bytes) != 0 ||
        ama10_ocl_d2h(t->ctx, initial_state_gradient->slow,
            t->initial_slow_cotangent, 0u, t->vector_bytes) != 0 ||
        ama10_ocl_d2h(t->ctx, parameter_gradient->fast_logit,
            t->fast_logit_gradient, 0u, t->vector_bytes) != 0 ||
        ama10_ocl_d2h(t->ctx, parameter_gradient->slow_logit,
            t->slow_logit_gradient, 0u, t->vector_bytes) != 0) goto done;
    *out_d_features_device = t->d_features;
    rc = pt_state_valid(initial_state_gradient) &&
         pt_finite_vector(parameter_gradient->fast_logit, PT_W) &&
         pt_finite_vector(parameter_gradient->slow_logit, PT_W) ? 0 : -2;
done:
    return rc;
}

int ama10_core_predictive_trace_backward_opencl(
    ama10_core_predictive_trace_t *t,
    const ama10_core_predictive_trace_params_t *params,
    ama10_cl_mem_t features, uint32_t event_count,
    const float *d_router_inputs,
    const ama10_core_predictive_trace_state_t *terminal_state_gradient,
    float *d_features,
    ama10_core_predictive_trace_state_t *initial_state_gradient,
    ama10_core_predictive_trace_gradient_t *parameter_gradient) {
    ama10_cl_mem_t d_features_device = NULL;
    int rc;
    if (!t || !t->initialized || !d_router_inputs || !d_features ||
        !event_count || event_count != t->forward_length ||
        !pt_finite_vector(d_router_inputs, (size_t)event_count * PT_R) ||
        ama10_ocl_h2d(t->ctx, t->d_router_inputs, 0u, d_router_inputs,
            (size_t)event_count * PT_R * sizeof(float)) != 0) return -1;
    rc = ama10_core_predictive_trace_backward_device(t, params, features,
        t->d_router_inputs, event_count, terminal_state_gradient,
        &d_features_device, initial_state_gradient, parameter_gradient);
    if (rc != 0 || ama10_ocl_d2h(t->ctx, d_features, d_features_device,
            0u, (size_t)event_count * PT_W * sizeof(float)) != 0) return -2;
    return pt_finite_vector(d_features, (size_t)event_count * PT_W) ? 0 : -3;
}

static uint32_t pt_rng(uint32_t *s) {
    *s = *s * UINT32_C(1664525) + UINT32_C(1013904223);
    return *s;
}

static float pt_rand_float(uint32_t *s) {
    return ((float)(pt_rng(s) >> 8) / 16777216.0f - 0.5f) * 0.2f;
}

static double pt_objective(const ama10_core_predictive_trace_params_t *p,
                           const ama10_core_predictive_trace_state_t *initial,
                           const float *x, uint32_t n, const float *dr,
                           const ama10_core_predictive_trace_state_t *terminal) {
    ama10_core_predictive_trace_state_t final = *initial;
    float *r = (float *)malloc((size_t)n * PT_R * sizeof(float));
    double sum = 0.0;
    if (!r || ama10_core_predictive_trace_forward_cpu(p, &final, x, n, r) != 0) {
        free(r);
        return NAN;
    }
    for (size_t i = 0u; i < (size_t)n * PT_R; ++i)
        sum += (double)r[i] * dr[i];
    for (uint32_t d = 0u; d < PT_W; ++d)
        sum += (double)final.fast[d] * terminal->fast[d] +
               (double)final.slow[d] * terminal->slow[d];
    free(r);
    return sum;
}

static double pt_abs_diff(double a, double b) {
    double x = fabs(a - b);
    return isfinite(x) ? x : HUGE_VAL;
}

static int pt_opencl_device_vjp_composition_test(
    ama10_core_predictive_trace_t *t,
    const ama10_core_predictive_trace_params_t *p,
    const ama10_core_predictive_trace_state_t *initial,
    const ama10_core_predictive_trace_state_t *terminal,
    const float *x, const float *dr, uint32_t n, uint32_t split,
    const float *expected_dx,
    const ama10_core_predictive_trace_state_t *expected_initial_gradient,
    const ama10_core_predictive_trace_gradient_t *expected_parameter_gradient,
    double *out_max_error) {
    ama10_cl_mem_t xdev = NULL, drdev = NULL, x1dev = NULL, x2dev = NULL;
    ama10_cl_mem_t dr1dev = NULL, dr2dev = NULL, dxdev = NULL;
    ama10_cl_mem_t routed = NULL;
    ama10_core_predictive_trace_state_t state, mid, gmid, ginit;
    ama10_core_predictive_trace_gradient_t gfull, g2, g1;
    float *dx = NULL;
    size_t xbytes = (size_t)n * PT_W * sizeof(float);
    size_t drbytes = (size_t)n * PT_R * sizeof(float);
    size_t x1bytes = (size_t)split * PT_W * sizeof(float);
    size_t x2bytes = (size_t)(n - split) * PT_W * sizeof(float);
    size_t dr1bytes = (size_t)split * PT_R * sizeof(float);
    size_t dr2bytes = (size_t)(n - split) * PT_R * sizeof(float);
    double max_error = 0.0;
    int rc = -1;
    if (!t || !t->initialized || !p || !initial || !terminal || !x || !dr ||
        !expected_dx || !expected_initial_gradient ||
        !expected_parameter_gradient || !out_max_error || split == 0u ||
        split >= n) return -1;
    *out_max_error = 0.0;
    dx = (float *)malloc(xbytes);
    if (!dx) goto done;
    xdev = ama10_ocl_alloc(t->ctx, xbytes);
    drdev = ama10_ocl_alloc(t->ctx, drbytes);
    x1dev = ama10_ocl_alloc(t->ctx, x1bytes);
    x2dev = ama10_ocl_alloc(t->ctx, x2bytes);
    dr1dev = ama10_ocl_alloc(t->ctx, dr1bytes);
    dr2dev = ama10_ocl_alloc(t->ctx, dr2bytes);
    if (!xdev || !drdev || !x1dev || !x2dev || !dr1dev || !dr2dev ||
        ama10_ocl_h2d(t->ctx, xdev, 0u, x, xbytes) != 0 ||
        ama10_ocl_h2d(t->ctx, drdev, 0u, dr, drbytes) != 0 ||
        ama10_ocl_h2d(t->ctx, x1dev, 0u, x, x1bytes) != 0 ||
        ama10_ocl_h2d(t->ctx, x2dev, 0u, x + (size_t)split * PT_W,
                      x2bytes) != 0 ||
        ama10_ocl_h2d(t->ctx, dr1dev, 0u, dr, dr1bytes) != 0 ||
        ama10_ocl_h2d(t->ctx, dr2dev, 0u,
            dr + (size_t)split * PT_R, dr2bytes) != 0) goto done;

    /* Full-sequence device VJP, with no feature-gradient readback in the API. */
    state = *initial;
    if (ama10_core_predictive_trace_forward_opencl(t, p, &state, xdev, n,
            &routed) != 0) goto done;
    if (ama10_core_predictive_trace_backward_device(t, p, xdev, drdev, n,
            terminal, &dxdev, &state, &gfull) != 0 || !dxdev ||
        ama10_ocl_d2h(t->ctx, dx, dxdev, 0u, xbytes) != 0) goto done;
    for (size_t i = 0u; i < (size_t)n * PT_W; ++i)
        max_error = fmax(max_error, pt_abs_diff(dx[i], expected_dx[i]));
    for (uint32_t d = 0u; d < PT_W; ++d) {
        max_error = fmax(max_error, pt_abs_diff(state.fast[d],
            expected_initial_gradient->fast[d]));
        max_error = fmax(max_error, pt_abs_diff(state.slow[d],
            expected_initial_gradient->slow[d]));
        max_error = fmax(max_error, pt_abs_diff(gfull.fast_logit[d],
            expected_parameter_gradient->fast_logit[d]));
        max_error = fmax(max_error, pt_abs_diff(gfull.slow_logit[d],
            expected_parameter_gradient->slow_logit[d]));
    }

    /* Recompute two chunks in forward order, then propagate the second
       chunk's state cotangent into the first chunk during reverse replay. */
    mid = *initial;
    if (ama10_core_predictive_trace_forward_opencl(t, p, &mid, x1dev, split,
            &routed) != 0) goto done;
    state = mid;
    if (ama10_core_predictive_trace_forward_opencl(t, p, &state, x2dev,
            n - split, &routed) != 0 ||
        ama10_core_predictive_trace_backward_device(t, p, x2dev, dr2dev,
            n - split, terminal, &dxdev, &gmid, &g2) != 0 ||
        ama10_ocl_d2h(t->ctx, dx + (size_t)split * PT_W, dxdev, 0u,
            x2bytes) != 0) goto done;
    state = *initial;
    if (ama10_core_predictive_trace_forward_opencl(t, p, &state, x1dev,
            split, &routed) != 0 ||
        ama10_core_predictive_trace_backward_device(t, p, x1dev, dr1dev,
            split, &gmid, &dxdev, &ginit, &g1) != 0 ||
        !dxdev) goto done;
    /* Read the first segment into the beginning of dx after the second
       segment was already captured at its proper offset. */
    if (ama10_ocl_d2h(t->ctx, dx, dxdev, 0u, x1bytes) != 0) goto done;
    for (size_t i = 0u; i < (size_t)n * PT_W; ++i)
        max_error = fmax(max_error, pt_abs_diff(dx[i], expected_dx[i]));
    for (uint32_t d = 0u; d < PT_W; ++d) {
        max_error = fmax(max_error, pt_abs_diff(ginit.fast[d],
            expected_initial_gradient->fast[d]));
        max_error = fmax(max_error, pt_abs_diff(ginit.slow[d],
            expected_initial_gradient->slow[d]));
        max_error = fmax(max_error, pt_abs_diff(g1.fast_logit[d] +
            g2.fast_logit[d], expected_parameter_gradient->fast_logit[d]));
        max_error = fmax(max_error, pt_abs_diff(g1.slow_logit[d] +
            g2.slow_logit[d], expected_parameter_gradient->slow_logit[d]));
    }
    if (!isfinite(max_error) || max_error > 2.0e-5) goto done;
    *out_max_error = max_error;
    rc = 0;
done:
    if (xdev) ama10_ocl_free(t->ctx, &xdev, xbytes);
    if (drdev) ama10_ocl_free(t->ctx, &drdev, drbytes);
    if (x1dev) ama10_ocl_free(t->ctx, &x1dev, x1bytes);
    if (x2dev) ama10_ocl_free(t->ctx, &x2dev, x2bytes);
    if (dr1dev) ama10_ocl_free(t->ctx, &dr1dev, dr1bytes);
    if (dr2dev) ama10_ocl_free(t->ctx, &dr2dev, dr2bytes);
    free(dx);
    return rc;
}

int ama10_core_predictive_trace_self_test(
    ama10_ocl_ctx_t *ctx, double *out_max_forward_error,
    double *out_max_vjp_error, double *out_max_finite_difference_error) {
    enum { N = 5, SPLIT = 2 };
    ama10_core_predictive_trace_params_t p;
    ama10_core_predictive_trace_state_t initial, whole, segmented;
    ama10_core_predictive_trace_state_t terminal, whole_initial_grad;
    ama10_core_predictive_trace_gradient_t whole_param_grad;
    ama10_core_predictive_trace_gradient_t split_param_grad;
    float *x = NULL, *router = NULL, *split_router = NULL, *dr = NULL;
    float *dx = NULL, *split_dx = NULL;
    double max_fwd = 0.0, max_vjp = 0.0, max_fd = 0.0;
    uint32_t rng = UINT32_C(0x414d5535);
    int rc = -1;
    if (!out_max_forward_error || !out_max_vjp_error ||
        !out_max_finite_difference_error) return -1;
    *out_max_forward_error = *out_max_vjp_error =
        *out_max_finite_difference_error = 0.0;
    ama10_core_predictive_trace_params_default(&p);
    ama10_core_predictive_trace_state_reset(&initial);
    for (uint32_t d = 0u; d < PT_W; ++d) {
        initial.fast[d] = pt_rand_float(&rng);
        initial.slow[d] = pt_rand_float(&rng);
        p.fast_logit[d] += pt_rand_float(&rng) * 0.3f;
        p.slow_logit[d] += pt_rand_float(&rng) * 0.02f;
        terminal.fast[d] = pt_rand_float(&rng);
        terminal.slow[d] = pt_rand_float(&rng);
    }
    x = (float *)malloc((size_t)N * PT_W * sizeof(float));
    router = (float *)malloc((size_t)N * PT_R * sizeof(float));
    split_router = (float *)malloc((size_t)N * PT_R * sizeof(float));
    dr = (float *)malloc((size_t)N * PT_R * sizeof(float));
    dx = (float *)malloc((size_t)N * PT_W * sizeof(float));
    split_dx = (float *)malloc((size_t)N * PT_W * sizeof(float));
    if (!x || !router || !split_router || !dr || !dx || !split_dx) goto done;
    for (size_t i = 0u; i < (size_t)N * PT_W; ++i) x[i] = pt_rand_float(&rng);
    for (size_t i = 0u; i < (size_t)N * PT_R; ++i) dr[i] = pt_rand_float(&rng);
    whole = initial;
    if (ama10_core_predictive_trace_forward_cpu(&p, &whole, x, N, router) != 0)
        goto done;
    segmented = initial;
    if (ama10_core_predictive_trace_forward_cpu(&p, &segmented, x, SPLIT,
            split_router) != 0 ||
        ama10_core_predictive_trace_forward_cpu(&p, &segmented,
            x + (size_t)SPLIT * PT_W, N - SPLIT,
            split_router + (size_t)SPLIT * PT_R) != 0) goto done;
    for (size_t i = 0u; i < (size_t)N * PT_R; ++i)
        if (pt_abs_diff(router[i], split_router[i]) > max_fwd)
            max_fwd = pt_abs_diff(router[i], split_router[i]);
    for (uint32_t d = 0u; d < PT_W; ++d) {
        double e0 = pt_abs_diff(whole.fast[d], segmented.fast[d]);
        double e1 = pt_abs_diff(whole.slow[d], segmented.slow[d]);
        if (e0 > max_fwd) max_fwd = e0;
        if (e1 > max_fwd) max_fwd = e1;
    }
    if (max_fwd > 1.0e-6) goto done;
    if (ama10_core_predictive_trace_backward_cpu(&p, &initial, x, N, dr,
            &terminal, dx, &whole_initial_grad, &whole_param_grad) != 0)
        goto done;

    /* Reverse segmented VJP: propagate the second chunk's input-state
       cotangent as the first chunk's terminal cotangent, with shared params. */
    {
        ama10_core_predictive_trace_state_t middle = initial;
        ama10_core_predictive_trace_state_t gmid, ginit;
        float *drouter2 = dr + (size_t)SPLIT * PT_R;
        float *dx1 = split_dx, *dx2 = split_dx + (size_t)SPLIT * PT_W;
        ama10_core_predictive_trace_gradient_t g2, g1;
        if (ama10_core_predictive_trace_forward_cpu(&p, &middle, x,
                SPLIT, split_router) != 0 ||
            ama10_core_predictive_trace_backward_cpu(&p, &middle,
                x + (size_t)SPLIT * PT_W, N - SPLIT, drouter2, &terminal,
                dx2, &gmid, &g2) != 0 ||
            ama10_core_predictive_trace_backward_cpu(&p, &initial, x,
                SPLIT, dr, &gmid, dx1, &ginit, &g1) != 0) goto done;
        for (uint32_t d = 0u; d < PT_W; ++d) {
            split_param_grad.fast_logit[d] = g1.fast_logit[d] + g2.fast_logit[d];
            split_param_grad.slow_logit[d] = g1.slow_logit[d] + g2.slow_logit[d];
            max_vjp = fmax(max_vjp, pt_abs_diff(ginit.fast[d],
                                                 whole_initial_grad.fast[d]));
            max_vjp = fmax(max_vjp, pt_abs_diff(ginit.slow[d],
                                                 whole_initial_grad.slow[d]));
            max_vjp = fmax(max_vjp, pt_abs_diff(split_param_grad.fast_logit[d],
                                                 whole_param_grad.fast_logit[d]));
            max_vjp = fmax(max_vjp, pt_abs_diff(split_param_grad.slow_logit[d],
                                                 whole_param_grad.slow_logit[d]));
        }
        for (size_t i = 0u; i < (size_t)N * PT_W; ++i)
            max_vjp = fmax(max_vjp, pt_abs_diff(dx[i], split_dx[i]));
        if (max_vjp > 2.0e-5) goto done;
    }

    /* Central finite differences for a feature and both learned time scales. */
    {
        const double eps = 1.0e-3;
        const size_t xi = (size_t)3u * PT_W + 17u;
        double plus, minus, fd;
        x[xi] += (float)eps;
        plus = pt_objective(&p, &initial, x, N, dr, &terminal);
        x[xi] -= (float)(2.0 * eps);
        minus = pt_objective(&p, &initial, x, N, dr, &terminal);
        x[xi] += (float)eps;
        fd = (plus - minus) / (2.0 * eps);
        max_fd = pt_abs_diff(fd, dx[xi]);
        {
            float old = p.fast_logit[17];
            p.fast_logit[17] = old + (float)eps;
            plus = pt_objective(&p, &initial, x, N, dr, &terminal);
            p.fast_logit[17] = old - (float)eps;
            minus = pt_objective(&p, &initial, x, N, dr, &terminal);
            p.fast_logit[17] = old;
            fd = (plus - minus) / (2.0 * eps);
            max_fd = fmax(max_fd, pt_abs_diff(fd,
                whole_param_grad.fast_logit[17]));
        }
        {
            float old = p.slow_logit[29];
            p.slow_logit[29] = old + (float)eps;
            plus = pt_objective(&p, &initial, x, N, dr, &terminal);
            p.slow_logit[29] = old - (float)eps;
            minus = pt_objective(&p, &initial, x, N, dr, &terminal);
            p.slow_logit[29] = old;
            fd = (plus - minus) / (2.0 * eps);
            max_fd = fmax(max_fd, pt_abs_diff(fd,
                whole_param_grad.slow_logit[29]));
        }
        if (!isfinite(max_fd) || max_fd > 2.0e-3) goto done;
    }

    if (ctx) {
        ama10_core_predictive_trace_t gpu;
        ama10_core_predictive_trace_state_t gpu_state = initial;
        ama10_core_predictive_trace_state_t gpu_initial_grad;
        ama10_core_predictive_trace_gradient_t gpu_param_grad;
        ama10_ocl_ctx_t *c = ctx;
        ama10_cl_mem_t xdev = NULL, rdev = NULL;
        size_t xbytes = (size_t)N * PT_W * sizeof(float);
        double device_composition_error = 0.0;
        float *rgpu = NULL, *dxgpu = NULL;
        memset(&gpu, 0, sizeof(gpu));
        rgpu = (float *)malloc((size_t)N * PT_R * sizeof(float));
        dxgpu = (float *)malloc((size_t)N * PT_W * sizeof(float));
        if (!rgpu || !dxgpu || ama10_core_predictive_trace_init(&gpu, c, N) != 0)
            goto gpu_done;
        xdev = ama10_ocl_alloc(c, xbytes);
        if (!xdev || ama10_ocl_h2d(c, xdev, 0u, x, xbytes) != 0 ||
            ama10_core_predictive_trace_forward_opencl(&gpu, &p, &gpu_state,
                xdev, N, &rdev) != 0 ||
            ama10_ocl_d2h(c, rgpu, rdev, 0u,
                (size_t)N * PT_R * sizeof(float)) != 0) goto gpu_done;
        for (size_t i = 0u; i < (size_t)N * PT_R; ++i)
            max_fwd = fmax(max_fwd, pt_abs_diff(router[i], rgpu[i]));
        for (uint32_t d = 0u; d < PT_W; ++d) {
            max_fwd = fmax(max_fwd, pt_abs_diff(whole.fast[d], gpu_state.fast[d]));
            max_fwd = fmax(max_fwd, pt_abs_diff(whole.slow[d], gpu_state.slow[d]));
        }
        if (max_fwd > 1.0e-5 || ama10_core_predictive_trace_backward_opencl(
                &gpu, &p, xdev, N, dr, &terminal, dxgpu,
                &gpu_initial_grad, &gpu_param_grad) != 0) goto gpu_done;
        for (size_t i = 0u; i < (size_t)N * PT_W; ++i)
            max_vjp = fmax(max_vjp, pt_abs_diff(dx[i], dxgpu[i]));
        for (uint32_t d = 0u; d < PT_W; ++d) {
            max_vjp = fmax(max_vjp, pt_abs_diff(whole_initial_grad.fast[d],
                                                 gpu_initial_grad.fast[d]));
            max_vjp = fmax(max_vjp, pt_abs_diff(whole_initial_grad.slow[d],
                                                 gpu_initial_grad.slow[d]));
            max_vjp = fmax(max_vjp, pt_abs_diff(whole_param_grad.fast_logit[d],
                                                 gpu_param_grad.fast_logit[d]));
            max_vjp = fmax(max_vjp, pt_abs_diff(whole_param_grad.slow_logit[d],
                                                 gpu_param_grad.slow_logit[d]));
        }
        if (max_vjp > 2.0e-5 ||
            pt_opencl_device_vjp_composition_test(&gpu, &p, &initial,
                &terminal, x, dr, N, SPLIT, dx, &whole_initial_grad,
                &whole_param_grad, &device_composition_error) != 0)
            goto gpu_done;
        max_vjp = fmax(max_vjp, device_composition_error);
        rc = 0;
gpu_done:
        if (xdev) ama10_ocl_free(c, &xdev, (size_t)N * PT_W * sizeof(float));
        ama10_core_predictive_trace_destroy(&gpu);
        free(rgpu); free(dxgpu);
        if (rc != 0) goto done;
    } else {
        rc = 0;
    }
    *out_max_forward_error = max_fwd;
    *out_max_vjp_error = max_vjp;
    *out_max_finite_difference_error = max_fd;
done:
    free(x); free(router); free(split_router); free(dr); free(dx); free(split_dx);
    return rc;
}
