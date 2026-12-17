#include "ama10_core_ctc_objective.h"

#include <float.h>
#include <math.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

#define ACTC_V AMA10_CORE_CTC_VOCAB_SIZE
#define ACTC_NEG_INF (-INFINITY)

static const char actc_opencl_source_a[] =
"inline float actc_cl_logadd(float a,float b){float ninf=as_float(0xff800000u);if(a==ninf)return b;if(b==ninf)return a;float hi=fmax(a,b),lo=fmin(a,b);return hi+log1p(exp(lo-hi));}\n"
"inline uint actc_cl_label(uint s,__global const uint*t,uint base){return(s&1u)?t[base+s/2u]:319u;}\n"
"inline int actc_cl_skip(uint d,__global const uint*t,uint base,uint l){if(d<2u||!(d&1u))return 0;uint i=d/2u;return i<l&&t[base+i]!=t[base+i-1u];}\n"
"__kernel void actc_logsoftmax(__global const float*x,__global float*lp,__global const uint*tl,__global uint*status,uint time,uint batch){size_t row=get_global_id(0);size_t rows=(size_t)time*(size_t)batch;if(row>=rows)return;uint b=(uint)(row/(size_t)time),t=(uint)(row%(size_t)time);size_t base=row*320u;if(t>=tl[b]){status[row]=0u;for(uint v=0u;v<320u;v++)lp[base+v]=0.0f;return;}float mx=-3.402823466e+38f;uint bad=0u;for(uint v=0u;v<320u;v++){float q=x[base+v];if(!isfinite(q))bad=1u;mx=fmax(mx,q);}if(bad){status[row]=1u;for(uint v=0u;v<320u;v++)lp[base+v]=0.0f;return;}float den=0.0f;for(uint v=0u;v<320u;v++)den+=exp(x[base+v]-mx);float norm=mx+log(den);status[row]=0u;for(uint v=0u;v<320u;v++)lp[base+v]=x[base+v]-norm;}\n"
"__kernel void actc_forward(__global const float*lp,__global const uint*target,__global const uint*tl,__global const uint*ll,__global float*a,__global float*z,uint time,uint target_cap){uint b=(uint)get_group_id(0),lane=(uint)get_local_id(0),width=(uint)get_local_size(0);uint tlen=tl[b],llen=ll[b],states=2u*llen+1u,stride=2u*target_cap+1u,tbase=b*target_cap;for(uint s=lane;s<states;s+=width){size_t ix=((size_t)b*time)*stride+s;a[ix]=s==0u?lp[((size_t)b*time)*320u+319u]:(s==1u?lp[((size_t)b*time)*320u+target[tbase]]:as_float(0xff800000u));}barrier(CLK_GLOBAL_MEM_FENCE);for(uint t=1u;t<tlen;t++){for(uint s=lane;s<states;s+=width){size_t prev=((size_t)b*time+t-1u)*stride+s;float incoming=a[prev];if(s>=1u)incoming=actc_cl_logadd(incoming,a[prev-1u]);if(actc_cl_skip(s,target,tbase,llen))incoming=actc_cl_logadd(incoming,a[prev-2u]);uint lab=actc_cl_label(s,target,tbase);a[((size_t)b*time+t)*stride+s]=incoming+lp[((size_t)b*time+t)*320u+lab];}barrier(CLK_GLOBAL_MEM_FENCE);}if(lane==0u){size_t last=((size_t)b*time+tlen-1u)*stride;z[b]=actc_cl_logadd(a[last+states-1u],a[last+states-2u]);}}\n";

static const char actc_opencl_source_b[] =
"__kernel void actc_backward(__global const float*lp,__global const uint*target,__global const uint*tl,__global const uint*ll,__global float*bt,uint time,uint target_cap){uint b=(uint)get_group_id(0),lane=(uint)get_local_id(0),width=(uint)get_local_size(0);uint tlen=tl[b],llen=ll[b],states=2u*llen+1u,stride=2u*target_cap+1u,tbase=b*target_cap;uint last_t=tlen-1u;for(uint s=lane;s<states;s+=width){size_t ix=((size_t)b*time+last_t)*stride+s;bt[ix]=(s==states-1u||s==states-2u)?0.0f:as_float(0xff800000u);}barrier(CLK_GLOBAL_MEM_FENCE);for(int ti=(int)tlen-2;ti>=0;--ti){uint t=(uint)ti;for(uint s=lane;s<states;s+=width){size_t next=((size_t)b*time+t+1u)*stride+s;uint lab=actc_cl_label(s,target,tbase);float outgoing=lp[((size_t)b*time+t+1u)*320u+lab]+bt[next];if(s+1u<states){uint d=s+1u;uint dl=actc_cl_label(d,target,tbase);outgoing=actc_cl_logadd(outgoing,lp[((size_t)b*time+t+1u)*320u+dl]+bt[next+1u]);}if(s+2u<states&&actc_cl_skip(s+2u,target,tbase,llen)){uint d=s+2u;uint dl=actc_cl_label(d,target,tbase);outgoing=actc_cl_logadd(outgoing,lp[((size_t)b*time+t+1u)*320u+dl]+bt[next+2u]);}bt[((size_t)b*time+t)*stride+s]=outgoing;}barrier(CLK_GLOBAL_MEM_FENCE);}}\n"
"__kernel void actc_gradient(__global const float*lp,__global const uint*target,__global const uint*tl,__global const uint*ll,__global const float*a,__global const float*bt,__global const float*z,__global float*dx,uint batch,uint time,uint target_cap,uint total_tokens){size_t ix=get_global_id(0),count=(size_t)batch*(size_t)time*320u;if(ix>=count)return;size_t v=ix%320u,row=ix/320u,b=row/(size_t)time,t=row%(size_t)time;uint tlen=tl[b],llen=ll[b],states=2u*llen+1u,stride=2u*target_cap+1u;if(t>=tlen){dx[ix]=0.0f;return;}size_t lpbase=row*320u;float occupancy=0.0f;size_t abase=row*stride;size_t tbase=b*target_cap;for(uint s=0u;s<states;s++){if(actc_cl_label(s,target,(uint)tbase)==(uint)v){float q=a[abase+s]+bt[abase+s]-z[b];occupancy+=exp(q);}}float probability=exp(lp[lpbase+v]);dx[ix]=(probability-occupancy)/(float)total_tokens;}\n"
"__kernel void actc_reduce_loss(__global const float*z,uint batch,uint total_tokens,__global float*loss){if(get_global_id(0)!=0u)return;float sum=0.0f;for(uint b=0u;b<batch;b++)sum-=z[b];loss[0]=sum/(float)total_tokens;}\n";

static double actc_logadd(double a, double b) {
    double hi;
    double lo;
    if (a == ACTC_NEG_INF) return b;
    if (b == ACTC_NEG_INF) return a;
    hi = a > b ? a : b;
    lo = a > b ? b : a;
    return hi + log1p(exp(lo - hi));
}

static size_t actc_label(size_t state, const uint32_t *target_ids) {
    return (state & 1u) ? (size_t)target_ids[state / 2u] :
                          (size_t)AMA10_CORE_CTC_BLANK_ID;
}

static int actc_skip_allowed(size_t destination,
                             const uint32_t *target_ids,
                             size_t target_length) {
    size_t target_index;
    if (destination < 2u || (destination & 1u) == 0u) return 0;
    target_index = destination / 2u;
    return target_index < target_length &&
           target_ids[target_index] != target_ids[target_index - 1u];
}

static int actc_size_product(size_t a, size_t b, size_t *out) {
    if (!out || (b != 0u && a > SIZE_MAX / b)) return -1;
    *out = a * b;
    return 0;
}

int ama10_core_ctc_objective_compute(
    const float *logits,
    uint32_t time,
    const uint32_t *target_ids,
    uint32_t target_length,
    float *out_loss,
    float *out_d_logits) {
    const size_t vocab = (size_t)AMA10_CORE_CTC_VOCAB_SIZE;
    const size_t t_count = (size_t)time;
    const size_t target_count = (size_t)target_length;
    const size_t state_count = target_count * 2u + 1u;
    size_t logits_count;
    size_t state_cells;
    double *log_probs = NULL;
    double *alpha = NULL;
    double *beta = NULL;
    double *gradient = NULL;
    double log_z;
    double loss;
    int result = -5;

    if (!logits || !target_ids || !out_loss || !out_d_logits ||
        out_loss == out_d_logits || time == 0u ||
        time > AMA10_CORE_CTC_MAX_TIME || target_length == 0u ||
        target_length > AMA10_CORE_CTC_MAX_TARGET)
        return -1;
    for (size_t i = 0u; i < target_count; ++i)
        if (target_ids[i] >= AMA10_CORE_CTC_BYTE_COUNT) return -1;

    {
        size_t minimum_time = target_count;
        for (size_t i = 1u; i < target_count; ++i)
            if (target_ids[i] == target_ids[i - 1u]) ++minimum_time;
        if (minimum_time > t_count) return -2;
    }

    if (actc_size_product(t_count, vocab, &logits_count) != 0 ||
        actc_size_product(t_count, state_count, &state_cells) != 0 ||
        state_cells > SIZE_MAX / sizeof(double) ||
        logits_count > SIZE_MAX / sizeof(double))
        return -1;

    log_probs = (double *)malloc(logits_count * sizeof(double));
    alpha = (double *)malloc(state_cells * sizeof(double));
    beta = (double *)malloc(state_cells * sizeof(double));
    gradient = (double *)malloc(logits_count * sizeof(double));
    if (!log_probs || !alpha || !beta || !gradient) {
        result = -3;
        goto cleanup;
    }

    for (size_t t = 0u; t < t_count; ++t) {
        const size_t row = t * vocab;
        double maximum = -INFINITY;
        double exp_sum = 0.0;
        for (size_t v = 0u; v < vocab; ++v) {
            const double value = (double)logits[row + v];
            if (!isfinite(value)) {
                result = -4;
                goto cleanup;
            }
            if (value > maximum) maximum = value;
        }
        for (size_t v = 0u; v < vocab; ++v)
            exp_sum += exp((double)logits[row + v] - maximum);
        if (!(exp_sum > 0.0) || !isfinite(exp_sum)) goto cleanup;
        {
            const double log_norm = maximum + log(exp_sum);
            for (size_t v = 0u; v < vocab; ++v)
                log_probs[row + v] = (double)logits[row + v] - log_norm;
        }
    }

    for (size_t i = 0u; i < state_cells; ++i) {
        alpha[i] = ACTC_NEG_INF;
        beta[i] = ACTC_NEG_INF;
    }
    alpha[0u] = log_probs[(size_t)AMA10_CORE_CTC_BLANK_ID];
    alpha[1u] = log_probs[(size_t)target_ids[0u]];

    for (size_t t = 1u; t < t_count; ++t) {
        const size_t previous = (t - 1u) * state_count;
        const size_t current = t * state_count;
        for (size_t s = 0u; s < state_count; ++s) {
            double incoming = alpha[previous + s];
            if (s >= 1u)
                incoming = actc_logadd(incoming, alpha[previous + s - 1u]);
            if (actc_skip_allowed(s, target_ids, target_count))
                incoming = actc_logadd(incoming, alpha[previous + s - 2u]);
            alpha[current + s] = incoming +
                log_probs[t * vocab + actc_label(s, target_ids)];
        }
    }

    {
        const size_t last = (t_count - 1u) * state_count;
        log_z = actc_logadd(alpha[last + state_count - 1u],
                            alpha[last + state_count - 2u]);
    }
    if (!isfinite(log_z)) goto cleanup;

    {
        const size_t last = (t_count - 1u) * state_count;
        beta[last + state_count - 1u] = 0.0;
        beta[last + state_count - 2u] = 0.0;
    }
    for (size_t t = t_count - 1u; t > 0u;) {
        const size_t current_t = --t;
        const size_t current = current_t * state_count;
        const size_t next = (current_t + 1u) * state_count;
        for (size_t s = 0u; s < state_count; ++s) {
            double outgoing = log_probs[(current_t + 1u) * vocab +
                                        actc_label(s, target_ids)] +
                              beta[next + s];
            if (s + 1u < state_count) {
                const size_t destination = s + 1u;
                const double candidate =
                    log_probs[(current_t + 1u) * vocab +
                              actc_label(destination, target_ids)] +
                    beta[next + destination];
                outgoing = actc_logadd(outgoing, candidate);
            }
            if (s + 2u < state_count &&
                actc_skip_allowed(s + 2u, target_ids, target_count)) {
                const size_t destination = s + 2u;
                const double candidate =
                    log_probs[(current_t + 1u) * vocab +
                              actc_label(destination, target_ids)] +
                    beta[next + destination];
                outgoing = actc_logadd(outgoing, candidate);
            }
            beta[current + s] = outgoing;
        }
    }

    loss = -log_z / (double)target_count;
    if (!isfinite(loss) || loss > (double)FLT_MAX) goto cleanup;
    for (size_t t = 0u; t < t_count; ++t) {
        double occupancy[AMA10_CORE_CTC_MAX_TARGET * 2u + 1u];
        double by_class[ACTC_V];
        const size_t row = t * vocab;
        const size_t state_row = t * state_count;
        memset(by_class, 0, sizeof(by_class));
        for (size_t s = 0u; s < state_count; ++s) {
            const double log_posterior = alpha[state_row + s] +
                                         beta[state_row + s] - log_z;
            occupancy[s] = isfinite(log_posterior) ? exp(log_posterior) : 0.0;
            by_class[actc_label(s, target_ids)] += occupancy[s];
        }
        for (size_t v = 0u; v < vocab; ++v) {
            const double probability = exp(log_probs[row + v]);
            gradient[row + v] =
                (probability - by_class[v]) / (double)target_count;
            if (!isfinite(gradient[row + v])) goto cleanup;
        }
    }

    if (!isfinite((double)(float)loss)) goto cleanup;
    for (size_t i = 0u; i < logits_count; ++i) {
        const float value = (float)gradient[i];
        if (!isfinite((double)value)) goto cleanup;
    }
    for (size_t i = 0u; i < logits_count; ++i) {
        const float value = (float)gradient[i];
        out_d_logits[i] = value;
    }
    *out_loss = (float)loss;
    result = 0;

cleanup:
    free(log_probs);
    free(alpha);
    free(beta);
    free(gradient);
    return result;
}

typedef struct {
    const float *logits;
    size_t time;
    const uint32_t *target_ids;
    size_t target_length;
    uint32_t alphabet[AMA10_CORE_CTC_MAX_TARGET + 1u];
    size_t alphabet_length;
    uint32_t path[AMA10_CORE_CTC_MAX_TIME];
    double *occupancy;
    double total_probability;
} actc_reference_t;

static void actc_reference_visit(actc_reference_t *reference,
                                 size_t time_index,
                                 double path_probability) {
    if (time_index < reference->time) {
        const size_t row = time_index * (size_t)ACTC_V;
        double maximum = -INFINITY;
        double denominator = 0.0;
        for (size_t v = 0u; v < (size_t)ACTC_V; ++v) {
            const double value = (double)reference->logits[row + v];
            if (value > maximum) maximum = value;
        }
        for (size_t v = 0u; v < (size_t)ACTC_V; ++v)
            denominator += exp((double)reference->logits[row + v] - maximum);
        for (size_t a = 0u; a < reference->alphabet_length; ++a) {
            const uint32_t label = reference->alphabet[a];
            const double probability =
                exp((double)reference->logits[row + (size_t)label] - maximum) /
                denominator;
            reference->path[time_index] = label;
            actc_reference_visit(reference, time_index + 1u,
                                 path_probability * probability);
        }
        return;
    }

    {
        size_t matched = 0u;
        uint32_t previous = AMA10_CORE_CTC_BLANK_ID;
        int valid = 1;
        for (size_t t = 0u; t < reference->time; ++t) {
            const uint32_t label = reference->path[t];
            if (label != AMA10_CORE_CTC_BLANK_ID && label != previous) {
                if (matched >= reference->target_length ||
                    label != reference->target_ids[matched]) {
                    valid = 0;
                    break;
                }
                ++matched;
            }
            previous = label;
        }
        if (valid && matched == reference->target_length) {
            reference->total_probability += path_probability;
            for (size_t t = 0u; t < reference->time; ++t)
                reference->occupancy[t * (size_t)ACTC_V +
                                     (size_t)reference->path[t]] +=
                    path_probability;
        }
    }
}

static int actc_reference_compute(const float *logits,
                                  size_t time,
                                  const uint32_t *target_ids,
                                  size_t target_length,
                                  double *out_loss,
                                  double *out_gradient) {
    actc_reference_t reference;
    const size_t cells = time * (size_t)ACTC_V;
    double *occupancy = (double *)calloc(cells, sizeof(double));
    if (!occupancy) return -1;
    memset(&reference, 0, sizeof(reference));
    reference.logits = logits;
    reference.time = time;
    reference.target_ids = target_ids;
    reference.target_length = target_length;
    reference.occupancy = occupancy;
    reference.alphabet[reference.alphabet_length++] =
        AMA10_CORE_CTC_BLANK_ID;
    for (size_t i = 0u; i < target_length; ++i) {
        size_t j;
        for (j = 0u; j < reference.alphabet_length; ++j)
            if (reference.alphabet[j] == target_ids[i]) break;
        if (j == reference.alphabet_length)
            reference.alphabet[reference.alphabet_length++] = target_ids[i];
    }
    actc_reference_visit(&reference, 0u, 1.0);
    if (!(reference.total_probability > 0.0) ||
        !isfinite(reference.total_probability)) {
        free(occupancy);
        return -1;
    }
    *out_loss = -log(reference.total_probability) / (double)target_length;
    for (size_t t = 0u; t < time; ++t) {
        const size_t row = t * (size_t)ACTC_V;
        double maximum = -INFINITY;
        double denominator = 0.0;
        for (size_t v = 0u; v < (size_t)ACTC_V; ++v)
            if ((double)logits[row + v] > maximum)
                maximum = (double)logits[row + v];
        for (size_t v = 0u; v < (size_t)ACTC_V; ++v)
            denominator += exp((double)logits[row + v] - maximum);
        for (size_t v = 0u; v < (size_t)ACTC_V; ++v) {
            const double probability =
                exp((double)logits[row + v] - maximum) / denominator;
            const double posterior = occupancy[row + v] /
                                     reference.total_probability;
            out_gradient[row + v] =
                (probability - posterior) / (double)target_length;
        }
    }
    free(occupancy);
    return 0;
}

int ama10_core_ctc_objective_self_test(void) {
    const uint32_t repeated_target[2] = { 7u, 7u };
    const uint32_t invalid_target[2] = { 7u, 7u };
    const uint32_t blank_path_target[2] = { 7u, 12u };
    const uint32_t nonfinite_target[1] = { 4u };
    const size_t repeated_time = 3u;
    const size_t blank_path_time = 3u;
    float repeated_logits[3u * AMA10_CORE_CTC_VOCAB_SIZE];
    float blank_logits[3u * AMA10_CORE_CTC_VOCAB_SIZE];
    float actual_gradient[3u * AMA10_CORE_CTC_VOCAB_SIZE];
    float reference_gradient[3u * AMA10_CORE_CTC_VOCAB_SIZE];
    float loss = -1.0f;
    double reference_loss = 0.0;
    double reference_gradient_double[3u * AMA10_CORE_CTC_VOCAB_SIZE];
    int status;

    for (size_t t = 0u; t < repeated_time; ++t) {
        for (size_t v = 0u; v < (size_t)ACTC_V; ++v) {
            const int centered = (int)((t * 17u + v * 7u) % 31u) - 15;
            repeated_logits[t * (size_t)ACTC_V + v] =
                (float)centered * 0.017f;
            blank_logits[t * (size_t)ACTC_V + v] =
                (float)(centered + ((v == 12u) ? 3 : 0)) * 0.019f;
        }
    }

    status = ama10_core_ctc_objective_compute(
        repeated_logits, (uint32_t)repeated_time, repeated_target, 2u,
        &loss, actual_gradient);
    if (status != 0 || actc_reference_compute(
            repeated_logits, repeated_time, repeated_target, 2u,
            &reference_loss, reference_gradient_double) != 0)
        return -1;
    if (fabs((double)loss - reference_loss) > 2e-6) return -2;
    for (size_t i = 0u; i < repeated_time * (size_t)ACTC_V; ++i) {
        reference_gradient[i] = (float)reference_gradient_double[i];
        if (fabs((double)actual_gradient[i] -
                 (double)reference_gradient[i]) > 2e-6)
            return -3;
    }

    {
        const size_t checks[][2] = {
            { 0u, 7u }, { 0u, AMA10_CORE_CTC_BLANK_ID },
            { 1u, 12u }, { 2u, 7u }, { 2u, AMA10_CORE_CTC_BLANK_ID }
        };
        const double epsilon = 0.002;
        for (size_t k = 0u; k < sizeof(checks) / sizeof(checks[0]); ++k) {
            const size_t index = checks[k][0] * (size_t)ACTC_V + checks[k][1];
            float plus_loss = 0.0f;
            float minus_loss = 0.0f;
            const float original = repeated_logits[index];
            repeated_logits[index] = (float)((double)original + epsilon);
            status = ama10_core_ctc_objective_compute(
                repeated_logits, (uint32_t)repeated_time, repeated_target, 2u,
                &plus_loss, actual_gradient);
            if (status != 0) return -4;
            repeated_logits[index] = (float)((double)original - epsilon);
            status = ama10_core_ctc_objective_compute(
                repeated_logits, (uint32_t)repeated_time, repeated_target, 2u,
                &minus_loss, actual_gradient);
            repeated_logits[index] = original;
            if (status != 0) return -5;
            {
                const double numeric =
                    ((double)plus_loss - (double)minus_loss) / (2.0 * epsilon);
                if (fabs(numeric -
                         (double)reference_gradient[
                             checks[k][0] * (size_t)ACTC_V + checks[k][1]]) >
                    8e-4)
                    return -6;
            }
        }
    }

    status = ama10_core_ctc_objective_compute(
        blank_logits, (uint32_t)blank_path_time, blank_path_target, 2u,
        &loss, actual_gradient);
    if (status != 0 || actc_reference_compute(
            blank_logits, blank_path_time, blank_path_target, 2u,
            &reference_loss, reference_gradient_double) != 0)
        return -7;
    if (fabs((double)loss - reference_loss) > 2e-6) return -8;
    for (size_t i = 0u; i < blank_path_time * (size_t)ACTC_V; ++i)
        if (fabs((double)actual_gradient[i] - reference_gradient_double[i]) >
            2e-6)
            return -9;

    loss = 123.0f;
    status = ama10_core_ctc_objective_compute(
        repeated_logits, 2u, invalid_target, 2u, &loss, actual_gradient);
    if (status != -2 || loss != 123.0f) return -10;

    repeated_logits[0] = NAN;
    status = ama10_core_ctc_objective_compute(
        repeated_logits, (uint32_t)repeated_time, nonfinite_target, 1u,
        &loss, actual_gradient);
    repeated_logits[0] = 0.0f;
    if (status != -4) return -11;
    return 0;
}

static int actc_ocl_local_size(ama10_ocl_ctx_t *ctx, size_t *out_local) {
    size_t local;
    if (!ctx || !out_local || !ctx->info.max_wg_size) return -1;
    local = ctx->info.max_wg_size < 128u ? ctx->info.max_wg_size : 128u;
    while (local && (local & (local - 1u)) != 0u) local &= local - 1u;
    if (!local) return -1;
    *out_local = local;
    return 0;
}

static size_t actc_ocl_round_up(size_t n, size_t multiple) {
    if (!multiple || n > SIZE_MAX - (multiple - 1u)) return 0u;
    return ((n + multiple - 1u) / multiple) * multiple;
}

static int actc_ocl_set_mem(ama10_cl_kernel_t kernel, uint32_t index,
                            ama10_cl_mem_t memory) {
    return ama10_ocl_set_arg(kernel, index, sizeof(memory), &memory);
}

static int actc_ocl_set_u32(ama10_cl_kernel_t kernel, uint32_t index,
                            uint32_t value) {
    return ama10_ocl_set_arg(kernel, index, sizeof(value), &value);
}

static void actc_ocl_free_one(ama10_core_ctc_opencl_t *objective,
                              ama10_cl_mem_t *memory, size_t bytes) {
    if (objective && objective->ctx && objective->ctx->initialized && memory &&
        *memory)
        ama10_ocl_free(objective->ctx, memory, bytes);
}

static void actc_ocl_release_buffers(ama10_core_ctc_opencl_t *objective) {
    size_t rows, logits, states, dp;
    size_t target_bytes = 0u, length_bytes = 0u, logp_bytes = 0u;
    size_t dp_bytes = 0u, likelihood_bytes = 0u, status_bytes = 0u;
    if (!objective) return;
    if (objective->capacity_batch && objective->capacity_time &&
        objective->capacity_target &&
        actc_size_product(objective->capacity_batch,
                          objective->capacity_time, &rows) == 0 &&
        actc_size_product(rows, (size_t)ACTC_V, &logits) == 0 &&
        actc_size_product(objective->capacity_target, 2u, &states) == 0 &&
        states < SIZE_MAX &&
        actc_size_product(rows, states + 1u, &dp) == 0 &&
        actc_size_product(objective->capacity_batch,
                          objective->capacity_target, &target_bytes) == 0 &&
        actc_size_product(target_bytes, sizeof(uint32_t),
                          &target_bytes) == 0 &&
        actc_size_product(objective->capacity_batch, sizeof(uint32_t),
                          &length_bytes) == 0 &&
        actc_size_product(logits, sizeof(float), &logp_bytes) == 0 &&
        actc_size_product(dp, sizeof(float), &dp_bytes) == 0 &&
        actc_size_product(objective->capacity_batch, sizeof(float),
                          &likelihood_bytes) == 0 &&
        actc_size_product(rows, sizeof(uint32_t), &status_bytes) == 0) {
        actc_ocl_free_one(objective, &objective->target_ids, target_bytes);
        actc_ocl_free_one(objective, &objective->time_lengths, length_bytes);
        actc_ocl_free_one(objective, &objective->target_lengths,
                          length_bytes);
        actc_ocl_free_one(objective, &objective->log_probs, logp_bytes);
        actc_ocl_free_one(objective, &objective->alpha, dp_bytes);
        actc_ocl_free_one(objective, &objective->beta, dp_bytes);
        actc_ocl_free_one(objective, &objective->log_likelihood,
                          likelihood_bytes);
        actc_ocl_free_one(objective, &objective->loss, sizeof(float));
        actc_ocl_free_one(objective, &objective->row_status, status_bytes);
    }
    objective->capacity_batch = 0u;
    objective->capacity_time = 0u;
    objective->capacity_target = 0u;
}

static int actc_ocl_reserve(ama10_core_ctc_opencl_t *objective,
                            size_t batch, size_t time, size_t target_capacity) {
    enum { ACTC_BUFFER_COUNT = 9 };
    ama10_cl_mem_t fresh[ACTC_BUFFER_COUNT] = {
        NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL
    };
    size_t sizes[ACTC_BUFFER_COUNT];
    size_t rows, logits, target_cells, states, dp, i;
    size_t max_alloc;
    size_t old_rows = 0u, old_logits = 0u, old_target = 0u, old_states = 0u;
    if (!objective || !objective->initialized || !batch || !time ||
        !target_capacity) return -1;
    if (objective->capacity_batch >= batch &&
        objective->capacity_time >= time &&
        objective->capacity_target >= target_capacity) return 0;
    if (actc_size_product(batch, time, &rows) != 0 ||
        actc_size_product(rows, (size_t)ACTC_V, &logits) != 0 ||
        actc_size_product(batch, target_capacity, &target_cells) != 0 ||
        actc_size_product(target_capacity, 2u, &states) != 0 ||
        states == SIZE_MAX ||
        actc_size_product(rows, states + 1u, &dp) != 0)
        return -1;
    sizes[7] = sizeof(float);
    if (actc_size_product(target_cells, sizeof(uint32_t), &sizes[0]) != 0 ||
        actc_size_product(batch, sizeof(uint32_t), &sizes[1]) != 0 ||
        actc_size_product(batch, sizeof(uint32_t), &sizes[2]) != 0 ||
        actc_size_product(logits, sizeof(float), &sizes[3]) != 0 ||
        actc_size_product(dp, sizeof(float), &sizes[4]) != 0 ||
        actc_size_product(dp, sizeof(float), &sizes[5]) != 0 ||
        actc_size_product(batch, sizeof(float), &sizes[6]) != 0 ||
        actc_size_product(rows, sizeof(uint32_t), &sizes[8]) != 0)
        return -1;
    max_alloc = objective->ctx->info.max_mem_alloc_bytes > (uint64_t)SIZE_MAX ?
                SIZE_MAX : (size_t)objective->ctx->info.max_mem_alloc_bytes;
    for (i = 0u; i < ACTC_BUFFER_COUNT; ++i)
        if (!sizes[i] || sizes[i] > max_alloc) return -2;
    for (i = 0u; i < ACTC_BUFFER_COUNT; ++i) {
        fresh[i] = ama10_ocl_alloc(objective->ctx, sizes[i]);
        if (!fresh[i]) {
            for (size_t j = 0u; j < ACTC_BUFFER_COUNT; ++j)
                actc_ocl_free_one(objective, &fresh[j], sizes[j]);
            return -3;
        }
    }
    if (objective->capacity_batch && objective->capacity_time &&
        objective->capacity_target) {
        old_rows = objective->capacity_batch * objective->capacity_time;
        old_logits = old_rows * (size_t)ACTC_V * sizeof(float);
        old_target = objective->capacity_batch * objective->capacity_target *
                     sizeof(uint32_t);
        old_states = old_rows * (2u * objective->capacity_target + 1u) *
                     sizeof(float);
        actc_ocl_free_one(objective, &objective->target_ids, old_target);
        actc_ocl_free_one(objective, &objective->time_lengths,
                          objective->capacity_batch * sizeof(uint32_t));
        actc_ocl_free_one(objective, &objective->target_lengths,
                          objective->capacity_batch * sizeof(uint32_t));
        actc_ocl_free_one(objective, &objective->log_probs, old_logits);
        actc_ocl_free_one(objective, &objective->alpha, old_states);
        actc_ocl_free_one(objective, &objective->beta, old_states);
        actc_ocl_free_one(objective, &objective->log_likelihood,
                          objective->capacity_batch * sizeof(float));
        actc_ocl_free_one(objective, &objective->loss, sizeof(float));
        actc_ocl_free_one(objective, &objective->row_status,
                          old_rows * sizeof(uint32_t));
    }
    objective->target_ids = fresh[0];
    objective->time_lengths = fresh[1];
    objective->target_lengths = fresh[2];
    objective->log_probs = fresh[3];
    objective->alpha = fresh[4];
    objective->beta = fresh[5];
    objective->log_likelihood = fresh[6];
    objective->loss = fresh[7];
    objective->row_status = fresh[8];
    objective->capacity_batch = batch;
    objective->capacity_time = time;
    objective->capacity_target = target_capacity;
    return 0;
}

int ama10_core_ctc_opencl_init(ama10_core_ctc_opencl_t *objective,
                               ama10_ocl_ctx_t *ctx) {
    size_t source_a_bytes, source_b_bytes;
    char *source;
    int build_status;
    if (!objective || !ctx || !ctx->initialized) return -1;
    memset(objective, 0, sizeof(*objective));
    objective->ctx = ctx;
    source_a_bytes = strlen(actc_opencl_source_a);
    source_b_bytes = strlen(actc_opencl_source_b);
    if (source_a_bytes > SIZE_MAX - source_b_bytes - 1u) return -2;
    source = (char *)malloc(source_a_bytes + source_b_bytes + 1u);
    if (!source) return -2;
    memcpy(source, actc_opencl_source_a, source_a_bytes);
    memcpy(source + source_a_bytes, actc_opencl_source_b, source_b_bytes + 1u);
    build_status = ama10_ocl_build_program(ctx, source, NULL,
                                          &objective->program);
    free(source);
    if (actc_ocl_local_size(ctx, &objective->local_size) != 0 ||
        build_status != 0 ||
        ama10_ocl_create_kernel(objective->program, "actc_logsoftmax",
                                &objective->log_softmax) != 0 ||
        ama10_ocl_create_kernel(objective->program, "actc_forward",
                                &objective->forward) != 0 ||
        ama10_ocl_create_kernel(objective->program, "actc_backward",
                                &objective->backward) != 0 ||
        ama10_ocl_create_kernel(objective->program, "actc_gradient",
                                &objective->gradient) != 0 ||
        ama10_ocl_create_kernel(objective->program, "actc_reduce_loss",
                                &objective->reduce_loss) != 0) {
        ama10_core_ctc_opencl_destroy(objective);
        return -2;
    }
    objective->initialized = 1;
    return 0;
}

void ama10_core_ctc_opencl_destroy(ama10_core_ctc_opencl_t *objective) {
    if (!objective) return;
    actc_ocl_release_buffers(objective);
    if (objective->ctx && objective->ctx->initialized) {
        if (objective->log_softmax)
            ama10_ocl_release_kernel(objective->log_softmax);
        if (objective->forward) ama10_ocl_release_kernel(objective->forward);
        if (objective->backward) ama10_ocl_release_kernel(objective->backward);
        if (objective->gradient) ama10_ocl_release_kernel(objective->gradient);
        if (objective->reduce_loss)
            ama10_ocl_release_kernel(objective->reduce_loss);
        if (objective->program) ama10_ocl_release_program(objective->program);
    }
    memset(objective, 0, sizeof(*objective));
}

static int actc_ocl_buffer_ok(ama10_ocl_ctx_t *ctx, ama10_cl_mem_t memory,
                              size_t bytes) {
    size_t actual = 0u;
    int cl_status = 0;
    return memory && ama10_ocl_mem_size(ctx, memory, &actual, &cl_status) == 0 &&
           cl_status == 0 && actual >= bytes;
}

static int actc_ocl_external(ama10_core_ctc_opencl_t *objective,
                             ama10_cl_mem_t memory, size_t bytes) {
    const ama10_cl_mem_t internal[] = {
        objective->target_ids, objective->time_lengths,
        objective->target_lengths, objective->log_probs, objective->alpha,
        objective->beta, objective->log_likelihood, objective->loss,
        objective->row_status
    };
    if (!actc_ocl_buffer_ok(objective->ctx, memory, bytes)) return 0;
    for (size_t i = 0u; i < sizeof(internal) / sizeof(internal[0]); ++i)
        if (memory == internal[i]) return 0;
    return 1;
}

int ama10_core_ctc_opencl_compute(
    ama10_core_ctc_opencl_t *objective,
    ama10_cl_mem_t logits,
    uint32_t batch,
    uint32_t time,
    uint32_t target_capacity,
    const uint32_t *host_target_ids,
    const uint32_t *host_time_lengths,
    const uint32_t *host_target_lengths,
    ama10_cl_mem_t d_logits,
    float *out_loss) {
    size_t rows, logits_count, logits_bytes, target_cells, target_bytes;
    size_t length_bytes, status_bytes, global_rows, global_gradient;
    size_t total_tokens = 0u;
    uint32_t total_tokens_u32;
    uint32_t batch_arg = batch, time_arg = time, target_cap_arg = target_capacity;
    uint32_t total_arg;
    uint32_t *host_status = NULL;
    float device_loss = 0.0f;
    int rc = -6;

    if (!objective || !objective->initialized || !objective->ctx ||
        !objective->ctx->initialized || !logits || !d_logits || !out_loss ||
        logits == d_logits || !batch || time == 0u ||
        time > AMA10_CORE_CTC_MAX_TIME || target_capacity == 0u ||
        target_capacity > AMA10_CORE_CTC_MAX_TARGET || !host_target_ids ||
        !host_time_lengths || !host_target_lengths)
        return -1;
    if (actc_size_product((size_t)batch, (size_t)time, &rows) != 0 ||
        actc_size_product(rows, (size_t)ACTC_V, &logits_count) != 0 ||
        actc_size_product(logits_count, sizeof(float), &logits_bytes) != 0 ||
        actc_size_product((size_t)batch, (size_t)target_capacity,
                          &target_cells) != 0 ||
        actc_size_product(target_cells, sizeof(uint32_t), &target_bytes) != 0 ||
        actc_size_product((size_t)batch, sizeof(uint32_t), &length_bytes) != 0 ||
        actc_size_product(rows, sizeof(uint32_t), &status_bytes) != 0)
        return -1;
    for (size_t b = 0u; b < (size_t)batch; ++b) {
        const uint32_t time_length = host_time_lengths[b];
        const uint32_t target_length = host_target_lengths[b];
        const size_t base = b * (size_t)target_capacity;
        size_t minimum_time = (size_t)target_length;
        if (time_length == 0u || time_length > time || target_length == 0u ||
            target_length > target_capacity) return -1;
        for (size_t i = 0u; i < (size_t)target_length; ++i) {
            if (host_target_ids[base + i] >= AMA10_CORE_CTC_BYTE_COUNT)
                return -1;
            if (i > 0u && host_target_ids[base + i] == host_target_ids[base + i - 1u])
                ++minimum_time;
        }
        if (minimum_time > (size_t)time_length) return -2;
        if (total_tokens > SIZE_MAX - (size_t)target_length) return -1;
        total_tokens += (size_t)target_length;
    }
    if (total_tokens == 0u || total_tokens > UINT32_MAX) return -1;
    total_tokens_u32 = (uint32_t)total_tokens;
    total_arg = total_tokens_u32;
    rc = actc_ocl_reserve(objective, batch, time, target_capacity);
    if (rc != 0) return -6;
    if (!actc_ocl_external(objective, logits, logits_bytes) ||
        !actc_ocl_external(objective, d_logits, logits_bytes) ||
        logits == d_logits) return -3;
    host_status = (uint32_t *)malloc(status_bytes);
    if (!host_status) return -4;
    if (ama10_ocl_h2d(objective->ctx, objective->target_ids, 0u,
                      host_target_ids, target_bytes) != 0 ||
        ama10_ocl_h2d(objective->ctx, objective->time_lengths, 0u,
                      host_time_lengths, length_bytes) != 0 ||
        ama10_ocl_h2d(objective->ctx, objective->target_lengths, 0u,
                      host_target_lengths, length_bytes) != 0)
        goto cleanup;

    global_rows = actc_ocl_round_up(rows, objective->local_size);
    global_gradient = actc_ocl_round_up(logits_count, objective->local_size);
    if (!global_rows || !global_gradient || batch > SIZE_MAX / objective->local_size)
        goto cleanup;
    if (actc_ocl_set_mem(objective->log_softmax, 0u, logits) != 0 ||
        actc_ocl_set_mem(objective->log_softmax, 1u, objective->log_probs) != 0 ||
        actc_ocl_set_mem(objective->log_softmax, 2u, objective->time_lengths) != 0 ||
        actc_ocl_set_mem(objective->log_softmax, 3u, objective->row_status) != 0 ||
        actc_ocl_set_u32(objective->log_softmax, 4u, time_arg) != 0 ||
        actc_ocl_set_u32(objective->log_softmax, 5u, batch_arg) != 0 ||
        ama10_ocl_launch_1d(objective->ctx, objective->log_softmax,
                            global_rows, objective->local_size) != 0)
        goto cleanup;

    if (actc_ocl_set_mem(objective->forward, 0u, objective->log_probs) != 0 ||
        actc_ocl_set_mem(objective->forward, 1u, objective->target_ids) != 0 ||
        actc_ocl_set_mem(objective->forward, 2u, objective->time_lengths) != 0 ||
        actc_ocl_set_mem(objective->forward, 3u, objective->target_lengths) != 0 ||
        actc_ocl_set_mem(objective->forward, 4u, objective->alpha) != 0 ||
        actc_ocl_set_mem(objective->forward, 5u, objective->log_likelihood) != 0 ||
        actc_ocl_set_u32(objective->forward, 6u, time_arg) != 0 ||
        actc_ocl_set_u32(objective->forward, 7u, target_cap_arg) != 0 ||
        ama10_ocl_launch_1d(objective->ctx, objective->forward,
                            (size_t)batch * objective->local_size,
                            objective->local_size) != 0)
        goto cleanup;

    if (actc_ocl_set_mem(objective->backward, 0u, objective->log_probs) != 0 ||
        actc_ocl_set_mem(objective->backward, 1u, objective->target_ids) != 0 ||
        actc_ocl_set_mem(objective->backward, 2u, objective->time_lengths) != 0 ||
        actc_ocl_set_mem(objective->backward, 3u, objective->target_lengths) != 0 ||
        actc_ocl_set_mem(objective->backward, 4u, objective->beta) != 0 ||
        actc_ocl_set_u32(objective->backward, 5u, time_arg) != 0 ||
        actc_ocl_set_u32(objective->backward, 6u, target_cap_arg) != 0 ||
        ama10_ocl_launch_1d(objective->ctx, objective->backward,
                            (size_t)batch * objective->local_size,
                            objective->local_size) != 0)
        goto cleanup;

    if (actc_ocl_set_mem(objective->gradient, 0u, objective->log_probs) != 0 ||
        actc_ocl_set_mem(objective->gradient, 1u, objective->target_ids) != 0 ||
        actc_ocl_set_mem(objective->gradient, 2u, objective->time_lengths) != 0 ||
        actc_ocl_set_mem(objective->gradient, 3u, objective->target_lengths) != 0 ||
        actc_ocl_set_mem(objective->gradient, 4u, objective->alpha) != 0 ||
        actc_ocl_set_mem(objective->gradient, 5u, objective->beta) != 0 ||
        actc_ocl_set_mem(objective->gradient, 6u, objective->log_likelihood) != 0 ||
        actc_ocl_set_mem(objective->gradient, 7u, d_logits) != 0 ||
        actc_ocl_set_u32(objective->gradient, 8u, batch_arg) != 0 ||
        actc_ocl_set_u32(objective->gradient, 9u, time_arg) != 0 ||
        actc_ocl_set_u32(objective->gradient, 10u, target_cap_arg) != 0 ||
        actc_ocl_set_u32(objective->gradient, 11u, total_arg) != 0 ||
        ama10_ocl_launch_1d(objective->ctx, objective->gradient,
                            global_gradient, objective->local_size) != 0)
        goto cleanup;

    if (actc_ocl_set_mem(objective->reduce_loss, 0u,
                         objective->log_likelihood) != 0 ||
        actc_ocl_set_u32(objective->reduce_loss, 1u, batch_arg) != 0 ||
        actc_ocl_set_u32(objective->reduce_loss, 2u, total_arg) != 0 ||
        actc_ocl_set_mem(objective->reduce_loss, 3u, objective->loss) != 0 ||
        ama10_ocl_launch_1d(objective->ctx, objective->reduce_loss, 1u, 1u) != 0 ||
        ama10_ocl_finish(objective->ctx) != 0 ||
        ama10_ocl_d2h(objective->ctx, host_status, objective->row_status, 0u,
                      status_bytes) != 0 ||
        ama10_ocl_d2h(objective->ctx, &device_loss, objective->loss, 0u,
                      sizeof(device_loss)) != 0 ||
        ama10_ocl_finish(objective->ctx) != 0)
        goto cleanup;
    for (size_t row = 0u; row < rows; ++row) {
        if (host_status[row]) {
            rc = -7;
            goto cleanup;
        }
    }
    if (!isfinite((double)device_loss)) {
        rc = -7;
        goto cleanup;
    }
    *out_loss = device_loss;
    rc = 0;

cleanup:
    free(host_status);
    return rc;
}

static uint32_t actc_test_rng(uint32_t *state) {
    uint32_t x = *state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x;
    return x;
}

static int actc_ocl_test_case(ama10_core_ctc_opencl_t *objective,
                              uint32_t batch, uint32_t time,
                              uint32_t target_capacity,
                              const uint32_t *target_ids,
                              const uint32_t *time_lengths,
                              const uint32_t *target_lengths,
                              const float *host_logits,
                              double *max_loss_error,
                              double *max_gradient_error) {
    size_t rows = (size_t)batch * (size_t)time;
    size_t elements = rows * (size_t)ACTC_V;
    size_t bytes = elements * sizeof(float);
    float *device_gradient = (float *)malloc(bytes);
    float *reference_gradient = (float *)malloc(bytes);
    double *reference_gradient_double =
        (double *)malloc(elements * sizeof(double));
    ama10_cl_mem_t d_logits = ama10_ocl_alloc(objective->ctx, bytes);
    ama10_cl_mem_t d_gradient = ama10_ocl_alloc(objective->ctx, bytes);
    float gpu_loss = 0.0f;
    double reference_loss_sum = 0.0;
    size_t total_tokens = 0u;
    int result = -1;
    if (!device_gradient || !reference_gradient || !reference_gradient_double ||
        !d_logits || !d_gradient) goto cleanup;
    if (ama10_ocl_h2d(objective->ctx, d_logits, 0u, host_logits, bytes) != 0 ||
        ama10_core_ctc_opencl_compute(objective, d_logits, batch, time,
                                      target_capacity, target_ids, time_lengths,
                                      target_lengths, d_gradient, &gpu_loss) != 0 ||
        ama10_ocl_d2h(objective->ctx, device_gradient, d_gradient, 0u,
                      bytes) != 0 || ama10_ocl_finish(objective->ctx) != 0)
        goto cleanup;
    for (size_t b = 0u; b < (size_t)batch; ++b)
        total_tokens += (size_t)target_lengths[b];
    if (total_tokens == 0u) goto cleanup;
    for (size_t b = 0u; b < (size_t)batch; ++b) {
        float row_loss_f = 0.0f;
        const size_t row_elements = (size_t)time_lengths[b] *
                                    (size_t)ACTC_V;
        const size_t logit_offset = b * (size_t)time * (size_t)ACTC_V;
        const size_t target_offset = b * (size_t)target_capacity;
        if (ama10_core_ctc_objective_compute(
                host_logits + logit_offset, time_lengths[b],
                target_ids + target_offset, target_lengths[b],
                &row_loss_f, reference_gradient + logit_offset) != 0)
            goto cleanup;
        reference_loss_sum += (double)row_loss_f *
                              (double)target_lengths[b];
        for (size_t i = 0u; i < row_elements; ++i)
            reference_gradient_double[logit_offset + i] =
                (double)reference_gradient[logit_offset + i] *
                ((double)target_lengths[b] / (double)total_tokens);
        for (size_t t = 0u; t < (size_t)time - (size_t)time_lengths[b]; ++t) {
            const size_t pad_offset = logit_offset +
                ((size_t)time_lengths[b] + t) * (size_t)ACTC_V;
            for (size_t v = 0u; v < (size_t)ACTC_V; ++v)
                reference_gradient_double[pad_offset + v] = 0.0;
        }
    }
    {
        const double expected_loss = reference_loss_sum / (double)total_tokens;
        const double loss_error = fabs((double)gpu_loss - expected_loss);
        if (loss_error > *max_loss_error) *max_loss_error = loss_error;
    }
    for (size_t i = 0u; i < elements; ++i) {
        const double error = fabs((double)device_gradient[i] -
                                  reference_gradient_double[i]);
        if (error > *max_gradient_error) *max_gradient_error = error;
    }
    result = 0;

cleanup:
    if (d_logits) ama10_ocl_free(objective->ctx, &d_logits, bytes);
    if (d_gradient) ama10_ocl_free(objective->ctx, &d_gradient, bytes);
    free(device_gradient);
    free(reference_gradient);
    free(reference_gradient_double);
    return result;
}

int ama10_core_ctc_opencl_self_test(ama10_ocl_ctx_t *ctx,
                                   double *out_max_loss_abs_error,
                                   double *out_max_gradient_abs_error) {
    ama10_core_ctc_opencl_t objective;
    uint32_t target_a[2u * 4u] = { 7u, 7u, 12u, 33u,
                                   8u, 19u, 19u, 0u };
    const uint32_t times_a[2] = { 7u, 6u };
    const uint32_t lengths_a[2] = { 4u, 3u };
    uint32_t target_b[AMA10_CORE_CTC_MAX_TARGET];
    const uint32_t time_b[1] = { AMA10_CORE_CTC_MAX_TIME };
    const uint32_t length_b[1] = { AMA10_CORE_CTC_MAX_TARGET };
    float *logits_a = NULL;
    float *logits_b = NULL;
    uint32_t seed = UINT32_C(0x6d2b79f5);
    double max_loss_error = 0.0;
    double max_gradient_error = 0.0;
    int status;
    if (!ctx || !ctx->initialized || !out_max_loss_abs_error ||
        !out_max_gradient_abs_error) return -1;
    memset(&objective, 0, sizeof(objective));
    status = ama10_core_ctc_opencl_init(&objective, ctx);
    if (status != 0) return -2;
    logits_a = (float *)malloc(2u * 7u * (size_t)ACTC_V * sizeof(float));
    logits_b = (float *)malloc((size_t)AMA10_CORE_CTC_MAX_TIME *
                               (size_t)ACTC_V * sizeof(float));
    if (!logits_a || !logits_b) {
        status = -3;
        goto cleanup;
    }
    for (size_t i = 0u; i < 2u * 7u * (size_t)ACTC_V; ++i) {
        const int value = (int)(actc_test_rng(&seed) & 0xffffu) - 32768;
        logits_a[i] = (float)value * (1.0f / 16384.0f);
    }
    for (size_t i = 0u; i < (size_t)AMA10_CORE_CTC_MAX_TIME *
                            (size_t)ACTC_V; ++i) {
        const int value = (int)(actc_test_rng(&seed) & 0xffffu) - 32768;
        logits_b[i] = (float)value * (1.0f / 16384.0f);
    }
    for (size_t i = 0u; i < (size_t)AMA10_CORE_CTC_MAX_TARGET; ++i)
        target_b[i] = (uint32_t)((i * 73u + 19u) & 255u);
    status = actc_ocl_test_case(&objective, 2u, 7u, 4u, target_a, times_a,
                                lengths_a, logits_a, &max_loss_error,
                                &max_gradient_error);
    if (status != 0) {
        status = -4;
        goto cleanup;
    }
    status = actc_ocl_test_case(&objective, 1u,
                                AMA10_CORE_CTC_MAX_TIME,
                                AMA10_CORE_CTC_MAX_TARGET, target_b, time_b,
                                length_b, logits_b, &max_loss_error,
                                &max_gradient_error);
    if (status != 0) {
        status = -5;
        goto cleanup;
    }
    *out_max_loss_abs_error = max_loss_error;
    *out_max_gradient_abs_error = max_gradient_error;
    status = 0;

cleanup:
    free(logits_a);
    free(logits_b);
    ama10_core_ctc_opencl_destroy(&objective);
    return status;
}
