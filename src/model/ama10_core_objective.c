#include "ama10_core_objective.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

static const char core_objective_source[] =
"__kernel void core_obj_prediction(__global const float *prediction,"
"__global const float *target,__global float *gradient,__global float *terms,"
"ulong count,float inv_count){ulong i=get_global_id(0);if(i>=count)return;"
"float d=prediction[i]-target[i];gradient[i]=2.0f*d*inv_count;terms[i]=d*d*inv_count;}\n"
"__kernel void core_obj_variance(__global const float *context,"
"__global float *gradient,__global float *terms,uint batch,uint width,float floor_value){"
"uint d=get_global_id(0);if(d>=width)return;float mean=0.0f;"
"for(uint b=0;b<batch;b++)mean+=context[(ulong)b*width+d];mean/=(float)batch;"
"float variance=0.0f;for(uint b=0;b<batch;b++){float x=context[(ulong)b*width+d]-mean;variance+=x*x;}"
"variance/=(float)batch;float deficit=fmax(0.0f,floor_value-variance);"
"terms[d]=0.25f*deficit*deficit/(float)width;"
"for(uint b=0;b<batch;b++){ulong i=(ulong)b*width+d;"
"gradient[i]=-deficit*(context[i]-mean)/((float)batch*(float)width);}}\n"
"__kernel void core_obj_prediction_variance(__global const float *prediction,"
"__global const float *target,__global float *gradient,__global float *terms,"
"ulong rows,uint width,float weight){uint d=get_global_id(0);if(d>=width)return;"
"float mean_p=0.0f,mean_t=0.0f;for(ulong b=0;b<rows;b++){ulong i=b*width+d;"
"mean_p+=prediction[i];mean_t+=target[i];}mean_p/=(float)rows;mean_t/=(float)rows;"
"float var_p=0.0f,var_t=0.0f;for(ulong b=0;b<rows;b++){ulong i=b*width+d;"
"float dp=prediction[i]-mean_p,dt=target[i]-mean_t;"
"var_p+=dp*dp;var_t+=dt*dt;}var_p/=(float)rows;var_t/=(float)rows;"
"float deficit=fmax(0.0f,var_t-var_p);"
"terms[d]+=weight*deficit*deficit/(float)width;"
"if(deficit>0.0f){float scale=-4.0f*weight*deficit/((float)rows*(float)width);"
"for(ulong b=0;b<rows;b++){ulong i=b*width+d;"
"gradient[i]+=scale*(prediction[i]-mean_p);}}}\n"
"__kernel void core_obj_relational(__global const float *prediction,"
"__global const float *target,__global float *gradient,__global float *terms,"
"uint rows,uint width,float weight,float temperature){"
"uint i=get_global_id(0);if(i>=rows)return;if(!(weight>0.0f)){terms[i]=0.0f;return;}"
"ulong ib=(ulong)i*(ulong)width;float np2=0.0f;"
"for(uint d=0;d<width;d++){float x=prediction[ib+d];np2=fma(x,x,np2);}"
"float np=sqrt(np2+1.0e-12f),inv_np=1.0f/np,max_logit=-3.402823466e38f;"
"float positive_logit=0.0f;"
"for(uint j=0;j<rows;j++){ulong jb=(ulong)j*(ulong)width;float dot=0.0f,nt2=0.0f;"
"for(uint d=0;d<width;d++){float pv=prediction[ib+d],tv=target[jb+d];"
"dot=fma(pv,tv,dot);nt2=fma(tv,tv,nt2);}"
"float nt=sqrt(nt2+1.0e-12f),cosine=dot/(np*nt);"
"float logit=cosine/temperature;if(j==i)positive_logit=logit;"
"max_logit=fmax(max_logit,logit);}"
"float exp_sum=0.0f;for(uint j=0;j<rows;j++){ulong jb=(ulong)j*(ulong)width;"
"float dot=0.0f,nt2=0.0f;for(uint d=0;d<width;d++){float pv=prediction[ib+d],tv=target[jb+d];"
"dot=fma(pv,tv,dot);nt2=fma(tv,tv,nt2);}"
"float nt=sqrt(nt2+1.0e-12f),logit=dot/(np*nt*temperature);"
"exp_sum+=exp(logit-max_logit);}"
"float inv_rows=1.0f/(float)rows;"
"terms[i]=weight*(log(exp_sum)+max_logit-positive_logit)*inv_rows;"
"for(uint j=0;j<rows;j++){ulong jb=(ulong)j*(ulong)width;float dot=0.0f,nt2=0.0f;"
"for(uint d=0;d<width;d++){float pv=prediction[ib+d],tv=target[jb+d];"
"dot=fma(pv,tv,dot);nt2=fma(tv,tv,nt2);}"
"float nt=sqrt(nt2+1.0e-12f),inv_nt=1.0f/nt,cosine=dot*inv_np*inv_nt;"
"float prob=exp(cosine/temperature-max_logit)/exp_sum;"
"float coefficient=weight*inv_rows*(prob-(j==i?1.0f:0.0f))/temperature;"
"for(uint d=0;d<width;d++){ulong k=ib+d;float pv=prediction[k];"
"float dc=target[jb+d]*inv_np*inv_nt-cosine*pv*inv_np*inv_np;"
"gradient[k]+=coefficient*dc;}}}\n"
"__kernel void core_obj_reduce(__global const float *prediction_terms,"
"__global const float *variance_terms,__global const float *contrastive_terms,"
"ulong prediction_count,uint width,uint contrastive_rows,"
"__global float *loss){if(get_global_id(0)!=0)return;float sum=0.0f;"
"for(ulong i=0;i<prediction_count;i++)sum+=prediction_terms[i];"
"for(uint d=0;d<width;d++)sum+=variance_terms[d];"
"for(uint i=0;i<contrastive_rows;i++)sum+=contrastive_terms[i];loss[0]=sum;}\n";

static int core_obj_buffer_ok(ama10_ocl_ctx_t *ctx, ama10_cl_mem_t mem,
                              size_t need) {
    size_t have = 0;
    int status = 0;
    return mem && ama10_ocl_mem_size(ctx, mem, &have, &status) == 0 &&
           status == 0 && have >= need;
}

static int core_obj_reserve(ama10_core_objective_t *o, size_t prediction_count,
                            size_t width, size_t contrastive_count) {
    if (prediction_count > o->prediction_capacity) {
        ama10_cl_mem_t next = ama10_ocl_alloc(o->ctx, prediction_count * sizeof(float));
        if (!next) return -1;
        if (o->prediction_terms)
            ama10_ocl_free(o->ctx, &o->prediction_terms,
                           o->prediction_capacity * sizeof(float));
        o->prediction_terms = next;
        o->prediction_capacity = prediction_count;
    }
    if (width > o->variance_capacity) {
        ama10_cl_mem_t next = ama10_ocl_alloc(o->ctx, width * sizeof(float));
        if (!next) return -2;
        if (o->variance_terms)
            ama10_ocl_free(o->ctx, &o->variance_terms,
                           o->variance_capacity * sizeof(float));
        o->variance_terms = next;
        o->variance_capacity = width;
    }
    if (contrastive_count > o->contrastive_capacity) {
        ama10_cl_mem_t next = ama10_ocl_alloc(o->ctx,
            contrastive_count * sizeof(float));
        if (!next) return -3;
        if (o->contrastive_terms)
            ama10_ocl_free(o->ctx, &o->contrastive_terms,
                           o->contrastive_capacity * sizeof(float));
        o->contrastive_terms = next;
        o->contrastive_capacity = contrastive_count;
    }
    return 0;
}

int ama10_core_objective_init(ama10_core_objective_t *o, ama10_ocl_ctx_t *ctx) {
    if (!o || !ctx || !ctx->initialized) return -1;
    memset(o, 0, sizeof(*o));
    o->ctx = ctx;
    if (ama10_ocl_build_program(ctx, core_objective_source, NULL, &o->program) != 0 ||
        ama10_ocl_create_kernel(o->program, "core_obj_prediction", &o->prediction) != 0 ||
        ama10_ocl_create_kernel(o->program, "core_obj_variance", &o->variance) != 0 ||
        ama10_ocl_create_kernel(o->program, "core_obj_prediction_variance",
                                &o->prediction_variance) != 0 ||
        ama10_ocl_create_kernel(o->program, "core_obj_relational",
                                &o->relational) != 0 ||
        ama10_ocl_create_kernel(o->program, "core_obj_reduce", &o->reduce) != 0) {
        ama10_core_objective_destroy(o);
        return -2;
    }
    o->initialized = 1;
    return 0;
}

void ama10_core_objective_destroy(ama10_core_objective_t *o) {
    if (!o) return;
    if (o->ctx) {
        if (o->prediction_terms)
            ama10_ocl_free(o->ctx, &o->prediction_terms,
                           o->prediction_capacity * sizeof(float));
        if (o->variance_terms)
            ama10_ocl_free(o->ctx, &o->variance_terms,
                           o->variance_capacity * sizeof(float));
        if (o->contrastive_terms)
            ama10_ocl_free(o->ctx, &o->contrastive_terms,
                           o->contrastive_capacity * sizeof(float));
    }
    if (o->prediction) ama10_ocl_release_kernel(o->prediction);
    if (o->variance) ama10_ocl_release_kernel(o->variance);
    if (o->prediction_variance) ama10_ocl_release_kernel(o->prediction_variance);
    if (o->relational) ama10_ocl_release_kernel(o->relational);
    if (o->reduce) ama10_ocl_release_kernel(o->reduce);
    if (o->program) ama10_ocl_release_program(o->program);
    memset(o, 0, sizeof(*o));
}

int ama10_core_objective_compute_relational(ama10_core_objective_t *o,
                                 ama10_cl_mem_t prediction,
                                 ama10_cl_mem_t target,
                                 ama10_cl_mem_t online_context,
                                 ama10_cl_mem_t d_prediction,
                                 ama10_cl_mem_t d_online_context,
                                 uint32_t batch, uint32_t horizons,
                                 uint32_t width, float variance_floor,
                                 float prediction_variance_weight,
                                 float contrastive_weight,
                                 float temperature,
                                 float *out_loss) {
    uint64_t prediction_count64;
    size_t prediction_count, local, work;
    uint32_t b = batch, d = width, rows;
    ama10_cl_mem_t d_loss = NULL;
    float staged_loss = 0.0f;
    int rc = -1;
    if (!o || !o->initialized || !prediction || !target || !online_context ||
        !d_prediction || !d_online_context || !out_loss || batch < 2u ||
        horizons == 0u || width == 0u || !isfinite(variance_floor) ||
        variance_floor < 0.0f || !isfinite(prediction_variance_weight) ||
        prediction_variance_weight < 0.0f ||
        !isfinite(contrastive_weight) || contrastive_weight < 0.0f ||
        !isfinite(temperature) || temperature <= 0.0f ||
        d_prediction == d_online_context ||
        d_prediction == prediction || d_prediction == target ||
        d_prediction == online_context || d_online_context == prediction ||
        d_online_context == target || d_online_context == online_context) return -1;
    if ((uint64_t)batch > UINT64_MAX / (uint64_t)horizons ||
        (uint64_t)batch * (uint64_t)horizons > UINT64_MAX / (uint64_t)width)
        return -2;
    prediction_count64 = (uint64_t)batch * horizons * width;
    if (prediction_count64 > SIZE_MAX / sizeof(float)) return -2;
    if ((uint64_t)batch * horizons > UINT32_MAX) return -2;
    rows = batch * horizons;
    if (rows < 2u) return -1;
    if (contrastive_weight > 0.0f && rows > 256u) return -2;
    prediction_count = (size_t)prediction_count64;
    if (!core_obj_buffer_ok(o->ctx, prediction, prediction_count * sizeof(float)) ||
        !core_obj_buffer_ok(o->ctx, target, prediction_count * sizeof(float)) ||
        !core_obj_buffer_ok(o->ctx, d_prediction, prediction_count * sizeof(float)) ||
        !core_obj_buffer_ok(o->ctx, online_context,
                            (size_t)batch * width * sizeof(float)) ||
        !core_obj_buffer_ok(o->ctx, d_online_context,
                            (size_t)batch * width * sizeof(float)) ||
        core_obj_reserve(o, prediction_count, width, rows) != 0) return -3;
    local = o->ctx->info.max_wg_size < 64u ? o->ctx->info.max_wg_size : 64u;
    if (local == 0u) return -3;
    d_loss = ama10_ocl_alloc(o->ctx, sizeof(float));
    if (!d_loss) return -4;
    {
        uint64_t n = prediction_count64;
        float inv_n = 1.0f / (float)prediction_count64;
        if (ama10_ocl_set_arg(o->prediction, 0, sizeof(prediction), &prediction) != 0 ||
            ama10_ocl_set_arg(o->prediction, 1, sizeof(target), &target) != 0 ||
            ama10_ocl_set_arg(o->prediction, 2, sizeof(d_prediction), &d_prediction) != 0 ||
            ama10_ocl_set_arg(o->prediction, 3, sizeof(o->prediction_terms),
                              &o->prediction_terms) != 0 ||
            ama10_ocl_set_arg(o->prediction, 4, sizeof(n), &n) != 0 ||
            ama10_ocl_set_arg(o->prediction, 5, sizeof(inv_n), &inv_n) != 0)
            goto cleanup;
        work = ((prediction_count + local - 1u) / local) * local;
        if (ama10_ocl_launch_1d(o->ctx, o->prediction, work, local) != 0) goto cleanup;
    }
    {
        float floor_value = variance_floor;
        if (ama10_ocl_set_arg(o->variance, 0, sizeof(online_context), &online_context) != 0 ||
            ama10_ocl_set_arg(o->variance, 1, sizeof(d_online_context), &d_online_context) != 0 ||
            ama10_ocl_set_arg(o->variance, 2, sizeof(o->variance_terms), &o->variance_terms) != 0 ||
            ama10_ocl_set_arg(o->variance, 3, sizeof(b), &b) != 0 ||
            ama10_ocl_set_arg(o->variance, 4, sizeof(d), &d) != 0 ||
            ama10_ocl_set_arg(o->variance, 5, sizeof(floor_value), &floor_value) != 0 ||
            ama10_ocl_launch_1d(o->ctx, o->variance, width, 1u) != 0) goto cleanup;
    }
    if (prediction_variance_weight > 0.0f) {
        uint64_t rows = prediction_count64 / (uint64_t)width;
        if (ama10_ocl_set_arg(o->prediction_variance, 0, sizeof(prediction),
                &prediction) != 0 ||
            ama10_ocl_set_arg(o->prediction_variance, 1, sizeof(target),
                &target) != 0 ||
            ama10_ocl_set_arg(o->prediction_variance, 2, sizeof(d_prediction),
                &d_prediction) != 0 ||
            ama10_ocl_set_arg(o->prediction_variance, 3,
                sizeof(o->variance_terms), &o->variance_terms) != 0 ||
            ama10_ocl_set_arg(o->prediction_variance, 4, sizeof(rows), &rows) != 0 ||
            ama10_ocl_set_arg(o->prediction_variance, 5, sizeof(d), &d) != 0 ||
            ama10_ocl_set_arg(o->prediction_variance, 6,
                sizeof(prediction_variance_weight), &prediction_variance_weight) != 0 ||
            ama10_ocl_launch_1d(o->ctx, o->prediction_variance, width, 1u) != 0)
            goto cleanup;
    }
    {
        if (ama10_ocl_set_arg(o->relational, 0, sizeof(prediction),
                &prediction) != 0 ||
            ama10_ocl_set_arg(o->relational, 1, sizeof(target), &target) != 0 ||
            ama10_ocl_set_arg(o->relational, 2, sizeof(d_prediction),
                &d_prediction) != 0 ||
            ama10_ocl_set_arg(o->relational, 3,
                sizeof(o->contrastive_terms), &o->contrastive_terms) != 0 ||
            ama10_ocl_set_arg(o->relational, 4, sizeof(rows), &rows) != 0 ||
            ama10_ocl_set_arg(o->relational, 5, sizeof(d), &d) != 0 ||
            ama10_ocl_set_arg(o->relational, 6, sizeof(contrastive_weight),
                &contrastive_weight) != 0 ||
            ama10_ocl_set_arg(o->relational, 7, sizeof(temperature),
                &temperature) != 0 ||
            ama10_ocl_launch_1d(o->ctx, o->relational, rows, 1u) != 0)
            goto cleanup;
    }
    {
        uint64_t n = prediction_count64;
        if (ama10_ocl_set_arg(o->reduce, 0, sizeof(o->prediction_terms),
                &o->prediction_terms) != 0 ||
            ama10_ocl_set_arg(o->reduce, 1, sizeof(o->variance_terms),
                &o->variance_terms) != 0 ||
            ama10_ocl_set_arg(o->reduce, 2, sizeof(o->contrastive_terms),
                &o->contrastive_terms) != 0 ||
            ama10_ocl_set_arg(o->reduce, 3, sizeof(n), &n) != 0 ||
            ama10_ocl_set_arg(o->reduce, 4, sizeof(d), &d) != 0 ||
            ama10_ocl_set_arg(o->reduce, 5, sizeof(rows), &rows) != 0 ||
            ama10_ocl_set_arg(o->reduce, 6, sizeof(d_loss), &d_loss) != 0 ||
            ama10_ocl_launch_1d(o->ctx, o->reduce, 1u, 1u) != 0) goto cleanup;
    }
    if (ama10_ocl_finish(o->ctx) != 0 ||
        ama10_ocl_d2h(o->ctx, &staged_loss, d_loss, 0, sizeof(staged_loss)) != 0 ||
        !isfinite(staged_loss)) goto cleanup;
    *out_loss = staged_loss;
    rc = 0;
cleanup:
    if (d_loss) ama10_ocl_free(o->ctx, &d_loss, sizeof(float));
    return rc;
}

int ama10_core_objective_compute_ex(ama10_core_objective_t *o,
                                 ama10_cl_mem_t prediction,
                                 ama10_cl_mem_t target,
                                 ama10_cl_mem_t online_context,
                                 ama10_cl_mem_t d_prediction,
                                 ama10_cl_mem_t d_online_context,
                                 uint32_t batch, uint32_t horizons,
                                 uint32_t width, float variance_floor,
                                 float prediction_variance_weight,
                                 float *out_loss) {
    return ama10_core_objective_compute_relational(o, prediction, target,
        online_context, d_prediction, d_online_context, batch, horizons, width,
        variance_floor, prediction_variance_weight, 0.0f, 1.0f, out_loss);
}

int ama10_core_objective_compute(ama10_core_objective_t *o,
                                 ama10_cl_mem_t prediction,
                                 ama10_cl_mem_t target,
                                 ama10_cl_mem_t online_context,
                                 ama10_cl_mem_t d_prediction,
                                 ama10_cl_mem_t d_online_context,
                                 uint32_t batch, uint32_t horizons,
                                 uint32_t width, float variance_floor,
                                 float *out_loss) {
    return ama10_core_objective_compute_ex(o, prediction, target, online_context,
        d_prediction, d_online_context, batch, horizons, width, variance_floor,
        0.0f, out_loss);
}

static double core_obj_reference_relational(
    const float *prediction, const float *target, const float *context,
    uint32_t batch, uint32_t horizons, uint32_t width,
    double variance_floor, double variance_weight,
    double contrastive_weight, double temperature,
    double *d_prediction, double *d_context) {
    const uint32_t rows = batch * horizons;
    const size_t count = (size_t)rows * width;
    double loss = 0.0;
    memset(d_prediction, 0, count * sizeof(double));
    memset(d_context, 0, (size_t)batch * width * sizeof(double));
    for (size_t i = 0; i < count; ++i) {
        double error = (double)prediction[i] - (double)target[i];
        loss += error * error / (double)count;
        d_prediction[i] += 2.0 * error / (double)count;
    }
    for (uint32_t d = 0; d < width; ++d) {
        double mean_p = 0.0, mean_t = 0.0, var_p = 0.0, var_t = 0.0;
        for (uint32_t r = 0; r < rows; ++r) {
            mean_p += prediction[(size_t)r * width + d];
            mean_t += target[(size_t)r * width + d];
        }
        mean_p /= (double)rows;
        mean_t /= (double)rows;
        for (uint32_t r = 0; r < rows; ++r) {
            double p = (double)prediction[(size_t)r * width + d] - mean_p;
            double t = (double)target[(size_t)r * width + d] - mean_t;
            var_p += p * p;
            var_t += t * t;
        }
        var_p /= (double)rows;
        var_t /= (double)rows;
        {
            double deficit = fmax(0.0, var_t - var_p);
            loss += variance_weight * deficit * deficit / (double)width;
            if (deficit > 0.0)
                for (uint32_t r = 0; r < rows; ++r) {
                    size_t i = (size_t)r * width + d;
                    d_prediction[i] -= 4.0 * variance_weight * deficit *
                        ((double)prediction[i] - mean_p) /
                        ((double)rows * (double)width);
                }
        }
    }
    for (uint32_t d = 0; d < width; ++d) {
        double mean = 0.0, variance = 0.0;
        for (uint32_t b = 0; b < batch; ++b)
            mean += context[(size_t)b * width + d];
        mean /= (double)batch;
        for (uint32_t b = 0; b < batch; ++b) {
            double x = (double)context[(size_t)b * width + d] - mean;
            variance += x * x;
        }
        variance /= (double)batch;
        {
            double deficit = fmax(0.0, variance_floor - variance);
            loss += 0.25 * deficit * deficit / (double)width;
            for (uint32_t b = 0; b < batch; ++b) {
                size_t i = (size_t)b * width + d;
                d_context[i] = -deficit *
                    ((double)context[i] - mean) /
                    ((double)batch * (double)width);
            }
        }
    }
    if (contrastive_weight > 0.0) {
        const double norm_epsilon = 1.0e-12;
        for (uint32_t i = 0; i < rows; ++i) {
            const size_t ib = (size_t)i * width;
            double np2 = 0.0, max_logit = -HUGE_VAL, positive_logit = 0.0;
            for (uint32_t d = 0; d < width; ++d) {
                double p = prediction[ib + d];
                np2 += p * p;
            }
            {
                double np = sqrt(np2 + norm_epsilon);
                for (uint32_t j = 0; j < rows; ++j) {
                    size_t jb = (size_t)j * width;
                    double dot = 0.0, nt2 = 0.0;
                    for (uint32_t d = 0; d < width; ++d) {
                        double p = prediction[ib + d], t = target[jb + d];
                        dot += p * t;
                        nt2 += t * t;
                    }
                    {
                        double nt = sqrt(nt2 + norm_epsilon);
                        double logit = dot / (np * nt * temperature);
                        if (j == i) positive_logit = logit;
                        if (logit > max_logit) max_logit = logit;
                    }
                }
                {
                    double exp_sum = 0.0;
                    for (uint32_t j = 0; j < rows; ++j) {
                        size_t jb = (size_t)j * width;
                        double dot = 0.0, nt2 = 0.0;
                        for (uint32_t d = 0; d < width; ++d) {
                            double p = prediction[ib + d], t = target[jb + d];
                            dot += p * t;
                            nt2 += t * t;
                        }
                        exp_sum += exp(dot /
                            (np * sqrt(nt2 + norm_epsilon) * temperature) -
                            max_logit);
                    }
                    loss += contrastive_weight *
                        (log(exp_sum) + max_logit - positive_logit) /
                        (double)rows;
                    for (uint32_t j = 0; j < rows; ++j) {
                        size_t jb = (size_t)j * width;
                        double dot = 0.0, nt2 = 0.0;
                        for (uint32_t d = 0; d < width; ++d) {
                            double p = prediction[ib + d], t = target[jb + d];
                            dot += p * t;
                            nt2 += t * t;
                        }
                        {
                            double nt = sqrt(nt2 + norm_epsilon);
                            double cosine = dot / (np * nt);
                            double prob = exp(cosine / temperature - max_logit) /
                                          exp_sum;
                            double coefficient = contrastive_weight /
                                ((double)rows * temperature) *
                                (prob - (j == i ? 1.0 : 0.0));
                            for (uint32_t d = 0; d < width; ++d) {
                                size_t k = ib + d;
                                double p = prediction[k];
                                double dc = (double)target[jb + d] / (np * nt) -
                                    cosine * p / (np * np);
                                d_prediction[k] += coefficient * dc;
                            }
                        }
                    }
                }
            }
        }
    }
    return loss;
}

int ama10_core_objective_self_test(ama10_ocl_ctx_t *ctx,
                                  double *out_loss_error,
                                  double *out_gradient_error) {
    enum { B = 4, H = 3, D = 8, P = B * H * D, C = B * D };
    ama10_core_objective_t objective;
    ama10_cl_mem_t d_prediction = NULL, d_target = NULL, d_context = NULL;
    ama10_cl_mem_t d_dp = NULL, d_dc = NULL;
    float prediction[P], target[P], context[C], dp[P], dc[C];
    float ref_dp[P], ref_dc[C], loss = 0.0f;
    float rejected_loss = -17.0f;
    double ref_loss = 0.0, max_loss_error = 0.0, max_grad_error = 0.0;
    uint64_t live_before;
    int rc = -1;
    memset(&objective, 0, sizeof(objective));
    if (!ctx || !ctx->initialized || !out_loss_error || !out_gradient_error) return -1;
    live_before = ctx->live_bytes;
    if (ama10_core_objective_init(&objective, ctx) != 0) goto cleanup;
    d_prediction = ama10_ocl_alloc(ctx, sizeof(prediction));
    d_target = ama10_ocl_alloc(ctx, sizeof(target));
    d_context = ama10_ocl_alloc(ctx, sizeof(context));
    d_dp = ama10_ocl_alloc(ctx, sizeof(dp));
    d_dc = ama10_ocl_alloc(ctx, sizeof(dc));
    if (!d_prediction || !d_target || !d_context || !d_dp || !d_dc) goto cleanup;
    for (size_t i = 0; i < P; ++i) {
        prediction[i] = (float)((int)((i * 7u + 2u) % 19u) - 9) * 0.03125f;
        target[i] = (float)((int)((i * 5u + 4u) % 17u) - 8) * 0.025f;
    }
    for (uint32_t b = 0; b < B; ++b) {
        for (uint32_t d = 0; d < D; ++d)
            context[b * D + d] = d % 2u == 0u ? 0.125f :
                (float)((int)((b * 11u + d * 3u) % 13u) - 6) * 0.07f;
    }
    if (ama10_ocl_h2d(ctx, d_prediction, 0, prediction, sizeof(prediction)) != 0 ||
        ama10_ocl_h2d(ctx, d_target, 0, target, sizeof(target)) != 0 ||
        ama10_ocl_h2d(ctx, d_context, 0, context, sizeof(context)) != 0) goto cleanup;
    if (ama10_core_objective_compute(&objective, d_prediction, d_target, d_context,
            d_prediction, d_dc, B, H, D, 0.5f, &rejected_loss) != -1 ||
        rejected_loss != -17.0f) goto cleanup;
    if (ama10_core_objective_compute(&objective, d_prediction, d_target, d_context,
            d_dp, d_dc, 1u, 1u, 1u, 0.5f, &rejected_loss) != -1 ||
        rejected_loss != -17.0f) goto cleanup;
    if (
        ama10_core_objective_compute(&objective, d_prediction, d_target, d_context,
            d_dp, d_dc, B, H, D, 0.5f, &loss) != 0 ||
        ama10_ocl_d2h(ctx, dp, d_dp, 0, sizeof(dp)) != 0 ||
        ama10_ocl_d2h(ctx, dc, d_dc, 0, sizeof(dc)) != 0) goto cleanup;
    for (size_t i = 0; i < P; ++i) {
        double delta = (double)prediction[i] - (double)target[i];
        ref_loss += delta * delta / (double)P;
        ref_dp[i] = 2.0f * (prediction[i] - target[i]) / (float)P;
    }
    for (uint32_t d = 0; d < D; ++d) {
        double mean = 0.0, variance = 0.0;
        for (uint32_t b = 0; b < B; ++b) mean += context[b * D + d];
        mean /= (double)B;
        for (uint32_t b = 0; b < B; ++b) {
            double x = context[b * D + d] - mean;
            variance += x * x;
        }
        variance /= (double)B;
        double deficit = fmax(0.0, 0.5 - variance);
        ref_loss += 0.25 * deficit * deficit / (double)D;
        for (uint32_t b = 0; b < B; ++b)
            ref_dc[b * D + d] = (float)(-deficit * (context[b * D + d] - mean) /
                                        ((double)B * (double)D));
    }
    for (size_t i = 0; i < P; ++i) {
        double e = fabs((double)dp[i] - (double)ref_dp[i]);
        if (e > max_grad_error) max_grad_error = e;
    }
    for (size_t i = 0; i < C; ++i) {
        double e = fabs((double)dc[i] - (double)ref_dc[i]);
        if (e > max_grad_error) max_grad_error = e;
    }
    {
        const float eps = 1.0e-3f;
        float original = prediction[3], loss_plus = 0.0f, loss_minus = 0.0f;
        prediction[3] = original + eps;
        if (ama10_ocl_h2d(ctx, d_prediction, 0, prediction, sizeof(prediction)) != 0 ||
            ama10_core_objective_compute(&objective, d_prediction, d_target, d_context,
                d_dp, d_dc, B, H, D, 0.5f, &loss_plus) != 0) goto cleanup;
        prediction[3] = original - eps;
        if (ama10_ocl_h2d(ctx, d_prediction, 0, prediction, sizeof(prediction)) != 0 ||
            ama10_core_objective_compute(&objective, d_prediction, d_target, d_context,
                d_dp, d_dc, B, H, D, 0.5f, &loss_minus) != 0) goto cleanup;
        prediction[3] = original;
        if (ama10_ocl_h2d(ctx, d_prediction, 0, prediction, sizeof(prediction)) != 0) goto cleanup;
        {
            double fd = ((double)loss_plus - (double)loss_minus) / (2.0 * (double)eps);
            double e = fabs(fd - (double)dp[3]);
            if (e > max_grad_error) max_grad_error = e;
        }
    }
    {
        const float eps = 1.0e-3f;
        float original = context[1], loss_plus = 0.0f, loss_minus = 0.0f;
        context[1] = original + eps;
        if (ama10_ocl_h2d(ctx, d_context, 0, context, sizeof(context)) != 0 ||
            ama10_core_objective_compute(&objective, d_prediction, d_target, d_context,
                d_dp, d_dc, B, H, D, 0.5f, &loss_plus) != 0) goto cleanup;
        context[1] = original - eps;
        if (ama10_ocl_h2d(ctx, d_context, 0, context, sizeof(context)) != 0 ||
            ama10_core_objective_compute(&objective, d_prediction, d_target, d_context,
                d_dp, d_dc, B, H, D, 0.5f, &loss_minus) != 0) goto cleanup;
        context[1] = original;
        if (ama10_ocl_h2d(ctx, d_context, 0, context, sizeof(context)) != 0) goto cleanup;
        {
            double fd = ((double)loss_plus - (double)loss_minus) / (2.0 * (double)eps);
            double e = fabs(fd - (double)dc[1]);
            if (e > max_grad_error) max_grad_error = e;
        }
    }
    max_loss_error = fabs((double)loss - ref_loss);
    if (max_loss_error > 2e-6 || max_grad_error > 5e-5) goto cleanup;

    /* Exercise an active target-variance deficit: predictions vary by only
     * 0.001 while each target coordinate alternates by 0.2 across rows. */
    {
        const uint64_t rows = (uint64_t)B * H;
        const float variance_weight = 4.0f;
        double regularized_ref_loss = 0.0;
        for (uint64_t r = 0; r < rows; ++r) {
            for (uint32_t d = 0; d < D; ++d) {
                size_t i = (size_t)r * D + d;
                prediction[i] = 0.001f * (float)((int)(r % 3u) - 1);
                target[i] = 0.2f * ((r & 1u) ? 1.0f : -1.0f) +
                            0.001f * (float)d;
            }
        }
        if (ama10_ocl_h2d(ctx, d_prediction, 0, prediction, sizeof(prediction)) != 0 ||
            ama10_ocl_h2d(ctx, d_target, 0, target, sizeof(target)) != 0 ||
            ama10_core_objective_compute_ex(&objective, d_prediction, d_target,
                d_context, d_dp, d_dc, B, H, D, 0.5f, variance_weight,
                &loss) != 0 ||
            ama10_ocl_d2h(ctx, dp, d_dp, 0, sizeof(dp)) != 0 ||
            ama10_ocl_d2h(ctx, dc, d_dc, 0, sizeof(dc)) != 0) goto cleanup;
        for (size_t i = 0; i < P; ++i) {
            double e = (double)prediction[i] - (double)target[i];
            regularized_ref_loss += e * e / (double)P;
        }
        for (uint32_t d = 0; d < D; ++d) {
            double mean_p = 0.0, mean_t = 0.0;
            double variance_p = 0.0, variance_t = 0.0;
            double mean_context = 0.0, variance_context = 0.0;
            for (uint64_t r = 0; r < rows; ++r) {
                mean_p += prediction[(size_t)r * D + d];
                mean_t += target[(size_t)r * D + d];
            }
            mean_p /= (double)rows;
            mean_t /= (double)rows;
            for (uint64_t r = 0; r < rows; ++r) {
                double pv = (double)prediction[(size_t)r * D + d] - mean_p;
                double tv = (double)target[(size_t)r * D + d] - mean_t;
                variance_p += pv * pv;
                variance_t += tv * tv;
            }
            variance_p /= (double)rows;
            variance_t /= (double)rows;
            {
                double deficit = fmax(0.0, variance_t - variance_p);
                regularized_ref_loss += (double)variance_weight * deficit * deficit /
                                        (double)D;
                for (uint64_t r = 0; r < rows; ++r) {
                    size_t i = (size_t)r * D + d;
                    double mse_grad = 2.0 *
                        ((double)prediction[i] - (double)target[i]) / (double)P;
                    double variance_grad = deficit > 0.0 ?
                        -4.0 * (double)variance_weight * deficit *
                        ((double)prediction[i] - mean_p) /
                        ((double)rows * (double)D) : 0.0;
                    double error = fabs((double)dp[i] - mse_grad - variance_grad);
                    if (error > max_grad_error) max_grad_error = error;
                }
            }
            for (uint32_t b = 0; b < B; ++b)
                mean_context += context[(size_t)b * D + d];
            mean_context /= (double)B;
            for (uint32_t b = 0; b < B; ++b) {
                double cv = (double)context[(size_t)b * D + d] - mean_context;
                variance_context += cv * cv;
            }
            variance_context /= (double)B;
            {
                double deficit = fmax(0.0, 0.5 - variance_context);
                regularized_ref_loss += 0.25 * deficit * deficit / (double)D;
                for (uint32_t b = 0; b < B; ++b) {
                    size_t i = (size_t)b * D + d;
                    double expected = -deficit *
                        ((double)context[i] - mean_context) /
                        ((double)B * (double)D);
                    double error = fabs((double)dc[i] - expected);
                    if (error > max_grad_error) max_grad_error = error;
                }
            }
        }
        {
            double error = fabs((double)loss - regularized_ref_loss);
            if (error > max_loss_error) max_loss_error = error;
        }
        {
            const float eps = 1.0e-3f;
            float original = prediction[3], loss_plus = 0.0f, loss_minus = 0.0f;
            prediction[3] = original + eps;
            if (ama10_ocl_h2d(ctx, d_prediction, 0, prediction, sizeof(prediction)) != 0 ||
                ama10_core_objective_compute_ex(&objective, d_prediction, d_target,
                    d_context, d_dp, d_dc, B, H, D, 0.5f, variance_weight,
                    &loss_plus) != 0) goto cleanup;
            prediction[3] = original - eps;
            if (ama10_ocl_h2d(ctx, d_prediction, 0, prediction, sizeof(prediction)) != 0 ||
                ama10_core_objective_compute_ex(&objective, d_prediction, d_target,
                    d_context, d_dp, d_dc, B, H, D, 0.5f, variance_weight,
                    &loss_minus) != 0) goto cleanup;
            prediction[3] = original;
            if (ama10_ocl_h2d(ctx, d_prediction, 0, prediction, sizeof(prediction)) != 0)
                goto cleanup;
            {
                double fd = ((double)loss_plus - (double)loss_minus) /
                            (2.0 * (double)eps);
                double error = fabs(fd - (double)dp[3]);
                if (error > max_grad_error) max_grad_error = error;
            }
        }
        {
            float wrapper_loss = -17.0f, zero_weight_loss = -17.0f;
            if (ama10_core_objective_compute(&objective, d_prediction, d_target,
                    d_context, d_dp, d_dc, B, H, D, 0.5f, &wrapper_loss) != 0 ||
                ama10_ocl_d2h(ctx, dp, d_dp, 0, sizeof(dp)) != 0 ||
                ama10_ocl_d2h(ctx, dc, d_dc, 0, sizeof(dc)) != 0 ||
                ama10_core_objective_compute_ex(&objective, d_prediction, d_target,
                    d_context, d_dp, d_dc, B, H, D, 0.5f, 0.0f,
                    &zero_weight_loss) != 0 ||
                ama10_ocl_d2h(ctx, ref_dp, d_dp, 0, sizeof(ref_dp)) != 0 ||
                ama10_ocl_d2h(ctx, ref_dc, d_dc, 0, sizeof(ref_dc)) != 0 ||
                fabs((double)wrapper_loss - (double)zero_weight_loss) > 1.0e-7)
                goto cleanup;
            for (size_t i = 0; i < P; ++i) {
                double error = fabs((double)dp[i] - (double)ref_dp[i]);
                if (error > max_grad_error) max_grad_error = error;
            }
            for (size_t i = 0; i < C; ++i) {
                double error = fabs((double)dc[i] - (double)ref_dc[i]);
                if (error > max_grad_error) max_grad_error = error;
            }
            if (ama10_core_objective_compute_ex(&objective, d_prediction, d_target,
                    d_context, d_dp, d_dc, B, H, D, 0.5f, -1.0f,
                    &wrapper_loss) != -1 || wrapper_loss != zero_weight_loss)
                goto cleanup;
        }
    }
    /* Relational positive-pair likelihood parity and finite-difference check.
     * Each row has a distinct target; only latent vectors enter this API. */
    {
        const float variance_weight = 0.4f;
        const float contrastive_weight = 0.7f;
        const float temperature = 0.2f;
        double ref_dp_double[P], ref_dc_double[C];
        double expected_loss;
        for (uint32_t r = 0; r < B * H; ++r) {
            for (uint32_t d = 0; d < D; ++d) {
                size_t i = (size_t)r * D + d;
                prediction[i] = 0.09f * sinf((float)(r + 1u) *
                    (float)(d + 2u) * 0.37f) +
                    0.02f * cosf((float)(r + 3u) * (float)(d + 1u) * 0.19f);
                target[i] = 0.12f * cosf((float)(r + 2u) *
                    (float)(d + 1u) * 0.29f) +
                    0.03f * sinf((float)(r + 1u) * (float)(d + 4u) * 0.11f);
            }
        }
        for (uint32_t b = 0; b < B; ++b)
            for (uint32_t d = 0; d < D; ++d)
                context[(size_t)b * D + d] = 0.08f *
                    sinf((float)(b + 1u) * (float)(d + 3u) * 0.23f);
        if (ama10_ocl_h2d(ctx, d_prediction, 0, prediction,
                          sizeof(prediction)) != 0 ||
            ama10_ocl_h2d(ctx, d_target, 0, target, sizeof(target)) != 0 ||
            ama10_ocl_h2d(ctx, d_context, 0, context, sizeof(context)) != 0 ||
            ama10_core_objective_compute_relational(&objective, d_prediction,
                d_target, d_context, d_dp, d_dc, B, H, D, 0.05f,
                variance_weight, contrastive_weight, temperature, &loss) != 0 ||
            ama10_ocl_d2h(ctx, dp, d_dp, 0, sizeof(dp)) != 0 ||
            ama10_ocl_d2h(ctx, dc, d_dc, 0, sizeof(dc)) != 0) goto cleanup;
        expected_loss = core_obj_reference_relational(prediction, target,
            context, B, H, D, 0.05, variance_weight, contrastive_weight,
            temperature, ref_dp_double, ref_dc_double);
        {
            double error = fabs((double)loss - expected_loss);
            if (error > max_loss_error) max_loss_error = error;
        }
        for (size_t i = 0; i < P; ++i) {
            double error = fabs((double)dp[i] - ref_dp_double[i]);
            if (error > max_grad_error) max_grad_error = error;
        }
        for (size_t i = 0; i < C; ++i) {
            double error = fabs((double)dc[i] - ref_dc_double[i]);
            if (error > max_grad_error) max_grad_error = error;
        }
        {
            const float eps = 1.0e-3f;
            const size_t probe = 17u;
            float original = prediction[probe], loss_plus = 0.0f;
            float loss_minus = 0.0f;
            prediction[probe] = original + eps;
            if (ama10_ocl_h2d(ctx, d_prediction, 0, prediction,
                    sizeof(prediction)) != 0 ||
                ama10_core_objective_compute_relational(&objective,
                    d_prediction, d_target, d_context, d_dp, d_dc,
                    B, H, D, 0.05f, variance_weight,
                    contrastive_weight, temperature, &loss_plus) != 0)
                goto cleanup;
            prediction[probe] = original - eps;
            if (ama10_ocl_h2d(ctx, d_prediction, 0, prediction,
                    sizeof(prediction)) != 0 ||
                ama10_core_objective_compute_relational(&objective,
                    d_prediction, d_target, d_context, d_dp, d_dc,
                    B, H, D, 0.05f, variance_weight,
                    contrastive_weight, temperature, &loss_minus) != 0)
                goto cleanup;
            prediction[probe] = original;
            if (ama10_ocl_h2d(ctx, d_prediction, 0, prediction,
                    sizeof(prediction)) != 0 ||
                ama10_core_objective_compute_relational(&objective,
                    d_prediction, d_target, d_context, d_dp, d_dc,
                    B, H, D, 0.05f, variance_weight,
                    contrastive_weight, temperature, &loss) != 0 ||
                ama10_ocl_d2h(ctx, dp, d_dp, 0, sizeof(dp)) != 0)
                goto cleanup;
            {
                double fd = ((double)loss_plus - (double)loss_minus) /
                            (2.0 * (double)eps);
                double error = fabs(fd - (double)dp[probe]);
                if (error > max_grad_error) max_grad_error = error;
            }
        }
        {
            float rejected_loss = -23.0f;
            if (ama10_core_objective_compute_relational(&objective,
                    d_prediction, d_target, d_context, d_dp, d_dc,
                    B, H, D, 0.05f, variance_weight, contrastive_weight,
                    0.0f, &rejected_loss) != -1 || rejected_loss != -23.0f)
                goto cleanup;
        }
    }
    *out_loss_error = max_loss_error;
    *out_gradient_error = max_grad_error;
    if (max_loss_error > 2e-6 || max_grad_error > 5e-5) goto cleanup;
    rc = 0;
cleanup:
    if (d_prediction) ama10_ocl_free(ctx, &d_prediction, sizeof(prediction));
    if (d_target) ama10_ocl_free(ctx, &d_target, sizeof(target));
    if (d_context) ama10_ocl_free(ctx, &d_context, sizeof(context));
    if (d_dp) ama10_ocl_free(ctx, &d_dp, sizeof(dp));
    if (d_dc) ama10_ocl_free(ctx, &d_dc, sizeof(dc));
    ama10_core_objective_destroy(&objective);
    if (ctx->live_bytes != live_before) return -2;
    return rc;
}
