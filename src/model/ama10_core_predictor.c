#include "ama10_core_predictor.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CORE_PRED_N (AMA10_CORE_WIDTH * AMA10_CORE_WIDTH)
#define CORE_PRED_BYTES ((size_t)CORE_PRED_N * sizeof(float))

static const char predictor_source[] =
"inline float ap_bf16_to_f32(ushort h){return as_float(((uint)h)<<16);}\n"
"inline ushort ap_f32_to_bf16(float x){uint u=as_uint(x);u+=0x7fffu+((u>>16)&1u);return (ushort)(u>>16);}\n"
"__kernel void ap_init_master(__global const uchar *payload,ulong off,__global float *master,uint n){"
"uint i=get_global_id(0);if(i>=n)return;ushort h=(ushort)payload[off+2ul*i];"
"h|=(ushort)((ushort)payload[off+2ul*i+1ul]<<8);master[i]=ap_bf16_to_f32(h);}\n"
"__kernel void ap_forward(__global const float *w,__global const float *x,__global float *y,uint batch,uint width){"
"ulong q=get_global_id(0);ulong n=(ulong)batch*width;if(q>=n)return;"
"uint b=(uint)(q/width),o=(uint)(q%width);float s=0.0f;"
"for(uint i=0;i<width;i++)s=fma(x[(ulong)b*width+i],w[(ulong)i*width+o],s);y[q]=s;}\n"
"__kernel void ap_batch_grad(__global const float *x,__global const float *dp,__global float *g,uint batch,uint width){"
"ulong q=get_global_id(0),n=(ulong)width*width;if(q>=n)return;uint i=(uint)(q/width),o=(uint)(q%width);"
"float s=0.0f;for(uint b=0;b<batch;b++)s=fma(x[(ulong)b*width+i],dp[(ulong)b*width+o],s);g[q]=s;}\n"
"__kernel void ap_adam_writeback(__global float *w,__global const float *g,__global float *m,__global float *v,"
"__global uchar *payload,ulong off,uint n,float lr,float wd,float b1,float b2,float eps,float inv_bc1,float inv_bc2){"
"uint i=get_global_id(0);if(i>=n)return;float gi=g[i],mi=b1*m[i]+(1.0f-b1)*gi;"
"float vi=b2*v[i]+(1.0f-b2)*gi*gi;m[i]=mi;v[i]=vi;"
"float wi=w[i]-lr*(mi*inv_bc1/(sqrt(vi*inv_bc2)+eps)+wd*w[i]);w[i]=wi;"
"ushort h=ap_f32_to_bf16(wi);payload[off+2ul*i]=(uchar)(h&255u);"
"payload[off+2ul*i+1ul]=(uchar)(h>>8);}\n";

static int predictor_has_buffer(ama10_ocl_ctx_t *ctx, ama10_cl_mem_t mem,
                                size_t required) {
    size_t actual = 0;
    int status = 0;
    return mem && ama10_ocl_mem_size(ctx, mem, &actual, &status) == 0 &&
           status == 0 && actual >= required;
}

static int predictor_mul_size(size_t a, size_t b, size_t *out) {
    if (!out || (a != 0u && b > SIZE_MAX / a)) return -1;
    *out = a * b;
    return 0;
}

static int predictor_round_work(ama10_ocl_ctx_t *ctx, size_t count,
                                size_t *local, size_t *global) {
    size_t l;
    if (!ctx || !local || !global || count == 0u) return -1;
    l = ctx->info.max_wg_size < 64u ? ctx->info.max_wg_size : 64u;
    if (l == 0u || count > SIZE_MAX - (l - 1u)) return -1;
    *local = l;
    *global = ((count + l - 1u) / l) * l;
    return 0;
}

static int predictor_set_arg(ama10_cl_kernel_t kernel, uint32_t index,
                             size_t size, const void *value) {
    return ama10_ocl_set_arg(kernel, index, size, value);
}

static int predictor_find_slice(const ama10_core_manifest_t *manifest,
                                size_t available_bytes, size_t *out_offset) {
    const ama10_core_tensor_desc_t *found = NULL;
    uint64_t relative, end;
    if (!manifest || !out_offset ||
        ama10_core_manifest_validate(manifest) != 0) return -1;
    for (uint32_t i = 0; i < manifest->tensor_count; ++i) {
        const ama10_core_tensor_desc_t *d = &manifest->tensors[i];
        if (d->tensor_id == AMA10_CORE_T_PREDICTOR && d->layer == UINT16_MAX) {
            if (found) return -2;
            found = d;
        }
    }
    if (!found || found->dtype != AMA10_CORE_DTYPE_BF16 || found->rank != 2u ||
        found->dims[0] != AMA10_CORE_WIDTH ||
        found->dims[1] != AMA10_CORE_WIDTH ||
        found->elements != (uint64_t)CORE_PRED_N ||
        found->bytes != (uint64_t)CORE_PRED_N * 2u ||
        found->offset < manifest->metadata_bytes) return -3;
    relative = found->offset - manifest->metadata_bytes;
    if (relative > UINT64_MAX - found->bytes) return -3;
    end = relative + found->bytes;
    if (end > (uint64_t)available_bytes || end > (uint64_t)SIZE_MAX) return -3;
    *out_offset = (size_t)relative;
    return 0;
}

static int predictor_reserve_batch(ama10_core_predictor_t *p, uint32_t batch) {
    size_t elems, bytes;
    ama10_cl_mem_t pred = NULL, dp = NULL, dc = NULL;
    if (!p || !p->ctx || batch < 2u ||
        predictor_mul_size((size_t)batch, AMA10_CORE_WIDTH, &elems) != 0 ||
        predictor_mul_size(elems, sizeof(float), &bytes) != 0) return -1;
    if (batch <= p->batch_capacity) return 0;
    pred = ama10_ocl_alloc(p->ctx, bytes);
    dp = ama10_ocl_alloc(p->ctx, bytes);
    dc = ama10_ocl_alloc(p->ctx, bytes);
    if (!pred || !dp || !dc) {
        if (pred) ama10_ocl_free(p->ctx, &pred, bytes);
        if (dp) ama10_ocl_free(p->ctx, &dp, bytes);
        if (dc) ama10_ocl_free(p->ctx, &dc, bytes);
        return -2;
    }
    if (p->prediction_f32)
        ama10_ocl_free(p->ctx, &p->prediction_f32,
                       p->batch_capacity * AMA10_CORE_WIDTH * sizeof(float));
    if (p->d_prediction_f32)
        ama10_ocl_free(p->ctx, &p->d_prediction_f32,
                       p->batch_capacity * AMA10_CORE_WIDTH * sizeof(float));
    if (p->d_context_f32)
        ama10_ocl_free(p->ctx, &p->d_context_f32,
                       p->batch_capacity * AMA10_CORE_WIDTH * sizeof(float));
    p->prediction_f32 = pred;
    p->d_prediction_f32 = dp;
    p->d_context_f32 = dc;
    p->batch_capacity = batch;
    return 0;
}

static int predictor_launch_forward(ama10_core_predictor_t *p,
                                    ama10_cl_mem_t context,
                                    uint32_t batch, ama10_cl_mem_t output) {
    size_t count, local, global;
    uint32_t width = AMA10_CORE_WIDTH;
    if (predictor_mul_size((size_t)batch, AMA10_CORE_WIDTH, &count) != 0) return -1;
    if (predictor_round_work(p->ctx, count, &local, &global) != 0 ||
        predictor_set_arg(p->forward_kernel, 0, sizeof(p->master_f32), &p->master_f32) != 0 ||
        predictor_set_arg(p->forward_kernel, 1, sizeof(context), &context) != 0 ||
        predictor_set_arg(p->forward_kernel, 2, sizeof(output), &output) != 0 ||
        predictor_set_arg(p->forward_kernel, 3, sizeof(batch), &batch) != 0 ||
        predictor_set_arg(p->forward_kernel, 4, sizeof(width), &width) != 0 ||
        ama10_ocl_launch_1d(p->ctx, p->forward_kernel, global, local) != 0) return -2;
    return 0;
}

static int predictor_loss_gradient(ama10_core_predictor_t *p,
                                   ama10_cl_mem_t context,
                                   ama10_cl_mem_t target,
                                   uint32_t batch, float variance_weight,
                                   float contrastive_weight,
                                   float contrastive_temperature,
                                   float *out_loss) {
    size_t local, global;
    uint32_t width = AMA10_CORE_WIDTH;
    int rc;
    if (!p || !p->initialized || !out_loss ||
        (rc = predictor_reserve_batch(p, batch)) != 0) return -1;
    if (predictor_launch_forward(p, context, batch, p->prediction_f32) != 0 ||
        ama10_core_objective_compute_relational(&p->objective,
            p->prediction_f32, target,
            context, p->d_prediction_f32, p->d_context_f32, batch, 1u,
            width, 0.0f, variance_weight, contrastive_weight,
            contrastive_temperature,
            out_loss) != 0)
        return -2;
    if (predictor_round_work(p->ctx, CORE_PRED_N, &local, &global) != 0 ||
        predictor_set_arg(p->batch_grad, 0, sizeof(context), &context) != 0 ||
        predictor_set_arg(p->batch_grad, 1, sizeof(p->d_prediction_f32),
                          &p->d_prediction_f32) != 0 ||
        predictor_set_arg(p->batch_grad, 2, sizeof(p->gradient_f32), &p->gradient_f32) != 0 ||
        predictor_set_arg(p->batch_grad, 3, sizeof(batch), &batch) != 0 ||
        predictor_set_arg(p->batch_grad, 4, sizeof(width), &width) != 0 ||
        ama10_ocl_launch_1d(p->ctx, p->batch_grad, global, local) != 0 ||
        ama10_ocl_finish(p->ctx) != 0) return -4;
    return 0;
}

int ama10_core_predictor_init(ama10_core_predictor_t *p,
                              ama10_ocl_ctx_t *ctx,
                              ama10_cl_mem_t packed_bf16_payload,
                              size_t available_payload_bytes,
                              const ama10_core_manifest_t *manifest) {
    size_t actual = 0, offset = 0, local, global;
    int status = 0;
    uint64_t offset_arg;
    uint32_t count = CORE_PRED_N;
    if (!p || !ctx || !ctx->initialized || !packed_bf16_payload || !manifest ||
        available_payload_bytes == 0u ||
        predictor_find_slice(manifest, available_payload_bytes, &offset) != 0 ||
        ama10_ocl_mem_size(ctx, packed_bf16_payload, &actual, &status) != 0 ||
        status != 0 || actual < available_payload_bytes ||
        predictor_round_work(ctx, CORE_PRED_N, &local, &global) != 0) return -1;
    memset(p, 0, sizeof(*p));
    p->ctx = ctx;
    p->packed_bf16_weights = packed_bf16_payload;
    p->payload_bytes = available_payload_bytes;
    p->predictor_payload_offset = offset;
    if (ama10_core_objective_init(&p->objective, ctx) != 0 ||
        ama10_ocl_build_program(ctx, predictor_source, NULL, &p->program) != 0 ||
        ama10_ocl_create_kernel(p->program, "ap_init_master", &p->init_master) != 0 ||
        ama10_ocl_create_kernel(p->program, "ap_forward", &p->forward_kernel) != 0 ||
        ama10_ocl_create_kernel(p->program, "ap_batch_grad", &p->batch_grad) != 0 ||
        ama10_ocl_create_kernel(p->program, "ap_adam_writeback", &p->adam_writeback) != 0)
        goto fail;
    p->master_f32 = ama10_ocl_alloc(ctx, CORE_PRED_BYTES);
    p->adam_m_f32 = ama10_ocl_alloc(ctx, CORE_PRED_BYTES);
    p->adam_v_f32 = ama10_ocl_alloc(ctx, CORE_PRED_BYTES);
    p->gradient_f32 = ama10_ocl_alloc(ctx, CORE_PRED_BYTES);
    if (!p->master_f32 || !p->adam_m_f32 || !p->adam_v_f32 || !p->gradient_f32)
        goto fail;
    offset_arg = (uint64_t)offset;
    if (predictor_set_arg(p->init_master, 0, sizeof(packed_bf16_payload),
                          &packed_bf16_payload) != 0 ||
        predictor_set_arg(p->init_master, 1, sizeof(offset_arg), &offset_arg) != 0 ||
        predictor_set_arg(p->init_master, 2, sizeof(p->master_f32), &p->master_f32) != 0 ||
        predictor_set_arg(p->init_master, 3, sizeof(count), &count) != 0 ||
        ama10_ocl_launch_1d(ctx, p->init_master, global, local) != 0 ||
        ama10_ocl_zero(ctx, p->adam_m_f32, 0, CORE_PRED_BYTES) != 0 ||
        ama10_ocl_zero(ctx, p->adam_v_f32, 0, CORE_PRED_BYTES) != 0 ||
        ama10_ocl_zero(ctx, p->gradient_f32, 0, CORE_PRED_BYTES) != 0 ||
        ama10_ocl_finish(ctx) != 0) goto fail;
    p->initialized = 1;
    return 0;
fail:
    ama10_core_predictor_destroy(p);
    return -2;
}

void ama10_core_predictor_destroy(ama10_core_predictor_t *p) {
    if (!p) return;
    if (p->ctx) {
        (void)ama10_ocl_finish(p->ctx);
        if (p->master_f32) ama10_ocl_free(p->ctx, &p->master_f32, CORE_PRED_BYTES);
        if (p->adam_m_f32) ama10_ocl_free(p->ctx, &p->adam_m_f32, CORE_PRED_BYTES);
        if (p->adam_v_f32) ama10_ocl_free(p->ctx, &p->adam_v_f32, CORE_PRED_BYTES);
        if (p->gradient_f32) ama10_ocl_free(p->ctx, &p->gradient_f32, CORE_PRED_BYTES);
        if (p->prediction_f32)
            ama10_ocl_free(p->ctx, &p->prediction_f32,
                           p->batch_capacity * AMA10_CORE_WIDTH * sizeof(float));
        if (p->d_prediction_f32)
            ama10_ocl_free(p->ctx, &p->d_prediction_f32,
                           p->batch_capacity * AMA10_CORE_WIDTH * sizeof(float));
        if (p->d_context_f32)
            ama10_ocl_free(p->ctx, &p->d_context_f32,
                           p->batch_capacity * AMA10_CORE_WIDTH * sizeof(float));
    }
    ama10_core_objective_destroy(&p->objective);
    if (p->init_master) ama10_ocl_release_kernel(p->init_master);
    if (p->forward_kernel) ama10_ocl_release_kernel(p->forward_kernel);
    if (p->batch_grad) ama10_ocl_release_kernel(p->batch_grad);
    if (p->adam_writeback) ama10_ocl_release_kernel(p->adam_writeback);
    if (p->program) ama10_ocl_release_program(p->program);
    memset(p, 0, sizeof(*p));
}

int ama10_core_predictor_forward(ama10_core_predictor_t *p,
                                 ama10_cl_mem_t context_f32,
                                 uint32_t batch,
                                 ama10_cl_mem_t output_f32) {
    size_t bytes;
    if (!p || !p->initialized || !context_f32 || !output_f32 || batch == 0u ||
        predictor_mul_size((size_t)batch, AMA10_CORE_WIDTH, &bytes) != 0 ||
        predictor_mul_size(bytes, sizeof(float), &bytes) != 0) return -1;
    if (!predictor_has_buffer(p->ctx, context_f32, bytes) ||
        !predictor_has_buffer(p->ctx, output_f32, bytes) ||
        output_f32 == context_f32 || output_f32 == p->packed_bf16_weights ||
        output_f32 == p->master_f32 || output_f32 == p->adam_m_f32 ||
        output_f32 == p->adam_v_f32 || output_f32 == p->gradient_f32 ||
        output_f32 == p->prediction_f32 || output_f32 == p->d_prediction_f32 ||
        output_f32 == p->d_context_f32) return -2;
    if (predictor_launch_forward(p, context_f32, batch, output_f32) != 0 ||
        ama10_ocl_finish(p->ctx) != 0) return -3;
    return 0;
}

static int predictor_step_impl(ama10_core_predictor_t *p,
                              ama10_cl_mem_t context_f32,
                              ama10_cl_mem_t frozen_target_f32,
                              uint32_t batch,
                              float learning_rate,
                              float weight_decay,
                              float prediction_variance_weight,
                              float contrastive_weight,
                              float contrastive_temperature,
                              float *out_pre_update_loss) {
    const float beta1 = 0.9f, beta2 = 0.999f, eps = 1.0e-8f;
    size_t bytes, local, global;
    uint32_t count = CORE_PRED_N;
    uint64_t off;
    float loss, inv_bc1, inv_bc2;
    uint64_t next_step;
    if (!p || !p->initialized || !context_f32 || !frozen_target_f32 ||
        !out_pre_update_loss || batch < 2u || !isfinite(learning_rate) ||
        learning_rate <= 0.0f || !isfinite(weight_decay) || weight_decay < 0.0f ||
        !isfinite(prediction_variance_weight) || prediction_variance_weight < 0.0f ||
        !isfinite(contrastive_weight) || contrastive_weight < 0.0f ||
        !isfinite(contrastive_temperature) || contrastive_temperature <= 0.0f ||
        p->optimizer_step == UINT64_MAX ||
        predictor_mul_size((size_t)batch, AMA10_CORE_WIDTH, &bytes) != 0 ||
        predictor_mul_size(bytes, sizeof(float), &bytes) != 0) return -1;
    if (!predictor_has_buffer(p->ctx, context_f32, bytes) ||
        !predictor_has_buffer(p->ctx, frozen_target_f32, bytes) ||
        context_f32 == frozen_target_f32 || context_f32 == p->packed_bf16_weights ||
        frozen_target_f32 == p->packed_bf16_weights) return -2;
    if (predictor_loss_gradient(p, context_f32, frozen_target_f32, batch,
                                prediction_variance_weight, contrastive_weight,
                                contrastive_temperature, &loss) != 0)
        return -3;
    next_step = p->optimizer_step + 1u;
    inv_bc1 = 1.0f / (1.0f - powf(beta1, (float)next_step));
    inv_bc2 = 1.0f / (1.0f - powf(beta2, (float)next_step));
    off = (uint64_t)p->predictor_payload_offset;
    if (predictor_round_work(p->ctx, CORE_PRED_N, &local, &global) != 0 ||
        predictor_set_arg(p->adam_writeback, 0, sizeof(p->master_f32), &p->master_f32) != 0 ||
        predictor_set_arg(p->adam_writeback, 1, sizeof(p->gradient_f32), &p->gradient_f32) != 0 ||
        predictor_set_arg(p->adam_writeback, 2, sizeof(p->adam_m_f32), &p->adam_m_f32) != 0 ||
        predictor_set_arg(p->adam_writeback, 3, sizeof(p->adam_v_f32), &p->adam_v_f32) != 0 ||
        predictor_set_arg(p->adam_writeback, 4, sizeof(p->packed_bf16_weights),
                          &p->packed_bf16_weights) != 0 ||
        predictor_set_arg(p->adam_writeback, 5, sizeof(off), &off) != 0 ||
        predictor_set_arg(p->adam_writeback, 6, sizeof(count), &count) != 0 ||
        predictor_set_arg(p->adam_writeback, 7, sizeof(learning_rate), &learning_rate) != 0 ||
        predictor_set_arg(p->adam_writeback, 8, sizeof(weight_decay), &weight_decay) != 0 ||
        predictor_set_arg(p->adam_writeback, 9, sizeof(beta1), &beta1) != 0 ||
        predictor_set_arg(p->adam_writeback, 10, sizeof(beta2), &beta2) != 0 ||
        predictor_set_arg(p->adam_writeback, 11, sizeof(eps), &eps) != 0 ||
        predictor_set_arg(p->adam_writeback, 12, sizeof(inv_bc1), &inv_bc1) != 0 ||
        predictor_set_arg(p->adam_writeback, 13, sizeof(inv_bc2), &inv_bc2) != 0 ||
        ama10_ocl_launch_1d(p->ctx, p->adam_writeback, global, local) != 0 ||
        ama10_ocl_finish(p->ctx) != 0) return -4;
    p->optimizer_step = next_step;
    *out_pre_update_loss = loss;
    return 0;
}

int ama10_core_predictor_step(ama10_core_predictor_t *p,
                              ama10_cl_mem_t context_f32,
                              ama10_cl_mem_t frozen_target_f32,
                              uint32_t batch,
                              float learning_rate,
                              float weight_decay,
                              float prediction_variance_weight,
                              float *out_pre_update_loss) {
    return predictor_step_impl(p, context_f32, frozen_target_f32, batch,
        learning_rate, weight_decay, prediction_variance_weight, 0.0f,
        0.1f, out_pre_update_loss);
}

int ama10_core_predictor_step_relational(
    ama10_core_predictor_t *p,
    ama10_cl_mem_t context_f32,
    ama10_cl_mem_t frozen_target_f32,
    uint32_t batch,
    float learning_rate,
    float weight_decay,
    float prediction_variance_weight,
    float contrastive_weight,
    float contrastive_temperature,
    float *out_pre_update_loss) {
    return predictor_step_impl(p, context_f32, frozen_target_f32, batch,
        learning_rate, weight_decay, prediction_variance_weight,
        contrastive_weight, contrastive_temperature, out_pre_update_loss);
}

static uint16_t predictor_f32_to_bf16(float x) {
    uint32_t bits;
    memcpy(&bits, &x, sizeof(bits));
    bits += 0x7fffu + ((bits >> 16) & 1u);
    return (uint16_t)(bits >> 16);
}

static float predictor_bf16_to_f32(uint16_t x) {
    uint32_t bits = (uint32_t)x << 16;
    float value;
    memcpy(&value, &bits, sizeof(value));
    return value;
}

static double predictor_reference_loss(const float *w, const float *x,
                                       const float *target, uint32_t batch) {
    double loss = 0.0;
    for (uint32_t b = 0; b < batch; ++b) {
        for (uint32_t o = 0; o < AMA10_CORE_WIDTH; ++o) {
            double y = 0.0;
            for (uint32_t i = 0; i < AMA10_CORE_WIDTH; ++i)
                y += (double)x[(size_t)b * AMA10_CORE_WIDTH + i] *
                     (double)w[(size_t)i * AMA10_CORE_WIDTH + o];
            double d = y - target[(size_t)b * AMA10_CORE_WIDTH + o];
            loss += d * d;
        }
    }
    return loss / ((double)batch * AMA10_CORE_WIDTH);
}

static double predictor_reference_composite_loss(
        const float *w, const float *x, const float *target, uint32_t batch,
        size_t perturbed_weight, double weight_delta) {
    size_t value_count, value_bytes;
    double *prediction = NULL;
    double loss = 0.0;
    if (!w || !x || !target || batch == 0u ||
        predictor_mul_size((size_t)batch, AMA10_CORE_WIDTH, &value_count) != 0 ||
        predictor_mul_size(value_count, sizeof(double), &value_bytes) != 0)
        return NAN;
    prediction = (double *)malloc(value_bytes);
    if (!prediction) return NAN;
    for (uint32_t b = 0; b < batch; ++b) {
        for (uint32_t o = 0; o < AMA10_CORE_WIDTH; ++o) {
            double y = 0.0;
            for (uint32_t i = 0; i < AMA10_CORE_WIDTH; ++i) {
                double wi = (double)w[(size_t)i * AMA10_CORE_WIDTH + o];
                if ((size_t)i * AMA10_CORE_WIDTH + o == perturbed_weight)
                    wi += weight_delta;
                y += (double)x[(size_t)b * AMA10_CORE_WIDTH + i] * wi;
            }
            prediction[(size_t)b * AMA10_CORE_WIDTH + o] = y;
            {
                double e = y - (double)target[(size_t)b * AMA10_CORE_WIDTH + o];
                loss += e * e;
            }
        }
    }
    loss /= (double)value_count;
    for (uint32_t o = 0; o < AMA10_CORE_WIDTH; ++o) {
        double mean_p = 0.0, mean_t = 0.0;
        double variance_p = 0.0, variance_t = 0.0;
        for (uint32_t b = 0; b < batch; ++b) {
            mean_p += prediction[(size_t)b * AMA10_CORE_WIDTH + o];
            mean_t += (double)target[(size_t)b * AMA10_CORE_WIDTH + o];
        }
        mean_p /= (double)batch;
        mean_t /= (double)batch;
        for (uint32_t b = 0; b < batch; ++b) {
            double dp = prediction[(size_t)b * AMA10_CORE_WIDTH + o] - mean_p;
            double dt = (double)target[(size_t)b * AMA10_CORE_WIDTH + o] - mean_t;
            variance_p += dp * dp;
            variance_t += dt * dt;
        }
        variance_p /= (double)batch;
        variance_t /= (double)batch;
        {
            double deficit = fmax(0.0, variance_t - variance_p);
            loss += (double)AMA10_CORE_PREDICTOR_VARIANCE_MATCH_WEIGHT *
                    deficit * deficit / (double)AMA10_CORE_WIDTH;
        }
    }
    free(prediction);
    return loss;
}

static double predictor_reference_weight_fd(const float *w, const float *x,
                                            const float *target, uint32_t batch,
                                            size_t index, double epsilon) {
    double plus = predictor_reference_composite_loss(w, x, target, batch,
                                                       index, epsilon);
    double minus = predictor_reference_composite_loss(w, x, target, batch,
                                                        index, -epsilon);
    return (plus - minus) / (2.0 * epsilon);
}

int ama10_core_predictor_self_test(ama10_ocl_ctx_t *ctx,
                                  double *out_max_gradient_abs_error,
                                  double *out_mse_before,
                                  double *out_mse_after) {
    enum { B = 4 };
    ama10_core_manifest_t manifest;
    ama10_core_predictor_t p;
    ama10_cl_mem_t payload = NULL, d_context = NULL, d_target = NULL, d_output = NULL;
    uint8_t *host_payload = NULL;
    float *x = NULL, *target = NULL, *master = NULL, *gpu_prediction = NULL;
    float *gpu_dp = NULL, *gpu_gradient = NULL, *master_after = NULL;
    size_t payload_bytes = 0, offset = 0, live_before;
    double max_error = 0.0, mse_before = 0.0, mse_after = 0.0;
    double composite_before = 0.0, composite_after = 0.0;
    float gpu_loss = 0.0f, step_loss = 0.0f;
    float relational_before = 0.0f, relational_step_loss = 0.0f;
    size_t bad_index = SIZE_MAX;
    float bad_value = 0.0f;
    const char *stage = "manifest";
    int rc = -1;
    memset(&p, 0, sizeof(p));
    if (!ctx || !ctx->initialized || !out_max_gradient_abs_error ||
        !out_mse_before || !out_mse_after || ama10_core_manifest_build(&manifest) != 0)
        return -1;
    live_before = ctx->live_bytes;
    if (predictor_find_slice(&manifest, (size_t)manifest.payload_bytes, &offset) != 0)
        goto cleanup;
    stage = "host_alloc";
    payload_bytes = offset + CORE_PRED_N * 2u;
    host_payload = (uint8_t *)calloc(payload_bytes, 1u);
    x = (float *)malloc((size_t)B * AMA10_CORE_WIDTH * sizeof(float));
    target = (float *)malloc((size_t)B * AMA10_CORE_WIDTH * sizeof(float));
    master = (float *)malloc(CORE_PRED_BYTES);
    gpu_prediction = (float *)malloc((size_t)B * AMA10_CORE_WIDTH * sizeof(float));
    gpu_dp = (float *)malloc((size_t)B * AMA10_CORE_WIDTH * sizeof(float));
    gpu_gradient = (float *)malloc(CORE_PRED_BYTES);
    master_after = (float *)malloc(CORE_PRED_BYTES);
    if (!host_payload || !x || !target || !master || !gpu_prediction || !gpu_dp ||
        !gpu_gradient || !master_after) goto cleanup;
    stage = "host_init";
    for (size_t i = 0; i < CORE_PRED_N; ++i) {
        float value = (float)((int)((i * 17u + i / 31u + 5u) % 31u) - 15) * 0.0005f;
        uint16_t bits = predictor_f32_to_bf16(value);
        host_payload[offset + i * 2u] = (uint8_t)(bits & 255u);
        host_payload[offset + i * 2u + 1u] = (uint8_t)(bits >> 8);
        master[i] = predictor_bf16_to_f32(bits);
    }
    for (uint32_t b = 0; b < B; ++b) {
        for (uint32_t d = 0; d < AMA10_CORE_WIDTH; ++d) {
            size_t q = (size_t)b * AMA10_CORE_WIDTH + d;
            double z = (double)((int)((b * 37u + d * 13u) % 101u) - 50) / 50.0;
            x[q] = (float)(0.035 * z +
                0.008 * sin((double)(b + 1u) * (double)(d + 3u) * 0.017));
        }
    }
    /* Shifted targets read arbitrary coordinates, so initialize all context first. */
    for (uint32_t b = 0; b < B; ++b) {
        for (uint32_t d = 0; d < AMA10_CORE_WIDTH; ++d) {
            size_t q = (size_t)b * AMA10_CORE_WIDTH + d;
            size_t shifted = (size_t)b * AMA10_CORE_WIDTH +
                (size_t)((d + 11u) % AMA10_CORE_WIDTH);
            target[q] = 0.12f * x[q] + 0.04f * x[shifted] +
                0.015f * (float)((int)b - 1);
        }
    }
    for (size_t i = 0; i < (size_t)B * AMA10_CORE_WIDTH; ++i)
        if (!isfinite(x[i]) || !isfinite(target[i])) {
            bad_index = i; bad_value = target[i]; stage = "host_target"; goto cleanup;
        }
    payload = ama10_ocl_alloc(ctx, payload_bytes);
    d_context = ama10_ocl_alloc(ctx, sizeof(float) * (size_t)B * AMA10_CORE_WIDTH);
    d_target = ama10_ocl_alloc(ctx, sizeof(float) * (size_t)B * AMA10_CORE_WIDTH);
    d_output = ama10_ocl_alloc(ctx, sizeof(float) * (size_t)B * AMA10_CORE_WIDTH);
    if (!payload || !d_context || !d_target || !d_output ||
        ama10_ocl_h2d(ctx, payload, 0, host_payload, payload_bytes) != 0 ||
        ama10_ocl_h2d(ctx, d_context, 0, x, sizeof(float) * (size_t)B * AMA10_CORE_WIDTH) != 0 ||
        ama10_ocl_h2d(ctx, d_target, 0, target, sizeof(float) * (size_t)B * AMA10_CORE_WIDTH) != 0)
        goto cleanup;
    if (ama10_core_predictor_init(&p, ctx, payload, payload_bytes, &manifest) != 0)
        goto cleanup;
    stage = "master_import";
    if (ama10_ocl_d2h(ctx, master_after, p.master_f32, 0, CORE_PRED_BYTES) != 0)
        goto cleanup;
    for (size_t i = 0; i < CORE_PRED_N; ++i)
        if (!isfinite(master_after[i]) || master_after[i] != master[i]) goto cleanup;
    stage = "loss_gradient";
    if (predictor_loss_gradient(&p, d_context, d_target, B,
            AMA10_CORE_PREDICTOR_VARIANCE_MATCH_WEIGHT, 0.0f, 0.1f,
            &gpu_loss) != 0 ||
        ama10_ocl_d2h(ctx, gpu_prediction, p.prediction_f32, 0,
                      sizeof(float) * (size_t)B * AMA10_CORE_WIDTH) != 0 ||
        ama10_ocl_d2h(ctx, gpu_dp, p.d_prediction_f32, 0,
                      sizeof(float) * (size_t)B * AMA10_CORE_WIDTH) != 0 ||
        ama10_ocl_d2h(ctx, gpu_gradient, p.gradient_f32, 0, CORE_PRED_BYTES) != 0)
        goto cleanup;
    mse_before = predictor_reference_loss(master, x, target, B);
    composite_before = predictor_reference_composite_loss(master, x, target, B,
                                                           SIZE_MAX, 0.0);
    if (fabs((double)gpu_loss - composite_before) > 2.0e-6) goto cleanup;
    stage = "forward_gradient_parity";
    for (uint32_t o = 0; o < AMA10_CORE_WIDTH; ++o) {
        double mean_p = 0.0, mean_t = 0.0, variance_p = 0.0, variance_t = 0.0;
        for (uint32_t b = 0; b < B; ++b) {
            size_t q = (size_t)b * AMA10_CORE_WIDTH + o;
            mean_p += (double)gpu_prediction[q];
            mean_t += (double)target[q];
        }
        mean_p /= (double)B;
        mean_t /= (double)B;
        for (uint32_t b = 0; b < B; ++b) {
            size_t q = (size_t)b * AMA10_CORE_WIDTH + o;
            double dpv = (double)gpu_prediction[q] - mean_p;
            double dtv = (double)target[q] - mean_t;
            variance_p += dpv * dpv;
            variance_t += dtv * dtv;
        }
        variance_p /= (double)B;
        variance_t /= (double)B;
        for (uint32_t b = 0; b < B; ++b) {
            size_t q = (size_t)b * AMA10_CORE_WIDTH + o;
            double y = 0.0;
            for (uint32_t i = 0; i < AMA10_CORE_WIDTH; ++i)
                y += (double)x[(size_t)b * AMA10_CORE_WIDTH + i] *
                     master[(size_t)i * AMA10_CORE_WIDTH + o];
            double deficit = fmax(0.0, variance_t - variance_p);
            double expected_dp = 2.0 * (y - (double)target[q]) /
                ((double)B * AMA10_CORE_WIDTH);
            if (deficit > 0.0)
                expected_dp -= 4.0 *
                    (double)AMA10_CORE_PREDICTOR_VARIANCE_MATCH_WEIGHT *
                    deficit * (y - mean_p) /
                    ((double)B * AMA10_CORE_WIDTH);
            {
                double pred_error = fabs((double)gpu_prediction[q] - y);
                double dp_error = fabs((double)gpu_dp[q] - expected_dp);
                if (!isfinite(gpu_prediction[q]) || !isfinite(gpu_dp[q]) ||
                    pred_error > 2.0e-5 || dp_error > 2.0e-7) goto cleanup;
            }
        }
    }
    {
        size_t probes[3] = {0u, (size_t)271u * AMA10_CORE_WIDTH + 419u,
                            (size_t)901u * AMA10_CORE_WIDTH + 73u};
        for (size_t pidx = 0; pidx < 3u; ++pidx) {
            size_t q = probes[pidx], in = q / AMA10_CORE_WIDTH, out = q % AMA10_CORE_WIDTH;
            double ref = 0.0;
            for (uint32_t b = 0; b < B; ++b)
                ref += (double)x[(size_t)b * AMA10_CORE_WIDTH + in] *
                       ((double)gpu_dp[(size_t)b * AMA10_CORE_WIDTH + out]);
            double err = fabs((double)gpu_gradient[q] - ref);
            double fd = predictor_reference_weight_fd(master, x, target, B, q, 0.125);
            double fd_err = fabs((double)gpu_gradient[q] - fd);
            if (err > max_error) max_error = err;
            if (fd_err > max_error) max_error = fd_err;
            if (!isfinite(gpu_gradient[q]) || err > 2.0e-7 || fd_err > 2.0e-7)
                goto cleanup;
        }
    }
    stage = "adam_update";
    if (ama10_core_predictor_step(&p, d_context, d_target, B, 0.003f, 0.0f,
                                  AMA10_CORE_PREDICTOR_VARIANCE_MATCH_WEIGHT,
                                  &step_loss) != 0 ||
        fabs((double)step_loss - composite_before) > 2.0e-6 ||
        ama10_core_predictor_forward(&p, d_context, B, d_output) != 0 ||
        ama10_ocl_d2h(ctx, gpu_prediction, d_output, 0,
                      sizeof(float) * (size_t)B * AMA10_CORE_WIDTH) != 0 ||
        ama10_ocl_d2h(ctx, master_after, p.master_f32, 0, CORE_PRED_BYTES) != 0)
        goto cleanup;
    for (size_t i = 0; i < CORE_PRED_N; ++i)
        if (!isfinite(master_after[i])) goto cleanup;
    mse_after = 0.0;
    for (size_t i = 0; i < (size_t)B * AMA10_CORE_WIDTH; ++i) {
        double d = (double)gpu_prediction[i] - target[i];
        mse_after += d * d;
    }
    mse_after /= (double)B * AMA10_CORE_WIDTH;
    composite_after = predictor_reference_composite_loss(master_after, x, target, B,
                                                          SIZE_MAX, 0.0);
    if (!(composite_after < composite_before - 1.0e-8) || p.optimizer_step != 1u)
        goto cleanup;
    stage = "relational_adam_update";
    if (ama10_core_predictor_forward(&p, d_context, B, d_output) != 0 ||
        ama10_core_objective_compute_relational(&p.objective,
            d_output, d_target, d_context, p.d_prediction_f32,
            p.d_context_f32, B, 1u, AMA10_CORE_WIDTH, 0.0f,
            AMA10_CORE_PREDICTOR_VARIANCE_MATCH_WEIGHT, 0.25f, 0.2f,
            &relational_before) != 0 ||
        !isfinite(relational_before) ||
        ama10_core_predictor_step_relational(&p, d_context, d_target, B,
            0.001f, 0.0f, AMA10_CORE_PREDICTOR_VARIANCE_MATCH_WEIGHT,
            0.25f, 0.2f, &relational_step_loss) != 0 ||
        !isfinite(relational_step_loss) ||
        fabs((double)relational_step_loss - (double)relational_before) > 2e-6 ||
        p.optimizer_step != 2u ||
        ama10_core_predictor_forward(&p, d_context, B, d_output) != 0 ||
        ama10_ocl_d2h(ctx, gpu_prediction, d_output, 0,
            sizeof(float) * (size_t)B * AMA10_CORE_WIDTH) != 0)
        goto cleanup;
    for (size_t i = 0; i < (size_t)B * AMA10_CORE_WIDTH; ++i)
        if (!isfinite(gpu_prediction[i])) goto cleanup;
    *out_max_gradient_abs_error = max_error;
    *out_mse_before = mse_before;
    *out_mse_after = mse_after;
    rc = 0;
cleanup:
    if (rc != 0) fprintf(stderr, "[CORE-PREDICTOR-SELFTEST] failed stage=%s loss=%.9g fd_grad_err=%.9g bad_index=%llu bad_value=%.9g\n",
                         stage, (double)gpu_loss, max_error,
                         (unsigned long long)bad_index, (double)bad_value);
    ama10_core_predictor_destroy(&p);
    if (payload) ama10_ocl_free(ctx, &payload, payload_bytes);
    if (d_context) ama10_ocl_free(ctx, &d_context, sizeof(float) * (size_t)B * AMA10_CORE_WIDTH);
    if (d_target) ama10_ocl_free(ctx, &d_target, sizeof(float) * (size_t)B * AMA10_CORE_WIDTH);
    if (d_output) ama10_ocl_free(ctx, &d_output, sizeof(float) * (size_t)B * AMA10_CORE_WIDTH);
    free(host_payload); free(x); free(target); free(master); free(gpu_prediction);
    free(gpu_dp); free(gpu_gradient); free(master_after);
    if (ctx->live_bytes != live_before) return -2;
    return rc;
}
