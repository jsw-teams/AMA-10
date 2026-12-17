#include "ama10_core_jepa_head.h"

#include <limits.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#define JH_WIDTH AMA10_CORE_WIDTH
#define JH_PREDICTOR_ELEMENTS ((size_t)JH_WIDTH * (size_t)JH_WIDTH)
#define JH_PREDICTOR_BYTES (JH_PREDICTOR_ELEMENTS * sizeof(float))

static const char jh_source[] =
"__kernel void jh_validate(__global const float *context,"
"__global const float *target,__global const float *prediction,"
"__global const float *d_prediction,__global const float *d_context,"
"__global const float *weight_gradient,__global int *status,ulong count,"
"ulong weight_offset,ulong weight_count){ulong i=get_global_id(0);"
"if(i<count&&(!isfinite(context[i])||!isfinite(target[i])||"
"!isfinite(prediction[i])||!isfinite(d_prediction[i])||"
"!isfinite(d_context[i])))atomic_or((volatile __global int*)status,1);"
"if(i<weight_count&&!isfinite(weight_gradient[weight_offset+i]))"
"atomic_or((volatile __global int*)status,1);}\n"
"__kernel void jh_scale_context(__global float *gradient,float scale,"
"ulong count){ulong i=get_global_id(0);if(i<count)gradient[i]*=scale;}\n";

static int jh_mul_size(size_t a, size_t b, size_t *out) {
    if (!out || (b != 0u && a > SIZE_MAX / b)) return -1;
    *out = a * b;
    return 0;
}

static int jh_round_work(ama10_ocl_ctx_t *ctx, size_t count,
                         size_t *out_local, size_t *out_global) {
    size_t local;
    if (!ctx || !out_local || !out_global || !count || !ctx->info.max_wg_size)
        return -1;
    local = ctx->info.max_wg_size < 128u ? ctx->info.max_wg_size : 128u;
    while (local && (local & (local - 1u)) != 0u) local &= local - 1u;
    if (!local || count > SIZE_MAX - (local - 1u)) return -1;
    *out_local = local;
    *out_global = ((count + local - 1u) / local) * local;
    return 0;
}

static int jh_buffer_has(ama10_ocl_ctx_t *ctx, ama10_cl_mem_t mem,
                         size_t required) {
    size_t actual = 0u;
    int status = 0;
    return mem && ama10_ocl_mem_size(ctx, mem, &actual, &status) == 0 &&
           status == 0 && actual >= required;
}

static int jh_find_predictor(const ama10_core_device_weights_t *weights,
                             size_t *out_element_offset) {
    const ama10_core_tensor_desc_t *found = NULL;
    uint64_t rel;
    if (!weights || !out_element_offset || !weights->bf16_weights ||
        weights->payload_bytes > SIZE_MAX ||
        weights->payload_bytes != weights->manifest.payload_bytes ||
        ama10_core_manifest_validate(&weights->manifest) != 0 ||
        weights->manifest.tensor_count != AMA10_CORE_TENSOR_COUNT) return -1;
    for (uint32_t i = 0u; i < weights->manifest.tensor_count; ++i) {
        const ama10_core_tensor_desc_t *d = &weights->manifest.tensors[i];
        if (d->tensor_id == AMA10_CORE_T_PREDICTOR &&
            d->layer == UINT16_MAX) {
            if (found) return -2;
            found = d;
        }
    }
    if (!found || found->dtype != AMA10_CORE_DTYPE_BF16 ||
        found->rank != 2u || found->dims[0] != JH_WIDTH ||
        found->dims[1] != JH_WIDTH ||
        found->elements != (uint64_t)JH_PREDICTOR_ELEMENTS ||
        found->elements > UINT64_MAX / 2u ||
        found->bytes != found->elements * 2u ||
        found->offset < weights->manifest.metadata_bytes ||
        (found->offset & 1u) != 0u) return -3;
    rel = found->offset - weights->manifest.metadata_bytes;
    if ((rel & 1u) != 0u || rel > weights->payload_bytes ||
        found->bytes > weights->payload_bytes - rel ||
        rel / 2u > SIZE_MAX) return -3;
    *out_element_offset = (size_t)(rel / 2u);
    return 0;
}

static int jh_validate_values(ama10_core_jepa_head_t *head,
                             ama10_cl_mem_t contexts,
                             ama10_cl_mem_t target_latents,
                             ama10_cl_mem_t d_context_out,
                             const ama10_core_joint_gradient_view_t *view,
                             uint64_t count,
                             size_t global,
                             size_t local) {
    int32_t host_invalid = 0;
    uint64_t weight_offset, weight_count = (uint64_t)JH_PREDICTOR_ELEMENTS;
    if (!head || !view ||
        ama10_ocl_zero(head->ctx, head->validation_status, 0u,
                       head->validation_status_bytes) != 0) return -1;
    weight_offset = (uint64_t)view->element_offset;
    if (ama10_ocl_set_arg(head->validate, 0u, sizeof(contexts), &contexts) != 0 ||
        ama10_ocl_set_arg(head->validate, 1u, sizeof(target_latents),
                          &target_latents) != 0 ||
        ama10_ocl_set_arg(head->validate, 2u, sizeof(head->prediction),
                          &head->prediction) != 0 ||
        ama10_ocl_set_arg(head->validate, 3u, sizeof(head->d_prediction),
                          &head->d_prediction) != 0 ||
        ama10_ocl_set_arg(head->validate, 4u, sizeof(d_context_out),
                          &d_context_out) != 0 ||
        ama10_ocl_set_arg(head->validate, 5u, sizeof(view->buffer),
                          &view->buffer) != 0 ||
        ama10_ocl_set_arg(head->validate, 6u,
                          sizeof(head->validation_status),
                          &head->validation_status) != 0 ||
        ama10_ocl_set_arg(head->validate, 7u, sizeof(count), &count) != 0 ||
        ama10_ocl_set_arg(head->validate, 8u, sizeof(weight_offset),
                          &weight_offset) != 0 ||
        ama10_ocl_set_arg(head->validate, 9u, sizeof(weight_count),
                          &weight_count) != 0 ||
        ama10_ocl_launch_1d(head->ctx, head->validate, global, local) != 0 ||
        ama10_ocl_finish(head->ctx) != 0 ||
        ama10_ocl_d2h(head->ctx, &host_invalid, head->validation_status,
                      0u, sizeof(host_invalid)) != 0 || host_invalid != 0)
        return -2;
    return 0;
}

int ama10_core_jepa_head_init(ama10_core_jepa_head_t *head,
                              ama10_ocl_ctx_t *ctx,
                              ama10_ocl_kernels_t *gemm,
                              uint32_t max_rows) {
    size_t elements, matrix_bytes, local, global;
    if (!head) return -1;
    memset(head, 0, sizeof(*head));
    if (!ctx || !ctx->initialized || !gemm ||
        max_rows < 2u || max_rows > 256u ||
        jh_mul_size((size_t)max_rows, JH_WIDTH, &elements) != 0 ||
        jh_mul_size(elements, sizeof(float), &matrix_bytes) != 0 ||
        matrix_bytes > ctx->info.max_mem_alloc_bytes ||
        jh_round_work(ctx, elements, &local, &global) != 0) return -1;
    head->ctx = ctx;
    head->gemm = gemm;
    head->max_rows = max_rows;
    head->matrix_bytes = matrix_bytes;
    head->validation_status_bytes = sizeof(int32_t);
    if (ama10_core_objective_init(&head->objective, ctx) != 0) goto fail;
    head->objective_ready = 1;
    if (ama10_ocl_build_program(ctx, jh_source, NULL, &head->program) != 0 ||
        ama10_ocl_create_kernel(head->program, "jh_validate",
                                &head->validate) != 0 ||
        ama10_ocl_create_kernel(head->program, "jh_scale_context",
                                &head->scale_context_gradient) != 0) goto fail;
    head->prediction = ama10_ocl_alloc(ctx, head->matrix_bytes);
    head->d_prediction = ama10_ocl_alloc(ctx, head->matrix_bytes);
    head->validation_status = ama10_ocl_alloc(ctx,
        head->validation_status_bytes);
    if (!head->prediction || !head->d_prediction ||
        !head->validation_status) goto fail;
    (void)local;
    (void)global;
    head->initialized = 1;
    return 0;
fail:
    ama10_core_jepa_head_destroy(head);
    return -2;
}

void ama10_core_jepa_head_destroy(ama10_core_jepa_head_t *head) {
    if (!head) return;
    if (head->ctx && head->ctx->initialized) {
        if (head->prediction)
            ama10_ocl_free(head->ctx, &head->prediction, head->matrix_bytes);
        if (head->d_prediction)
            ama10_ocl_free(head->ctx, &head->d_prediction, head->matrix_bytes);
        if (head->validation_status)
            ama10_ocl_free(head->ctx, &head->validation_status,
                           head->validation_status_bytes);
    }
    if (head->objective_ready)
        ama10_core_objective_destroy(&head->objective);
    if (head->scale_context_gradient)
        ama10_ocl_release_kernel(head->scale_context_gradient);
    if (head->validate) ama10_ocl_release_kernel(head->validate);
    if (head->program) ama10_ocl_release_program(head->program);
    memset(head, 0, sizeof(*head));
}

int ama10_core_jepa_head_compute_weighted(
    ama10_core_jepa_head_t *head,
    const ama10_core_device_weights_t *weights,
    ama10_cl_mem_t contexts,
    ama10_cl_mem_t target_latents,
    uint32_t rows,
    float variance_floor,
    float prediction_variance_weight,
    float contrastive_weight,
    float temperature,
    float objective_weight,
    ama10_core_joint_optimizer_t *optimizer,
    ama10_cl_mem_t d_context_out,
    float *out_loss) {
    ama10_core_joint_gradient_view_t view;
    size_t offset, count, matrix_bytes, view_end_bytes, gradient_bytes;
    size_t local, global, gradient_global, validation_global;
    uint64_t count64;
    float loss = 0.0f;
    if (!head || !head->initialized || !weights || !contexts ||
        !target_latents || !optimizer || !d_context_out || !out_loss ||
        rows < 2u || rows > head->max_rows ||
        !isfinite(variance_floor) || variance_floor < 0.0f ||
        !isfinite(prediction_variance_weight) ||
        prediction_variance_weight < 0.0f ||
        !isfinite(contrastive_weight) || contrastive_weight < 0.0f ||
        !isfinite(temperature) || temperature <= 0.0f ||
        !isfinite(objective_weight) || objective_weight <= 0.0f ||
        jh_mul_size((size_t)rows, JH_WIDTH, &count) != 0 ||
        jh_mul_size(count, sizeof(float), &matrix_bytes) != 0 ||
        jh_mul_size(JH_PREDICTOR_ELEMENTS, sizeof(float),
                    &gradient_bytes) != 0 ||
        jh_round_work(head->ctx, count, &local, &global) != 0 ||
        jh_find_predictor(weights, &offset) != 0 ||
        !jh_buffer_has(head->ctx, weights->bf16_weights,
                       (size_t)weights->payload_bytes) ||
        !jh_buffer_has(head->ctx, contexts, matrix_bytes) ||
        !jh_buffer_has(head->ctx, target_latents, matrix_bytes) ||
        !jh_buffer_has(head->ctx, d_context_out, matrix_bytes) ||
        contexts == target_latents || contexts == d_context_out ||
        target_latents == d_context_out ||
        contexts == weights->bf16_weights ||
        target_latents == weights->bf16_weights ||
        d_context_out == weights->bf16_weights ||
        contexts == head->validation_status ||
        target_latents == head->validation_status ||
        d_context_out == head->validation_status ||
        d_context_out == head->prediction ||
        d_context_out == head->d_prediction ||
        target_latents == head->prediction ||
        target_latents == head->d_prediction ||
        contexts == head->prediction || contexts == head->d_prediction ||
        !jh_buffer_has(head->ctx, head->prediction, head->matrix_bytes) ||
        !jh_buffer_has(head->ctx, head->d_prediction, head->matrix_bytes) ||
        !jh_buffer_has(head->ctx, head->validation_status,
                       head->validation_status_bytes)) return -1;
    if (ama10_core_joint_optimizer_gradient_view(optimizer,
            AMA10_CORE_T_PREDICTOR, AMA10_CORE_JOINT_GLOBAL_LAYER,
            &view) != 0 || view.rank != 2u || view.dims[0] != JH_WIDTH ||
        view.dims[1] != JH_WIDTH ||
        view.elements != (uint64_t)JH_PREDICTOR_ELEMENTS ||
        view.element_offset > UINT64_MAX - view.elements ||
        view.element_offset + view.elements >
            (uint64_t)(SIZE_MAX / sizeof(float))) return -2;
    view_end_bytes = (size_t)(view.element_offset + view.elements) *
                     sizeof(float);
    if (view_end_bytes < gradient_bytes ||
        !jh_buffer_has(head->ctx, view.buffer, view_end_bytes) ||
        view.buffer == contexts || view.buffer == target_latents ||
        view.buffer == d_context_out || view.buffer == weights->bf16_weights ||
        view.buffer == head->prediction || view.buffer == head->d_prediction ||
        view.buffer == head->validation_status)
        return -2;
    count64 = (uint64_t)count;
    if (jh_round_work(head->ctx, JH_PREDICTOR_ELEMENTS, &local,
                      &gradient_global) != 0) return -2;
    validation_global = global > gradient_global ? global : gradient_global;
    /* Distinct stage codes keep device failures reproducible in a caller. */
    if (ama10_ocl_bgemm_f32_bf16(head->ctx, head->gemm, 0, 0,
            (int)rows, (int)JH_WIDTH, (int)JH_WIDTH, 1.0f,
            contexts, 0u, (int)JH_WIDTH,
            weights->bf16_weights, offset, (int)JH_WIDTH,
            0.0f, head->prediction, 0u, (int)JH_WIDTH) != 0) return -3;
    if (ama10_core_objective_compute_relational(&head->objective,
            head->prediction, target_latents, contexts,
            head->d_prediction, d_context_out,
            rows, 1u, JH_WIDTH, variance_floor,
            prediction_variance_weight, contrastive_weight, temperature,
            &loss) != 0) return -4;
    if (ama10_ocl_bgemm_f32_bf16(head->ctx, head->gemm, 0, 1,
            (int)rows, (int)JH_WIDTH, (int)JH_WIDTH, 1.0f,
            head->d_prediction, 0u, (int)JH_WIDTH,
            weights->bf16_weights, offset, (int)JH_WIDTH,
            1.0f, d_context_out, 0u, (int)JH_WIDTH) != 0) return -5;
    if (jh_validate_values(head, contexts, target_latents, d_context_out,
                           &view, count64, validation_global, local) != 0)
        return -6;
    if (objective_weight != 1.0f) {
        if (ama10_ocl_set_arg(head->scale_context_gradient, 0u,
                sizeof(d_context_out), &d_context_out) != 0 ||
            ama10_ocl_set_arg(head->scale_context_gradient, 1u,
                sizeof(objective_weight), &objective_weight) != 0 ||
            ama10_ocl_set_arg(head->scale_context_gradient, 2u,
                sizeof(count64), &count64) != 0 ||
            ama10_ocl_launch_1d(head->ctx, head->scale_context_gradient,
                global, local) != 0) return -7;
    }
    if (jh_validate_values(head, contexts, target_latents, d_context_out,
                           &view, count64, validation_global, local) != 0)
        return -8;
    if (ama10_ocl_sgemm(head->ctx, head->gemm, 1, 0,
            (int)JH_WIDTH, (int)JH_WIDTH, (int)rows, objective_weight,
            contexts, 0u, (int)JH_WIDTH,
            head->d_prediction, 0u, (int)JH_WIDTH,
            1.0f, view.buffer,
            (size_t)view.element_offset, (int)JH_WIDTH) != 0) return -7;
    if (jh_validate_values(head, contexts, target_latents, d_context_out,
                           &view, count64, validation_global, local) != 0)
        return -9;
    if (ama10_core_joint_optimizer_store_tensor(optimizer,
            AMA10_CORE_T_PREDICTOR,
            AMA10_CORE_JOINT_GLOBAL_LAYER) != 0) return -10;
    head->predictor_payload_element_offset = offset;
    *out_loss = loss;
    return 0;
}

int ama10_core_jepa_head_compute(
    ama10_core_jepa_head_t *head,
    const ama10_core_device_weights_t *weights,
    ama10_cl_mem_t contexts,
    ama10_cl_mem_t target_latents,
    uint32_t rows,
    float variance_floor,
    float prediction_variance_weight,
    float contrastive_weight,
    float temperature,
    ama10_core_joint_optimizer_t *optimizer,
    ama10_cl_mem_t d_context_out,
    float *out_loss) {
    return ama10_core_jepa_head_compute_weighted(head, weights, contexts,
        target_latents, rows, variance_floor, prediction_variance_weight,
        contrastive_weight, temperature, 1.0f, optimizer, d_context_out,
        out_loss);
}

static uint16_t jh_f32_to_bf16(float x) {
    uint32_t bits;
    memcpy(&bits, &x, sizeof(bits));
    bits += UINT32_C(0x7fff) + ((bits >> 16) & 1u);
    return (uint16_t)(bits >> 16);
}

static float jh_bf16_to_f32(uint16_t x) {
    uint32_t bits = (uint32_t)x << 16;
    float result;
    memcpy(&result, &bits, sizeof(result));
    return result;
}

int ama10_core_jepa_head_self_test(ama10_ocl_ctx_t *ctx,
                                   ama10_ocl_kernels_t *gemm,
                                   double *out_max_weight_gradient_error,
                                   double *out_max_context_gradient_error,
                                   float *out_loss) {
    enum { ROWS = 4 };
    ama10_core_jepa_head_t head;
    ama10_core_joint_optimizer_t optimizer;
    ama10_core_device_weights_t weights;
    ama10_core_manifest_t manifest;
    ama10_core_tensor_desc_t predictor_desc;
    ama10_cl_mem_t contexts = NULL, target = NULL;
    ama10_cl_mem_t d_context = NULL, gradient = NULL;
    uint8_t *host_payload = NULL;
    float *host_context = NULL, *host_target = NULL;
    float *host_prediction_gradient = NULL, *host_context_gradient = NULL;
    float *host_weight_gradient = NULL, *host_target_after = NULL;
    uint16_t *host_predictor_bf16 = NULL;
    size_t payload_bytes = 0u, predictor_offset = 0u, live_before = 0u;
    size_t matrix_bytes = (size_t)ROWS * JH_WIDTH * sizeof(float);
    size_t host_weights_bytes = JH_PREDICTOR_ELEMENTS * sizeof(uint16_t);
    size_t fake_gradient_bytes = JH_PREDICTOR_BYTES;
    double max_w_error = 0.0, max_c_error = 0.0;
    float loss = 0.0f;
    int predictor_found = 0, head_ready = 0, compute_rc = 0, rc = -1;
    memset(&head, 0, sizeof(head));
    memset(&optimizer, 0, sizeof(optimizer));
    memset(&weights, 0, sizeof(weights));
    if (!ctx || !ctx->initialized || !gemm ||
        !out_max_weight_gradient_error || !out_max_context_gradient_error ||
        !out_loss || ama10_core_manifest_build(&manifest) != 0) return -1;
    live_before = (size_t)ctx->live_bytes;
    if (manifest.payload_bytes > SIZE_MAX) {
        rc = -2;
        goto cleanup;
    }
    rc = -3;
    payload_bytes = (size_t)manifest.payload_bytes;
    memset(&predictor_desc, 0, sizeof(predictor_desc));
    for (uint32_t i = 0u; i < manifest.tensor_count; ++i) {
        const ama10_core_tensor_desc_t *d = &manifest.tensors[i];
        if (d->tensor_id == AMA10_CORE_T_PREDICTOR &&
            d->layer == UINT16_MAX) {
            predictor_desc = *d;
            predictor_found = 1;
            break;
        }
    }
    if (!predictor_found || predictor_desc.dtype != AMA10_CORE_DTYPE_BF16 ||
        predictor_desc.offset < manifest.metadata_bytes) goto cleanup;
    predictor_offset = (size_t)((predictor_desc.offset -
                                  manifest.metadata_bytes) / 2u);
    host_payload = (uint8_t *)calloc(payload_bytes, 1u);
    host_context = (float *)malloc(matrix_bytes);
    host_target = (float *)malloc(matrix_bytes);
    host_prediction_gradient = (float *)malloc(matrix_bytes);
    host_context_gradient = (float *)malloc(matrix_bytes);
    host_weight_gradient = (float *)malloc(fake_gradient_bytes);
    host_target_after = (float *)malloc(matrix_bytes);
    host_predictor_bf16 = (uint16_t *)malloc(host_weights_bytes);
    if (!host_payload || !host_context || !host_target ||
        !host_prediction_gradient || !host_context_gradient ||
        !host_weight_gradient || !host_target_after || !host_predictor_bf16)
        goto cleanup;
    for (size_t i = 0u; i < JH_PREDICTOR_ELEMENTS; ++i) {
        float value = (float)((int)((i * 17u + i / 31u + 5u) % 31u) - 15) *
                      0.001f;
        uint16_t bf16 = jh_f32_to_bf16(value);
        host_predictor_bf16[i] = bf16;
        host_payload[predictor_offset * 2u + i * 2u] =
            (uint8_t)(bf16 & UINT16_C(0xff));
        host_payload[predictor_offset * 2u + i * 2u + 1u] =
            (uint8_t)(bf16 >> 8);
    }
    for (uint32_t row = 0u; row < ROWS; ++row) {
        for (uint32_t d = 0u; d < JH_WIDTH; ++d) {
            size_t i = (size_t)row * JH_WIDTH + d;
            size_t shifted = (size_t)row * JH_WIDTH +
                             (size_t)((d + 19u) % JH_WIDTH);
            double z = (double)((int)((row * 37u + d * 13u) % 101u) - 50) /
                       50.0;
            host_context[i] = (float)(0.04 * z +
                0.006 * sin((double)(row + 1u) * (double)(d + 2u) * 0.013));
            host_target[i] = 0.2f * host_context[i] +
                             0.05f * host_context[shifted] +
                             0.01f * (float)((int)row - 1);
        }
    }
    rc = -4;
    weights.bf16_weights = ama10_ocl_alloc(ctx, payload_bytes);
    contexts = ama10_ocl_alloc(ctx, matrix_bytes);
    target = ama10_ocl_alloc(ctx, matrix_bytes);
    d_context = ama10_ocl_alloc(ctx, matrix_bytes);
    gradient = ama10_ocl_alloc(ctx, fake_gradient_bytes);
    if (!weights.bf16_weights || !contexts || !target || !d_context ||
        !gradient || ama10_ocl_h2d(ctx, weights.bf16_weights, 0u,
            host_payload, payload_bytes) != 0 ||
        ama10_ocl_h2d(ctx, contexts, 0u, host_context, matrix_bytes) != 0 ||
        ama10_ocl_h2d(ctx, target, 0u, host_target, matrix_bytes) != 0 ||
        ama10_ocl_zero(ctx, gradient, 0u, fake_gradient_bytes) != 0)
        goto cleanup;
    rc = -5;
    weights.payload_bytes = manifest.payload_bytes;
    weights.seed = UINT64_C(0x4a45504148454144);
    weights.manifest = manifest;
    optimizer.initialized = 1;
    optimizer.tensor_count = 1u;
    optimizer.descriptors[0] = predictor_desc;
    optimizer.element_offsets[0] = 0u;
    optimizer.gradient = gradient;
    if (ama10_core_jepa_head_init(&head, ctx, gemm, ROWS) != 0) {
        rc = -6;
        goto cleanup;
    }
    head_ready = 1;
    rc = -7;
    compute_rc = ama10_core_jepa_head_compute(&head, &weights, contexts, target,
            ROWS, 0.0f, 0.75f, 0.2f, 0.2f, &optimizer,
            d_context, &loss);
    if (compute_rc != 0) {
        rc = -100 + compute_rc;
        goto cleanup;
    }
    if (ama10_ocl_d2h(ctx, host_prediction_gradient, head.d_prediction,
                      0u, matrix_bytes) != 0) { rc = -9; goto cleanup; }
    if (ama10_ocl_d2h(ctx, host_context_gradient, d_context,
                      0u, matrix_bytes) != 0) { rc = -10; goto cleanup; }
    if (ama10_ocl_d2h(ctx, host_weight_gradient, gradient,
                      0u, fake_gradient_bytes) != 0) { rc = -11; goto cleanup; }
    if (ama10_ocl_d2h(ctx, host_target_after, target,
                      0u, matrix_bytes) != 0) { rc = -12; goto cleanup; }
    if (!isfinite(loss)) { rc = -13; goto cleanup; }
    if ((optimizer.active[0] & UINT64_C(1)) == 0u) { rc = -14; goto cleanup; }
    if (memcmp(host_target_after, host_target, matrix_bytes) != 0) {
        rc = -15;
        goto cleanup;
    }
    for (uint32_t input = 0u; input < JH_WIDTH; ++input) {
        for (uint32_t output = 0u; output < JH_WIDTH; ++output) {
            double expected = 0.0;
            size_t wi = (size_t)input * JH_WIDTH + output;
            for (uint32_t row = 0u; row < ROWS; ++row)
                expected += (double)host_context[(size_t)row * JH_WIDTH + input] *
                    (double)host_prediction_gradient[(size_t)row * JH_WIDTH + output];
            {
                double error = fabs(expected - (double)host_weight_gradient[wi]);
                if (error > max_w_error) max_w_error = error;
            }
        }
    }
    for (uint32_t row = 0u; row < ROWS; ++row) {
        for (uint32_t input = 0u; input < JH_WIDTH; ++input) {
            double expected = 0.0;
            for (uint32_t output = 0u; output < JH_WIDTH; ++output) {
                size_t wi = (size_t)input * JH_WIDTH + output;
                expected += (double)host_prediction_gradient[
                    (size_t)row * JH_WIDTH + output] *
                    (double)jh_bf16_to_f32(host_predictor_bf16[wi]);
            }
            {
                double error = fabs(expected - (double)host_context_gradient[
                    (size_t)row * JH_WIDTH + input]);
                if (error > max_c_error) max_c_error = error;
            }
        }
    }
    *out_max_weight_gradient_error = max_w_error;
    *out_max_context_gradient_error = max_c_error;
    *out_loss = loss;
    rc = 0;
cleanup:
    if (head_ready || head.ctx) ama10_core_jepa_head_destroy(&head);
    if (weights.bf16_weights)
        ama10_ocl_free(ctx, &weights.bf16_weights, payload_bytes);
    if (contexts) ama10_ocl_free(ctx, &contexts, matrix_bytes);
    if (target) ama10_ocl_free(ctx, &target, matrix_bytes);
    if (d_context) ama10_ocl_free(ctx, &d_context, matrix_bytes);
    if (gradient) ama10_ocl_free(ctx, &gradient, fake_gradient_bytes);
    free(host_payload);
    free(host_context);
    free(host_target);
    free(host_prediction_gradient);
    free(host_context_gradient);
    free(host_weight_gradient);
    free(host_target_after);
    free(host_predictor_bf16);
    if (ctx->live_bytes != live_before) rc = -20;
    return rc;
}
