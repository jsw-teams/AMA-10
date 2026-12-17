#include "ama10_core_vision_eval.h"

#include "ama10_core_model.h"
#include "ama10_core_predictor.h"
#include "ama10_core_vision_pairs.h"
#include "ama10_sha256.h"

#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CORE_VE_COUNT AMA10_JEPA_V224_EXPECTED_HELDOUT_COUNT
#define CORE_VE_WIDTH AMA10_CORE_WIDTH
#define CORE_VE_LATENT_BYTES ((size_t)CORE_VE_COUNT * CORE_VE_WIDTH * sizeof(float))
#define CORE_VE_CHUNK (1024u * 1024u)

static int core_ve_has_buffer(ama10_ocl_ctx_t *ctx, ama10_cl_mem_t mem,
                              size_t required) {
    size_t actual = 0u;
    int status = 0;
    return mem && ama10_ocl_mem_size(ctx, mem, &actual, &status) == 0 &&
           status == 0 && actual >= required;
}

static int core_ve_predictor_slice(const ama10_core_manifest_t *manifest,
                                  size_t *out_offset, size_t *out_bytes) {
    const ama10_core_tensor_desc_t *found = NULL;
    uint64_t relative;
    if (!manifest || !out_offset || !out_bytes ||
        ama10_core_manifest_validate(manifest) != 0) return -1;
    for (uint32_t i = 0; i < manifest->tensor_count; ++i) {
        const ama10_core_tensor_desc_t *d = &manifest->tensors[i];
        if (d->tensor_id == AMA10_CORE_T_PREDICTOR && d->layer == UINT16_MAX) {
            if (found) return -2;
            found = d;
        }
    }
    if (!found || found->offset < manifest->metadata_bytes ||
        found->dtype != AMA10_CORE_DTYPE_BF16 || found->rank != 2u ||
        found->dims[0] != AMA10_CORE_WIDTH ||
        found->dims[1] != AMA10_CORE_WIDTH ||
        found->bytes != (uint64_t)AMA10_CORE_WIDTH * AMA10_CORE_WIDTH * 2u)
        return -3;
    relative = found->offset - manifest->metadata_bytes;
    if (relative > manifest->payload_bytes ||
        found->bytes > manifest->payload_bytes - relative ||
        relative > (uint64_t)SIZE_MAX || found->bytes > (uint64_t)SIZE_MAX)
        return -3;
    *out_offset = (size_t)relative;
    *out_bytes = (size_t)found->bytes;
    return 0;
}

static int core_ve_compare_payload_range(ama10_ocl_ctx_t *ctx,
                                         ama10_cl_mem_t a,
                                         ama10_cl_mem_t b,
                                         size_t offset, size_t length,
                                         uint8_t *host_a, uint8_t *host_b) {
    while (length != 0u) {
        size_t chunk = length < CORE_VE_CHUNK ? length : CORE_VE_CHUNK;
        if (ama10_ocl_d2h(ctx, host_a, a, offset, chunk) != 0 ||
            ama10_ocl_d2h(ctx, host_b, b, offset, chunk) != 0 ||
            memcmp(host_a, host_b, chunk) != 0) return -1;
        offset += chunk;
        length -= chunk;
    }
    return 0;
}

static int core_ve_verify_head_only_pair(ama10_ocl_ctx_t *ctx,
        const ama10_core_device_weights_t *reference,
        const ama10_core_device_weights_t *candidate) {
    uint8_t *host_a = NULL, *host_b = NULL;
    size_t predictor_offset, predictor_bytes, payload_bytes;
    size_t tail_offset, tail_bytes;
    int rc = -1;
    if (!ctx || !reference || !candidate || !reference->bf16_weights ||
        !candidate->bf16_weights || reference->seed != candidate->seed ||
        reference->payload_bytes != candidate->payload_bytes ||
        reference->manifest.payload_bytes != candidate->manifest.payload_bytes ||
        memcmp(reference->manifest.topology_sha256,
               candidate->manifest.topology_sha256, 32u) != 0 ||
        memcmp(reference->manifest.table_sha256,
               candidate->manifest.table_sha256, 32u) != 0 ||
        core_ve_predictor_slice(&reference->manifest, &predictor_offset,
                                &predictor_bytes) != 0 ||
        core_ve_predictor_slice(&candidate->manifest, &tail_offset,
                                &tail_bytes) != 0 ||
        predictor_offset != tail_offset || predictor_bytes != tail_bytes ||
        reference->payload_bytes > (uint64_t)SIZE_MAX) return -1;
    payload_bytes = (size_t)reference->payload_bytes;
    if (!core_ve_has_buffer(ctx, reference->bf16_weights, payload_bytes) ||
        !core_ve_has_buffer(ctx, candidate->bf16_weights, payload_bytes)) return -2;
    host_a = (uint8_t *)malloc(CORE_VE_CHUNK);
    host_b = (uint8_t *)malloc(CORE_VE_CHUNK);
    if (!host_a || !host_b) { rc = -3; goto cleanup; }
    if (core_ve_compare_payload_range(ctx, reference->bf16_weights,
            candidate->bf16_weights, 0u, predictor_offset, host_a, host_b) != 0)
        goto cleanup;
    tail_offset = predictor_offset + predictor_bytes;
    tail_bytes = payload_bytes - tail_offset;
    if (core_ve_compare_payload_range(ctx, reference->bf16_weights,
            candidate->bf16_weights, tail_offset, tail_bytes, host_a, host_b) != 0)
        goto cleanup;
    rc = 0;
cleanup:
    free(host_a);
    free(host_b);
    return rc;
}

static void core_ve_hash_u64le(ama10_sha256_ctx_t *sha, uint64_t value) {
    uint8_t bytes[8];
    for (unsigned i = 0; i < 8u; ++i) bytes[i] = (uint8_t)(value >> (i * 8u));
    ama10_sha256_update(sha, bytes, sizeof(bytes));
}

static int core_ve_compute_report(const float *contexts, const float *targets,
        const float *predictions, float device_mse, uint64_t sample_seed,
        const uint64_t *record_ids, const uint8_t topology_sha256[32],
        ama10_core_vision_eval_report_t *out) {
    ama10_core_vision_eval_report_t report;
    double sum_context = 0.0, sum_target = 0.0, sum_prediction = 0.0;
    double sum_target_sq = 0.0, sum_prediction_sq = 0.0;
    double sum_error_sq = 0.0, sum_paired_cosine = 0.0;
    double context_mean, target_mean, prediction_mean;
    double context_var = 0.0, target_var = 0.0, prediction_var = 0.0;
    double target_feature_mean[CORE_VE_WIDTH] = {0.0};
    double target_feature_m2[CORE_VE_WIDTH] = {0.0};
    double prediction_feature_mean[CORE_VE_WIDTH] = {0.0};
    double prediction_feature_m2[CORE_VE_WIDTH] = {0.0};
    double target_feature_variance_sum = 0.0;
    double prediction_feature_variance_sum = 0.0;
    const size_t value_count = (size_t)CORE_VE_COUNT * CORE_VE_WIDTH;
    double mse_cpu;
    float mse_reference_f32 = 0.0f;
    float inv_count = 1.0f / (float)value_count;
    double *prediction_norms = NULL, *target_norms = NULL;
    ama10_sha256_ctx_t id_sha;
    if (!contexts || !targets || !predictions || !record_ids || !topology_sha256 ||
        !out || !isfinite(device_mse)) return -1;
    memset(&report, 0, sizeof(report));
    prediction_norms = (double *)calloc(CORE_VE_COUNT, sizeof(double));
    target_norms = (double *)calloc(CORE_VE_COUNT, sizeof(double));
    if (!prediction_norms || !target_norms) { free(prediction_norms); free(target_norms); return -2; }
    for (size_t i = 0; i < value_count; ++i) {
        double c = contexts[i], t = targets[i], p = predictions[i];
        double error = p - t;
        size_t record = i / CORE_VE_WIDTH;
        size_t feature = i % CORE_VE_WIDTH;
        double observations = (double)(record + 1u);
        if (!isfinite(c) || !isfinite(t) || !isfinite(p)) {
            free(prediction_norms); free(target_norms); return -3;
        }
        {
            double target_delta = t - target_feature_mean[feature];
            double prediction_delta = p - prediction_feature_mean[feature];
            target_feature_mean[feature] += target_delta / observations;
            prediction_feature_mean[feature] += prediction_delta / observations;
            target_feature_m2[feature] += target_delta *
                (t - target_feature_mean[feature]);
            prediction_feature_m2[feature] += prediction_delta *
                (p - prediction_feature_mean[feature]);
            if (!isfinite(target_feature_mean[feature]) ||
                !isfinite(prediction_feature_mean[feature]) ||
                !isfinite(target_feature_m2[feature]) ||
                !isfinite(prediction_feature_m2[feature])) {
                free(prediction_norms); free(target_norms); return -3;
            }
        }
        sum_context += c; sum_target += t; sum_prediction += p;
        sum_target_sq += t * t;
        sum_prediction_sq += p * p; sum_error_sq += error * error;
        {
            float df = predictions[i] - targets[i];
            mse_reference_f32 += (df * df) * inv_count;
        }
    }
    mse_cpu = sum_error_sq / (double)value_count;
    if (fabs((double)mse_reference_f32 - (double)device_mse) >
        1.0e-5 * fmax(1.0, mse_cpu)) {
        fprintf(stderr, "[CORE-HELDOUT] FP32 loss parity failed cpu_ordered=%.9g device=%.9g cpu_double=%.9g\n",
                (double)mse_reference_f32, (double)device_mse, mse_cpu);
        free(prediction_norms); free(target_norms); return -4;
    }
    context_mean = sum_context / (double)value_count;
    target_mean = sum_target / (double)value_count;
    prediction_mean = sum_prediction / (double)value_count;
    for (size_t d = 0; d < CORE_VE_WIDTH; ++d) {
        double target_variance = target_feature_m2[d] / (double)CORE_VE_COUNT;
        double prediction_variance =
            prediction_feature_m2[d] / (double)CORE_VE_COUNT;
        if (!isfinite(target_variance) || !isfinite(prediction_variance) ||
            target_variance < 0.0 || prediction_variance < 0.0) {
            free(prediction_norms); free(target_norms); return -3;
        }
        target_feature_variance_sum += target_variance;
        prediction_feature_variance_sum += prediction_variance;
        if (!isfinite(target_feature_variance_sum) ||
            !isfinite(prediction_feature_variance_sum)) {
            free(prediction_norms); free(target_norms); return -3;
        }
    }
    for (uint32_t r = 0; r < CORE_VE_COUNT; ++r) {
        double dot = 0.0;
        for (uint32_t d = 0; d < CORE_VE_WIDTH; ++d) {
            size_t q = (size_t)r * CORE_VE_WIDTH + d;
            double c = contexts[q], t = targets[q], p = predictions[q];
            context_var += (c - context_mean) * (c - context_mean);
            target_var += (t - target_mean) * (t - target_mean);
            prediction_var += (p - prediction_mean) * (p - prediction_mean);
            target_norms[r] += t * t;
            prediction_norms[r] += p * p;
            dot += t * p;
        }
        if (prediction_norms[r] <= DBL_MIN) ++report.zero_norm_predictions;
        if (prediction_norms[r] > DBL_MIN && target_norms[r] > DBL_MIN)
            sum_paired_cosine += dot /
                sqrt(prediction_norms[r] * target_norms[r]);
    }
    report.records = CORE_VE_COUNT;
    report.sample_seed = sample_seed;
    report.predictor_mse = mse_cpu;
    report.target_prediction_rms = sqrt(mse_cpu);
    report.mean_paired_cosine = sum_paired_cosine / (double)CORE_VE_COUNT;
    report.context_population_variance = context_var / (double)value_count;
    report.target_population_variance = target_var / (double)value_count;
    report.prediction_population_variance = prediction_var / (double)value_count;
    report.target_feature_variance_mean =
        target_feature_variance_sum / (double)CORE_VE_WIDTH;
    report.prediction_feature_variance_mean =
        prediction_feature_variance_sum / (double)CORE_VE_WIDTH;
    report.target_rms = sqrt(sum_target_sq / (double)value_count);
    report.prediction_rms = sqrt(sum_prediction_sq / (double)value_count);

    for (uint32_t r = 0; r < CORE_VE_COUNT; ++r) {
        double best_score[5] = {-DBL_MAX, -DBL_MAX, -DBL_MAX, -DBL_MAX, -DBL_MAX};
        uint32_t best_index[5] = {UINT32_MAX, UINT32_MAX, UINT32_MAX,
                                   UINT32_MAX, UINT32_MAX};
        if (prediction_norms[r] > DBL_MIN) {
            for (uint32_t j = 0; j < CORE_VE_COUNT; ++j) {
                double dot = 0.0, similarity;
                if (target_norms[j] <= DBL_MIN) continue;
                for (uint32_t d = 0; d < CORE_VE_WIDTH; ++d)
                    dot += (double)predictions[(size_t)r * CORE_VE_WIDTH + d] *
                           (double)targets[(size_t)j * CORE_VE_WIDTH + d];
                similarity = dot / sqrt(prediction_norms[r] * target_norms[j]);
                for (uint32_t rank = 0; rank < 5u; ++rank) {
                    if (similarity > best_score[rank] ||
                        (similarity == best_score[rank] && j < best_index[rank])) {
                        for (uint32_t shift = 4u; shift > rank; --shift) {
                            best_score[shift] = best_score[shift - 1u];
                            best_index[shift] = best_index[shift - 1u];
                        }
                        best_score[rank] = similarity;
                        best_index[rank] = j;
                        break;
                    }
                }
            }
        }
        if (best_index[0] == r) ++report.top1_hits;
        for (uint32_t k = 0; k < 5u; ++k)
            if (best_index[k] == r) { ++report.top5_hits; break; }
    }
    report.top1_accuracy = (double)report.top1_hits / (double)CORE_VE_COUNT;
    report.top5_accuracy = (double)report.top5_hits / (double)CORE_VE_COUNT;
    ama10_sha256_init(&id_sha);
    for (uint32_t r = 0; r < CORE_VE_COUNT; ++r)
        core_ve_hash_u64le(&id_sha, record_ids[r]);
    ama10_sha256_final(&id_sha, report.ordered_record_ids_sha256);
    memcpy(report.topology_sha256, topology_sha256, 32u);
    *out = report;
    free(prediction_norms);
    free(target_norms);
    return 0;
}

static int core_ve_score_predictor(ama10_ocl_ctx_t *ctx,
        const ama10_core_device_weights_t *weights,
        ama10_cl_mem_t contexts, ama10_cl_mem_t targets,
        ama10_cl_mem_t predictions, ama10_cl_mem_t d_prediction,
        ama10_cl_mem_t d_context, const float *host_contexts,
        const float *host_targets, const uint64_t *record_ids,
        uint64_t sample_seed, float *host_predictions,
        ama10_core_vision_eval_report_t *out_report) {
    ama10_core_predictor_t predictor;
    float loss = 0.0f;
    size_t payload_bytes;
    int rc = -1;
    memset(&predictor, 0, sizeof(predictor));
    if (!ctx || !weights || weights->payload_bytes > (uint64_t)SIZE_MAX ||
        !host_contexts || !host_targets || !host_predictions || !out_report)
        return -1;
    payload_bytes = (size_t)weights->payload_bytes;
    if (ama10_core_predictor_init(&predictor, ctx, weights->bf16_weights,
            payload_bytes, &weights->manifest) != 0) {
        fprintf(stderr, "[CORE-HELDOUT] predictor init failed\n");
        return -2;
    }
    if (ama10_core_predictor_forward(&predictor, contexts, CORE_VE_COUNT,
            predictions) != 0) {
        fprintf(stderr, "[CORE-HELDOUT] predictor forward failed batch=%u\n", CORE_VE_COUNT);
        goto cleanup;
    }
    if (ama10_core_objective_compute(&predictor.objective, predictions,
            targets, contexts, d_prediction, d_context, CORE_VE_COUNT, 1u,
            CORE_VE_WIDTH, 0.0f, &loss) != 0 || !isfinite(loss)) {
        fprintf(stderr, "[CORE-HELDOUT] objective reduction failed/nonfinite\n");
        goto cleanup;
    }
    if (ama10_ocl_finish(ctx) != 0 ||
        ama10_ocl_d2h(ctx, host_predictions, predictions, 0,
            CORE_VE_LATENT_BYTES) != 0) {
        fprintf(stderr, "[CORE-HELDOUT] prediction readback failed\n");
        goto cleanup;
    }
    {
        int metrics_rc = core_ve_compute_report(host_contexts, host_targets,
            host_predictions, loss, sample_seed, record_ids,
            weights->manifest.topology_sha256, out_report);
        if (metrics_rc != 0) {
            fprintf(stderr, "[CORE-HELDOUT] report metrics rejected rc=%d device_mse=%.9g\n",
                    metrics_rc, (double)loss);
            goto cleanup;
        }
    }
    rc = 0;
cleanup:
    ama10_core_predictor_destroy(&predictor);
    return rc;
}

int ama10_core_vision_eval_compare_predictors(
    ama10_ocl_ctx_t *ctx,
    ama10_ocl_kernels_t *gemm,
    const ama10_core_device_weights_t *reference_weights,
    const ama10_core_device_weights_t *candidate_weights,
    ama10_jepa_v224_heldout_reader_t *reader,
    uint64_t sample_seed,
    ama10_core_vision_eval_report_t *out_reference,
    ama10_core_vision_eval_report_t *out_candidate) {
    ama10_core_dynamics_t projection;
    ama10_core_model_t model;
    ama10_core_vision_eval_report_t staged_reference, staged_candidate;
    ama10_jepa_v224_heldout_rgb_t heldout_rgb;
    ama10_core_vision_sample_t sample;
    ama10_cl_mem_t contexts = NULL, targets = NULL, d_patch = NULL;
    ama10_cl_mem_t d_event = NULL, d_state = NULL, d_query = NULL;
    ama10_cl_mem_t d_predictions = NULL, d_d_prediction = NULL, d_d_context = NULL;
    float *host_contexts = NULL, *host_targets = NULL, *host_predictions = NULL;
    uint64_t *record_ids = NULL;
    float zero_query[AMA10_CORE_QUERY] = {0.0f};
    float event_query[AMA10_CORE_QUERY];
    uint8_t ordered_id_sha[32];
    ama10_sha256_ctx_t id_sha;
    size_t query_bytes = (size_t)AMA10_CORE_QUERY * sizeof(float);
    size_t patch_bytes = (size_t)AMA10_CORE_VISION_PATCH_FLOATS * sizeof(float);
    size_t live_before = 0u;
    int projection_ready = 0, model_ready = 0, rc = -1;

    memset(&projection, 0, sizeof(projection));
    memset(&model, 0, sizeof(model));
    memset(&staged_reference, 0, sizeof(staged_reference));
    memset(&staged_candidate, 0, sizeof(staged_candidate));
    if (!ctx || !ctx->initialized || !gemm || !reference_weights ||
        !candidate_weights || !reader || !out_reference || !out_candidate ||
        out_reference == out_candidate ||
        ama10_jepa_v224_heldout_count(reader) != CORE_VE_COUNT ||
        ama10_core_manifest_validate(&reference_weights->manifest) != 0 ||
        ama10_core_manifest_validate(&candidate_weights->manifest) != 0 ||
        core_ve_verify_head_only_pair(ctx, reference_weights,
                                      candidate_weights) != 0 ||
        ama10_jepa_v224_heldout_reader_self_test(reader) != 0) return -1;
    live_before = ctx->live_bytes;
    contexts = ama10_ocl_alloc(ctx, CORE_VE_LATENT_BYTES);
    targets = ama10_ocl_alloc(ctx, CORE_VE_LATENT_BYTES);
    d_patch = ama10_ocl_alloc(ctx, patch_bytes);
    d_event = ama10_ocl_alloc(ctx, (size_t)CORE_VE_WIDTH * sizeof(float));
    d_state = ama10_ocl_alloc(ctx, (size_t)CORE_VE_WIDTH * sizeof(float));
    d_query = ama10_ocl_alloc(ctx, query_bytes);
    d_predictions = ama10_ocl_alloc(ctx, CORE_VE_LATENT_BYTES);
    d_d_prediction = ama10_ocl_alloc(ctx, CORE_VE_LATENT_BYTES);
    d_d_context = ama10_ocl_alloc(ctx, CORE_VE_LATENT_BYTES);
    host_contexts = (float *)malloc(CORE_VE_LATENT_BYTES);
    host_targets = (float *)malloc(CORE_VE_LATENT_BYTES);
    host_predictions = (float *)malloc(CORE_VE_LATENT_BYTES);
    record_ids = (uint64_t *)malloc((size_t)CORE_VE_COUNT * sizeof(uint64_t));
    if (!contexts || !targets || !d_patch || !d_event || !d_state || !d_query ||
        !d_predictions || !d_d_prediction || !d_d_context || !host_contexts ||
        !host_targets || !host_predictions || !record_ids) { rc = -2; goto cleanup; }
    if (ama10_core_dynamics_init(&projection, ctx) != 0) { rc = -3; goto cleanup; }
    projection_ready = 1;
    if (ama10_core_model_init(&model, ctx, gemm, 1u) != 0) { rc = -4; goto cleanup; }
    model_ready = 1;
    ama10_sha256_init(&id_sha);
    for (uint32_t r = 0; r < CORE_VE_COUNT; ++r) {
        size_t row_offset = (size_t)r * CORE_VE_WIDTH * sizeof(float);
        if (ama10_jepa_v224_heldout_next(reader, &heldout_rgb) != 0 ||
            heldout_rgb.split != AMA10_JEPA_V224_SPLIT_HELDOUT ||
            ama10_core_vision_sample_from_heldout_rgb(&heldout_rgb,
                sample_seed, &sample) != 0 || sample.record_id != heldout_rgb.record_id) {
            rc = -5; goto cleanup;
        }
        if (r != 0u && heldout_rgb.record_id <= record_ids[r - 1u]) {
            rc = -6; goto cleanup;
        }
        record_ids[r] = heldout_rgb.record_id;
        core_ve_hash_u64le(&id_sha, heldout_rgb.record_id);
        if (ama10_core_model_reset(&model) != 0) { rc = -7; goto cleanup; }
        for (uint32_t p = 0; p < sample.visible_count; ++p) {
            if (ama10_core_vision_event_query(&sample, p, event_query) != 0 ||
                ama10_ocl_h2d(ctx, d_query, 0u, event_query, query_bytes) != 0 ||
                ama10_ocl_h2d(ctx, d_patch, 0u, sample.visible_rgb[p], patch_bytes) != 0 ||
                ama10_core_project_bf16(&projection, reference_weights,
                    AMA10_CORE_T_IMAGE_STEM, UINT16_MAX, d_patch, d_event, 1u) != 0 ||
                ama10_core_model_forward_event(&model, reference_weights, 1u,
                    d_event, d_query, d_state) != 0) { rc = -8; goto cleanup; }
        }
        if (ama10_ocl_copy_d2d(ctx, contexts, row_offset, d_state, 0u,
                (size_t)CORE_VE_WIDTH * sizeof(float)) != 0 ||
            ama10_core_model_reset(&model) != 0 ||
            ama10_ocl_h2d(ctx, d_query, 0u, zero_query, query_bytes) != 0 ||
            ama10_ocl_h2d(ctx, d_patch, 0u, sample.target_rgb, patch_bytes) != 0 ||
            ama10_core_project_bf16(&projection, reference_weights,
                AMA10_CORE_T_IMAGE_STEM, UINT16_MAX, d_patch, d_event, 1u) != 0 ||
            ama10_core_model_forward_event(&model, reference_weights, 1u,
                d_event, d_query, d_state) != 0 ||
            ama10_ocl_copy_d2d(ctx, targets, row_offset, d_state, 0u,
                (size_t)CORE_VE_WIDTH * sizeof(float)) != 0) {
            rc = -9; goto cleanup;
        }
        if (((r + 1u) % 50u) == 0u || r + 1u == CORE_VE_COUNT) {
            fprintf(stderr, "[CORE-HELDOUT-PROGRESS] encoded=%u/%u\n",
                    r + 1u, CORE_VE_COUNT);
            fflush(stderr);
        }
    }
    {
        int end_rc = ama10_jepa_v224_heldout_next(reader, &heldout_rgb);
        if (end_rc != 1) {
            fprintf(stderr, "[CORE-HELDOUT] unexpected reader end code=%d after %u records\n",
                    end_rc, CORE_VE_COUNT);
            rc = -10; goto cleanup;
        }
    }
    if (ama10_ocl_finish(ctx) != 0 ||
        ama10_ocl_d2h(ctx, host_contexts, contexts, 0u, CORE_VE_LATENT_BYTES) != 0 ||
        ama10_ocl_d2h(ctx, host_targets, targets, 0u, CORE_VE_LATENT_BYTES) != 0) {
        fprintf(stderr, "[CORE-HELDOUT] latent buffer finish/readback failed\n");
        rc = -10; goto cleanup;
    }
    ama10_sha256_final(&id_sha, ordered_id_sha);
    if (core_ve_score_predictor(ctx, reference_weights, contexts, targets,
            d_predictions, d_d_prediction, d_d_context, host_contexts, host_targets,
            record_ids, sample_seed, host_predictions, &staged_reference) != 0 ||
        memcmp(staged_reference.ordered_record_ids_sha256,
               ordered_id_sha, sizeof(ordered_id_sha)) != 0) {
        fprintf(stderr, "[CORE-HELDOUT] reference head score/record digest mismatch\n");
        rc = -11; goto cleanup;
    }
    if (core_ve_score_predictor(ctx, candidate_weights, contexts, targets,
            d_predictions, d_d_prediction, d_d_context, host_contexts, host_targets,
            record_ids, sample_seed, host_predictions, &staged_candidate) != 0 ||
        memcmp(staged_candidate.ordered_record_ids_sha256,
               ordered_id_sha, sizeof(ordered_id_sha)) != 0) {
        fprintf(stderr, "[CORE-HELDOUT] candidate head score/record digest mismatch\n");
        rc = -12; goto cleanup;
    }
    rc = 0;

cleanup:
    if (model_ready) ama10_core_model_destroy(&model);
    if (projection_ready) ama10_core_dynamics_destroy(&projection);
    if (contexts) ama10_ocl_free(ctx, &contexts, CORE_VE_LATENT_BYTES);
    if (targets) ama10_ocl_free(ctx, &targets, CORE_VE_LATENT_BYTES);
    if (d_patch) ama10_ocl_free(ctx, &d_patch, patch_bytes);
    if (d_event) ama10_ocl_free(ctx, &d_event, (size_t)CORE_VE_WIDTH * sizeof(float));
    if (d_state) ama10_ocl_free(ctx, &d_state, (size_t)CORE_VE_WIDTH * sizeof(float));
    if (d_query) ama10_ocl_free(ctx, &d_query, query_bytes);
    if (d_predictions) ama10_ocl_free(ctx, &d_predictions, CORE_VE_LATENT_BYTES);
    if (d_d_prediction) ama10_ocl_free(ctx, &d_d_prediction, CORE_VE_LATENT_BYTES);
    if (d_d_context) ama10_ocl_free(ctx, &d_d_context, CORE_VE_LATENT_BYTES);
    free(host_contexts); free(host_targets); free(host_predictions); free(record_ids);
    if (ctx->live_bytes != live_before) {
        fprintf(stderr, "[CORE-HELDOUT] evaluator allocation accounting mismatch before=%llu after=%llu\n",
                (unsigned long long)live_before,
                (unsigned long long)ctx->live_bytes);
        if (rc == 0) rc = -13;
    }
    if (rc == 0) {
        *out_reference = staged_reference;
        *out_candidate = staged_candidate;
    }
    return rc;
}
