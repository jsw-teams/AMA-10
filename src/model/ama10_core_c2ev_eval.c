#include "ama10_core_c2ev_eval.h"

#include "ama10_sha256.h"

#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CORE_C2EV_WIDTH AMA10_CORE_WIDTH
#define CORE_C2EV_RECORDS AMA10_CORE_C2EV_DEV_RECORDS
#define CORE_C2EV_RGB_BYTES \
    ((size_t)AMA10_JEPA_V224_WIDTH * AMA10_JEPA_V224_HEIGHT * 3u)

static const uint8_t core_c2ev_prompt[] =
    AMA10_JEPA_V224_C2EV_CANONICAL_PROMPT;

typedef struct {
    uint64_t id;
    uint64_t priority;
} core_c2ev_ranked_id_t;

typedef struct {
    uint64_t ids[CORE_C2EV_RECORDS];
    uint32_t count;
} core_c2ev_id_scan_t;

typedef struct {
    ama10_ocl_ctx_t *ctx;
    ama10_ocl_kernels_t *gemm;
    const ama10_core_device_weights_t *online_weights;
    const ama10_core_device_weights_t *target_weights;
    ama10_core_dynamics_t projection;
    ama10_core_model_t online_model;
    ama10_core_model_t target_model;
    ama10_cl_mem_t d_patch;
    ama10_cl_mem_t d_event;
    ama10_cl_mem_t d_state;
    ama10_cl_mem_t d_query;
    float *host_contexts;
    float *host_targets;
    const uint64_t *selected_ids;
    uint8_t *selected_seen;
    uint32_t selected_count;
    uint32_t records_seen;
    uint32_t callbacks_seen;
    uint64_t sample_seed;
    ama10_sha256_ctx_t ordered_ids_sha;
} core_c2ev_stream_t;

static int core_c2ev_size_mul(size_t a, size_t b, size_t *out) {
    if (!out || (b != 0u && a > SIZE_MAX / b)) return -1;
    *out = a * b;
    return 0;
}

static int core_c2ev_has(ama10_ocl_ctx_t *ctx, ama10_cl_mem_t mem,
                         size_t required) {
    size_t actual = 0u;
    int status = 0;
    return mem && ama10_ocl_mem_size(ctx, mem, &actual, &status) == 0 &&
           status == 0 && actual >= required;
}

static int core_c2ev_weights_valid(
        ama10_ocl_ctx_t *ctx,
        const ama10_core_device_weights_t *weights) {
    return ctx && weights && weights->bf16_weights &&
        ama10_core_manifest_validate(&weights->manifest) == 0 &&
        weights->payload_bytes == weights->manifest.payload_bytes &&
        weights->payload_bytes == AMA10_CORE_WEIGHT_BYTES &&
        weights->payload_bytes <= (uint64_t)SIZE_MAX &&
        core_c2ev_has(ctx, weights->bf16_weights,
                      (size_t)weights->payload_bytes);
}

static void core_c2ev_store_u64le(uint8_t out[8], uint64_t value) {
    uint32_t i;
    for (i = 0u; i < 8u; ++i)
        out[i] = (uint8_t)(value >> (8u * i));
}

static void core_c2ev_hex(const uint8_t digest[32], char out[65]) {
    static const char digits[] = "0123456789abcdef";
    uint32_t i;
    for (i = 0u; i < 32u; ++i) {
        out[2u * i] = digits[digest[i] >> 4];
        out[2u * i + 1u] = digits[digest[i] & 15u];
    }
    out[64] = '\0';
}

static uint64_t core_c2ev_mix64(uint64_t value) {
    value ^= value >> 30;
    value *= UINT64_C(0xbf58476d1ce4e5b9);
    value ^= value >> 27;
    value *= UINT64_C(0x94d049bb133111eb);
    value ^= value >> 31;
    return value;
}

static int core_c2ev_ranked_id_compare(const void *left, const void *right) {
    const core_c2ev_ranked_id_t *a =
        (const core_c2ev_ranked_id_t *)left;
    const core_c2ev_ranked_id_t *b =
        (const core_c2ev_ranked_id_t *)right;
    if (a->priority < b->priority) return -1;
    if (a->priority > b->priority) return 1;
    if (a->id < b->id) return -1;
    if (a->id > b->id) return 1;
    return 0;
}

static int core_c2ev_scan_id(uint64_t record_id, const uint8_t *rgb,
                             size_t rgb_bytes, void *opaque) {
    core_c2ev_id_scan_t *scan = (core_c2ev_id_scan_t *)opaque;
    uint32_t i;
    if (!scan || !rgb || rgb_bytes != CORE_C2EV_RGB_BYTES ||
        scan->count >= CORE_C2EV_RECORDS) return -1;
    for (i = 0u; i < scan->count; ++i)
        if (scan->ids[i] == record_id) return -2;
    scan->ids[scan->count++] = record_id;
    return 0;
}

static int core_c2ev_select_ids(const core_c2ev_id_scan_t *scan,
                                uint64_t sample_seed, uint32_t count,
                                uint64_t *selected_ids) {
    core_c2ev_ranked_id_t *ranked;
    size_t bytes;
    uint32_t i;
    if (!scan || scan->count != CORE_C2EV_RECORDS ||
        count < AMA10_CORE_C2EV_MIN_SAMPLE ||
        count > CORE_C2EV_RECORDS || !selected_ids ||
        core_c2ev_size_mul((size_t)scan->count, sizeof(*ranked), &bytes) != 0)
        return -1;
    ranked = (core_c2ev_ranked_id_t *)malloc(bytes);
    if (!ranked) return -2;
    for (i = 0u; i < scan->count; ++i) {
        ranked[i].id = scan->ids[i];
        ranked[i].priority = core_c2ev_mix64(sample_seed ^
            core_c2ev_mix64(scan->ids[i] ^ UINT64_C(0x414d553543324556)));
    }
    qsort(ranked, scan->count, sizeof(*ranked),
          core_c2ev_ranked_id_compare);
    for (i = 0u; i < count; ++i) selected_ids[i] = ranked[i].id;
    free(ranked);
    return 0;
}

static int core_c2ev_find_selected(const core_c2ev_stream_t *stream,
                                  uint64_t record_id, uint32_t *out_index) {
    uint32_t i;
    if (!stream || !out_index) return -1;
    for (i = 0u; i < stream->selected_count; ++i) {
        if (stream->selected_ids[i] == record_id) {
            *out_index = i;
            return 1;
        }
    }
    return 0;
}

static int core_c2ev_encode_selected(uint64_t record_id, const uint8_t *rgb,
                                     size_t rgb_bytes, void *opaque) {
    core_c2ev_stream_t *stream = (core_c2ev_stream_t *)opaque;
    ama10_jepa_v224_heldout_rgb_t heldout;
    ama10_core_vision_sample_t sample;
    float zero_query[AMA10_CORE_QUERY] = {0.0f};
    float event_query[AMA10_CORE_QUERY];
    uint8_t id_bytes[8];
    uint32_t row, selected_index, p;
    int is_selected;

    if (!stream || !stream->ctx || !rgb ||
        rgb_bytes != CORE_C2EV_RGB_BYTES ||
        stream->callbacks_seen >= CORE_C2EV_RECORDS) return -1;
    ++stream->callbacks_seen;
    is_selected = core_c2ev_find_selected(stream, record_id, &selected_index);
    if (is_selected < 0) return -2;
    if (is_selected == 0) return 0;
    if (stream->selected_seen[selected_index]) return -3;
    if (stream->records_seen >= stream->selected_count) return -4;
    row = stream->records_seen;

    memset(&heldout, 0, sizeof(heldout));
    heldout.split = AMA10_JEPA_V224_SPLIT_HELDOUT;
    heldout.record_id = record_id;
    heldout.rgb = rgb;
    heldout.rgb_bytes = rgb_bytes;
    if (ama10_core_vision_sample_from_heldout_rgb(&heldout,
            stream->sample_seed, &sample) != 0 ||
        sample.record_id != record_id || sample.visible_count == 0u ||
        sample.visible_count > AMA10_CORE_VISION_MAX_VISIBLE_PATCHES)
        return -5;

    if (ama10_core_model_reset(&stream->online_model) != 0) return -6;
    for (p = 0u; p < sample.visible_count; ++p) {
        if (ama10_core_vision_event_query(&sample, p, event_query) != 0 ||
            ama10_ocl_h2d(stream->ctx, stream->d_query, 0u, event_query,
                          sizeof(event_query)) != 0 ||
            ama10_ocl_h2d(stream->ctx, stream->d_patch, 0u,
                          sample.visible_rgb[p],
                          sizeof(sample.visible_rgb[p])) != 0 ||
            ama10_core_project_bf16(&stream->projection,
                stream->online_weights, AMA10_CORE_T_IMAGE_STEM, UINT16_MAX,
                stream->d_patch, stream->d_event, 1u) != 0 ||
            ama10_core_model_forward_event(&stream->online_model,
                stream->online_weights, 1u, stream->d_event, stream->d_query,
                stream->d_state) != 0) return -7;
    }
    if (ama10_ocl_d2h(stream->ctx,
            stream->host_contexts + (size_t)row * CORE_C2EV_WIDTH,
            stream->d_state, 0u,
            (size_t)CORE_C2EV_WIDTH * sizeof(float)) != 0)
        return -8;

    if (ama10_core_model_reset(&stream->target_model) != 0 ||
        ama10_ocl_h2d(stream->ctx, stream->d_query, 0u, zero_query,
                      sizeof(zero_query)) != 0 ||
        ama10_ocl_h2d(stream->ctx, stream->d_patch, 0u, sample.target_rgb,
                      sizeof(sample.target_rgb)) != 0 ||
        ama10_core_project_bf16(&stream->projection, stream->target_weights,
            AMA10_CORE_T_IMAGE_STEM, UINT16_MAX, stream->d_patch,
            stream->d_event, 1u) != 0 ||
        ama10_core_model_forward_event(&stream->target_model,
            stream->target_weights, 1u, stream->d_event, stream->d_query,
            stream->d_state) != 0 ||
        ama10_ocl_d2h(stream->ctx,
            stream->host_targets + (size_t)row * CORE_C2EV_WIDTH,
            stream->d_state, 0u,
            (size_t)CORE_C2EV_WIDTH * sizeof(float)) != 0)
        return -9;

    for (p = 0u; p < CORE_C2EV_WIDTH; ++p) {
        if (!isfinite(stream->host_contexts[
                (size_t)row * CORE_C2EV_WIDTH + p]) ||
            !isfinite(stream->host_targets[
                (size_t)row * CORE_C2EV_WIDTH + p])) return -10;
    }
    stream->selected_seen[selected_index] = 1u;
    core_c2ev_store_u64le(id_bytes, record_id);
    ama10_sha256_update(&stream->ordered_ids_sha, id_bytes, sizeof(id_bytes));
    ++stream->records_seen;
    return 0;
}

static double core_c2ev_cosine(const float *scores, uint32_t count,
                               uint32_t row, uint32_t column,
                               const double *pred_norms,
                               const double *target_norms) {
    double denominator = pred_norms[row] * target_norms[column];
    if (!(denominator > DBL_MIN) || !isfinite(denominator)) return 0.0;
    return (double)scores[(size_t)row * count + column] / denominator;
}

static void core_c2ev_rank_row(const float *scores, uint32_t count,
                              uint32_t row, const double *pred_norms,
                              const double *target_norms,
                              uint32_t *out_top1, uint32_t *out_top5) {
    double best_score[5] = {-DBL_MAX, -DBL_MAX, -DBL_MAX, -DBL_MAX, -DBL_MAX};
    uint32_t best_index[5] = {UINT32_MAX, UINT32_MAX, UINT32_MAX,
                              UINT32_MAX, UINT32_MAX};
    uint32_t column, rank;
    for (column = 0u; column < count; ++column) {
        double similarity = core_c2ev_cosine(scores, count, row, column,
                                             pred_norms, target_norms);
        for (rank = 0u; rank < 5u; ++rank) {
            if (similarity > best_score[rank] ||
                (similarity == best_score[rank] &&
                 column < best_index[rank])) {
                uint32_t shift;
                for (shift = 4u; shift > rank; --shift) {
                    best_score[shift] = best_score[shift - 1u];
                    best_index[shift] = best_index[shift - 1u];
                }
                best_score[rank] = similarity;
                best_index[rank] = column;
                break;
            }
        }
    }
    if (best_index[0] == row) ++*out_top1;
    for (rank = 0u; rank < 5u; ++rank) {
        if (best_index[rank] == row) {
            ++*out_top5;
            break;
        }
    }
}

int ama10_core_c2ev_eval_dev(
    ama10_ocl_ctx_t *ctx,
    ama10_ocl_kernels_t *gemm,
    const char *c2ev_pack_path,
    const ama10_core_device_weights_t *online_weights,
    const ama10_core_device_weights_t *frozen_target_weights,
    uint64_t sample_seed,
    uint32_t sample_count,
    ama10_core_c2ev_eval_report_t *out_report) {
    size_t selected_id_bytes, seen_bytes;
    size_t value_count, latent_bytes, score_count, score_bytes;
    ama10_core_c2ev_eval_report_t staged_report;
    ama10_jepa_v224_c2ev_dev_validation_report_t first_report, second_report;
    core_c2ev_id_scan_t id_scan;
    core_c2ev_stream_t stream;
    ama10_core_predictor_t predictor;
    ama10_cl_mem_t d_contexts = NULL, d_targets = NULL;
    ama10_cl_mem_t d_predictions = NULL, d_scores = NULL;
    uint64_t *selected_ids = NULL;
    uint8_t *selected_seen = NULL;
    float *host_predictions = NULL, *host_scores = NULL;
    double *pred_norms = NULL, *target_norms = NULL;
    double *mean_prediction = NULL, *mean_target = NULL;
    uint8_t ordered_ids_digest[32];
    uint64_t live_before = 0u;
    double sum_error = 0.0, sum_prediction_sq = 0.0, sum_target_sq = 0.0;
    double sum_prediction_variance = 0.0, sum_target_variance = 0.0;
    uint32_t row, feature;
    int projection_ready = 0, online_model_ready = 0, target_model_ready = 0;
    int predictor_ready = 0, rc = -1;

    memset(&staged_report, 0, sizeof(staged_report));
    memset(&first_report, 0, sizeof(first_report));
    memset(&second_report, 0, sizeof(second_report));
    memset(&id_scan, 0, sizeof(id_scan));
    memset(&stream, 0, sizeof(stream));
    memset(&predictor, 0, sizeof(predictor));
    if (sample_count == 0u) sample_count = CORE_C2EV_RECORDS;
    if (!ctx || !ctx->initialized || !gemm || !c2ev_pack_path ||
        !*c2ev_pack_path || !out_report ||
        sample_count < AMA10_CORE_C2EV_MIN_SAMPLE ||
        sample_count > CORE_C2EV_RECORDS ||
        !core_c2ev_weights_valid(ctx, online_weights) ||
        !core_c2ev_weights_valid(ctx, frozen_target_weights) ||
        online_weights->payload_bytes != frozen_target_weights->payload_bytes ||
        memcmp(online_weights->manifest.table_sha256,
               frozen_target_weights->manifest.table_sha256, 32u) != 0 ||
        memcmp(online_weights->manifest.topology_sha256,
               frozen_target_weights->manifest.topology_sha256, 32u) != 0 ||
        core_c2ev_size_mul((size_t)sample_count, sizeof(uint64_t),
                           &selected_id_bytes) != 0 ||
        core_c2ev_size_mul((size_t)sample_count, sizeof(uint8_t),
                           &seen_bytes) != 0 ||
        core_c2ev_size_mul((size_t)sample_count, CORE_C2EV_WIDTH,
                           &value_count) != 0 ||
        core_c2ev_size_mul(value_count, sizeof(float), &latent_bytes) != 0 ||
        core_c2ev_size_mul((size_t)sample_count, (size_t)sample_count,
                           &score_count) != 0 ||
        core_c2ev_size_mul(score_count, sizeof(float), &score_bytes) != 0 ||
        sample_count > (uint32_t)INT_MAX ||
        CORE_C2EV_WIDTH > (uint32_t)INT_MAX) return -1;

    live_before = ctx->live_bytes;
    selected_ids = (uint64_t *)malloc(selected_id_bytes);
    selected_seen = (uint8_t *)malloc(seen_bytes);
    if (!selected_ids || !selected_seen) { rc = -2; goto cleanup; }
    memset(selected_seen, 0, seen_bytes);

    /* Pass one records only IDs. The visitor validates all 2,000 DEV RGB and
       reference bytes against the footer-bound split hash. */
    if (ama10_jepa_v224_c2ev_visit_dev_rgb(c2ev_pack_path,
            core_c2ev_prompt, sizeof(core_c2ev_prompt) - 1u,
            core_c2ev_scan_id, &id_scan, &first_report) != 0 ||
        id_scan.count != CORE_C2EV_RECORDS ||
        first_report.records_validated != CORE_C2EV_RECORDS ||
        !memchr(first_report.dev_payload_sha256, '\0',
                sizeof(first_report.dev_payload_sha256))) {
        fprintf(stderr, "[CORE-C2EV-DEV] initial DEV validation failed\n");
        rc = -3; goto cleanup;
    }
    if (core_c2ev_select_ids(&id_scan, sample_seed, sample_count,
                             selected_ids) != 0) {
        rc = -4; goto cleanup;
    }

    stream.ctx = ctx;
    stream.gemm = gemm;
    stream.online_weights = online_weights;
    stream.target_weights = frozen_target_weights;
    stream.selected_ids = selected_ids;
    stream.selected_seen = selected_seen;
    stream.selected_count = sample_count;
    stream.sample_seed = sample_seed;
    stream.host_contexts = (float *)malloc(latent_bytes);
    stream.host_targets = (float *)malloc(latent_bytes);
    host_predictions = (float *)malloc(latent_bytes);
    host_scores = (float *)malloc(score_bytes);
    pred_norms = (double *)calloc(sample_count, sizeof(double));
    target_norms = (double *)calloc(sample_count, sizeof(double));
    mean_prediction = (double *)calloc(CORE_C2EV_WIDTH, sizeof(double));
    mean_target = (double *)calloc(CORE_C2EV_WIDTH, sizeof(double));
    if (!stream.host_contexts || !stream.host_targets || !host_predictions ||
        !host_scores || !pred_norms || !target_norms || !mean_prediction ||
        !mean_target) { rc = -5; goto cleanup; }

    if (ama10_core_dynamics_init(&stream.projection, ctx) != 0) {
        rc = -6; goto cleanup;
    }
    projection_ready = 1;
    if (ama10_core_model_init(&stream.online_model, ctx, gemm, 1u) != 0) {
        rc = -7; goto cleanup;
    }
    online_model_ready = 1;
    if (ama10_core_model_init(&stream.target_model, ctx, gemm, 1u) != 0) {
        rc = -8; goto cleanup;
    }
    target_model_ready = 1;
    stream.d_patch = ama10_ocl_alloc(ctx,
        (size_t)AMA10_CORE_VISION_PATCH_FLOATS * sizeof(float));
    stream.d_event = ama10_ocl_alloc(ctx,
        (size_t)CORE_C2EV_WIDTH * sizeof(float));
    stream.d_state = ama10_ocl_alloc(ctx,
        (size_t)CORE_C2EV_WIDTH * sizeof(float));
    stream.d_query = ama10_ocl_alloc(ctx,
        (size_t)AMA10_CORE_QUERY * sizeof(float));
    if (!stream.d_patch || !stream.d_event || !stream.d_state ||
        !stream.d_query) { rc = -9; goto cleanup; }

    ama10_sha256_init(&stream.ordered_ids_sha);
    /* Pass two revalidates the entire DEV hash while only selected IDs enter
       either model. Callback arguments contain RGB and ID, never captions. */
    if (ama10_jepa_v224_c2ev_visit_dev_rgb(c2ev_pack_path,
            core_c2ev_prompt, sizeof(core_c2ev_prompt) - 1u,
            core_c2ev_encode_selected, &stream, &second_report) != 0 ||
        stream.callbacks_seen != CORE_C2EV_RECORDS ||
        stream.records_seen != sample_count ||
        second_report.records_validated != CORE_C2EV_RECORDS ||
        !memchr(second_report.dev_payload_sha256, '\0',
                sizeof(second_report.dev_payload_sha256)) ||
        strcmp(first_report.dev_payload_sha256,
               second_report.dev_payload_sha256) != 0) {
        fprintf(stderr, "[CORE-C2EV-DEV] inference pass/hash validation failed\n");
        rc = -10; goto cleanup;
    }
    for (row = 0u; row < sample_count; ++row)
        if (!selected_seen[row]) { rc = -11; goto cleanup; }
    ama10_sha256_final(&stream.ordered_ids_sha, ordered_ids_digest);

    d_contexts = ama10_ocl_alloc(ctx, latent_bytes);
    d_targets = ama10_ocl_alloc(ctx, latent_bytes);
    d_predictions = ama10_ocl_alloc(ctx, latent_bytes);
    d_scores = ama10_ocl_alloc(ctx, score_bytes);
    if (!d_contexts || !d_targets || !d_predictions || !d_scores ||
        ama10_ocl_h2d(ctx, d_contexts, 0u, stream.host_contexts,
                      latent_bytes) != 0 ||
        ama10_ocl_h2d(ctx, d_targets, 0u, stream.host_targets,
                      latent_bytes) != 0) {
        rc = -12; goto cleanup;
    }
    if (ama10_core_predictor_init(&predictor, ctx,
            online_weights->bf16_weights,
            (size_t)online_weights->payload_bytes,
            &online_weights->manifest) != 0) {
        rc = -13; goto cleanup;
    }
    predictor_ready = 1;
    if (ama10_core_predictor_forward(&predictor, d_contexts,
            sample_count, d_predictions) != 0 ||
        ama10_ocl_finish(ctx) != 0 ||
        ama10_ocl_d2h(ctx, host_predictions, d_predictions, 0u,
                       latent_bytes) != 0) {
        rc = -14; goto cleanup;
    }

    for (row = 0u; row < sample_count; ++row) {
        size_t row_offset = (size_t)row * CORE_C2EV_WIDTH;
        for (feature = 0u; feature < CORE_C2EV_WIDTH; ++feature) {
            double prediction = host_predictions[row_offset + feature];
            double target = stream.host_targets[row_offset + feature];
            double error = prediction - target;
            if (!isfinite(prediction) || !isfinite(target)) {
                rc = -15; goto cleanup;
            }
            sum_error += error * error;
            sum_prediction_sq += prediction * prediction;
            sum_target_sq += target * target;
            mean_prediction[feature] += prediction;
            mean_target[feature] += target;
            pred_norms[row] += prediction * prediction;
            target_norms[row] += target * target;
        }
        pred_norms[row] = sqrt(pred_norms[row]);
        target_norms[row] = sqrt(target_norms[row]);
        if (!(pred_norms[row] > DBL_MIN))
            ++staged_report.zero_norm_predictions;
    }
    for (feature = 0u; feature < CORE_C2EV_WIDTH; ++feature) {
        mean_prediction[feature] /= (double)sample_count;
        mean_target[feature] /= (double)sample_count;
    }
    for (row = 0u; row < sample_count; ++row) {
        size_t row_offset = (size_t)row * CORE_C2EV_WIDTH;
        for (feature = 0u; feature < CORE_C2EV_WIDTH; ++feature) {
            double dp = (double)host_predictions[row_offset + feature] -
                        mean_prediction[feature];
            double dt = (double)stream.host_targets[row_offset + feature] -
                        mean_target[feature];
            sum_prediction_variance += dp * dp;
            sum_target_variance += dt * dt;
        }
    }
    if (ama10_ocl_sgemm(ctx, gemm, 0, 1,
            (int)sample_count, (int)sample_count, (int)CORE_C2EV_WIDTH,
            1.0f, d_predictions, 0u, (int)CORE_C2EV_WIDTH,
            d_targets, 0u, (int)CORE_C2EV_WIDTH,
            0.0f, d_scores, 0u, (int)sample_count) != 0 ||
        ama10_ocl_finish(ctx) != 0 ||
        ama10_ocl_d2h(ctx, host_scores, d_scores, 0u, score_bytes) != 0) {
        rc = -16; goto cleanup;
    }
    for (row = 0u; row < sample_count; ++row) {
        core_c2ev_rank_row(host_scores, sample_count, row,
                           pred_norms, target_norms,
                           &staged_report.top1_hits,
                           &staged_report.top5_hits);
        staged_report.mean_paired_cosine += core_c2ev_cosine(
            host_scores, sample_count, row, row, pred_norms, target_norms);
    }

    staged_report.dev_records_validated = first_report.records_validated;
    staged_report.inference_records = sample_count;
    staged_report.sample_seed = sample_seed;
    staged_report.predictor_mse = sum_error / (double)value_count;
    staged_report.mean_paired_cosine /= (double)sample_count;
    staged_report.top1_accuracy =
        (double)staged_report.top1_hits / (double)sample_count;
    staged_report.top5_accuracy =
        (double)staged_report.top5_hits / (double)sample_count;
    staged_report.target_rms = sqrt(sum_target_sq / (double)value_count);
    staged_report.prediction_rms =
        sqrt(sum_prediction_sq / (double)value_count);
    staged_report.target_feature_variance_mean = sum_target_variance /
        ((double)sample_count * (double)CORE_C2EV_WIDTH);
    staged_report.prediction_feature_variance_mean = sum_prediction_variance /
        ((double)sample_count * (double)CORE_C2EV_WIDTH);
    core_c2ev_hex(ordered_ids_digest, staged_report.ordered_record_ids_sha256);
    memcpy(staged_report.dev_payload_sha256,
           first_report.dev_payload_sha256,
           sizeof(staged_report.dev_payload_sha256));
    rc = 0;

cleanup:
    if (predictor_ready) ama10_core_predictor_destroy(&predictor);
    if (d_contexts) ama10_ocl_free(ctx, &d_contexts, latent_bytes);
    if (d_targets) ama10_ocl_free(ctx, &d_targets, latent_bytes);
    if (d_predictions) ama10_ocl_free(ctx, &d_predictions, latent_bytes);
    if (d_scores) ama10_ocl_free(ctx, &d_scores, score_bytes);
    if (stream.d_patch) ama10_ocl_free(ctx, &stream.d_patch,
        (size_t)AMA10_CORE_VISION_PATCH_FLOATS * sizeof(float));
    if (stream.d_event) ama10_ocl_free(ctx, &stream.d_event,
        (size_t)CORE_C2EV_WIDTH * sizeof(float));
    if (stream.d_state) ama10_ocl_free(ctx, &stream.d_state,
        (size_t)CORE_C2EV_WIDTH * sizeof(float));
    if (stream.d_query) ama10_ocl_free(ctx, &stream.d_query,
        (size_t)AMA10_CORE_QUERY * sizeof(float));
    if (target_model_ready) ama10_core_model_destroy(&stream.target_model);
    if (online_model_ready) ama10_core_model_destroy(&stream.online_model);
    if (projection_ready) ama10_core_dynamics_destroy(&stream.projection);
    free(stream.host_contexts);
    free(stream.host_targets);
    free(selected_ids);
    free(selected_seen);
    free(host_predictions);
    free(host_scores);
    free(pred_norms);
    free(target_norms);
    free(mean_prediction);
    free(mean_target);
    if (ctx && ctx->live_bytes != live_before) {
        fprintf(stderr,
            "[CORE-C2EV-DEV] OpenCL allocation accounting mismatch before=%llu after=%llu\n",
            (unsigned long long)live_before,
            (unsigned long long)ctx->live_bytes);
        if (rc == 0) rc = -17;
    }
    if (rc == 0) *out_report = staged_report;
    return rc;
}
