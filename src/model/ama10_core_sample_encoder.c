#include "ama10_core_sample_encoder.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#define ASE_Q AMA10_CORE_QUERY
#define ASE_PI 3.14159265358979323846

static int ase_mul_size(size_t a, size_t b, size_t *out) {
    if (!out || (b != 0u && a > SIZE_MAX / b)) return -1;
    *out = a * b;
    return 0;
}

static uint64_t ase_mix64(uint64_t x) {
    x += UINT64_C(0x9e3779b97f4a7c15);
    x = (x ^ (x >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)) * UINT64_C(0x94d049bb133111eb);
    return x ^ (x >> 31);
}

static uint64_t ase_next_u64(uint64_t *state) {
    *state += UINT64_C(0x9e3779b97f4a7c15);
    return ase_mix64(*state - UINT64_C(0x9e3779b97f4a7c15));
}

static double ase_uniform_open(uint64_t *state) {
    uint64_t bits = ase_next_u64(state) >> 11;
    return ((double)bits + 0.5) * (1.0 / 9007199254740992.0);
}

static float ase_normal(uint64_t *state) {
    double u1 = ase_uniform_open(state);
    double u2 = ase_uniform_open(state);
    double value = sqrt(-2.0 * log(u1)) * cos(2.0 * ASE_PI * u2);
    return (float)value;
}

static float ase_flow_time(uint64_t seed) {
    float t = (float)ase_uniform_open(&seed);
    if (t < 0.02f) t = 0.02f;
    if (t > 0.98f) t = 0.98f;
    return t;
}

static void ase_clear(ama10_core_sample_encoder_t *e) {
    if (!e) return;
    e->full_event_count = 0u;
    e->event_count = 0u;
    e->segment_count = 0u;
    e->feature_values_used = 0u;
    memset(&e->prepared, 0, sizeof(e->prepared));
}

int ama10_core_sample_encoder_init(ama10_core_sample_encoder_t *e,
                                   uint32_t event_capacity,
                                   uint64_t noise_seed) {
    size_t feature_values, query_values, target_values;
    if (!e || !event_capacity ||
        event_capacity > AMA10_CORE_MAX_POSITIONS) return -1;
    memset(e, 0, sizeof(*e));
    if (ase_mul_size(event_capacity, AMA10_CORE_SAMPLE_INPUT_WIDTH,
                     &feature_values) != 0 ||
        ase_mul_size(event_capacity, ASE_Q, &query_values) != 0 ||
        ase_mul_size(event_capacity, AMA10_CORE_SAMPLE_TARGET_WIDTH,
                     &target_values) != 0 ||
        feature_values > SIZE_MAX / sizeof(float) ||
        query_values > SIZE_MAX / sizeof(float) ||
        target_values > SIZE_MAX / sizeof(float)) return -1;
    e->token_ids = (uint32_t *)calloc(event_capacity, sizeof(uint32_t));
    e->token_targets = (uint32_t *)calloc(event_capacity, sizeof(uint32_t));
    e->token_target_mask = (uint8_t *)calloc(event_capacity, sizeof(uint8_t));
    e->assistant_target_mark = (uint8_t *)calloc(event_capacity, sizeof(uint8_t));
    e->feature_storage = (float *)calloc(feature_values, sizeof(float));
    e->queries = (float *)calloc(query_values, sizeof(float));
    e->position_ids = (uint32_t *)calloc(event_capacity, sizeof(uint32_t));
    e->continuous_targets = (float *)calloc(target_values, sizeof(float));
    e->continuous_target_mask = (uint32_t *)calloc(event_capacity,
                                                    sizeof(uint32_t));
    if (!e->token_ids || !e->token_targets || !e->token_target_mask ||
        !e->assistant_target_mark || !e->feature_storage || !e->queries ||
        !e->position_ids || !e->continuous_targets ||
        !e->continuous_target_mask) {
        ama10_core_sample_encoder_destroy(e);
        return -2;
    }
    e->event_capacity = event_capacity;
    e->noise_seed = noise_seed;
    e->initialized = 1;
    return 0;
}

void ama10_core_sample_encoder_destroy(ama10_core_sample_encoder_t *e) {
    if (!e) return;
    free(e->token_ids);
    free(e->token_targets);
    free(e->token_target_mask);
    free(e->assistant_target_mark);
    free(e->feature_storage);
    free(e->queries);
    free(e->position_ids);
    free(e->continuous_targets);
    free(e->continuous_target_mask);
    memset(e, 0, sizeof(*e));
}

void ama10_core_sample_encoder_set_noise_seed(
    ama10_core_sample_encoder_t *e, uint64_t noise_seed) {
    if (e && e->initialized) e->noise_seed = noise_seed;
}

static int ase_append(ama10_core_sample_encoder_t *e,
                      ama10_core_event_kind_t kind,
                      uint32_t token_id,
                      const float *feature,
                      uint32_t feature_width,
                      uint8_t assistant_mark,
                      float q0, float q1, float q2,
                      uint32_t *out_index) {
    ama10_core_sample_segment_t *seg = NULL;
    uint32_t index;
    size_t feature_cap;
    if (!e || !e->initialized ||
        e->full_event_count >= e->event_capacity ||
        e->full_event_count >= AMA10_CORE_MAX_POSITIONS ||
        assistant_mark > 1u || !isfinite(q0) || !isfinite(q1) ||
        !isfinite(q2)) return AMA10_CORE_SAMPLE_ERR_CAPACITY;
    if (kind == AMA10_CORE_EVENT_TOKEN) {
        if (token_id >= AMA10_CORE_VOCAB || feature_width != 0u || feature)
            return AMA10_CORE_SAMPLE_ERR_FORMAT;
    } else if ((kind == AMA10_CORE_EVENT_IMAGE && feature_width != 192u) ||
               (kind == AMA10_CORE_EVENT_AUDIO && feature_width != 80u) ||
               (kind == AMA10_CORE_EVENT_PHYSICAL &&
                feature_width != AMA10_CORE_SAMPLE_PHYSICAL_INPUT_WIDTH) ||
               (kind != AMA10_CORE_EVENT_IMAGE &&
                kind != AMA10_CORE_EVENT_AUDIO &&
                kind != AMA10_CORE_EVENT_PHYSICAL)) {
        return AMA10_CORE_SAMPLE_ERR_FORMAT;
    }
    if (feature && kind != AMA10_CORE_EVENT_TOKEN) {
        for (uint32_t i = 0u; i < feature_width; ++i)
            if (!isfinite(feature[i])) return AMA10_CORE_SAMPLE_ERR_NONFINITE;
    }
    index = e->full_event_count;
    e->token_ids[index] = 0u;
    e->token_targets[index] = 0u;
    e->token_target_mask[index] = 0u;
    e->assistant_target_mark[index] = assistant_mark;
    e->continuous_target_mask[index] = 0u;
    memset(e->queries + (size_t)index * ASE_Q, 0,
           ASE_Q * sizeof(float));
    e->position_ids[index] = index;
    if (e->segment_count) {
        ama10_core_sample_segment_t *last =
            &e->prepared.segments[e->segment_count - 1u];
        if (last->kind == kind && last->feature_width == feature_width &&
            last->event_offset + last->event_count == index) seg = last;
    }
    if (!seg) {
        if (e->segment_count >= AMA10_CORE_SAMPLE_MAX_SEGMENTS)
            return AMA10_CORE_SAMPLE_ERR_CAPACITY;
        seg = &e->prepared.segments[e->segment_count++];
        memset(seg, 0, sizeof(*seg));
        seg->kind = kind;
        seg->event_offset = index;
        seg->feature_width = feature_width;
        seg->token_ids = e->token_ids + index;
        seg->queries = e->queries + (size_t)index * ASE_Q;
        seg->position_ids = e->position_ids + index;
        if (kind != AMA10_CORE_EVENT_TOKEN) {
            feature_cap = (size_t)e->event_capacity *
                          AMA10_CORE_SAMPLE_INPUT_WIDTH;
            if (e->feature_values_used > feature_cap - feature_width)
                return AMA10_CORE_SAMPLE_ERR_CAPACITY;
            seg->features = e->feature_storage + e->feature_values_used;
        }
    }
    if (kind == AMA10_CORE_EVENT_TOKEN) {
        e->token_ids[index] = token_id;
    } else {
        size_t dst = e->feature_values_used;
        if (feature_width > (size_t)e->event_capacity *
                                AMA10_CORE_SAMPLE_INPUT_WIDTH - dst)
            return AMA10_CORE_SAMPLE_ERR_CAPACITY;
        if (feature) memcpy(e->feature_storage + dst, feature,
                            (size_t)feature_width * sizeof(float));
        else memset(e->feature_storage + dst, 0,
                    (size_t)feature_width * sizeof(float));
        e->feature_values_used += feature_width;
    }
    e->queries[(size_t)index * ASE_Q] = q0;
    e->queries[(size_t)index * ASE_Q + 1u] = q1;
    e->queries[(size_t)index * ASE_Q + 2u] = q2;
    e->position_ids[index] = index;
    ++seg->event_count;
    seg->feature_value_count += feature_width;
    ++e->full_event_count;
    if (out_index) *out_index = index;
    return AMA10_CORE_SAMPLE_OK;
}

static int ase_append_token(ama10_core_sample_encoder_t *e, uint32_t id,
                            uint8_t assistant_mark, uint32_t *out_index) {
    return ase_append(e, AMA10_CORE_EVENT_TOKEN, id, NULL, 0u,
                      assistant_mark, 0.0f, 0.0f, 0.0f, out_index);
}

static int ase_append_bytes(ama10_core_sample_encoder_t *e,
                            const uint8_t *bytes, size_t length,
                            uint8_t assistant_mark) {
    if ((!bytes && length) || assistant_mark > 1u) return -1;
    for (size_t i = 0u; i < length; ++i) {
        if (bytes[i] == 0u) return AMA10_CORE_SAMPLE_ERR_LABEL;
        if (ase_append_token(e, (uint32_t)bytes[i], assistant_mark,
                             NULL) != AMA10_CORE_SAMPLE_OK) return -1;
    }
    return 0;
}

static int ase_append_protocol_prefix(ama10_core_sample_encoder_t *e) {
    return ase_append_token(e, AMA10_TOK_BOS, 0u, NULL) == 0 &&
           ase_append_token(e, AMA10_TOK_MSG_START, 0u, NULL) == 0 &&
           ase_append_token(e, AMA10_TOK_ROLE_USER, 0u, NULL) == 0 ? 0 : -1;
}

static int ase_set_head(ama10_core_sample_encoder_t *e,
                        ama10_core_sample_target_kind_t kind,
                        uint32_t width, uint32_t tensor_id,
                        uint32_t compatible) {
    if (!e || !width || width > AMA10_CORE_SAMPLE_TARGET_WIDTH ||
        e->prepared.continuous_target_width != 0u) return -1;
    e->prepared.continuous_target_kind = kind;
    e->prepared.continuous_target_width = width;
    e->prepared.continuous_tensor_id = tensor_id;
    e->prepared.manifest_head_compatible = compatible;
    e->prepared.loss_flags |= AMA10_CORE_SAMPLE_LOSS_CONTINUOUS;
    if (!compatible)
        e->prepared.loss_flags |= AMA10_CORE_SAMPLE_LOSS_TARGET_HEAD_MISSING;
    return 0;
}

static int ase_set_target(ama10_core_sample_encoder_t *e, uint32_t event,
                          const float *values, uint32_t width) {
    size_t offset;
    if (!e || event >= e->event_capacity || !values || !width ||
        width != e->prepared.continuous_target_width) return -1;
    offset = (size_t)event * AMA10_CORE_SAMPLE_TARGET_WIDTH;
    for (uint32_t i = 0u; i < width; ++i) {
        if (!isfinite(values[i])) return AMA10_CORE_SAMPLE_ERR_NONFINITE;
    }
    memcpy(e->continuous_targets + offset, values,
           (size_t)width * sizeof(float));
    e->continuous_target_mask[event] = 1u;
    return 0;
}

static int ase_set_flow_target(ama10_core_sample_encoder_t *e,
                               uint32_t event, const float *clean,
                               uint32_t width, float t, uint64_t *rng) {
    float input[AMA10_CORE_SAMPLE_INPUT_WIDTH];
    float velocity[AMA10_CORE_SAMPLE_INPUT_WIDTH];
    size_t qoff = (size_t)event * ASE_Q;
    if (!e || !clean || width > AMA10_CORE_SAMPLE_INPUT_WIDTH || !rng ||
        !isfinite(t) || t < 0.0f || t > 1.0f) return -1;
    for (uint32_t i = 0u; i < width; ++i) {
        float noise = ase_normal(rng);
        if (!isfinite(clean[i]) || !isfinite(noise))
            return AMA10_CORE_SAMPLE_ERR_NONFINITE;
        input[i] = (1.0f - t) * noise + t * clean[i];
        velocity[i] = clean[i] - noise;
    }
    /* Replace the feature vector of the most recently appended continuous
       event. Segments are appended in order, so this is the last packed row. */
    if (!e->segment_count) return -1;
    {
        ama10_core_sample_segment_t *seg =
            &e->prepared.segments[e->segment_count - 1u];
        size_t row_offset;
        if (seg->kind == AMA10_CORE_EVENT_TOKEN ||
            seg->event_offset + seg->event_count != e->full_event_count ||
            seg->feature_width != width) return -1;
        row_offset = e->feature_values_used - width;
        memcpy(e->feature_storage + row_offset, input,
               (size_t)width * sizeof(float));
        e->queries[qoff + 2u] = t;
    }
    return ase_set_target(e, event, velocity, width);
}

static void ase_pop_terminal(ama10_core_sample_encoder_t *e) {
    ama10_core_sample_segment_t *last;
    if (!e || !e->full_event_count || !e->segment_count) return;
    last = &e->prepared.segments[e->segment_count - 1u];
    if (last->event_count && last->event_offset + last->event_count ==
        e->full_event_count) {
        if (last->kind != AMA10_CORE_EVENT_TOKEN) {
            e->feature_values_used -= last->feature_width;
            last->feature_value_count -= last->feature_width;
        }
        --last->event_count;
        if (!last->event_count) {
            memset(last, 0, sizeof(*last));
            --e->segment_count;
        }
    }
    --e->full_event_count;
}

static int ase_validate_prepared(const ama10_core_sample_encoder_t *e) {
    const ama10_core_prepared_sample_t *p;
    uint32_t expected_offset = 0u;
    size_t feature_values = 0u;
    if (!e || !e->initialized) return -1;
    p = &e->prepared;
    if (!p->event_count || p->event_count > p->event_capacity ||
        p->event_capacity != e->event_capacity ||
        p->event_count > AMA10_CORE_MAX_POSITIONS ||
        p->required_position_extent < p->event_count ||
        p->target_row_stride != AMA10_CORE_SAMPLE_TARGET_WIDTH ||
        p->query_value_count != (size_t)p->event_count * ASE_Q ||
        p->target_value_capacity != (size_t)p->event_capacity *
                                      AMA10_CORE_SAMPLE_TARGET_WIDTH ||
        p->segment_count > AMA10_CORE_SAMPLE_MAX_SEGMENTS ||
        !p->token_targets || !p->token_target_mask ||
        !p->continuous_targets || !p->continuous_target_mask ||
        p->continuous_target_width > p->target_row_stride) return -1;
    for (uint32_t s = 0u; s < p->segment_count; ++s) {
        const ama10_core_sample_segment_t *seg = &p->segments[s];
        if (!seg->event_count || seg->event_offset != expected_offset ||
            seg->event_offset > p->event_count ||
            seg->event_count > p->event_count - seg->event_offset ||
            !seg->queries || !seg->position_ids || !seg->token_ids) return -1;
        if (seg->kind == AMA10_CORE_EVENT_TOKEN) {
            if (seg->feature_width || seg->feature_value_count || seg->features)
                return -1;
        } else {
            size_t expected_values;
            if (!seg->feature_width ||
                seg->feature_width > AMA10_CORE_SAMPLE_INPUT_WIDTH ||
                !seg->features ||
                ase_mul_size(seg->event_count, seg->feature_width,
                             &expected_values) != 0 ||
                seg->feature_value_count != expected_values ||
                feature_values > SIZE_MAX - expected_values) return -1;
            feature_values += expected_values;
        }
        expected_offset += seg->event_count;
    }
    if (expected_offset != p->event_count ||
        feature_values != p->feature_value_count ||
        feature_values != e->feature_values_used ||
        feature_values > (size_t)p->event_capacity *
                         AMA10_CORE_SAMPLE_INPUT_WIDTH) return -1;
    if (p->ctc_event_count) {
        if (!(p->loss_flags & AMA10_CORE_SAMPLE_LOSS_CTC) ||
            !p->ctc_target_ids || !p->ctc_target_length ||
            p->ctc_target_length > AMA10_CORE_SAMPLE_CTC_MAX_LABELS ||
            p->ctc_event_offset > p->event_count ||
            p->ctc_event_count > p->event_count - p->ctc_event_offset)
            return -1;
    } else if (p->ctc_target_length != 0u) {
        return -1;
    }
    if (p->continuous_target_width) {
        if (!(p->loss_flags & AMA10_CORE_SAMPLE_LOSS_CONTINUOUS) ||
            !p->continuous_tensor_id || !p->manifest_head_compatible)
            return -1;
    } else if (p->continuous_target_kind != AMA10_CORE_SAMPLE_TARGET_NONE ||
               p->continuous_tensor_id || p->manifest_head_compatible) {
        return -1;
    }
    for (uint32_t i = 0u; i < p->event_count; ++i) {
        if (p->token_target_mask[i] > 1u ||
            p->continuous_target_mask[i] > 1u) return -1;
    }
    return 0;
}

static int ase_finalize(ama10_core_sample_encoder_t *e,
                        const ama10_core_data_sample_t *sample,
                        ama10_core_sample_task_t task,
                        const ama10_core_prepared_sample_t **out) {
    if (!e || !sample || !out || e->full_event_count < 2u)
        return AMA10_CORE_SAMPLE_ERR_FORMAT;
    for (uint32_t i = 0u; i + 1u < e->full_event_count; ++i) {
        uint32_t next = i + 1u;
        /* Non-token next events have no discrete target. */
        ama10_core_event_kind_t next_kind = AMA10_CORE_EVENT_TOKEN;
        for (uint32_t s = 0u; s < e->segment_count; ++s) {
            const ama10_core_sample_segment_t *seg =
                &e->prepared.segments[s];
            if (next >= seg->event_offset &&
                next < seg->event_offset + seg->event_count) {
                next_kind = seg->kind;
                break;
            }
        }
        if (next_kind == AMA10_CORE_EVENT_TOKEN) {
            e->token_targets[i] = e->token_ids[next];
            e->token_target_mask[i] = e->assistant_target_mark[next];
        }
    }
    ase_pop_terminal(e);
    e->event_count = e->full_event_count;
    e->prepared.task = task;
    e->prepared.source_kind = sample->kind;
    e->prepared.record_id = sample->record_id;
    e->prepared.event_count = e->event_count;
    e->prepared.segment_count = e->segment_count;
    e->prepared.event_capacity = e->event_capacity;
    e->prepared.required_position_extent = e->event_count;
    e->prepared.target_row_stride = AMA10_CORE_SAMPLE_TARGET_WIDTH;
    e->prepared.feature_value_count = e->feature_values_used;
    e->prepared.query_value_count = (size_t)e->event_count * ASE_Q;
    e->prepared.target_value_capacity = (size_t)e->event_capacity *
                                        AMA10_CORE_SAMPLE_TARGET_WIDTH;
    e->prepared.token_targets = e->token_targets;
    e->prepared.token_target_mask = e->token_target_mask;
    e->prepared.continuous_targets = e->continuous_targets;
    e->prepared.continuous_target_mask = e->continuous_target_mask;
    e->prepared.ctc_target_ids = e->ctc_target_ids_storage;
    if (task == AMA10_CORE_SAMPLE_TEXT_CAUSAL ||
        task == AMA10_CORE_SAMPLE_IMAGE_CAPTION ||
        task == AMA10_CORE_SAMPLE_IMAGE_FLOW ||
        task == AMA10_CORE_SAMPLE_AUDIO_ASR ||
        task == AMA10_CORE_SAMPLE_AUDIO_MEL_FLOW)
        e->prepared.loss_flags |= AMA10_CORE_SAMPLE_LOSS_TOKEN_CE;
    if (ase_validate_prepared(e) != 0)
        return AMA10_CORE_SAMPLE_ERR_FORMAT;
    *out = &e->prepared;
    return AMA10_CORE_SAMPLE_OK;
}

static int ase_prepare_text(ama10_core_sample_encoder_t *e,
                            const ama10_core_data_sample_t *sample,
                            const ama10_core_prepared_sample_t **out) {
    const uint16_t *ids;
    const uint8_t *mask;
    uint32_t width;
    if (sample->kind == AMA10_CORE_DATA_TEXT) {
        ids = sample->data.text.ids;
        mask = sample->data.text.assistant_mask;
        width = sample->data.text.input_width;
    } else {
        ids = sample->data.raw_text.ids;
        mask = sample->data.raw_text.assistant_mask;
        width = sample->data.raw_text.input_width;
    }
    if (!ids || !mask || width < 2u) return AMA10_CORE_SAMPLE_ERR_FORMAT;
    if (width > e->event_capacity) return AMA10_CORE_SAMPLE_ERR_CAPACITY;
    for (uint32_t i = 0u; i < width; ++i) {
        if (ids[i] >= AMA10_CORE_VOCAB || mask[i] > 1u ||
            (sample->kind == AMA10_CORE_DATA_RAW_TEXT && ids[i] == 0u))
            return AMA10_CORE_SAMPLE_ERR_LABEL;
        if (ase_append_token(e, ids[i], mask[i], NULL) != 0)
            return AMA10_CORE_SAMPLE_ERR_CAPACITY;
    }
    return ase_finalize(e, sample, AMA10_CORE_SAMPLE_TEXT_CAUSAL, out);
}

static int ase_rgb_patch(const uint8_t *rgb, uint32_t height, uint32_t width,
                         uint32_t channels, uint32_t patch_side,
                         uint32_t patch_x, uint32_t patch_y, float out[192]) {
    uint32_t k = 0u;
    if (!rgb || channels != 3u || patch_side != 8u ||
        width % patch_side || height % patch_side ||
        patch_x >= width / patch_side || patch_y >= height / patch_side)
        return -1;
    for (uint32_t y = 0u; y < patch_side; ++y) {
        for (uint32_t x = 0u; x < patch_side; ++x) {
            size_t pixel = ((size_t)(patch_y * patch_side + y) * width +
                            (patch_x * patch_side + x)) * channels;
            for (uint32_t c = 0u; c < channels; ++c)
                out[k++] = (float)rgb[pixel + c] * (2.0f / 255.0f) - 1.0f;
        }
    }
    return 0;
}

static int ase_append_rgb_grid(ama10_core_sample_encoder_t *e,
                               const uint8_t *rgb, uint32_t height,
                               uint32_t width, uint32_t channels,
                               uint32_t patch_side, uint32_t frame,
                               uint32_t frame_count,
                               uint32_t flow_mode, float flow_time,
                               uint64_t *rng,
                               uint32_t *out_first,
                               uint32_t *out_count) {
    uint32_t grid_x, grid_y, first, count = 0u;
    float patch[192];
    if (!e || !rgb || !out_first || !out_count || !patch_side ||
        width % patch_side || height % patch_side) return -1;
    grid_x = width / patch_side;
    grid_y = height / patch_side;
    first = e->full_event_count;
    for (uint32_t py = 0u; py < grid_y; ++py) {
        for (uint32_t px = 0u; px < grid_x; ++px) {
            float q0 = grid_x > 1u ? (float)px / (float)(grid_x - 1u) : 0.0f;
            float q1 = grid_y > 1u ? (float)py / (float)(grid_y - 1u) : 0.0f;
            float q2 = frame_count > 1u ?
                (float)frame / (float)(frame_count - 1u) : 0.0f;
            uint32_t event;
            if (ase_rgb_patch(rgb, height, width, channels, patch_side,
                              px, py, patch) != 0) return -1;
            if (ase_append(e, AMA10_CORE_EVENT_IMAGE, 0u, patch, 192u, 0u,
                           q0, q1, q2, &event) != 0) return -1;
            ++count;
            if (flow_mode) {
                float t = flow_time;
                if (ase_set_flow_target(e, event, patch, 192u, t, rng) != 0)
                    return -1;
            }
        }
    }
    *out_first = first;
    *out_count = count;
    return 0;
}

static int ase_prepare_image_caption(ama10_core_sample_encoder_t *e,
                                     const ama10_core_data_sample_t *sample,
                                     const ama10_core_prepared_sample_t **out) {
    uint32_t first, count;
    if (sample->kind != AMA10_CORE_DATA_IMAGE ||
        sample->split != AMA10_JEPA_V224_SPLIT_TRAIN ||
        !sample->data.image.rgb || !sample->data.image.caption_utf8 ||
        sample->data.image.height != 224u || sample->data.image.width != 224u ||
        sample->data.image.rgb_bytes != (size_t)224u * 224u * 3u)
        return AMA10_CORE_SAMPLE_ERR_KIND;
    if (ase_append_protocol_prefix(e) != 0 ||
        ase_append_token(e, AMA10_TOK_IMAGE, 0u, NULL) != 0 ||
        ase_append_rgb_grid(e, sample->data.image.rgb, 224u, 224u, 3u, 8u,
            0u, 1u, 0u, 0.0f, NULL, &first, &count) != 0 ||
        ase_append_token(e, AMA10_TOK_MSG_END, 0u, NULL) != 0 ||
        ase_append_token(e, AMA10_TOK_MSG_START, 0u, NULL) != 0 ||
        ase_append_token(e, AMA10_TOK_ROLE_ASSIST, 0u, NULL) != 0 ||
        ase_append_bytes(e, sample->data.image.caption_utf8,
                         sample->data.image.caption_bytes, 1u) != 0 ||
        ase_append_token(e, AMA10_TOK_EOS, 1u, NULL) != 0)
        return AMA10_CORE_SAMPLE_ERR_FORMAT;
    (void)first;
    (void)count;
    e->prepared.loss_flags |= AMA10_CORE_SAMPLE_LOSS_TOKEN_CE;
    return ase_finalize(e, sample, AMA10_CORE_SAMPLE_IMAGE_CAPTION, out);
}

static int ase_prepare_image_flow(ama10_core_sample_encoder_t *e,
                                  const ama10_core_data_sample_t *sample,
                                  const ama10_core_prepared_sample_t **out) {
    float t;
    uint32_t first, count;
    uint64_t rng, flow_rng, flow_seed;
    if (sample->kind != AMA10_CORE_DATA_IMAGE ||
        sample->split != AMA10_JEPA_V224_SPLIT_TRAIN ||
        !sample->data.image.rgb || !sample->data.image.caption_utf8 ||
        sample->data.image.height != 224u || sample->data.image.width != 224u ||
        sample->data.image.rgb_bytes != (size_t)224u * 224u * 3u)
        return AMA10_CORE_SAMPLE_ERR_KIND;
    rng = ase_mix64(e->noise_seed ^ sample->record_id ^
        (uint64_t)AMA10_CORE_SAMPLE_IMAGE_FLOW * UINT64_C(0xd6e8feb86659fd93));
    t = ase_flow_time(ase_mix64(rng ^ UINT64_C(0xa0761d6478bd642f)));
    flow_rng = ase_mix64(rng ^ UINT64_C(0xe7037ed1a0b428db));
    flow_seed = flow_rng;
    if (ase_append_protocol_prefix(e) != 0 ||
        ase_append_bytes(e, sample->data.image.caption_utf8,
                         sample->data.image.caption_bytes, 0u) != 0 ||
        ase_append_token(e, AMA10_TOK_MSG_END, 0u, NULL) != 0 ||
        ase_append_token(e, AMA10_TOK_MSG_START, 0u, NULL) != 0 ||
        ase_append_token(e, AMA10_TOK_ROLE_ASSIST, 0u, NULL) != 0 ||
        ase_append_token(e, AMA10_TOK_IMAGE, 0u, NULL) != 0 ||
        ase_set_head(e, AMA10_CORE_SAMPLE_TARGET_IMAGE_VELOCITY, 192u,
                     AMA10_CORE_T_IMAGE_FLOW, 1u) != 0 ||
        ase_append_rgb_grid(e, sample->data.image.rgb, 224u, 224u, 3u, 8u,
            0u, 1u, 1u, t, &flow_rng, &first, &count) != 0 ||
        ase_append_token(e, AMA10_TOK_EOS, 1u, NULL) != 0)
        return AMA10_CORE_SAMPLE_ERR_FORMAT;
    (void)first;
    e->prepared.loss_flags |= AMA10_CORE_SAMPLE_LOSS_TOKEN_CE;
    e->prepared.flow_time = t;
    e->prepared.noise_seed = flow_seed;
    return ase_finalize(e, sample, AMA10_CORE_SAMPLE_IMAGE_FLOW, out);
}

static int ase_append_audio_frames(ama10_core_sample_encoder_t *e,
                                   const float *mel, uint32_t frames,
                                   uint32_t mel_width, uint32_t as_input,
                                   float flow_time, uint64_t *rng,
                                   uint32_t *first) {
    if (!e || !mel || mel_width != 80u || frames == 0u || !first) return -1;
    *first = e->full_event_count;
    for (uint32_t t = 0u; t < frames; ++t) {
        const float *row = mel + (size_t)t * mel_width;
        float q0 = frames > 1u ? (float)t / (float)(frames - 1u) : 0.0f;
        uint32_t event;
        float feature[80];
        for (uint32_t d = 0u; d < mel_width; ++d)
            if (!isfinite(row[d])) return AMA10_CORE_SAMPLE_ERR_NONFINITE;
        if (as_input) memcpy(feature, row, sizeof(feature));
        else memset(feature, 0, sizeof(feature));
        if (ase_append(e, AMA10_CORE_EVENT_AUDIO, 0u, feature, 80u, 0u,
                       q0, 0.0f, 0.0f, &event) != 0) return -1;
        if (!as_input && ase_set_flow_target(e, event, row, 80u,
                                             flow_time, rng) != 0) return -1;
    }
    return 0;
}

static int ase_extract_ctc(const uint8_t *text, size_t bytes,
                           uint32_t target[AMA10_CORE_SAMPLE_CTC_MAX_LABELS],
                           uint32_t *out_len) {
    size_t repeats = 0u;
    if ((!text && bytes) || !target || !out_len || bytes == 0u ||
        bytes > AMA10_CORE_SAMPLE_CTC_MAX_LABELS) return -1;
    for (size_t i = 0u; i < bytes; ++i) {
        if (text[i] == 0u) return -1;
        target[i] = text[i];
        if (i && text[i] == text[i - 1u]) ++repeats;
    }
    *out_len = (uint32_t)bytes;
    /* The time axis is checked by the caller, which knows its frame count. */
    (void)repeats;
    return 0;
}

static int ase_prepare_audio_asr(ama10_core_sample_encoder_t *e,
                                 const ama10_core_data_sample_t *sample,
                                 const ama10_core_prepared_sample_t **out) {
    uint32_t first_audio, ctc_len;
    uint64_t rng;
    const uint8_t *text;
    size_t text_bytes;
    if (sample->kind != AMA10_CORE_DATA_AUDIO || !sample->data.audio.mel ||
        !sample->data.audio.transcript_utf8 || !sample->data.audio.valid_frames ||
        sample->data.audio.valid_frames > sample->data.audio.max_frames ||
        sample->data.audio.mel_width != 80u) return AMA10_CORE_SAMPLE_ERR_KIND;
    text = sample->data.audio.transcript_utf8;
    text_bytes = sample->data.audio.transcript_bytes;
    e->prepared.ctc_target_ids = e->ctc_target_ids_storage;
    if (ase_extract_ctc(text, text_bytes, e->ctc_target_ids_storage,
                        &ctc_len) != 0) return AMA10_CORE_SAMPLE_ERR_LABEL;
    {
        uint32_t repeats = 0u;
        for (uint32_t i = 1u; i < ctc_len; ++i)
            if (e->ctc_target_ids_storage[i] ==
                e->ctc_target_ids_storage[i - 1u]) ++repeats;
        if (sample->data.audio.valid_frames < ctc_len + repeats)
            return AMA10_CORE_SAMPLE_ERR_LABEL;
    }
    if (ase_append_protocol_prefix(e) != 0 ||
        ase_append_token(e, AMA10_TOK_AUDIO, 0u, NULL) != 0)
        return AMA10_CORE_SAMPLE_ERR_CAPACITY;
    first_audio = e->full_event_count;
    if (ase_append_audio_frames(e, sample->data.audio.mel,
            sample->data.audio.valid_frames, sample->data.audio.mel_width,
            1u, 0.0f, NULL, &first_audio) != 0 ||
        ase_append_token(e, AMA10_TOK_MSG_END, 0u, NULL) != 0 ||
        ase_append_token(e, AMA10_TOK_MSG_START, 0u, NULL) != 0 ||
        ase_append_token(e, AMA10_TOK_ROLE_ASSIST, 0u, NULL) != 0 ||
        ase_append_bytes(e, text, text_bytes, 1u) != 0 ||
        ase_append_token(e, AMA10_TOK_EOS, 1u, NULL) != 0)
        return AMA10_CORE_SAMPLE_ERR_CAPACITY;
    e->prepared.ctc_event_offset = first_audio;
    e->prepared.ctc_event_count = sample->data.audio.valid_frames;
    e->prepared.ctc_target_length = ctc_len;
    e->prepared.ctc_target_ids = e->ctc_target_ids_storage;
    e->prepared.loss_flags |= AMA10_CORE_SAMPLE_LOSS_CTC |
                              AMA10_CORE_SAMPLE_LOSS_TOKEN_CE;
    rng = ase_mix64(e->noise_seed ^ sample->record_id ^
        (uint64_t)AMA10_CORE_SAMPLE_AUDIO_ASR * UINT64_C(0xa0761d6478bd642f));
    e->prepared.noise_seed = rng;
    return ase_finalize(e, sample, AMA10_CORE_SAMPLE_AUDIO_ASR, out);
}

static int ase_prepare_audio_mel_flow(ama10_core_sample_encoder_t *e,
                                      const ama10_core_data_sample_t *sample,
                                      const ama10_core_prepared_sample_t **out) {
    float t;
    uint64_t rng, flow_rng, flow_seed;
    uint32_t first_audio;
    const uint8_t *text;
    size_t text_bytes;
    if (sample->kind != AMA10_CORE_DATA_AUDIO || !sample->data.audio.mel ||
        !sample->data.audio.transcript_utf8 || !sample->data.audio.valid_frames ||
        sample->data.audio.valid_frames > sample->data.audio.max_frames ||
        sample->data.audio.mel_width != 80u) return AMA10_CORE_SAMPLE_ERR_KIND;
    text = sample->data.audio.transcript_utf8;
    text_bytes = sample->data.audio.transcript_bytes;
    if (ase_append_protocol_prefix(e) != 0 ||
        ase_append_bytes(e, text, text_bytes, 0u) != 0 ||
        ase_append_token(e, AMA10_TOK_MSG_END, 0u, NULL) != 0 ||
        ase_append_token(e, AMA10_TOK_MSG_START, 0u, NULL) != 0 ||
        ase_append_token(e, AMA10_TOK_ROLE_ASSIST, 0u, NULL) != 0 ||
        ase_append_token(e, AMA10_TOK_AUDIO, 0u, NULL) != 0)
        return AMA10_CORE_SAMPLE_ERR_CAPACITY;
    if (ase_set_head(e, AMA10_CORE_SAMPLE_TARGET_MEL_VELOCITY, 80u,
                     AMA10_CORE_T_AUDIO_OUTPUT, 1u) != 0)
        return AMA10_CORE_SAMPLE_ERR_FORMAT;
    rng = ase_mix64(e->noise_seed ^ sample->record_id ^
        (uint64_t)AMA10_CORE_SAMPLE_AUDIO_MEL_FLOW * UINT64_C(0xe7037ed1a0b428db));
    t = ase_flow_time(ase_mix64(rng ^ UINT64_C(0xa0761d6478bd642f)));
    flow_rng = ase_mix64(rng ^ UINT64_C(0xd6e8feb86659fd93));
    flow_seed = flow_rng;
    if (ase_append_audio_frames(e, sample->data.audio.mel,
            sample->data.audio.valid_frames, sample->data.audio.mel_width,
            0u, t, &flow_rng, &first_audio) != 0 ||
        ase_append_token(e, AMA10_TOK_EOS, 1u, NULL) != 0)
        return AMA10_CORE_SAMPLE_ERR_CAPACITY;
    (void)first_audio;
    e->prepared.flow_time = t;
    e->prepared.noise_seed = flow_seed;
    return ase_finalize(e, sample, AMA10_CORE_SAMPLE_AUDIO_MEL_FLOW, out);
}

static int ase_prepare_voco(ama10_core_sample_encoder_t *e,
                            const ama10_core_data_sample_t *sample,
                            const ama10_core_prepared_sample_t **out) {
    uint32_t first;
    if (sample->kind != AMA10_CORE_DATA_TTS || !sample->data.tts.mel ||
        !sample->data.tts.log_magnitude || !sample->data.tts.phase_cos ||
        !sample->data.tts.phase_sin || !sample->data.tts.valid_frames ||
        sample->data.tts.valid_frames > sample->data.tts.fixed_frames ||
        sample->data.tts.mel_width != 80u || sample->data.tts.fft_bins != 257u)
        return AMA10_CORE_SAMPLE_ERR_KIND;
    if (ase_append_protocol_prefix(e) != 0 ||
        ase_append_token(e, AMA10_TOK_AUDIO, 0u, NULL) != 0 ||
        ase_set_head(e, AMA10_CORE_SAMPLE_TARGET_STFT_PHASE,
            AMA10_CORE_AUDIO_SPECTRUM_WIDTH,
            AMA10_CORE_T_AUDIO_SPECTRUM, 1u) != 0)
        return AMA10_CORE_SAMPLE_ERR_CAPACITY;
    first = e->full_event_count;
    for (uint32_t t = 0u; t < sample->data.tts.valid_frames; ++t) {
        uint32_t event;
        const float *mel = sample->data.tts.mel + (size_t)t * 80u;
        const float *lm = sample->data.tts.log_magnitude + (size_t)t * 257u;
        const float *pc = sample->data.tts.phase_cos + (size_t)t * 257u;
        const float *ps = sample->data.tts.phase_sin + (size_t)t * 257u;
        float q0 = sample->data.tts.valid_frames > 1u ?
            (float)t / (float)(sample->data.tts.valid_frames - 1u) : 0.0f;
        if (ase_append(e, AMA10_CORE_EVENT_AUDIO, 0u, mel, 80u, 0u,
                       q0, 0.0f, 0.0f, &event) != 0)
            return AMA10_CORE_SAMPLE_ERR_NONFINITE;
        for (uint32_t j = 0u; j < 257u; ++j) {
            size_t dst = (size_t)event * AMA10_CORE_SAMPLE_TARGET_WIDTH;
            float phase_norm = pc[j] * pc[j] + ps[j] * ps[j];
            if (!isfinite(lm[j]) || !isfinite(pc[j]) || !isfinite(ps[j]) ||
                !isfinite(phase_norm) || phase_norm > 1.05f)
                return AMA10_CORE_SAMPLE_ERR_NONFINITE;
            e->continuous_targets[dst + j] = lm[j];
            e->continuous_targets[dst + 257u + j] = pc[j];
            e->continuous_targets[dst + 514u + j] = ps[j];
        }
        e->continuous_target_mask[event] = 1u;
    }
    if (ase_append_token(e, AMA10_TOK_MSG_END, 0u, NULL) != 0)
        return AMA10_CORE_SAMPLE_ERR_CAPACITY;
    e->prepared.noise_seed = sample->record_id;
    e->prepared.postprocess_flags =
        AMA10_CORE_SAMPLE_POST_PHASE_UNIT_NORMALIZE |
        AMA10_CORE_SAMPLE_POST_COMPLEX_ISTFT;
    e->prepared.waveform_sample_rate_hz = 16000u;
    e->prepared.spectrum_fft_size = 512u;
    e->prepared.spectrum_hop = 200u;
    (void)first;
    return ase_finalize(e, sample, AMA10_CORE_SAMPLE_VOCO_SPECTROGRAM, out);
}

static int ase_prepare_video(ama10_core_sample_encoder_t *e,
                             const ama10_core_data_sample_t *sample,
                             const ama10_core_prepared_sample_t **out) {
    float physical[AMA10_CORE_SAMPLE_PHYSICAL_INPUT_WIDTH];
    if (sample->kind != AMA10_CORE_DATA_VIDEO_PHYSICS ||
        !sample->data.video_physics.parameters ||
        !sample->data.video_physics.states ||
        !sample->data.video_physics.rgb_frames ||
        sample->data.video_physics.frames != 8u ||
        sample->data.video_physics.height != 64u ||
        sample->data.video_physics.width != 64u ||
        sample->data.video_physics.channels != 3u)
        return AMA10_CORE_SAMPLE_ERR_KIND;
    if (ase_append_protocol_prefix(e) != 0 ||
        ase_append_token(e, AMA10_TOK_VIDEO, 0u, NULL) != 0 ||
        ase_set_head(e, AMA10_CORE_SAMPLE_TARGET_PHYSICAL_STATE,
                     AMA10_CORE_PHYSICAL_TARGETS,
                     AMA10_CORE_T_PHYSICAL_OUTPUT, 1u) != 0)
        return AMA10_CORE_SAMPLE_ERR_CAPACITY;
    for (uint32_t frame = 0u; frame < 8u; ++frame) {
        const uint8_t *rgb = sample->data.video_physics.rgb_frames +
            (size_t)frame * 64u * 64u * 3u;
        float state_q = (float)frame / 7.0f;
        uint32_t first, patches, state_event;
        if (ase_append_rgb_grid(e, rgb, 64u, 64u, 3u, 8u, frame, 8u,
                                0u, 0.0f, NULL, &first, &patches) != 0 ||
            patches != 64u) return AMA10_CORE_SAMPLE_ERR_CAPACITY;
        memset(physical, 0, sizeof(physical));
        for (uint32_t d = 0u; d < 4u; ++d) {
            physical[d] = sample->data.video_physics.states[(size_t)frame * 4u + d];
            physical[4u + d] = sample->data.video_physics.parameters[d];
            if (!isfinite(physical[d]) || !isfinite(physical[4u + d]))
                return AMA10_CORE_SAMPLE_ERR_NONFINITE;
        }
        if (ase_append(e, AMA10_CORE_EVENT_PHYSICAL, 0u, physical,
                       AMA10_CORE_SAMPLE_PHYSICAL_INPUT_WIDTH, 0u,
                       state_q, 0.0f, 0.0f, &state_event) != 0)
            return AMA10_CORE_SAMPLE_ERR_CAPACITY;
        if (frame + 1u < 8u) {
            float next_state[4];
            for (uint32_t d = 0u; d < 4u; ++d) {
                next_state[d] = sample->data.video_physics.states[
                    (size_t)(frame + 1u) * 4u + d];
                if (!isfinite(next_state[d]))
                    return AMA10_CORE_SAMPLE_ERR_NONFINITE;
            }
            if (ase_set_target(e, state_event, next_state, 4u) != 0)
                return AMA10_CORE_SAMPLE_ERR_FORMAT;
        }
    }
    if (ase_append_token(e, AMA10_TOK_MSG_END, 0u, NULL) != 0)
        return AMA10_CORE_SAMPLE_ERR_CAPACITY;
    return ase_finalize(e, sample, AMA10_CORE_SAMPLE_VIDEO_PHYSICS, out);
}

int ama10_core_sample_encoder_prepare(
    ama10_core_sample_encoder_t *e,
    const ama10_core_data_sample_t *sample,
    ama10_core_sample_task_t task,
    const ama10_core_prepared_sample_t **out) {
    int rc;
    if (!e || !e->initialized || !sample || !out) return -1;
    *out = NULL;
    ase_clear(e);
    switch (task) {
        case AMA10_CORE_SAMPLE_TEXT_CAUSAL:
            if (sample->kind != AMA10_CORE_DATA_TEXT &&
                sample->kind != AMA10_CORE_DATA_RAW_TEXT)
                return AMA10_CORE_SAMPLE_ERR_KIND;
            rc = ase_prepare_text(e, sample, out);
            break;
        case AMA10_CORE_SAMPLE_IMAGE_CAPTION:
            rc = ase_prepare_image_caption(e, sample, out);
            break;
        case AMA10_CORE_SAMPLE_IMAGE_FLOW:
            rc = ase_prepare_image_flow(e, sample, out);
            break;
        case AMA10_CORE_SAMPLE_AUDIO_ASR:
            rc = ase_prepare_audio_asr(e, sample, out);
            break;
        case AMA10_CORE_SAMPLE_AUDIO_MEL_FLOW:
            rc = ase_prepare_audio_mel_flow(e, sample, out);
            break;
        case AMA10_CORE_SAMPLE_VOCO_SPECTROGRAM:
            rc = ase_prepare_voco(e, sample, out);
            break;
        case AMA10_CORE_SAMPLE_VIDEO_PHYSICS:
            rc = ase_prepare_video(e, sample, out);
            break;
        default:
            return AMA10_CORE_SAMPLE_ERR_ARGUMENT;
    }
    if (rc != AMA10_CORE_SAMPLE_OK) {
        *out = NULL;
        return rc;
    }
    e->prepared.segment_count = e->segment_count;
    e->prepared.event_count = e->event_count;
    return AMA10_CORE_SAMPLE_OK;
}

int ama10_core_sample_encoder_self_test(void) {
    ama10_core_sample_encoder_t e;
    const ama10_core_prepared_sample_t *p = NULL;
    ama10_core_data_sample_t sample;
    uint16_t text_ids[5] = {AMA10_TOK_BOS, AMA10_TOK_MSG_START,
        AMA10_TOK_ROLE_ASSIST, (uint16_t)'x', AMA10_TOK_EOS};
    uint8_t text_mask[5] = {0u, 0u, 0u, 1u, 1u};
    uint8_t image[224u * 224u * 3u];
    uint8_t caption[3] = {'c', 'a', 't'};
    float mel[4u * 80u];
    uint8_t transcript[3] = {'a', 'a', 'b'};
    float voco_mel[80u], lm[257u], pc[257u], ps[257u];
    float states[8u * 4u], params[4u];
    uint8_t video[8u * 64u * 64u * 3u];
    int rc = -1;
    memset(&e, 0, sizeof(e));
    if (ama10_core_sample_encoder_init(&e, 2048u,
                                       UINT64_C(0x4153452d54455354)) != 0)
        return -1;
    rc = -10;
    memset(&sample, 0, sizeof(sample));
    sample.kind = AMA10_CORE_DATA_TEXT;
    sample.record_id = 11u;
    sample.data.text.ids = text_ids;
    sample.data.text.assistant_mask = text_mask;
    sample.data.text.input_width = 5u;
    if (ama10_core_sample_encoder_prepare(&e, &sample,
            AMA10_CORE_SAMPLE_TEXT_CAUSAL, &p) != 0 || !p ||
        p->event_count != 4u || p->segment_count != 1u ||
        p->token_targets[2] != (uint32_t)'x' ||
        p->token_target_mask[2] != 1u || p->token_targets[3] != AMA10_TOK_EOS ||
        p->token_target_mask[3] != 1u) goto cleanup;

    for (size_t i = 0u; i < sizeof(image); ++i)
        image[i] = (uint8_t)(i * 37u + 13u);
    rc = -11;
    memset(&sample, 0, sizeof(sample));
    sample.kind = AMA10_CORE_DATA_IMAGE;
    sample.record_id = 22u;
    sample.split = AMA10_JEPA_V224_SPLIT_TRAIN;
    sample.data.image.rgb = image;
    sample.data.image.rgb_bytes = sizeof(image);
    sample.data.image.caption_utf8 = caption;
    sample.data.image.caption_bytes = sizeof(caption);
    sample.data.image.height = 224u;
    sample.data.image.width = 224u;
    if (ama10_core_sample_encoder_prepare(&e, &sample,
            AMA10_CORE_SAMPLE_IMAGE_CAPTION, &p) != 0 || !p ||
        p->event_count != 4u + 784u + 3u + 3u ||
        p->segment_count != 3u || p->segments[1].kind != AMA10_CORE_EVENT_IMAGE ||
        p->segments[1].event_count != 784u ||
        p->token_target_mask[p->segments[1].event_offset + 784u + 2u] != 1u)
        goto cleanup;
    sample.split = AMA10_JEPA_V224_SPLIT_HELDOUT;
    if (ama10_core_sample_encoder_prepare(&e, &sample,
            AMA10_CORE_SAMPLE_IMAGE_CAPTION, &p) !=
            AMA10_CORE_SAMPLE_ERR_KIND || p != NULL) goto cleanup;
    sample.split = AMA10_JEPA_V224_SPLIT_TRAIN;

    rc = -12;
    if (ama10_core_sample_encoder_prepare(&e, &sample,
            AMA10_CORE_SAMPLE_IMAGE_FLOW, &p) != 0 || !p ||
        p->continuous_target_width != 192u || !p->manifest_head_compatible ||
        p->continuous_tensor_id != AMA10_CORE_T_IMAGE_FLOW ||
        p->segments[1].kind != AMA10_CORE_EVENT_IMAGE ||
        p->segments[1].event_count != 784u) goto cleanup;
    {
        uint32_t first_flow_event = p->segments[1].event_offset;
        float first_input[192];
        memcpy(first_input, p->segments[1].features, sizeof(first_input));
        if (ama10_core_sample_encoder_prepare(&e, &sample,
                AMA10_CORE_SAMPLE_IMAGE_FLOW, &p) != 0 || !p ||
            memcmp(first_input, p->segments[1].features,
                   sizeof(first_input)) != 0 ||
            p->continuous_target_mask[first_flow_event] != 1u ||
            !isfinite(p->continuous_targets[(size_t)first_flow_event *
                AMA10_CORE_SAMPLE_TARGET_WIDTH])) goto cleanup;
    }

    for (size_t i = 0u; i < sizeof(mel) / sizeof(mel[0]); ++i)
        mel[i] = (float)((int)(i % 19u) - 9) * 0.02f;
    rc = -13;
    memset(&sample, 0, sizeof(sample));
    sample.kind = AMA10_CORE_DATA_AUDIO;
    sample.record_id = 33u;
    sample.data.audio.mel = mel;
    sample.data.audio.transcript_utf8 = transcript;
    sample.data.audio.transcript_bytes = sizeof(transcript);
    sample.data.audio.valid_frames = 4u;
    sample.data.audio.speaker_id = 2u;
    sample.data.audio.max_frames = 4u;
    sample.data.audio.mel_width = 80u;
    if (ama10_core_sample_encoder_prepare(&e, &sample,
            AMA10_CORE_SAMPLE_AUDIO_ASR, &p) != 0 || !p ||
        p->ctc_target_length != 3u || p->ctc_event_count != 4u ||
        p->ctc_target_ids[0] != (uint32_t)'a' ||
        p->ctc_target_ids[1] != (uint32_t)'a' ||
        p->ctc_target_ids[2] != (uint32_t)'b' ||
        !(p->loss_flags & AMA10_CORE_SAMPLE_LOSS_CTC) ||
        p->token_target_mask[p->ctc_event_offset + p->ctc_event_count + 2u] != 1u)
        goto cleanup;
    if (ama10_core_sample_encoder_prepare(&e, &sample,
            AMA10_CORE_SAMPLE_AUDIO_MEL_FLOW, &p) != 0 || !p ||
        p->continuous_target_width != 80u || !p->manifest_head_compatible ||
        p->continuous_target_mask[p->event_count - 2u] == 0u) goto cleanup;

    for (uint32_t i = 0u; i < 80u; ++i) voco_mel[i] = (float)i * 0.01f;
    rc = -14;
    for (uint32_t i = 0u; i < 257u; ++i) {
        lm[i] = (float)i * 0.001f;
        pc[i] = 1.0f;
        ps[i] = 0.0f;
    }
    memset(&sample, 0, sizeof(sample));
    sample.kind = AMA10_CORE_DATA_TTS;
    sample.record_id = 44u;
    sample.data.tts.mel = voco_mel;
    sample.data.tts.log_magnitude = lm;
    sample.data.tts.phase_cos = pc;
    sample.data.tts.phase_sin = ps;
    sample.data.tts.valid_frames = 1u;
    sample.data.tts.fixed_frames = 1u;
    sample.data.tts.mel_width = 80u;
    sample.data.tts.fft_bins = 257u;
    if (ama10_core_sample_encoder_prepare(&e, &sample,
            AMA10_CORE_SAMPLE_VOCO_SPECTROGRAM, &p) != 0 || !p ||
        p->continuous_target_width != AMA10_CORE_AUDIO_SPECTRUM_WIDTH ||
        !p->manifest_head_compatible ||
        p->continuous_tensor_id != AMA10_CORE_T_AUDIO_SPECTRUM ||
        p->segment_count != 2u || p->segments[1].kind != AMA10_CORE_EVENT_AUDIO ||
        p->segments[1].event_count != 1u) goto cleanup;
    {
        size_t spectrum_offset = (size_t)p->segments[1].event_offset *
                                 AMA10_CORE_SAMPLE_TARGET_WIDTH;
        if (p->continuous_targets[spectrum_offset] != lm[0] ||
            p->continuous_targets[spectrum_offset + 257u] != pc[0] ||
            p->continuous_targets[spectrum_offset + 514u] != ps[0] ||
            !p->continuous_target_mask[p->segments[1].event_offset])
            goto cleanup;
    }

    for (size_t i = 0u; i < sizeof(video); ++i) video[i] = (uint8_t)(i * 11u);
    rc = -15;
    for (uint32_t i = 0u; i < 32u; ++i) states[i] = (float)i * 0.1f;
    for (uint32_t i = 0u; i < 4u; ++i) params[i] = (float)i * 0.25f;
    memset(&sample, 0, sizeof(sample));
    sample.kind = AMA10_CORE_DATA_VIDEO_PHYSICS;
    sample.record_id = 55u;
    sample.data.video_physics.parameters = params;
    sample.data.video_physics.states = states;
    sample.data.video_physics.rgb_frames = video;
    sample.data.video_physics.frames = 8u;
    sample.data.video_physics.height = 64u;
    sample.data.video_physics.width = 64u;
    sample.data.video_physics.channels = 3u;
    if (ama10_core_sample_encoder_prepare(&e, &sample,
            AMA10_CORE_SAMPLE_VIDEO_PHYSICS, &p) != 0 || !p ||
        p->continuous_target_width != AMA10_CORE_PHYSICAL_TARGETS ||
        !p->manifest_head_compatible ||
        p->continuous_tensor_id != AMA10_CORE_T_PHYSICAL_OUTPUT ||
        p->segment_count != 17u) goto cleanup;
    if (p->segments[2].kind != AMA10_CORE_EVENT_PHYSICAL ||
        p->segments[2].feature_width != AMA10_CORE_PHYSICAL_INPUTS ||
        p->segments[2].feature_value_count != AMA10_CORE_PHYSICAL_INPUTS ||
        p->segments[2].features[0] != states[0] ||
        p->segments[2].features[4] != params[0] ||
        p->continuous_targets[(size_t)p->segments[2].event_offset *
            AMA10_CORE_SAMPLE_TARGET_WIDTH] != states[4]) goto cleanup;
    {
        uint32_t targets = 0u;
        for (uint32_t i = 0u; i < p->event_count; ++i)
            targets += p->continuous_target_mask[i] != 0u;
        if (targets != 7u) goto cleanup;
    }
    rc = 0;
cleanup:
    ama10_core_sample_encoder_destroy(&e);
    return rc;
}
