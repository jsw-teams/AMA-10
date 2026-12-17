#include "ama10_core_multitask_step.h"

#include "ama10_core_candidate.h"
#include "ama10_core_ctc_objective.h"
#include "ama10_core_event_adapter.h"
#include "ama10_core_modality_heads.h"
#include "ama10_core_token_objective.h"
#include "ama10_sha256.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define STEP_W AMA10_CORE_WIDTH
#define STEP_Q AMA10_CORE_QUERY
#define STEP_D AMA10_CORE_AUDIO_SPECTRUM_WIDTH
#define STEP_TRAIN_MAX_POSITIONS 4096u
#define STEP_STATE_HEADER_BYTES 32768u
#define STEP_STATE_FOOTER_BYTES 32u
#define STEP_STATE_CHUNK_BYTES (1024u * 1024u)
#define STEP_STATE_KIND_COUNT 6u
#define STEP_STATE_SOURCE_RECORD_BYTES 160u
#define STEP_STATE_CURSOR_RECORD_BYTES 160u
#define STEP_STATE_TASK_OFFSET 256u
#define STEP_STATE_BASE_OFFSET 512u
#define STEP_STATE_ONLINE_OFFSET 4608u
#define STEP_STATE_TARGET_OFFSET 8704u
#define STEP_STATE_SOURCES_OFFSET 12800u
#define STEP_STATE_CURSORS_OFFSET 13760u
#define STEP_STATE_PATH_CAP 4096u

_Static_assert(sizeof(float) == sizeof(uint32_t), "OpenCL state requires 32-bit host float");

typedef struct {
    uint32_t active;
    ama10_core_data_info_t info;
    ama10_core_data_cursor_t cursor;
} step_source_snapshot_t;

typedef struct {
    uint64_t step;
    uint64_t parameter_count;
    uint64_t payload_bytes;
    uint64_t state_array_bytes;
    uint32_t tensor_count;
    uint32_t sequence_capacity;
    uint32_t bptt_chunk_size;
    uint32_t task_plan_bytes;
    uint64_t seed;
    uint64_t sampler_seed;
    float learning_rate;
    float weight_decay;
    float target_beta;
    float task_weight;
    uint8_t topology_sha256[32];
    uint8_t table_sha256[32];
    uint8_t online_sha256[32];
    uint8_t target_sha256[32];
    char task_plan[AMA10_CORE_STEP_PLAN_CAP];
    char output_base[STEP_STATE_PATH_CAP];
    char online_path[STEP_STATE_PATH_CAP];
    char target_path[STEP_STATE_PATH_CAP];
    step_source_snapshot_t source[STEP_STATE_KIND_COUNT];
} step_train_state_t;

static int step_has_core_suffix(const char *path);

static int step_output_base_is_protected(const char *path) {
    const char *name, *p;
    if (!path) return 1;
    name = path;
    for (p = path; *p; ++p)
        if (*p == '/' || *p == '\\') name = p + 1;
    for (p = name; *p; ++p) {
        static const char core[] = "core";
        static const char protected_name[] = "protected_baseline";
        size_t i;
        for (i = 0u; core[i] && p[i]; ++i) {
            char c = p[i];
            if (c >= 'A' && c <= 'Z') c = (char)(c - 'A' + 'a');
            if (c != core[i]) break;
        }
        if (core[i] == '\0') return 1;
        for (i = 0u; protected_name[i] && p[i]; ++i) {
            char c = p[i];
            if (c >= 'A' && c <= 'Z') c = (char)(c - 'A' + 'a');
            if (c != protected_name[i]) break;
        }
        if (protected_name[i] == '\0') return 1;
    }
    return 0;
}

static void step_put_u32le(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)v; p[1] = (uint8_t)(v >> 8);
    p[2] = (uint8_t)(v >> 16); p[3] = (uint8_t)(v >> 24);
}

static void step_put_u64le(uint8_t *p, uint64_t v) {
    step_put_u32le(p, (uint32_t)v);
    step_put_u32le(p + 4u, (uint32_t)(v >> 32));
}

static uint32_t step_get_u32le(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
        ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static uint64_t step_get_u64le(const uint8_t *p) {
    return (uint64_t)step_get_u32le(p) |
        ((uint64_t)step_get_u32le(p + 4u) << 32);
}

static void step_put_f32le(uint8_t *p, float v) {
    uint32_t bits = 0u;
    memcpy(&bits, &v, sizeof(bits));
    step_put_u32le(p, bits);
}

static float step_get_f32le(const uint8_t *p) {
    uint32_t bits = step_get_u32le(p);
    float v = 0.0f;
    memcpy(&v, &bits, sizeof(v));
    return v;
}

static int step_file_exists(const char *path) {
    FILE *fp = path ? fopen(path, "rb") : NULL;
    if (!fp) return 0;
    fclose(fp);
    return 1;
}

static int step_file_sha256(const char *path, uint8_t digest[32],
                            uint64_t *out_bytes) {
    uint8_t *buffer = NULL;
    ama10_sha256_ctx_t sha;
    FILE *fp;
    uint64_t total = 0u;
    if (!path || !digest) return -1;
    fp = fopen(path, "rb");
    if (!fp) return -2;
    buffer = (uint8_t *)malloc(STEP_STATE_CHUNK_BYTES);
    if (!buffer) { fclose(fp); return -6; }
    ama10_sha256_init(&sha);
    for (;;) {
        size_t got = fread(buffer, 1u, STEP_STATE_CHUNK_BYTES, fp);
        if (got) {
            if (total > UINT64_MAX - (uint64_t)got) {
                free(buffer);
                fclose(fp);
                return -3;
            }
            total += (uint64_t)got;
            ama10_sha256_update(&sha, buffer, got);
        }
        if (got < STEP_STATE_CHUNK_BYTES) {
            if (ferror(fp)) { free(buffer); fclose(fp); return -4; }
            break;
        }
    }
    free(buffer);
    if (fclose(fp) != 0) return -5;
    ama10_sha256_final(&sha, digest);
    if (out_bytes) *out_bytes = total;
    return 0;
}

static void step_encode_image_cursor(uint8_t *p,
                                     const ama10_jepa_v224_cursor_t *c) {
    step_put_u32le(p, c->schema_version);
    step_put_u64le(p + 4u, c->seed);
    step_put_u64le(p + 12u, c->epoch);
    step_put_u64le(p + 20u, c->position);
    memcpy(p + 28u, c->pack_sha256, 32u);
    step_put_u32le(p + 60u, c->caption_filter_version);
    step_put_u32le(p + 64u, c->excluded_train_count);
    step_put_u32le(p + 68u, c->eligible_train_count);
    memcpy(p + 72u, c->excluded_train_ids_sha256, 32u);
}

static void step_decode_image_cursor(const uint8_t *p,
                                     ama10_jepa_v224_cursor_t *c) {
    memset(c, 0, sizeof(*c));
    c->schema_version = step_get_u32le(p);
    c->seed = step_get_u64le(p + 4u);
    c->epoch = step_get_u64le(p + 12u);
    c->position = step_get_u64le(p + 20u);
    memcpy(c->pack_sha256, p + 28u, 32u);
    c->caption_filter_version = step_get_u32le(p + 60u);
    c->excluded_train_count = step_get_u32le(p + 64u);
    c->eligible_train_count = step_get_u32le(p + 68u);
    memcpy(c->excluded_train_ids_sha256, p + 72u, 32u);
}

static void step_encode_source_record(uint8_t *p,
                                      const step_source_snapshot_t *s,
                                      ama10_core_data_kind_t kind) {
    memset(p, 0, STEP_STATE_SOURCE_RECORD_BYTES);
    step_put_u32le(p, s->active);
    step_put_u32le(p + 4u, (uint32_t)kind);
    if (!s->active) return;
    step_put_u32le(p + 8u, s->info.schema_version);
    step_put_u32le(p + 12u, s->info.source_count);
    step_put_u64le(p + 16u, s->info.train_count);
    step_put_u64le(p + 24u, s->info.heldout_count);
    step_put_u64le(p + 32u, s->info.eligible_train_count);
    step_put_u64le(p + 40u, s->info.file_bytes);
    step_put_u64le(p + 48u, s->info.source_file_bytes[0]);
    step_put_u64le(p + 56u, s->info.source_file_bytes[1]);
    memcpy(p + 64u, s->info.source_sha256, 32u);
    memcpy(p + 96u, s->info.source_sha256_parts[0], 32u);
    memcpy(p + 128u, s->info.source_sha256_parts[1], 32u);
}

static void step_decode_source_record(const uint8_t *p,
                                      step_source_snapshot_t *s,
                                      ama10_core_data_kind_t expected_kind) {
    memset(s, 0, sizeof(*s));
    s->active = step_get_u32le(p);
    if (step_get_u32le(p + 4u) != (uint32_t)expected_kind) {
        s->active = 2u;
        return;
    }
    if (!s->active) return;
    s->info.kind = expected_kind;
    s->info.schema_version = step_get_u32le(p + 8u);
    s->info.source_count = step_get_u32le(p + 12u);
    s->info.train_count = step_get_u64le(p + 16u);
    s->info.heldout_count = step_get_u64le(p + 24u);
    s->info.eligible_train_count = step_get_u64le(p + 32u);
    s->info.file_bytes = step_get_u64le(p + 40u);
    s->info.source_file_bytes[0] = step_get_u64le(p + 48u);
    s->info.source_file_bytes[1] = step_get_u64le(p + 56u);
    memcpy(s->info.source_sha256, p + 64u, 32u);
    memcpy(s->info.source_sha256_parts[0], p + 96u, 32u);
    memcpy(s->info.source_sha256_parts[1], p + 128u, 32u);
}

static void step_encode_data_cursor(uint8_t *p,
                                    const ama10_core_data_cursor_t *c) {
    memset(p, 0, STEP_STATE_CURSOR_RECORD_BYTES);
    step_put_u32le(p, c->cursor_schema_version);
    step_put_u32le(p + 4u, (uint32_t)c->kind);
    step_put_u32le(p + 8u, c->source_schema_version);
    step_put_u64le(p + 12u, c->epoch);
    step_put_u64le(p + 20u, c->position);
    step_put_u64le(p + 28u, c->train_count);
    step_put_u64le(p + 36u, c->sampler_seed);
    step_encode_image_cursor(p + 44u, &c->image_cursor);
}

static void step_decode_data_cursor(const uint8_t *p,
                                    ama10_core_data_cursor_t *c) {
    memset(c, 0, sizeof(*c));
    c->cursor_schema_version = step_get_u32le(p);
    c->kind = (ama10_core_data_kind_t)step_get_u32le(p + 4u);
    c->source_schema_version = step_get_u32le(p + 8u);
    c->epoch = step_get_u64le(p + 12u);
    c->position = step_get_u64le(p + 20u);
    c->train_count = step_get_u64le(p + 28u);
    c->sampler_seed = step_get_u64le(p + 36u);
    step_decode_image_cursor(p + 44u, &c->image_cursor);
}

static int step_state_capture_sources(step_train_state_t *state,
    ama10_core_multitask_data_t *data, uint32_t active_kind_mask) {
    static const ama10_core_data_kind_t kinds[STEP_STATE_KIND_COUNT] = {
        AMA10_CORE_DATA_TEXT, AMA10_CORE_DATA_IMAGE,
        AMA10_CORE_DATA_AUDIO, AMA10_CORE_DATA_TTS,
        AMA10_CORE_DATA_VIDEO_PHYSICS, AMA10_CORE_DATA_RAW_TEXT
    };
    if (!state || !data || !active_kind_mask) return -1;
    for (uint32_t k = 0u; k < STEP_STATE_KIND_COUNT; ++k) {
        if ((active_kind_mask & (UINT32_C(1) << k)) == 0u) continue;
        state->source[k].active = 1u;
        if (ama10_core_multitask_data_get_info(data, kinds[k],
                &state->source[k].info) != AMA10_CORE_DATA_OK ||
            ama10_core_multitask_data_get_cursor(data, kinds[k],
                &state->source[k].cursor) != AMA10_CORE_DATA_OK) return -2;
    }
    return 0;
}

static int step_state_validate_sources(const step_train_state_t *state,
    ama10_core_multitask_data_t *data) {
    static const ama10_core_data_kind_t kinds[STEP_STATE_KIND_COUNT] = {
        AMA10_CORE_DATA_TEXT, AMA10_CORE_DATA_IMAGE,
        AMA10_CORE_DATA_AUDIO, AMA10_CORE_DATA_TTS,
        AMA10_CORE_DATA_VIDEO_PHYSICS, AMA10_CORE_DATA_RAW_TEXT
    };
    if (!state || !data) return -1;
    for (uint32_t k = 0u; k < STEP_STATE_KIND_COUNT; ++k) {
        ama10_core_data_info_t current;
        ama10_core_data_cursor_t cursor;
        const step_source_snapshot_t *saved = &state->source[k];
        int rc = ama10_core_multitask_data_get_info(data, kinds[k], &current);
        if (!saved->active) {
            if (rc == AMA10_CORE_DATA_OK) return -2;
            continue;
        }
        if (rc != AMA10_CORE_DATA_OK || current.kind != saved->info.kind ||
            current.schema_version != saved->info.schema_version ||
            current.source_count != saved->info.source_count ||
            current.train_count != saved->info.train_count ||
            current.heldout_count != saved->info.heldout_count ||
            current.eligible_train_count != saved->info.eligible_train_count ||
            current.file_bytes != saved->info.file_bytes ||
            memcmp(current.source_file_bytes, saved->info.source_file_bytes,
                sizeof(current.source_file_bytes)) != 0 ||
            memcmp(current.source_sha256, saved->info.source_sha256, 32u) != 0 ||
            memcmp(current.source_sha256_parts, saved->info.source_sha256_parts,
                sizeof(current.source_sha256_parts)) != 0 ||
            ama10_core_multitask_data_get_cursor(data, kinds[k], &cursor) !=
                AMA10_CORE_DATA_OK ||
            cursor.train_count != saved->cursor.train_count ||
            cursor.source_schema_version != saved->cursor.source_schema_version ||
            cursor.sampler_seed != saved->cursor.sampler_seed) return -3;
    }
    for (uint32_t k = 0u; k < STEP_STATE_KIND_COUNT; ++k)
        if (state->source[k].active &&
            ama10_core_multitask_data_set_cursor(data,
                &state->source[k].cursor) != AMA10_CORE_DATA_OK) return -4;
    return 0;
}

static int step_state_encode_header(const step_train_state_t *state,
                                    uint8_t header[STEP_STATE_HEADER_BYTES]) {
    uint64_t payload, total;
    static const ama10_core_data_kind_t kinds[STEP_STATE_KIND_COUNT] = {
        AMA10_CORE_DATA_TEXT, AMA10_CORE_DATA_IMAGE,
        AMA10_CORE_DATA_AUDIO, AMA10_CORE_DATA_TTS,
        AMA10_CORE_DATA_VIDEO_PHYSICS, AMA10_CORE_DATA_RAW_TEXT
    };
    size_t plan_len, base_len, online_len, target_len;
    if (!state || !header || !state->state_array_bytes ||
        state->state_array_bytes > UINT64_MAX / 4u) return -1;
    plan_len = strlen(state->task_plan);
    base_len = strlen(state->output_base);
    online_len = strlen(state->online_path);
    target_len = strlen(state->target_path);
    if (!plan_len || plan_len >= AMA10_CORE_STEP_PLAN_CAP ||
        !base_len || base_len >= STEP_STATE_PATH_CAP ||
        !online_len || online_len >= STEP_STATE_PATH_CAP ||
        !target_len || target_len >= STEP_STATE_PATH_CAP) return -2;
    payload = state->state_array_bytes * 4u;
    if (payload > UINT64_MAX - STEP_STATE_HEADER_BYTES - STEP_STATE_FOOTER_BYTES)
        return -3;
    total = STEP_STATE_HEADER_BYTES + payload + STEP_STATE_FOOTER_BYTES;
    memset(header, 0, STEP_STATE_HEADER_BYTES);
    memcpy(header, "AMTS", 4u);
    step_put_u32le(header + 4u, 1u);
    step_put_u32le(header + 8u, STEP_STATE_HEADER_BYTES);
    step_put_u64le(header + 16u, total);
    step_put_u64le(header + 24u, state->step);
    step_put_u64le(header + 32u, state->parameter_count);
    step_put_u64le(header + 40u, state->payload_bytes);
    step_put_u64le(header + 48u, state->state_array_bytes);
    step_put_u32le(header + 56u, state->tensor_count);
    step_put_u32le(header + 60u, state->sequence_capacity);
    step_put_u32le(header + 64u, state->bptt_chunk_size);
    step_put_u32le(header + 68u, (uint32_t)plan_len);
    step_put_f32le(header + 72u, state->learning_rate);
    step_put_f32le(header + 76u, state->weight_decay);
    step_put_f32le(header + 80u, state->target_beta);
    step_put_f32le(header + 84u, state->task_weight);
    step_put_u64le(header + 88u, state->seed);
    step_put_u64le(header + 96u, state->sampler_seed);
    step_put_f32le(header + 104u, 0.9f);
    step_put_f32le(header + 108u, 0.999f);
    step_put_f32le(header + 112u, 1.0e-8f);
    memcpy(header + 120u, state->topology_sha256, 32u);
    memcpy(header + 152u, state->table_sha256, 32u);
    memcpy(header + 184u, state->online_sha256, 32u);
    memcpy(header + 216u, state->target_sha256, 32u);
    memcpy(header + STEP_STATE_TASK_OFFSET, state->task_plan, plan_len);
    memcpy(header + STEP_STATE_BASE_OFFSET, state->output_base, base_len);
    memcpy(header + STEP_STATE_ONLINE_OFFSET, state->online_path, online_len);
    memcpy(header + STEP_STATE_TARGET_OFFSET, state->target_path, target_len);
    for (uint32_t k = 0u; k < STEP_STATE_KIND_COUNT; ++k) {
        step_encode_source_record(header + STEP_STATE_SOURCES_OFFSET +
            (size_t)k * STEP_STATE_SOURCE_RECORD_BYTES,
            &state->source[k], kinds[k]);
        if (state->source[k].active)
            step_encode_data_cursor(header + STEP_STATE_CURSORS_OFFSET +
                (size_t)k * STEP_STATE_CURSOR_RECORD_BYTES,
                &state->source[k].cursor);
    }
    return 0;
}

static int step_state_decode_header(const uint8_t header[STEP_STATE_HEADER_BYTES],
                                    step_train_state_t *state) {
    static const ama10_core_data_kind_t kinds[STEP_STATE_KIND_COUNT] = {
        AMA10_CORE_DATA_TEXT, AMA10_CORE_DATA_IMAGE,
        AMA10_CORE_DATA_AUDIO, AMA10_CORE_DATA_TTS,
        AMA10_CORE_DATA_VIDEO_PHYSICS, AMA10_CORE_DATA_RAW_TEXT
    };
    uint32_t plan_len;
    if (!header || !state || memcmp(header, "AMTS", 4u) != 0 ||
        step_get_u32le(header + 4u) != 1u ||
        step_get_u32le(header + 8u) != STEP_STATE_HEADER_BYTES ||
        step_get_f32le(header + 104u) != 0.9f ||
        step_get_f32le(header + 108u) != 0.999f ||
        step_get_f32le(header + 112u) != 1.0e-8f) return -1;
    memset(state, 0, sizeof(*state));
    state->step = step_get_u64le(header + 24u);
    state->parameter_count = step_get_u64le(header + 32u);
    state->payload_bytes = step_get_u64le(header + 40u);
    state->state_array_bytes = step_get_u64le(header + 48u);
    state->tensor_count = step_get_u32le(header + 56u);
    state->sequence_capacity = step_get_u32le(header + 60u);
    state->bptt_chunk_size = step_get_u32le(header + 64u);
    plan_len = step_get_u32le(header + 68u);
    state->task_plan_bytes = plan_len;
    state->learning_rate = step_get_f32le(header + 72u);
    state->weight_decay = step_get_f32le(header + 76u);
    state->target_beta = step_get_f32le(header + 80u);
    state->task_weight = step_get_f32le(header + 84u);
    state->seed = step_get_u64le(header + 88u);
    state->sampler_seed = step_get_u64le(header + 96u);
    memcpy(state->topology_sha256, header + 120u, 32u);
    memcpy(state->table_sha256, header + 152u, 32u);
    memcpy(state->online_sha256, header + 184u, 32u);
    memcpy(state->target_sha256, header + 216u, 32u);
    if (!plan_len || plan_len >= sizeof(state->task_plan) ||
        state->state_array_bytes == 0u || state->state_array_bytes > UINT64_MAX / 4u ||
        !state->parameter_count || !state->payload_bytes || !state->tensor_count ||
        !state->sequence_capacity || !state->bptt_chunk_size) return -2;
    memcpy(state->task_plan, header + STEP_STATE_TASK_OFFSET, plan_len);
    state->task_plan[plan_len] = '\0';
    if (memchr(state->task_plan, '\0', plan_len) != NULL) return -3;
    if (!memchr(header + STEP_STATE_BASE_OFFSET, '\0', STEP_STATE_PATH_CAP) ||
        !memchr(header + STEP_STATE_ONLINE_OFFSET, '\0', STEP_STATE_PATH_CAP) ||
        !memchr(header + STEP_STATE_TARGET_OFFSET, '\0', STEP_STATE_PATH_CAP))
        return -4;
    memcpy(state->output_base, header + STEP_STATE_BASE_OFFSET, STEP_STATE_PATH_CAP);
    memcpy(state->online_path, header + STEP_STATE_ONLINE_OFFSET, STEP_STATE_PATH_CAP);
    memcpy(state->target_path, header + STEP_STATE_TARGET_OFFSET, STEP_STATE_PATH_CAP);
    for (uint32_t k = 0u; k < STEP_STATE_KIND_COUNT; ++k) {
        step_decode_source_record(header + STEP_STATE_SOURCES_OFFSET +
            (size_t)k * STEP_STATE_SOURCE_RECORD_BYTES, &state->source[k], kinds[k]);
        if (state->source[k].active > 1u) return -5;
        if (state->source[k].active) {
            step_decode_data_cursor(header + STEP_STATE_CURSORS_OFFSET +
                (size_t)k * STEP_STATE_CURSOR_RECORD_BYTES,
                &state->source[k].cursor);
            if (state->source[k].cursor.kind != kinds[k]) return -6;
        }
    }
    {
        uint64_t expected_payload, expected_total;
        if (state->state_array_bytes > UINT64_MAX / 4u) return -7;
        expected_payload = state->state_array_bytes * 4u;
        if (expected_payload > UINT64_MAX - STEP_STATE_HEADER_BYTES -
                STEP_STATE_FOOTER_BYTES) return -7;
        expected_total = STEP_STATE_HEADER_BYTES + expected_payload +
                         STEP_STATE_FOOTER_BYTES;
        if (step_get_u64le(header + 16u) != expected_total) return -8;
    }
    return 0;
}

static int step_state_verify_file(const char *path,
                                  step_train_state_t *out_state) {
    uint8_t header[STEP_STATE_HEADER_BYTES];
    uint8_t *chunk = NULL;
    uint8_t footer[STEP_STATE_FOOTER_BYTES], digest[32];
    ama10_sha256_ctx_t sha;
    step_train_state_t decoded;
    FILE *fp;
    uint64_t remain;
    int rc = -1;
    if (!path || !out_state) return -1;
    fp = fopen(path, "rb");
    if (!fp) return -2;
    chunk = (uint8_t *)malloc(STEP_STATE_CHUNK_BYTES);
    if (!chunk) { fclose(fp); return -3; }
    if (fread(header, 1u, sizeof(header), fp) != sizeof(header) ||
        step_state_decode_header(header, &decoded) != 0) goto cleanup;
    remain = decoded.state_array_bytes * 4u;
    ama10_sha256_init(&sha);
    ama10_sha256_update(&sha, header, sizeof(header));
    while (remain) {
        size_t n = remain < STEP_STATE_CHUNK_BYTES ?
            (size_t)remain : STEP_STATE_CHUNK_BYTES;
        if (fread(chunk, 1u, n, fp) != n) goto cleanup;
        ama10_sha256_update(&sha, chunk, n);
        remain -= n;
    }
    if (fread(footer, 1u, sizeof(footer), fp) != sizeof(footer) ||
        fgetc(fp) != EOF || ferror(fp)) goto cleanup;
    ama10_sha256_final(&sha, digest);
    if (memcmp(digest, footer, sizeof(digest)) != 0) goto cleanup;
    *out_state = decoded;
    rc = 0;
cleanup:
    free(chunk);
    if (fclose(fp) != 0 && rc == 0) rc = -3;
    return rc;
}

static int step_state_restore_arrays(const char *path,
    ama10_core_joint_optimizer_t *optimizer) {
    FILE *fp = NULL;
    uint8_t header[STEP_STATE_HEADER_BYTES];
    step_train_state_t state;
    uint8_t *byte_stage = NULL;
    float *float_stage = NULL;
    ama10_cl_mem_t buffers[4];
    int rc = -1;
    if (!path || !optimizer || !optimizer->initialized ||
        optimizer->target_update_pending) return -1;
    fp = fopen(path, "rb");
    if (!fp || fread(header, 1u, sizeof(header), fp) != sizeof(header) ||
        step_state_decode_header(header, &state) != 0 ||
        state.state_array_bytes != optimizer->state_array_bytes) goto cleanup;
    byte_stage = (uint8_t *)malloc(STEP_STATE_CHUNK_BYTES);
    float_stage = (float *)malloc(STEP_STATE_CHUNK_BYTES);
    if (!byte_stage || !float_stage) goto cleanup;
    buffers[0] = optimizer->master;
    buffers[1] = optimizer->moment1;
    buffers[2] = optimizer->moment2;
    buffers[3] = optimizer->target_master;
    for (uint32_t a = 0u; a < 4u; ++a) {
        size_t offset = 0u;
        while (offset < optimizer->state_array_bytes) {
            size_t bytes = optimizer->state_array_bytes - offset;
            size_t elements;
            if (bytes > STEP_STATE_CHUNK_BYTES) bytes = STEP_STATE_CHUNK_BYTES;
            bytes -= bytes % sizeof(float);
            if (!bytes) goto cleanup;
            if (fread(byte_stage, 1u, bytes, fp) != bytes) goto cleanup;
            elements = bytes / sizeof(float);
            for (size_t i = 0u; i < elements; ++i) {
                uint32_t bits = step_get_u32le(byte_stage + i * 4u);
                memcpy(&float_stage[i], &bits, sizeof(bits));
            }
            if (ama10_ocl_h2d(optimizer->ctx, buffers[a], offset,
                    float_stage, bytes) != 0) goto cleanup;
            offset += bytes;
        }
    }
    if (ama10_ocl_finish(optimizer->ctx) != 0) goto cleanup;
    rc = 0;
cleanup:
    free(byte_stage);
    free(float_stage);
    if (fp && fclose(fp) != 0 && rc == 0) rc = -2;
    return rc;
}

static int step_state_write_atomic(const char *path,
    const step_train_state_t *state, ama10_core_joint_optimizer_t *optimizer) {
    uint8_t header[STEP_STATE_HEADER_BYTES];
    uint8_t footer[32], *encoded = NULL;
    float *stage = NULL;
    ama10_cl_mem_t buffers[4];
    ama10_sha256_ctx_t sha;
    char temporary[STEP_STATE_PATH_CAP + 8u];
    size_t path_len;
    FILE *fp = NULL;
    int temp_owned = 0, rc = -1;
    if (!path || !state || !optimizer || !optimizer->initialized ||
        optimizer->target_update_pending || !optimizer->step ||
        (path_len = strlen(path)) == 0u || path_len + sizeof(".tmp") > sizeof(temporary) ||
        step_state_encode_header(state, header) != 0 || step_file_exists(path))
        return -1;
    if (snprintf(temporary, sizeof(temporary), "%s.tmp", path) < 0 ||
        step_file_exists(temporary)) return -2;
    fp = fopen(temporary, "wbx");
    if (!fp) return -3;
    temp_owned = 1;
    stage = (float *)malloc(STEP_STATE_CHUNK_BYTES);
    encoded = (uint8_t *)malloc(STEP_STATE_CHUNK_BYTES);
    if (!stage || !encoded) goto cleanup;
    buffers[0] = optimizer->master;
    buffers[1] = optimizer->moment1;
    buffers[2] = optimizer->moment2;
    buffers[3] = optimizer->target_master;
    ama10_sha256_init(&sha);
    if (fwrite(header, 1u, sizeof(header), fp) != sizeof(header)) goto cleanup;
    ama10_sha256_update(&sha, header, sizeof(header));
    for (uint32_t a = 0u; a < 4u; ++a) {
        size_t offset = 0u;
        while (offset < optimizer->state_array_bytes) {
            size_t bytes = optimizer->state_array_bytes - offset;
            size_t elements;
            if (bytes > STEP_STATE_CHUNK_BYTES) bytes = STEP_STATE_CHUNK_BYTES;
            bytes -= bytes % sizeof(float);
            if (!bytes) goto cleanup;
            elements = bytes / sizeof(float);
            if (ama10_ocl_d2h(optimizer->ctx, stage, buffers[a], offset,
                    bytes) != 0) goto cleanup;
            for (size_t i = 0u; i < elements; ++i) {
                uint32_t bits = 0u;
                memcpy(&bits, &stage[i], sizeof(bits));
                step_put_u32le(encoded + i * 4u, bits);
            }
            if (fwrite(encoded, 1u, bytes, fp) != bytes) goto cleanup;
            ama10_sha256_update(&sha, encoded, bytes);
            offset += bytes;
        }
    }
    if (ama10_ocl_finish(optimizer->ctx) != 0) goto cleanup;
    ama10_sha256_final(&sha, footer);
    if (fwrite(footer, 1u, sizeof(footer), fp) != sizeof(footer) ||
        fflush(fp) != 0) goto cleanup;
    if (fclose(fp) != 0) { fp = NULL; goto cleanup; }
    fp = NULL;
    if (step_file_exists(path) || rename(temporary, path) != 0) goto cleanup;
    temp_owned = 0;
    rc = 0;
cleanup:
    if (fp) (void)fclose(fp);
    if (temp_owned) (void)remove(temporary);
    free(stage);
    free(encoded);
    return rc;
}

static double step_now_seconds(void) {
    struct timespec ts;
    if (timespec_get(&ts, TIME_UTC) != TIME_UTC) return 0.0;
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1.0e-9;
}

static int step_derive_generation_paths(const char *base, uint64_t step,
    int initial, char online[STEP_STATE_PATH_CAP],
    char target[STEP_STATE_PATH_CAP], char state[STEP_STATE_PATH_CAP]) {
    char root[STEP_STATE_PATH_CAP];
    size_t length;
    int n;
    if (!base || !online || !target || !state ||
        (length = strlen(base)) == 0u || length >= sizeof(root) ||
        length < 5u || strcmp(base + length - 5u, ".ama") != 0) return -1;
    memcpy(root, base, length - 5u);
    root[length - 5u] = '\0';
    if (initial) n = snprintf(online, STEP_STATE_PATH_CAP, "%s", base);
    else n = snprintf(online, STEP_STATE_PATH_CAP,
        "%s.step%08llu.ama", root, (unsigned long long)step);
    if (n < 0 || (size_t)n >= STEP_STATE_PATH_CAP) return -2;
    if (initial) n = snprintf(target, STEP_STATE_PATH_CAP,
        "%s.target.ama", root);
    else n = snprintf(target, STEP_STATE_PATH_CAP,
        "%s.target.ama", online);
    if (n < 0 || (size_t)n >= STEP_STATE_PATH_CAP) return -3;
    n = snprintf(state, STEP_STATE_PATH_CAP, "%s.state", online);
    if (n < 0 || (size_t)n >= STEP_STATE_PATH_CAP) return -4;
    return 0;
}

static int step_prune_generation(const char *expected_base,
                                 uint64_t newer_step) {
    step_train_state_t old;
    uint8_t digest[32];
    char old_online[STEP_STATE_PATH_CAP], old_target[STEP_STATE_PATH_CAP];
    char expected_state[STEP_STATE_PATH_CAP];
    uint64_t online_bytes = 0u, target_bytes = 0u, state_bytes = 0u;
    uint64_t old_step;
    if (newer_step < 3u) return 0;
    old_step = newer_step - 2u;
    if (!expected_base || step_derive_generation_paths(expected_base, old_step,
            old_step == 1u, old_online, old_target, expected_state) != 0)
        return -1;
    if (!step_file_exists(expected_state)) return 0;
    if (step_state_verify_file(expected_state, &old) != 0 ||
        strcmp(old.output_base, expected_base) != 0 || old.step > newer_step ||
        old.step != old_step ||
        strcmp(old.online_path, old_online) != 0 ||
        strcmp(old.target_path, old_target) != 0 ||
        !step_has_core_suffix(old_online) || !step_has_core_suffix(old_target) ||
        step_file_sha256(old_online, digest, &online_bytes) != 0 ||
        memcmp(digest, old.online_sha256, sizeof(digest)) != 0 ||
        step_file_sha256(old_target, digest, &target_bytes) != 0 ||
        memcmp(digest, old.target_sha256, sizeof(digest)) != 0 ||
        step_file_sha256(expected_state, digest, &state_bytes) != 0) {
        fprintf(stderr, "[CORE-RETENTION] kept older generation; derived step %llu did not verify: %s\n",
            (unsigned long long)old_step, expected_state);
        return -1;
    }
    if (remove(old_online) != 0 || remove(old_target) != 0 ||
        remove(expected_state) != 0) {
        fprintf(stderr, "[CORE-RETENTION] partial cleanup for verified old CORE generation: %s\n",
            expected_state);
        return -2;
    }
    printf("[CORE-RETENTION] removed_verified_step=%llu bytes=%llu online=%s target=%s state=%s\n",
        (unsigned long long)old_step,
        (unsigned long long)(online_bytes + target_bytes + state_bytes),
        old_online, old_target, expected_state);
    return 0;
}

static int step_state_matches_config(const step_train_state_t *state,
    const ama10_core_multitask_step_config_t *config,
    const ama10_core_multitask_data_config_t *data_config) {
    return state && config && data_config &&
        strcmp(state->task_plan, config->task_plan) == 0 &&
        strcmp(state->output_base, config->candidate_path) == 0 &&
        state->sequence_capacity == config->sequence_capacity &&
        state->bptt_chunk_size == config->bptt_chunk_size &&
        state->seed == config->seed &&
        state->sampler_seed == data_config->sampler_seed &&
        state->learning_rate == config->learning_rate &&
        state->weight_decay == config->weight_decay &&
        state->target_beta == config->target_beta &&
        state->task_weight == config->task_weight;
}

static int step_make_generation_paths(const char *base, uint64_t step,
    int initial, char online[STEP_STATE_PATH_CAP],
    char target[STEP_STATE_PATH_CAP], char state[STEP_STATE_PATH_CAP]) {
    if (!base || !online || !target || !state || (!initial && step < 2u) ||
        step_derive_generation_paths(base, step, initial, online, target,
            state) != 0) return -1;
    return step_file_exists(online) || step_file_exists(target) ||
        step_file_exists(state) ? -2 : 0;
}

static int step_state_restore_arrays(const char *path,
    ama10_core_joint_optimizer_t *optimizer);

typedef enum {
    STEP_TYPED_TEXT = 0,
    STEP_RAW_TEXT,
    STEP_IMAGE_CAPTION,
    STEP_IMAGE_FLOW,
    STEP_ASR,
    STEP_MEL_FLOW,
    STEP_VOCO,
    STEP_VIDEO_PHYSICS
} step_task_t;

typedef struct {
    ama10_ocl_ctx_t *ctx;
    ama10_ocl_kernels_t *gemm;
    ama10_core_device_weights_t *weights;
    ama10_core_joint_optimizer_t *optimizer;
    ama10_core_multitask_trainer_t *trainer;
    ama10_core_sample_encoder_t encoder;
    ama10_core_event_adapter_t adapter;
    ama10_core_token_objective_t token;
    ama10_core_ctc_opencl_t ctc;
    ama10_core_modality_heads_t modality;
    ama10_cl_program_t program;
    ama10_cl_kernel_t add_scaled;
    ama10_cl_kernel_t scale_vector;
    ama10_cl_kernel_t combine_token;
    ama10_cl_mem_t event_inputs;
    ama10_cl_mem_t target_event_inputs;
    ama10_cl_mem_t event_queries;
    ama10_cl_mem_t segment_events;
    ama10_cl_mem_t segment_queries;
    ama10_cl_mem_t segment_features;
    ama10_cl_mem_t segment_d_events;
    ama10_cl_mem_t segment_d_queries;
    ama10_cl_mem_t segment_d_features;
    ama10_cl_mem_t token_features;
    ama10_cl_mem_t hidden_gradient;
    ama10_cl_mem_t auxiliary_hidden_gradient;
    ama10_cl_mem_t token_head_gradient;
    ama10_cl_mem_t token_input_gradient;
    ama10_cl_mem_t token_combined_gradient;
    ama10_cl_mem_t continuous_targets;
    ama10_cl_mem_t continuous_mask;
    ama10_cl_mem_t head_prediction;
    ama10_cl_mem_t head_gradient;
    ama10_cl_mem_t ctc_hidden;
    ama10_cl_mem_t ctc_logits;
    ama10_cl_mem_t ctc_d_logits;
    ama10_cl_mem_t ctc_d_hidden;
    uint32_t *host_input_ids;
    uint32_t *host_targets;
    uint32_t *host_token_mask;
    uint32_t *host_continuous_mask;
    float *host_continuous_targets;
    size_t capacity;
    size_t matrix_bytes;
    size_t query_bytes;
    size_t feature_bytes;
    size_t continuous_bytes;
    size_t head_gradient_bytes;
    size_t token_gradient_bytes;
    size_t ctc_matrix_bytes;
    size_t ctc_hidden_bytes;
    int components_ready;
} step_workspace_t;

typedef struct {
    step_task_t task;
    ama10_core_data_kind_t data_kind;
    ama10_core_sample_task_t sample_task;
    const char *name;
} step_plan_item_t;

static const char step_source[] =
"__kernel void step_add_scaled(__global float *dst,"
" __global const float *src, ulong offset, ulong count, float scale) {"
" ulong i=get_global_id(0); if(i<count) dst[offset+i]+=src[i]*scale;}\n"
"__kernel void step_scale(__global float *v, ulong count, float scale) {"
" ulong i=get_global_id(0); if(i<count) v[i]*=scale;}\n"
"__kernel void step_combine_token(__global const float *head,"
" __global const float *input, __global float *out, ulong count, float scale) {"
" ulong i=get_global_id(0); if(i<count) out[i]=head[i]*scale+input[i];}\n";

static int step_mul(size_t a, size_t b, size_t *out) {
    if (!out || (b != 0u && a > SIZE_MAX / b)) return -1;
    *out = a * b;
    return 0;
}

static int step_alloc(step_workspace_t *w, ama10_cl_mem_t *out, size_t bytes) {
    if (!w || !w->ctx || !out || !bytes ||
        (uint64_t)bytes > w->ctx->info.max_mem_alloc_bytes) return -1;
    *out = ama10_ocl_alloc(w->ctx, bytes);
    return *out ? 0 : -2;
}

static int step_round(ama10_ocl_ctx_t *ctx, size_t count,
                      size_t *local, size_t *global) {
    size_t l;
    if (!ctx || !count || !local || !global || !ctx->info.max_wg_size)
        return -1;
    l = ctx->info.max_wg_size < 128u ? ctx->info.max_wg_size : 128u;
    while (l && (l & (l - 1u)) != 0u) l &= l - 1u;
    if (!l || count > SIZE_MAX - (l - 1u)) return -1;
    *local = l;
    *global = ((count + l - 1u) / l) * l;
    return 0;
}

static int step_launch_accumulate(step_workspace_t *w,
                                  ama10_cl_mem_t destination,
                                  ama10_cl_mem_t source,
                                  size_t destination_element_offset,
                                  size_t count, float scale) {
    uint64_t offset = (uint64_t)destination_element_offset;
    uint64_t count_arg = (uint64_t)count;
    size_t local, global;
    if (!w || !destination || !source || !count || !isfinite(scale) ||
        step_round(w->ctx, count, &local, &global) != 0 ||
        ama10_ocl_set_arg(w->add_scaled, 0u, sizeof(destination),
                          &destination) != 0 ||
        ama10_ocl_set_arg(w->add_scaled, 1u, sizeof(source), &source) != 0 ||
        ama10_ocl_set_arg(w->add_scaled, 2u, sizeof(offset), &offset) != 0 ||
        ama10_ocl_set_arg(w->add_scaled, 3u, sizeof(count_arg), &count_arg) != 0 ||
        ama10_ocl_set_arg(w->add_scaled, 4u, sizeof(scale), &scale) != 0 ||
        ama10_ocl_launch_1d(w->ctx, w->add_scaled, global, local) != 0)
        return -1;
    return 0;
}

static int step_scale(step_workspace_t *w, ama10_cl_mem_t buffer,
                      size_t count, float scale) {
    uint64_t count_arg = (uint64_t)count;
    size_t local, global;
    if (!w || !buffer || !count || !isfinite(scale) ||
        step_round(w->ctx, count, &local, &global) != 0 ||
        ama10_ocl_set_arg(w->scale_vector, 0u, sizeof(buffer), &buffer) != 0 ||
        ama10_ocl_set_arg(w->scale_vector, 1u, sizeof(count_arg),
                          &count_arg) != 0 ||
        ama10_ocl_set_arg(w->scale_vector, 2u, sizeof(scale), &scale) != 0 ||
        ama10_ocl_launch_1d(w->ctx, w->scale_vector, global, local) != 0)
        return -1;
    return 0;
}

static int step_find_bf16_tensor(const ama10_core_device_weights_t *weights,
                                 uint32_t tensor_id, uint32_t dim0,
                                 uint32_t dim1, size_t *out_element_offset) {
    const ama10_core_tensor_desc_t *found = NULL;
    uint64_t relative;
    if (!weights || !out_element_offset ||
        ama10_core_manifest_validate(&weights->manifest) != 0) return -1;
    for (uint32_t i = 0u; i < weights->manifest.tensor_count; ++i) {
        const ama10_core_tensor_desc_t *d = &weights->manifest.tensors[i];
        if (d->tensor_id == tensor_id && d->layer == UINT16_MAX) {
            if (found) return -2;
            found = d;
        }
    }
    if (!found || found->rank != 2u || found->dtype != AMA10_CORE_DTYPE_BF16 ||
        found->dims[0] != dim0 || found->dims[1] != dim1 ||
        found->offset < weights->manifest.metadata_bytes ||
        (found->offset & 1u) != 0u) return -3;
    relative = found->offset - weights->manifest.metadata_bytes;
    if ((relative & 1u) != 0u || relative > SIZE_MAX ||
        relative / 2u > SIZE_MAX) return -3;
    *out_element_offset = (size_t)(relative / 2u);
    return 0;
}

static int step_parse_item(const char *name, step_plan_item_t *item) {
    if (!name || !item) return -1;
    memset(item, 0, sizeof(*item));
    item->name = name;
    if (strcmp(name, "typed-text") == 0) {
        item->task = STEP_TYPED_TEXT;
        item->data_kind = AMA10_CORE_DATA_TEXT;
        item->sample_task = AMA10_CORE_SAMPLE_TEXT_CAUSAL;
    } else if (strcmp(name, "raw-text") == 0) {
        item->task = STEP_RAW_TEXT;
        item->data_kind = AMA10_CORE_DATA_RAW_TEXT;
        item->sample_task = AMA10_CORE_SAMPLE_TEXT_CAUSAL;
    } else if (strcmp(name, "image-caption") == 0) {
        item->task = STEP_IMAGE_CAPTION;
        item->data_kind = AMA10_CORE_DATA_IMAGE;
        item->sample_task = AMA10_CORE_SAMPLE_IMAGE_CAPTION;
    } else if (strcmp(name, "image-flow") == 0) {
        item->task = STEP_IMAGE_FLOW;
        item->data_kind = AMA10_CORE_DATA_IMAGE;
        item->sample_task = AMA10_CORE_SAMPLE_IMAGE_FLOW;
    } else if (strcmp(name, "asr") == 0) {
        item->task = STEP_ASR;
        item->data_kind = AMA10_CORE_DATA_AUDIO;
        item->sample_task = AMA10_CORE_SAMPLE_AUDIO_ASR;
    } else if (strcmp(name, "mel-flow") == 0) {
        item->task = STEP_MEL_FLOW;
        item->data_kind = AMA10_CORE_DATA_AUDIO;
        item->sample_task = AMA10_CORE_SAMPLE_AUDIO_MEL_FLOW;
    } else if (strcmp(name, "voco") == 0) {
        item->task = STEP_VOCO;
        item->data_kind = AMA10_CORE_DATA_TTS;
        item->sample_task = AMA10_CORE_SAMPLE_VOCO_SPECTROGRAM;
    } else if (strcmp(name, "video-physics") == 0) {
        item->task = STEP_VIDEO_PHYSICS;
        item->data_kind = AMA10_CORE_DATA_VIDEO_PHYSICS;
        item->sample_task = AMA10_CORE_SAMPLE_VIDEO_PHYSICS;
    } else {
        return -1;
    }
    return 0;
}

static int step_parse_plan(const char *text, step_plan_item_t *items,
                           uint32_t *out_count) {
    static const char *all_items[] = {
        "typed-text", "raw-text", "image-caption", "image-flow", "asr",
        "mel-flow", "voco", "video-physics"
    };
    char copy[AMA10_CORE_STEP_PLAN_CAP];
    uint32_t count = 0u;
    size_t len;
    if (!text || !items || !out_count) return -1;
    len = strlen(text);
    if (!len || len >= sizeof(copy)) return -1;
    memcpy(copy, text, len + 1u);
    if (strcmp(copy, "all") == 0) {
        for (size_t i = 0u; i < sizeof(all_items) / sizeof(all_items[0]); ++i) {
            if (step_parse_item(all_items[i], &items[count]) != 0) return -2;
            ++count;
        }
        *out_count = count;
        return 0;
    }
    for (char *token = strtok(copy, ","); token;
         token = strtok(NULL, ",")) {
        step_plan_item_t candidate;
        while (*token == ' ' || *token == '\t') ++token;
        size_t n = strlen(token);
        while (n && (token[n - 1u] == ' ' || token[n - 1u] == '\t'))
            token[--n] = '\0';
        if (!n || count >= AMA10_CORE_STEP_MAX_TASKS ||
            step_parse_item(token, &candidate) != 0) return -2;
        items[count] = candidate;
        ++count;
    }
    if (!count) return -2;
    *out_count = count;
    return 0;
}

static int step_has_core_suffix(const char *path) {
    size_t n;
    if (!path || (n = strlen(path)) < 5u) return 0;
    return strcmp(path + n - 5u, ".ama") == 0;
}

int ama10_core_multitask_step_validate_plan(const char *task_plan,
                                           uint32_t *out_task_count) {
    step_plan_item_t items[AMA10_CORE_STEP_MAX_TASKS];
    return step_parse_plan(task_plan, items, out_task_count);
}

static void step_workspace_destroy(step_workspace_t *w) {
    if (!w) return;
    if (w->ctx && w->ctx->initialized) {
#define STEP_FREE(field, bytes) do { if (w->field) ama10_ocl_free(w->ctx, \
        &w->field, (bytes)); } while (0)
        STEP_FREE(event_inputs, w->matrix_bytes);
        STEP_FREE(target_event_inputs, w->matrix_bytes);
        STEP_FREE(event_queries, w->query_bytes);
        STEP_FREE(segment_events, w->matrix_bytes);
        STEP_FREE(segment_queries, w->query_bytes);
        STEP_FREE(segment_features, w->feature_bytes);
        STEP_FREE(segment_d_events, w->matrix_bytes);
        STEP_FREE(segment_d_queries, w->query_bytes);
        STEP_FREE(segment_d_features, w->matrix_bytes);
        STEP_FREE(token_features, w->matrix_bytes);
        STEP_FREE(hidden_gradient, w->matrix_bytes);
        STEP_FREE(auxiliary_hidden_gradient, w->matrix_bytes);
        STEP_FREE(token_head_gradient, w->token_gradient_bytes);
        STEP_FREE(token_input_gradient, w->token_gradient_bytes);
        STEP_FREE(token_combined_gradient, w->token_gradient_bytes);
        STEP_FREE(continuous_targets, w->continuous_bytes);
        STEP_FREE(continuous_mask, w->capacity * sizeof(uint32_t));
        STEP_FREE(head_prediction, w->continuous_bytes);
        STEP_FREE(head_gradient, w->head_gradient_bytes);
        STEP_FREE(ctc_hidden, w->ctc_hidden_bytes);
        STEP_FREE(ctc_logits, w->ctc_matrix_bytes);
        STEP_FREE(ctc_d_logits, w->ctc_matrix_bytes);
        STEP_FREE(ctc_d_hidden, w->ctc_hidden_bytes);
#undef STEP_FREE
    }
    if (w->add_scaled) ama10_ocl_release_kernel(w->add_scaled);
    if (w->scale_vector) ama10_ocl_release_kernel(w->scale_vector);
    if (w->combine_token) ama10_ocl_release_kernel(w->combine_token);
    if (w->program) ama10_ocl_release_program(w->program);
    if (w->ctx && w->ctx->initialized) {
        ama10_core_modality_heads_destroy(&w->modality);
        ama10_core_ctc_opencl_destroy(&w->ctc);
        ama10_core_token_objective_destroy(&w->token);
        ama10_core_event_adapter_destroy(&w->adapter);
        ama10_core_sample_encoder_destroy(&w->encoder);
        if (w->trainer) {
            ama10_core_multitask_trainer_destroy(w->trainer);
            free(w->trainer);
        }
    }
    free(w->host_input_ids);
    free(w->host_targets);
    free(w->host_token_mask);
    free(w->host_continuous_mask);
    free(w->host_continuous_targets);
    memset(w, 0, sizeof(*w));
}

static int step_workspace_init(step_workspace_t *w,
                               ama10_ocl_ctx_t *ctx,
                               ama10_ocl_kernels_t *gemm,
                               ama10_core_device_weights_t *weights,
                               ama10_core_joint_optimizer_t *optimizer,
                               uint32_t capacity,
                               uint32_t chunk_size,
                               uint64_t seed) {
    size_t elements, query_elements, feature_elements, cont_elements;
    size_t token_elements, head_elements, ctc_elements;
    if (!w || !ctx || !gemm || !weights || !optimizer ||
        capacity < 2u || capacity > AMA10_CORE_MAX_POSITIONS) return -1;
    memset(w, 0, sizeof(*w));
    w->ctx = ctx;
    w->gemm = gemm;
    w->weights = weights;
    w->optimizer = optimizer;
    w->capacity = capacity;
    if (step_mul(capacity, STEP_W, &elements) != 0 ||
        step_mul(elements, sizeof(float), &w->matrix_bytes) != 0 ||
        step_mul(capacity, STEP_Q, &query_elements) != 0 ||
        step_mul(query_elements, sizeof(float), &w->query_bytes) != 0 ||
        step_mul(capacity, AMA10_CORE_SAMPLE_INPUT_WIDTH,
                 &feature_elements) != 0 ||
        step_mul(feature_elements, sizeof(float), &w->feature_bytes) != 0 ||
        step_mul(capacity, STEP_D, &cont_elements) != 0 ||
        step_mul(cont_elements, sizeof(float), &w->continuous_bytes) != 0 ||
        step_mul((size_t)AMA10_CORE_VOCAB, STEP_W, &token_elements) != 0 ||
        step_mul(token_elements, sizeof(float), &w->token_gradient_bytes) != 0 ||
        step_mul(STEP_W, STEP_D, &head_elements) != 0 ||
        step_mul(head_elements, sizeof(float), &w->head_gradient_bytes) != 0 ||
        step_mul(AMA10_CORE_CTC_MAX_TIME, AMA10_CORE_CTC_VOCAB_SIZE,
                 &ctc_elements) != 0 ||
        step_mul(ctc_elements, sizeof(float), &w->ctc_matrix_bytes) != 0 ||
        step_mul(AMA10_CORE_CTC_MAX_TIME, STEP_W, &elements) != 0 ||
        step_mul(elements, sizeof(float), &w->ctc_hidden_bytes) != 0)
        goto fail;
    w->trainer = (ama10_core_multitask_trainer_t *)calloc(1u,
        sizeof(*w->trainer));
    w->host_input_ids = (uint32_t *)calloc(capacity, sizeof(uint32_t));
    w->host_targets = (uint32_t *)calloc(capacity, sizeof(uint32_t));
    w->host_token_mask = (uint32_t *)calloc(capacity, sizeof(uint32_t));
    w->host_continuous_mask = (uint32_t *)calloc(capacity, sizeof(uint32_t));
    w->host_continuous_targets = (float *)calloc(
        (size_t)capacity * STEP_D, sizeof(float));
    if (!w->trainer || !w->host_input_ids || !w->host_targets ||
        !w->host_token_mask || !w->host_continuous_mask ||
        !w->host_continuous_targets ||
        ama10_core_multitask_trainer_init(w->trainer, ctx, gemm, optimizer,
            capacity, chunk_size) != 0 ||
        capacity >= AMA10_CORE_MAX_POSITIONS ||
        ama10_core_sample_encoder_init(&w->encoder, capacity + 1u, seed) != 0 ||
        ama10_core_event_adapter_init(&w->adapter, ctx, gemm, capacity) != 0 ||
        ama10_core_token_objective_init(&w->token, ctx, gemm) != 0 ||
        ama10_core_ctc_opencl_init(&w->ctc, ctx) != 0 ||
        ama10_core_modality_heads_init(&w->modality, ctx, gemm) != 0 ||
        ama10_ocl_build_program(ctx, step_source, NULL, &w->program) != 0 ||
        ama10_ocl_create_kernel(w->program, "step_add_scaled",
                                &w->add_scaled) != 0 ||
        ama10_ocl_create_kernel(w->program, "step_scale",
                                &w->scale_vector) != 0 ||
        ama10_ocl_create_kernel(w->program, "step_combine_token",
                                &w->combine_token) != 0)
        goto fail;
    w->components_ready = 1;
    if (step_alloc(w, &w->event_inputs, w->matrix_bytes) != 0 ||
        step_alloc(w, &w->target_event_inputs, w->matrix_bytes) != 0 ||
        step_alloc(w, &w->event_queries, w->query_bytes) != 0 ||
        step_alloc(w, &w->segment_events, w->matrix_bytes) != 0 ||
        step_alloc(w, &w->segment_queries, w->query_bytes) != 0 ||
        step_alloc(w, &w->segment_features, w->feature_bytes) != 0 ||
        step_alloc(w, &w->segment_d_events, w->matrix_bytes) != 0 ||
        step_alloc(w, &w->segment_d_queries, w->query_bytes) != 0 ||
        /* Token lookup VJPs return a full core-width gradient (1024). */
        step_alloc(w, &w->segment_d_features, w->matrix_bytes) != 0 ||
        step_alloc(w, &w->token_features, w->matrix_bytes) != 0 ||
        step_alloc(w, &w->hidden_gradient, w->matrix_bytes) != 0 ||
        step_alloc(w, &w->auxiliary_hidden_gradient, w->matrix_bytes) != 0 ||
        step_alloc(w, &w->token_head_gradient, w->token_gradient_bytes) != 0 ||
        step_alloc(w, &w->token_input_gradient, w->token_gradient_bytes) != 0 ||
        step_alloc(w, &w->token_combined_gradient, w->token_gradient_bytes) != 0 ||
        step_alloc(w, &w->continuous_targets, w->continuous_bytes) != 0 ||
        step_alloc(w, &w->continuous_mask,
                   (size_t)capacity * sizeof(uint32_t)) != 0 ||
        step_alloc(w, &w->head_prediction, w->continuous_bytes) != 0 ||
        step_alloc(w, &w->head_gradient, w->head_gradient_bytes) != 0 ||
        step_alloc(w, &w->ctc_hidden, w->ctc_hidden_bytes) != 0 ||
        step_alloc(w, &w->ctc_logits, w->ctc_matrix_bytes) != 0 ||
        step_alloc(w, &w->ctc_d_logits, w->ctc_matrix_bytes) != 0 ||
        step_alloc(w, &w->ctc_d_hidden, w->ctc_hidden_bytes) != 0)
        goto fail;
    return 0;
fail:
    step_workspace_destroy(w);
    return -2;
}

static int step_stage_segments(step_workspace_t *w,
                               const ama10_core_prepared_sample_t *p,
                               const ama10_core_device_weights_t *weights,
                               ama10_cl_mem_t output_events) {
    size_t row_bytes = (size_t)STEP_W * sizeof(float);
    if (!w || !p || !weights || !output_events || !p->event_count ||
        p->event_count > w->capacity ||
        p->event_count > AMA10_CORE_MAX_POSITIONS ||
        p->required_position_extent < p->event_count ||
        p->required_position_extent > AMA10_CORE_MAX_POSITIONS ||
        ama10_ocl_h2d(w->ctx, w->event_queries, 0u, p->segments[0].queries,
            (size_t)p->event_count * STEP_Q * sizeof(float)) != 0)
        return -1;
    for (uint32_t s = 0u; s < p->segment_count; ++s) {
        const ama10_core_sample_segment_t *seg = &p->segments[s];
        const size_t positions = seg->event_count;
        const size_t q_bytes = positions * STEP_Q * sizeof(float);
        const size_t event_bytes = positions * row_bytes;
        ama10_cl_mem_t features = NULL;
        if (!positions || seg->event_offset > p->event_count ||
            positions > p->event_count - seg->event_offset ||
            ama10_ocl_h2d(w->ctx, w->segment_queries, 0u, seg->queries,
                q_bytes) != 0) return -2;
        for (uint32_t i = 0u; i < seg->event_count; ++i)
            if (seg->position_ids[i] >= AMA10_CORE_MAX_POSITIONS ||
                (i != 0u && seg->position_ids[i] <
                            seg->position_ids[i - 1u])) return -2;
        if (seg->kind == AMA10_CORE_EVENT_TOKEN) {
            if (!seg->token_ids || ama10_core_token_objective_lookup(
                    &w->token, weights, seg->token_ids, 1u,
                    seg->event_count, w->token_features) != 0) return -3;
            features = w->token_features;
        } else {
            size_t feature_bytes = seg->feature_value_count * sizeof(float);
            if (!seg->features || feature_bytes > w->feature_bytes ||
                ama10_ocl_h2d(w->ctx, w->segment_features, 0u,
                    seg->features, feature_bytes) != 0) return -4;
            features = w->segment_features;
        }
        if (ama10_core_event_adapter_forward(&w->adapter, weights,
                seg->kind, seg->event_count, features, w->segment_queries,
                seg->position_ids, w->segment_events) != 0 ||
            ama10_ocl_copy_d2d(w->ctx, output_events,
                (size_t)seg->event_offset * row_bytes,
                w->segment_events, 0u, event_bytes) != 0) return -5;
    }
    return 0;
}

static void step_prepare_host_arrays(step_workspace_t *w,
                                     const ama10_core_prepared_sample_t *p) {
    memset(w->host_input_ids, 0, (size_t)p->event_count * sizeof(uint32_t));
    memset(w->host_targets, 0, (size_t)p->event_count * sizeof(uint32_t));
    memset(w->host_token_mask, 0, (size_t)p->event_count * sizeof(uint32_t));
    memset(w->host_continuous_mask, 0,
           (size_t)p->event_count * sizeof(uint32_t));
    memset(w->host_continuous_targets, 0,
           (size_t)p->event_count * STEP_D * sizeof(float));
    for (uint32_t s = 0u; s < p->segment_count; ++s) {
        const ama10_core_sample_segment_t *seg = &p->segments[s];
        if (seg->kind == AMA10_CORE_EVENT_TOKEN)
            memcpy(w->host_input_ids + seg->event_offset, seg->token_ids,
                (size_t)seg->event_count * sizeof(uint32_t));
    }
    uint32_t active_tokens = 0u;
    for (uint32_t i = 0u; i < p->event_count; ++i) {
        w->host_targets[i] = p->token_targets[i];
        w->host_token_mask[i] = p->token_target_mask[i];
        w->host_continuous_mask[i] = p->continuous_target_mask[i];
        active_tokens += w->host_token_mask[i];
        if (p->continuous_target_width) {
            size_t src = (size_t)i * p->target_row_stride;
            size_t dst = (size_t)i * p->continuous_target_width;
            memcpy(w->host_continuous_targets + dst,
                   p->continuous_targets + src,
                   (size_t)p->continuous_target_width * sizeof(float));
        }
    }
    (void)active_tokens;
}

static int step_ctc_head(step_workspace_t *w,
                         const ama10_core_prepared_sample_t *p,
                         ama10_cl_mem_t hidden,
                         uint32_t *out_active,
                         float *out_loss) {
    ama10_core_joint_gradient_view_t vocab_view;
    uint32_t ids[AMA10_CORE_CTC_MAX_TARGET] = {0u};
    uint32_t times[1], target_lengths[1];
    size_t vocab_offset, count, row_offset;
    float loss = 0.0f;
    uint32_t rows;
    if (out_active) *out_active = 0u;
    if (out_loss) *out_loss = 0.0f;
    if (!w || !p || !hidden || !out_active || !out_loss ||
        !p->ctc_event_count || !p->ctc_target_length ||
        p->ctc_target_length > AMA10_CORE_CTC_MAX_TARGET ||
        p->ctc_event_count > AMA10_CORE_CTC_MAX_TIME ||
        p->ctc_event_offset > p->event_count ||
        p->ctc_event_count > p->event_count - p->ctc_event_offset ||
        step_find_bf16_tensor(w->weights, AMA10_CORE_T_TOKEN_EMBED,
            AMA10_CORE_VOCAB, STEP_W, &vocab_offset) != 0 ||
        ama10_core_joint_optimizer_gradient_view(w->optimizer,
            AMA10_CORE_T_TOKEN_EMBED, AMA10_CORE_JOINT_GLOBAL_LAYER,
            &vocab_view) != 0) return -1;
    rows = p->ctc_event_count;
    if (step_mul((size_t)rows, STEP_W, &count) != 0 ||
        step_mul((size_t)p->ctc_event_offset, STEP_W, &row_offset) != 0)
        return -2;
    row_offset *= sizeof(float);
    if (ama10_ocl_copy_d2d(w->ctx, w->ctc_hidden, 0u, hidden, row_offset,
            count * sizeof(float)) != 0 ||
        ama10_ocl_bgemm_f32_bf16(w->ctx, w->gemm, 0, 1,
            (int)rows, (int)AMA10_CORE_VOCAB, (int)STEP_W, 1.0f,
            w->ctc_hidden, 0u, (int)STEP_W, w->weights->bf16_weights,
            vocab_offset, (int)STEP_W, 0.0f, w->ctc_logits, 0u,
            (int)AMA10_CORE_VOCAB) != 0) return -3;
    memcpy(ids, p->ctc_target_ids,
           (size_t)p->ctc_target_length * sizeof(uint32_t));
    times[0] = rows;
    target_lengths[0] = p->ctc_target_length;
    if (ama10_core_ctc_opencl_compute(&w->ctc, w->ctc_logits, 1u, rows,
            AMA10_CORE_CTC_MAX_TARGET, ids, times, target_lengths,
            w->ctc_d_logits, &loss) != 0 || !isfinite(loss)) return -4;
    if (ama10_ocl_bgemm_f32_bf16(w->ctx, w->gemm, 0, 0,
            (int)rows, (int)STEP_W, (int)AMA10_CORE_VOCAB, 1.0f,
            w->ctc_d_logits, 0u, (int)AMA10_CORE_VOCAB,
            w->weights->bf16_weights, vocab_offset, (int)STEP_W,
            0.0f, w->ctc_d_hidden, 0u, (int)STEP_W) != 0 ||
        ama10_ocl_sgemm(w->ctx, w->gemm, 1, 0,
            (int)AMA10_CORE_VOCAB, (int)STEP_W, (int)rows, 1.0f,
            w->ctc_d_logits, 0u, (int)AMA10_CORE_VOCAB,
            w->ctc_hidden, 0u, (int)STEP_W, 1.0f,
            w->token_head_gradient, 0u, (int)STEP_W) != 0)
        return -5;
    row_offset = (size_t)p->ctc_event_offset * STEP_W;
    if (step_launch_accumulate(w, w->hidden_gradient, w->ctc_d_hidden,
            row_offset, count, 1.0f) != 0) return -6;
    *out_active = p->ctc_target_length;
    *out_loss = loss;
    return 0;
}

static int step_continuous_head(step_workspace_t *w,
                                const ama10_core_prepared_sample_t *p,
                                ama10_cl_mem_t hidden,
                                float task_weight,
                                float *out_loss) {
    ama10_core_joint_gradient_view_t view;
    uint32_t tensor_id = 0u;
    size_t hidden_count;
    float loss = 0.0f;
    if (out_loss) *out_loss = 0.0f;
    if (!w || !p || !hidden || !out_loss ||
        !p->continuous_target_width || !p->continuous_tensor_id ||
        p->continuous_target_width > STEP_D || !isfinite(task_weight) ||
        task_weight <= 0.0f) return -1;
    if (ama10_ocl_h2d(w->ctx, w->continuous_targets, 0u,
            w->host_continuous_targets,
            (size_t)p->event_count * p->continuous_target_width *
                sizeof(float)) != 0 ||
        ama10_ocl_h2d(w->ctx, w->continuous_mask, 0u,
            w->host_continuous_mask,
            (size_t)p->event_count * sizeof(uint32_t)) != 0 ||
        ama10_ocl_zero(w->ctx, w->head_gradient, 0u,
            w->head_gradient_bytes) != 0) return -2;
    if (ama10_core_modality_heads_compute(&w->modality, w->weights,
            p->continuous_tensor_id, 1u, p->event_count, hidden,
            w->continuous_targets, w->continuous_mask, w->head_prediction,
            w->auxiliary_hidden_gradient, w->head_gradient,
            &loss, &tensor_id) != 0 || tensor_id != p->continuous_tensor_id ||
        !isfinite(loss)) return -3;
    if (step_mul((size_t)p->event_count, STEP_W, &hidden_count) != 0 ||
        step_launch_accumulate(w, w->hidden_gradient,
            w->auxiliary_hidden_gradient, 0u, hidden_count, 1.0f) != 0 ||
        ama10_core_joint_optimizer_gradient_view(w->optimizer, tensor_id,
            AMA10_CORE_JOINT_GLOBAL_LAYER, &view) != 0 ||
        view.elements > SIZE_MAX / sizeof(float) ||
        view.elements * sizeof(float) > w->head_gradient_bytes ||
        step_launch_accumulate(w, view.buffer, w->head_gradient,
            (size_t)view.element_offset, (size_t)view.elements,
            task_weight) != 0 ||
        ama10_core_joint_optimizer_store_tensor(w->optimizer, tensor_id,
            AMA10_CORE_JOINT_GLOBAL_LAYER) != 0) return -4;
    *out_loss = loss;
    return 0;
}

static int step_token_objective(step_workspace_t *w,
                               const ama10_core_prepared_sample_t *p,
                               ama10_cl_mem_t hidden,
                               uint32_t *out_active,
                               float *out_loss) {
    uint32_t active = 0u;
    float loss = 0.0f;
    size_t hidden_count;
    if (out_active) *out_active = 0u;
    if (out_loss) *out_loss = 0.0f;
    if (!w || !p || !hidden || !out_active || !out_loss) return -1;
    for (uint32_t i = 0u; i < p->event_count; ++i)
        active += w->host_token_mask[i];
    if (!active) return 1;
    if (ama10_core_token_objective_lookup(&w->token, w->weights,
            w->host_input_ids, 1u, p->event_count, w->token_features) != 0)
        return -2;
    if (ama10_core_token_objective_compute(&w->token, w->weights, hidden,
            w->host_targets, w->host_token_mask, 1u, p->event_count, active,
            w->auxiliary_hidden_gradient, w->token_head_gradient, &loss) != 0 ||
        !isfinite(loss) || step_mul((size_t)p->event_count, STEP_W,
                                    &hidden_count) != 0 ||
        step_launch_accumulate(w, w->hidden_gradient,
            w->auxiliary_hidden_gradient, 0u, hidden_count, 1.0f) != 0)
        return -3;
    *out_active = active;
    *out_loss = loss;
    return 0;
}

static int step_replay_adapter_vjps(step_workspace_t *w,
                                   const ama10_core_prepared_sample_t *p,
                                   ama10_cl_mem_t d_inputs,
                                   float task_weight) {
    ama10_core_joint_gradient_view_t vocab_view;
    size_t row_bytes = (size_t)STEP_W * sizeof(float);
    int saw_token = 0;
    for (uint32_t s = 0u; s < p->segment_count; ++s) {
        const ama10_core_sample_segment_t *seg = &p->segments[s];
        size_t positions = seg->event_count;
        size_t feature_bytes, query_bytes, event_bytes;
        ama10_cl_mem_t features;
        if (!positions ||
            step_mul(positions, seg->kind == AMA10_CORE_EVENT_TOKEN ?
                STEP_W : seg->feature_width, &feature_bytes) != 0 ||
            step_mul(feature_bytes, sizeof(float), &feature_bytes) != 0 ||
            step_mul(positions, STEP_Q * sizeof(float), &query_bytes) != 0 ||
            step_mul(positions, row_bytes, &event_bytes) != 0 ||
            ama10_ocl_h2d(w->ctx, w->segment_queries, 0u, seg->queries,
                query_bytes) != 0) return -1;
        if (seg->kind == AMA10_CORE_EVENT_TOKEN) {
            if (ama10_core_token_objective_lookup(&w->token, w->weights,
                    seg->token_ids, 1u, seg->event_count,
                    w->token_features) != 0) return -2;
            features = w->token_features;
        } else {
            if (feature_bytes > w->feature_bytes ||
                ama10_ocl_h2d(w->ctx, w->segment_features, 0u,
                    seg->features, feature_bytes) != 0) return -3;
            features = w->segment_features;
        }
        if (ama10_core_event_adapter_forward(&w->adapter, w->weights,
                seg->kind, seg->event_count, features, w->segment_queries,
                seg->position_ids, w->segment_events) != 0 ||
            ama10_ocl_copy_d2d(w->ctx, w->segment_d_events, 0u, d_inputs,
                (size_t)seg->event_offset * row_bytes, event_bytes) != 0 ||
            ama10_core_event_adapter_backward(&w->adapter, w->weights,
                seg->kind, seg->event_count, features, w->segment_queries,
                w->segment_d_events, w->optimizer, w->segment_d_features,
                w->segment_d_queries) != 0) return -4;
        if (seg->kind == AMA10_CORE_EVENT_TOKEN) {
            saw_token = 1;
            if (ama10_core_token_objective_lookup_vjp(&w->token,
                    w->segment_d_features, w->token_input_gradient,
                    1u, seg->event_count) != 0) return -5;
        }
    }
    if (!saw_token) return 0;
    if (ama10_core_joint_optimizer_gradient_view(w->optimizer,
            AMA10_CORE_T_TOKEN_EMBED, AMA10_CORE_JOINT_GLOBAL_LAYER,
            &vocab_view) != 0 ||
        ama10_ocl_set_arg(w->combine_token, 0u,
            sizeof(w->token_head_gradient), &w->token_head_gradient) != 0 ||
        ama10_ocl_set_arg(w->combine_token, 1u,
            sizeof(w->token_input_gradient), &w->token_input_gradient) != 0 ||
        ama10_ocl_set_arg(w->combine_token, 2u,
            sizeof(w->token_combined_gradient), &w->token_combined_gradient) != 0)
        return -6;
    {
        uint64_t count = (uint64_t)AMA10_CORE_VOCAB * STEP_W;
        float scale = task_weight;
        size_t local, global;
        if (step_round(w->ctx, (size_t)count, &local, &global) != 0 ||
            ama10_ocl_set_arg(w->combine_token, 3u, sizeof(count), &count) != 0 ||
            ama10_ocl_set_arg(w->combine_token, 4u, sizeof(scale), &scale) != 0 ||
            ama10_ocl_launch_1d(w->ctx, w->combine_token, global, local) != 0 ||
            ama10_core_event_adapter_accumulate_token_table_gradient(
                &w->adapter, w->token_combined_gradient, w->optimizer) != 0)
            return -7;
    }
    return 0;
}

static int step_process_item(step_workspace_t *w,
                             ama10_core_multitask_data_t *data,
                             const step_plan_item_t *item,
                             uint32_t task_index,
                             uint64_t seed,
                             float task_weight,
                             ama10_core_multitask_step_report_t *report) {
    ama10_core_data_sample_t sample;
    const ama10_core_prepared_sample_t *p = NULL;
    ama10_cl_mem_t hidden = NULL, d_inputs = NULL, d_queries = NULL;
    uint32_t active_tokens = 0u, ctc_active = 0u, jepa_rows = 0u;
    uint32_t seq = 0u;
    uint32_t context_index[256], target_index[256];
    float token_loss = 0.0f, ctc_loss = 0.0f, continuous_loss = 0.0f;
    float jepa_loss = 0.0f, task_loss = 0.0f;
    int rc, stage_rc, replay_rc;
    if (!w || !data || !item || !report || !isfinite(task_weight) ||
        task_weight <= 0.0f) return -1;
    memset(&sample, 0, sizeof(sample));
    rc = ama10_core_multitask_data_next(data, item->data_kind, &sample);
    if (rc == AMA10_CORE_DATA_END) {
        ama10_core_data_cursor_t cursor;
        if (ama10_core_multitask_data_get_cursor(data, item->data_kind,
                &cursor) != AMA10_CORE_DATA_OK || cursor.epoch == UINT64_MAX ||
            ama10_core_multitask_data_reset_epoch(data, item->data_kind,
                cursor.epoch + 1u) != AMA10_CORE_DATA_OK) return -2;
        rc = ama10_core_multitask_data_next(data, item->data_kind, &sample);
    }
    if (rc != AMA10_CORE_DATA_OK) return -3;
    ama10_core_sample_encoder_set_noise_seed(&w->encoder,
        seed ^ sample.record_id ^ (uint64_t)item->task);
    if (ama10_core_sample_encoder_prepare(&w->encoder, &sample,
            item->sample_task, &p) != AMA10_CORE_SAMPLE_OK || !p ||
        !p->event_count || p->event_count > w->capacity ||
        p->event_count > AMA10_CORE_MAX_POSITIONS) return -4;
    seq = p->event_count;
    step_prepare_host_arrays(w, p);
    if (ama10_ocl_zero(w->ctx, w->hidden_gradient, 0u,
            (size_t)seq * STEP_W * sizeof(float)) != 0) return -51;
    if (ama10_ocl_zero(w->ctx, w->token_head_gradient, 0u,
            w->token_gradient_bytes) != 0) return -52;
    if (ama10_ocl_zero(w->ctx, w->token_input_gradient, 0u,
            w->token_gradient_bytes) != 0) return -53;
    stage_rc = step_stage_segments(w, p, w->weights, w->event_inputs);
    if (stage_rc != 0) {
        fprintf(stderr, "[CORE-MULTITASK-STEP-DETAIL] substage=online-events code=%d kind=%u events=%u segments=%u\n",
            stage_rc, (unsigned)item->data_kind, (unsigned)p->event_count,
            (unsigned)p->segment_count);
        return -54;
    }
    stage_rc = step_stage_segments(w, p, w->optimizer->target_weights,
                                   w->target_event_inputs);
    if (stage_rc != 0) {
        fprintf(stderr, "[CORE-MULTITASK-STEP-DETAIL] substage=target-events code=%d kind=%u events=%u segments=%u\n",
            stage_rc, (unsigned)item->data_kind, (unsigned)p->event_count,
            (unsigned)p->segment_count);
        return -55;
    }
    if (ama10_core_multitask_trainer_forward(w->trainer, task_index, seq,
            w->event_inputs, w->event_queries, &hidden) != 0 || !hidden)
        return -56;
    if (p->loss_flags & AMA10_CORE_SAMPLE_LOSS_TOKEN_CE) {
        rc = step_token_objective(w, p, hidden, &active_tokens, &token_loss);
        if (rc != 0) return -6;
        task_loss += token_loss;
    }
    if (p->loss_flags & AMA10_CORE_SAMPLE_LOSS_CTC) {
        rc = step_ctc_head(w, p, hidden, &ctc_active, &ctc_loss);
        if (rc != 0) return -7;
        task_loss += ctc_loss;
    }
    if (p->loss_flags & AMA10_CORE_SAMPLE_LOSS_CONTINUOUS) {
        rc = step_continuous_head(w, p, hidden, task_weight,
                                  &continuous_loss);
        if (rc != 0) return -8;
        task_loss += continuous_loss;
    }
    if (!isfinite(task_loss)) return -9;
    if (step_scale(w, w->hidden_gradient,
            (size_t)seq * STEP_W, task_weight) != 0) return -10;
    if (seq >= 3u) {
        jepa_rows = seq - 1u < 256u ? seq - 1u : 256u;
        for (uint32_t r = 0u; r < jepa_rows; ++r) {
            uint32_t context = (uint32_t)(((uint64_t)r * (uint64_t)(seq - 1u)) /
                                          (uint64_t)jepa_rows);
            if (context >= seq - 1u) context = seq - 2u;
            context_index[r] = context;
            target_index[r] = context + 1u;
        }
        if (ama10_core_multitask_trainer_jepa_with_target_inputs(w->trainer,
                w->hidden_gradient, w->target_event_inputs, context_index,
                target_index, jepa_rows, 0.01f, 0.1f, 0.1f, 0.2f,
                task_weight, &jepa_loss) != 0) return -11;
    }
    if (ama10_core_multitask_trainer_backward(w->trainer,
            w->hidden_gradient, task_loss, 1u, task_weight,
            &d_inputs, &d_queries) != 0 || !d_inputs || !d_queries)
        return -12;
    replay_rc = step_replay_adapter_vjps(w, p, d_inputs, task_weight);
    if (replay_rc != 0) {
        fprintf(stderr, "[CORE-MULTITASK-STEP-DETAIL] substage=adapter-vjp code=%d task=%s events=%u segments=%u\n",
            replay_rc, item->name, (unsigned)seq,
            (unsigned)p->segment_count);
        return -13;
    }
    if (report) {
        report->record_ids[task_index] = sample.record_id;
        report->event_counts[task_index] = seq;
        report->task_losses[task_index] = task_loss;
        report->jepa_losses[task_index] = jepa_loss;
        (void)snprintf((char *)report->task_names[task_index],
            sizeof(report->task_names[task_index]), "%s", item->name);
        report->completed_tasks = task_index + 1u;
    }
    return 0;
}

static int step_data_configure(
    ama10_core_multitask_data_config_t *config,
    const step_plan_item_t *items, uint32_t count) {
    int need_text = 0, need_raw_text = 0, need_image = 0;
    int need_audio = 0, need_tts = 0, need_video = 0;
    if (!config || !items || !count) return -1;
    ama10_core_multitask_data_default_config(config);
    for (uint32_t i = 0u; i < count; ++i) {
        switch (items[i].data_kind) {
            case AMA10_CORE_DATA_TEXT: need_text = 1; break;
            case AMA10_CORE_DATA_RAW_TEXT: need_raw_text = 1; break;
            case AMA10_CORE_DATA_IMAGE: need_image = 1; break;
            case AMA10_CORE_DATA_AUDIO: need_audio = 1; break;
            case AMA10_CORE_DATA_TTS: need_tts = 1; break;
            case AMA10_CORE_DATA_VIDEO_PHYSICS: need_video = 1; break;
            default: return -2;
        }
    }
    if (!need_text) {
        config->typed_text_path = NULL;
        config->typed_text_aux_path = NULL;
    }
    if (!need_raw_text) {
        config->raw_text_c007_path = NULL;
        config->raw_text_c008_path = NULL;
    }
    if (!need_image) config->v224_path = NULL;
    if (!need_audio) config->a80s_path = NULL;
    if (!need_tts) config->voco_path = NULL;
    if (!need_video) config->p64r_path = NULL;
    return 0;
}

int ama10_core_multitask_step_run(
    const ama10_core_multitask_step_config_t *config,
    ama10_core_multitask_step_report_t *out_report) {
    step_plan_item_t items[AMA10_CORE_STEP_MAX_TASKS];
    ama10_core_multitask_data_config_t data_config;
    ama10_core_multitask_data_t *data = NULL;
    ama10_ocl_ctx_t ctx;
    ama10_ocl_kernels_t gemm;
    ama10_core_device_weights_t online, target;
    ama10_core_joint_optimizer_t optimizer;
    ama10_core_multitask_trainer_t *trainer = NULL;
    step_workspace_t workspace;
    ama10_core_multitask_report_t trainer_report;
    ama10_core_manifest_t current_manifest;
    step_train_state_t resume_state;
    uint8_t *host_payload = NULL;
    char online_input[STEP_STATE_PATH_CAP], target_input[STEP_STATE_PATH_CAP];
    char output_path[STEP_STATE_PATH_CAP], target_output[STEP_STATE_PATH_CAP];
    char state_output[STEP_STATE_PATH_CAP];
    const char *online_load_path = NULL, *target_load_path = NULL;
    size_t plan_count;
    uint32_t count = 0u;
    uint32_t active_kind_mask = 0u;
    uint64_t first_step = 0u;
    uint32_t completed_updates = 0u;
    uint32_t requested_steps;
    int ctx_ready = 0, gemm_ready = 0, online_ready = 0, target_ready = 0;
    int optimizer_ready = 0, workspace_ready = 0, window_begun = 0;
    int resume_loaded = 0;
    int rc = -1, commit_rc;
    const char *failure_stage = "validate";
    uint32_t failed_task_index = UINT32_MAX;
    int failure_code = 0;

    memset(&ctx, 0, sizeof(ctx));
    memset(&gemm, 0, sizeof(gemm));
    memset(&online, 0, sizeof(online));
    memset(&target, 0, sizeof(target));
    memset(&optimizer, 0, sizeof(optimizer));
    memset(&workspace, 0, sizeof(workspace));
    memset(&trainer_report, 0, sizeof(trainer_report));
    memset(&current_manifest, 0, sizeof(current_manifest));
    memset(&resume_state, 0, sizeof(resume_state));
    memset(online_input, 0, sizeof(online_input));
    memset(target_input, 0, sizeof(target_input));
    if (out_report) memset(out_report, 0, sizeof(*out_report));
    if (!config || !out_report || (!config->checkpoint_path &&
            !config->resume_state_path) || !config->candidate_path ||
        !config->task_plan ||
        !config->sequence_capacity ||
        config->sequence_capacity > STEP_TRAIN_MAX_POSITIONS ||
        !config->bptt_chunk_size ||
        config->bptt_chunk_size > config->sequence_capacity ||
        !isfinite(config->learning_rate) || config->learning_rate <= 0.0f ||
        !isfinite(config->weight_decay) || config->weight_decay < 0.0f ||
        !isfinite(config->target_beta) || config->target_beta < 0.0f ||
        config->target_beta > 1.0f || !isfinite(config->task_weight) ||
        config->task_weight <= 0.0f ||
        (config->checkpoint_path &&
         !step_has_core_suffix(config->checkpoint_path)) ||
        (config->target_checkpoint_path &&
         !step_has_core_suffix(config->target_checkpoint_path)) ||
        !step_has_core_suffix(config->candidate_path) ||
        step_output_base_is_protected(config->candidate_path) ||
        strlen(config->candidate_path) >= STEP_STATE_PATH_CAP ||
        strlen(config->task_plan) >= AMA10_CORE_STEP_PLAN_CAP ||
        step_parse_plan(config->task_plan, items, &count) != 0) return -1;
    for (uint32_t i = 0u; i < count; ++i) {
        uint32_t kind = (uint32_t)items[i].data_kind;
        if (kind == 0u || kind > STEP_STATE_KIND_COUNT) return -1;
        active_kind_mask |= UINT32_C(1) << (kind - 1u);
    }
    requested_steps = config->optimizer_steps ? config->optimizer_steps : 1u;
    if (requested_steps > 10000u) return -1;
    plan_count = (size_t)count;
    out_report->task_count = count;
    failure_stage = "data-open";
    if (step_data_configure(&data_config, items, count) != 0) goto cleanup;
    failure_code = ama10_core_multitask_data_open(&data, &data_config);
    if (failure_code != AMA10_CORE_DATA_OK) goto cleanup;
    failure_code = 0;
    if (config->resume_state_path) {
        uint64_t file_bytes = 0u;
        uint8_t digest[32];
        failure_stage = "state-verify";
        if (step_state_verify_file(config->resume_state_path, &resume_state) != 0 ||
            !step_state_matches_config(&resume_state, config, &data_config) ||
            step_state_validate_sources(&resume_state, data) != 0 ||
            step_file_sha256(resume_state.online_path, digest, &file_bytes) != 0 ||
            memcmp(digest, resume_state.online_sha256, sizeof(digest)) != 0 ||
            step_file_sha256(resume_state.target_path, digest, &file_bytes) != 0 ||
            memcmp(digest, resume_state.target_sha256, sizeof(digest)) != 0) {
            failure_code = -20;
            goto cleanup;
        }
        if (snprintf(online_input, sizeof(online_input), "%s",
                resume_state.online_path) < 0 ||
            snprintf(target_input, sizeof(target_input), "%s",
                resume_state.target_path) < 0) {
            failure_code = -21;
            goto cleanup;
        }
        online_load_path = online_input;
        target_load_path = target_input;
        resume_loaded = 1;
    } else {
        if (!config->checkpoint_path) {
            failure_code = -22;
            goto cleanup;
        }
        online_load_path = config->checkpoint_path;
        target_load_path = config->target_checkpoint_path ?
            config->target_checkpoint_path : config->checkpoint_path;
        if (!step_has_core_suffix(target_load_path)) {
            failure_code = -22;
            goto cleanup;
        }
    }
    failure_stage = "checkpoint-paths";
    if (step_make_generation_paths(config->candidate_path,
            resume_loaded ? resume_state.step + 1u : 1u,
            !resume_loaded, output_path, target_output, state_output) != 0) {
        failure_code = -27;
        goto cleanup;
    }
    failure_stage = "opencl-init";
    if (ama10_ocl_init(&ctx, config->platform_index,
                       config->device_index) != 0) goto cleanup;
    ctx_ready = 1;
    failure_stage = "gemm-init";
    if (ama10_ocl_kernels_init(&gemm, &ctx) != 0) goto cleanup;
    gemm_ready = 1;
    failure_stage = "online-load";
    if (ama10_core_checkpoint_load_device(&ctx, online_load_path,
            &online) != 0) goto cleanup;
    online_ready = 1;
    failure_stage = "target-load";
    if (ama10_core_checkpoint_load_device(&ctx, target_load_path,
            &target) != 0) goto cleanup;
    target_ready = 1;
    failure_stage = "manifest-check";
    if (ama10_core_manifest_build(&current_manifest) != 0 ||
        ama10_core_manifest_validate(&online.manifest) != 0 ||
        ama10_core_manifest_validate(&target.manifest) != 0 ||
        online.manifest.payload_bytes != target.manifest.payload_bytes ||
        online.manifest.parameter_count != target.manifest.parameter_count ||
        online.manifest.tensor_count != target.manifest.tensor_count ||
        memcmp(online.manifest.topology_sha256,
               current_manifest.topology_sha256, 32u) != 0 ||
        memcmp(online.manifest.table_sha256,
               current_manifest.table_sha256, 32u) != 0 ||
        memcmp(target.manifest.table_sha256, current_manifest.table_sha256,
               32u) != 0 ||
        memcmp(online.manifest.table_sha256, target.manifest.table_sha256,
               sizeof(online.manifest.table_sha256)) != 0 ||
        online.bf16_weights == target.bf16_weights) goto cleanup;
    failure_stage = "optimizer-init";
    if (ama10_core_joint_optimizer_init(&optimizer, &ctx,
            &online, &target) != 0) goto cleanup;
    optimizer_ready = 1;
    if (resume_loaded) {
        failure_stage = "state-restore";
        if (resume_state.parameter_count != online.manifest.parameter_count ||
            resume_state.payload_bytes != online.manifest.payload_bytes ||
            resume_state.tensor_count != online.manifest.tensor_count ||
            resume_state.state_array_bytes != optimizer.state_array_bytes ||
            memcmp(resume_state.topology_sha256,
                online.manifest.topology_sha256, 32u) != 0 ||
            memcmp(resume_state.table_sha256,
                online.manifest.table_sha256, 32u) != 0 ||
            step_state_restore_arrays(config->resume_state_path,
                &optimizer) != 0) {
            failure_code = -23;
            goto cleanup;
        }
        optimizer.step = resume_state.step;
    }
    failure_stage = "workspace-init";
    if (step_workspace_init(&workspace, &ctx, &gemm, &online, &optimizer,
            config->sequence_capacity, config->bptt_chunk_size,
            config->seed) != 0) goto cleanup;
    workspace_ready = 1;
    trainer = workspace.trainer;
    if (!host_payload) {
        if (online.payload_bytes > (uint64_t)SIZE_MAX) {
            failure_stage = "checkpoint-memory";
            failure_code = -24;
            goto cleanup;
        }
        host_payload = (uint8_t *)malloc((size_t)online.payload_bytes);
        if (!host_payload) {
            failure_stage = "checkpoint-memory";
            failure_code = -25;
            goto cleanup;
        }
    }
    first_step = optimizer.step;
    for (uint32_t update = 0u; update < requested_steps; ++update) {
        ama10_core_multitask_step_report_t step_report;
        step_train_state_t next_state;
        uint64_t step_before = optimizer.step;
        uint64_t online_file_bytes = 0u, target_file_bytes = 0u;
        double started = step_now_seconds();
        double elapsed;
        memset(&step_report, 0, sizeof(step_report));
        step_report.task_count = count;
        failure_stage = "checkpoint-paths";
        if (step_make_generation_paths(config->candidate_path,
                optimizer.step + 1u, !resume_loaded && update == 0u,
                output_path, target_output, state_output) != 0) {
            failure_code = -27;
            goto cleanup;
        }
        failure_stage = "window-begin";
        if (ama10_core_multitask_trainer_begin(trainer, count) != 0)
            goto cleanup;
        window_begun = 1;
        for (uint32_t i = 0u; i < count; ++i) {
            int task_rc;
            failure_stage = "task-process";
            failed_task_index = i;
            task_rc = step_process_item(&workspace, data, &items[i], i,
                    config->seed, config->task_weight, &step_report);
            if (task_rc != 0) {
                failure_code = task_rc;
                *out_report = step_report;
                goto cleanup;
            }
        }
        failed_task_index = UINT32_MAX;
        failure_stage = "optimizer-commit";
        commit_rc = ama10_core_multitask_trainer_commit(trainer,
                config->learning_rate, config->weight_decay,
                config->target_beta, &trainer_report);
        if (commit_rc == 1)
            commit_rc = ama10_core_multitask_trainer_retry_target(trainer);
        if (commit_rc != 0) {
            failure_code = commit_rc;
            *out_report = step_report;
            goto cleanup;
        }
        window_begun = 0;
        failure_stage = "optimizer-state";
        if (optimizer.step != step_before + 1u || optimizer.target_update_pending ||
            !ama10_core_multitask_trainer_checkpoint_boundary_safe(trainer)) {
            failure_code = -26;
            goto cleanup;
        }
        failure_stage = "checkpoint-write-online";
        if (ama10_ocl_d2h(&ctx, host_payload, online.bf16_weights, 0u,
                (size_t)online.payload_bytes) != 0 || ama10_ocl_finish(&ctx) != 0 ||
            ama10_core_candidate_write_atomic(output_path, &online.manifest,
                online.seed, host_payload, (size_t)online.payload_bytes) != 0) {
            failure_code = -28;
            goto cleanup;
        }
        failure_stage = "checkpoint-write-target";
        if (ama10_ocl_d2h(&ctx, host_payload, target.bf16_weights, 0u,
                (size_t)target.payload_bytes) != 0 || ama10_ocl_finish(&ctx) != 0 ||
            ama10_core_candidate_write_atomic(target_output, &target.manifest,
                target.seed, host_payload, (size_t)target.payload_bytes) != 0) {
            failure_code = -29;
            goto cleanup;
        }
        memset(&next_state, 0, sizeof(next_state));
        next_state.step = optimizer.step;
        next_state.parameter_count = online.manifest.parameter_count;
        next_state.payload_bytes = online.manifest.payload_bytes;
        next_state.state_array_bytes = optimizer.state_array_bytes;
        next_state.tensor_count = online.manifest.tensor_count;
        next_state.sequence_capacity = config->sequence_capacity;
        next_state.bptt_chunk_size = config->bptt_chunk_size;
        next_state.learning_rate = config->learning_rate;
        next_state.weight_decay = config->weight_decay;
        next_state.target_beta = config->target_beta;
        next_state.task_weight = config->task_weight;
        next_state.seed = config->seed;
        next_state.sampler_seed = data_config.sampler_seed;
        memcpy(next_state.task_plan, config->task_plan,
            strlen(config->task_plan) + 1u);
        memcpy(next_state.output_base, config->candidate_path,
            strlen(config->candidate_path) + 1u);
        memcpy(next_state.online_path, output_path, strlen(output_path) + 1u);
        memcpy(next_state.target_path, target_output, strlen(target_output) + 1u);
        memcpy(next_state.topology_sha256, online.manifest.topology_sha256, 32u);
        memcpy(next_state.table_sha256, online.manifest.table_sha256, 32u);
        failure_stage = "checkpoint-hash";
        if (step_file_sha256(output_path, next_state.online_sha256,
                &online_file_bytes) != 0 ||
            step_file_sha256(target_output, next_state.target_sha256,
                &target_file_bytes) != 0 ||
            step_state_capture_sources(&next_state, data, active_kind_mask) != 0) {
            failure_code = -30;
            goto cleanup;
        }
        failure_stage = "state-write";
        if (step_state_write_atomic(state_output, &next_state, &optimizer) != 0) {
            failure_code = -31;
            goto cleanup;
        }
        {
            step_train_state_t committed;
            uint8_t digest[32];
            failure_stage = "generation-verify";
            if (step_state_verify_file(state_output, &committed) != 0 ||
                committed.step != next_state.step ||
                strcmp(committed.online_path, output_path) != 0 ||
                strcmp(committed.target_path, target_output) != 0 ||
                memcmp(committed.online_sha256, next_state.online_sha256, 32u) != 0 ||
                memcmp(committed.target_sha256, next_state.target_sha256, 32u) != 0 ||
                step_file_sha256(output_path, digest, &online_file_bytes) != 0 ||
                memcmp(digest, committed.online_sha256, 32u) != 0 ||
                step_file_sha256(target_output, digest, &target_file_bytes) != 0 ||
                memcmp(digest, committed.target_sha256, 32u) != 0) {
                failure_code = -32;
                goto cleanup;
            }
        }
        (void)step_prune_generation(config->candidate_path, optimizer.step);
        elapsed = step_now_seconds() - started;
        if (!(elapsed > 0.0)) elapsed = 1.0e-9;
        for (uint32_t i = 0u; i < count; ++i)
            printf("[CORE-TRAIN-DOMAIN] step=%llu domain=%s record=%llu loss=%.8g jepa=%.8g\n",
                (unsigned long long)optimizer.step,
                (const char *)step_report.task_names[i],
                (unsigned long long)step_report.record_ids[i],
                step_report.task_losses[i], step_report.jepa_losses[i]);
        printf("[CORE-TRAIN-CHECKPOINT] step=%llu tasks=%u elapsed_s=%.3f records_per_s=%.6f generation_bytes=%llu retained_generations<=2 online=%s target=%s state=%s\n",
            (unsigned long long)optimizer.step, (unsigned)count, elapsed,
            (double)count / elapsed,
            (unsigned long long)(online_file_bytes + target_file_bytes +
                STEP_STATE_HEADER_BYTES + STEP_STATE_FOOTER_BYTES +
                4u * optimizer.state_array_bytes),
            output_path, target_output, state_output);
        *out_report = step_report;
        ++completed_updates;
        resume_loaded = 1;
    }
    out_report->optimizer_step_before = first_step;
    out_report->optimizer_step_after = optimizer.step;
    out_report->completed_updates = completed_updates;
    out_report->completed_tasks = (uint32_t)plan_count;
    rc = 0;

cleanup:
    if (trainer && trainer->initialized &&
        trainer->state == AMA10_CORE_MT_TARGET_PENDING &&
        ama10_core_multitask_trainer_retry_target(trainer) != 0) {
        if (data) ama10_core_multitask_data_close(&data);
        free(host_payload);
        fprintf(stderr, "[CORE-MULTITASK-STEP] online apply succeeded; EMA target remains pending; preserving device state until process exit\n");
        return -14;
    }
    if (window_begun && trainer && trainer->initialized &&
        (trainer->state == AMA10_CORE_MT_ACCUMULATING ||
         trainer->state == AMA10_CORE_MT_FORWARD_PENDING))
        (void)ama10_core_multitask_trainer_abort(trainer);
    free(host_payload);
    if (data) ama10_core_multitask_data_close(&data);
    if (workspace_ready || workspace.ctx) step_workspace_destroy(&workspace);
    if (optimizer_ready) ama10_core_joint_optimizer_destroy(&optimizer);
    if (target_ready) ama10_core_device_weights_release(&ctx, &target);
    if (online_ready) ama10_core_device_weights_release(&ctx, &online);
    if (gemm_ready) ama10_ocl_kernels_destroy(&gemm);
    if (ctx_ready) ama10_ocl_destroy(&ctx);
    if (rc != 0) {
        (void)snprintf((char *)out_report->failure_stage,
            sizeof(out_report->failure_stage), "%s", failure_stage);
        out_report->failed_task_index = failed_task_index;
        out_report->failure_code = failure_code;
        fprintf(stderr, "[CORE-MULTITASK-STEP-DETAIL] stage=%s task_index=%u code=%d\n",
            failure_stage, (unsigned)failed_task_index, failure_code);
    }
    return rc;
}
