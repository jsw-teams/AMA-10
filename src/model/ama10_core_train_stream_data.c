#include "ama10_core_train_stream_data.h"

#include "ama10_sha256.h"

#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CORE_TRAIN_STREAM_SCAN_BYTES (64u * 1024u)

typedef struct {
    uint64_t file_offset;
    uint64_t byte_length;
    uint64_t record_id;
} core_train_record_index_t;

struct ama10_core_train_stream {
    FILE *file;
    char path[AMA10_CORE_TRAIN_STREAM_MAX_PATH];
    uint64_t file_bytes;
    uint64_t seed;
    uint64_t epoch;
    uint64_t rng_state;
    uint8_t source_sha256[32];
    uint8_t permutation_sha256[32];
    core_train_record_index_t *records;
    uint64_t *permutation;
    uint64_t record_count;
    uint64_t permutation_cursor;
    uint64_t token_cursor;
    uint32_t has_current_record;
    uint32_t record_boundary_pending;
    ama10_typed_sft_record_t parsed;
    uint64_t current_record_id;
    uint64_t current_record_offset;
    uint64_t current_record_bytes;
    uint8_t *raw_record;
    size_t raw_record_capacity;
    size_t segment_capacity;
    uint16_t *segment_ids;
    uint8_t *segment_mask;
    uint8_t *segment_boundaries;
    uint64_t *segment_record_ids;
    uint64_t *segment_file_offsets;
    uint64_t *segment_token_offsets;
};

static int ts_mul_size(size_t a, size_t b, size_t *out) {
    if (!out || (b != 0u && a > SIZE_MAX / b)) return -1;
    *out = a * b;
    return 0;
}

static void ts_store_u16_le(uint8_t out[2], uint16_t value) {
    out[0] = (uint8_t)value;
    out[1] = (uint8_t)(value >> 8);
}

static void ts_store_u64_le(uint8_t out[8], uint64_t value) {
    for (unsigned i = 0u; i < 8u; ++i)
        out[i] = (uint8_t)(value >> (8u * i));
}

static uint64_t ts_rng_next(uint64_t *state) {
    uint64_t value = *state;
    if (!value) value = UINT64_C(0x9e3779b97f4a7c15);
    value ^= value >> 12;
    value ^= value << 25;
    value ^= value >> 27;
    *state = value;
    return value * UINT64_C(0x2545f4914f6cdd1d);
}

static uint64_t ts_rng_bounded(uint64_t *state, uint64_t bound) {
    uint64_t value;
    uint64_t threshold;
    if (bound <= 1u) return 0u;
    threshold = (uint64_t)(0u - bound) % bound;
    do {
        value = ts_rng_next(state);
    } while (value < threshold);
    return value % bound;
}

static uint64_t ts_epoch_seed(uint64_t seed, uint64_t epoch) {
    uint64_t value = seed ^ (epoch + UINT64_C(0x9e3779b97f4a7c15));
    value += UINT64_C(0x9e3779b97f4a7c15);
    value = (value ^ (value >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
    value = (value ^ (value >> 27)) * UINT64_C(0x94d049bb133111eb);
    return value ^ (value >> 31);
}

static int ts_contains_ci(const char *text, const char *needle) {
    size_t needle_len;
    if (!text || !needle || !needle[0]) return 0;
    needle_len = strlen(needle);
    for (; *text; ++text) {
        size_t i;
        for (i = 0u; i < needle_len && text[i]; ++i) {
            char a = text[i], b = needle[i];
            if (a >= 'A' && a <= 'Z') a = (char)(a - 'A' + 'a');
            if (b >= 'A' && b <= 'Z') b = (char)(b - 'A' + 'a');
            if (a != b) break;
        }
        if (i == needle_len) return 1;
    }
    return 0;
}

static int ts_validate_train_path(const char *path) {
    const char *base;
    const char *slash, *backslash;
    if (!path || !path[0]) return -1;
    slash = strrchr(path, '/');
    backslash = strrchr(path, '\\');
    base = path;
    if (slash && slash + 1u > base) base = slash + 1u;
    if (backslash && backslash + 1u > base) base = backslash + 1u;
    if (!base[0] || !ts_contains_ci(base, "train") ||
        ts_contains_ci(base, "_val") || ts_contains_ci(base, "_test") ||
        ts_contains_ci(base, "sealed")) return -1;
    return 0;
}

static int ts_index_push(ama10_core_train_stream_t *stream,
                         size_t *capacity, uint64_t offset,
                         uint64_t length) {
    core_train_record_index_t *next;
    size_t new_capacity;
    if (!stream || !capacity || !length ||
        stream->record_count == UINT64_MAX ||
        stream->record_count >= (uint64_t)(SIZE_MAX / sizeof(*stream->records)))
        return -1;
    if ((size_t)stream->record_count == *capacity) {
        new_capacity = *capacity ? *capacity * 2u : 256u;
        if (new_capacity < *capacity ||
            new_capacity > SIZE_MAX / sizeof(*stream->records)) return -1;
        next = (core_train_record_index_t *)realloc(
            stream->records, new_capacity * sizeof(*stream->records));
        if (!next) return -2;
        stream->records = next;
        *capacity = new_capacity;
    }
    stream->records[stream->record_count].file_offset = offset;
    stream->records[stream->record_count].byte_length = length;
    stream->records[stream->record_count].record_id = stream->record_count;
    stream->record_count++;
    return 0;
}

static int ts_build_index(ama10_core_train_stream_t *stream) {
    uint8_t buffer[CORE_TRAIN_STREAM_SCAN_BYTES];
    ama10_sha256_ctx_t hash;
    uint64_t byte_position = 0u;
    uint64_t record_start = 0u;
    size_t record_capacity = 0u;
    int rc = 0;
    if (!stream || !stream->file || fseek(stream->file, 0L, SEEK_SET) != 0)
        return AMA10_CORE_TRAIN_STREAM_ERR_IO;
    ama10_sha256_init(&hash);
    for (;;) {
        size_t got = fread(buffer, 1u, sizeof(buffer), stream->file);
        if (got) {
            ama10_sha256_update(&hash, buffer, got);
            for (size_t i = 0u; i < got; ++i) {
                uint64_t at = byte_position + (uint64_t)i;
                if (buffer[i] == 0u) {
                    if (at > record_start) {
                        rc = ts_index_push(stream, &record_capacity,
                                           record_start, at - record_start);
                        if (rc != 0) break;
                    }
                    record_start = at + 1u;
                }
            }
            if (rc != 0) break;
            if (byte_position > UINT64_MAX - (uint64_t)got) {
                rc = -3;
                break;
            }
            byte_position += (uint64_t)got;
        }
        if (got < sizeof(buffer)) {
            if (ferror(stream->file)) rc = -4;
            break;
        }
    }
    if (rc == 0 && byte_position > record_start) {
        rc = ts_index_push(stream, &record_capacity,
                           record_start, byte_position - record_start);
        if (rc == -2) rc = -5;
        else if (rc != 0) rc = -3;
    }
    if (rc == 0) {
        ama10_sha256_final(&hash, stream->source_sha256);
        stream->file_bytes = byte_position;
        if (!stream->record_count) rc = -6;
    }
    if (fseek(stream->file, 0L, SEEK_SET) != 0 && rc == 0) rc = -4;
    if (rc == -2 || rc == -5)
        return AMA10_CORE_TRAIN_STREAM_ERR_MEMORY;
    if (rc == -3) return AMA10_CORE_TRAIN_STREAM_ERR_OVERFLOW;
    if (rc == -4) return AMA10_CORE_TRAIN_STREAM_ERR_IO;
    if (rc != 0) return AMA10_CORE_TRAIN_STREAM_ERR_FORMAT;
    return AMA10_CORE_TRAIN_STREAM_OK;
}

static int ts_permutation_digest(const uint64_t *order, uint64_t count,
                                 uint8_t out[32]) {
    ama10_sha256_ctx_t hash;
    uint8_t encoded[8];
    if ((!order && count) || !out) return -1;
    ama10_sha256_init(&hash);
    for (uint64_t i = 0u; i < count; ++i) {
        ts_store_u64_le(encoded, order[i]);
        ama10_sha256_update(&hash, encoded, sizeof(encoded));
    }
    ama10_sha256_final(&hash, out);
    return 0;
}

static int ts_make_permutation(ama10_core_train_stream_t *stream,
                               uint64_t epoch) {
    uint64_t state;
    uint64_t *next;
    if (!stream || !stream->record_count ||
        stream->record_count > (uint64_t)(SIZE_MAX / sizeof(*stream->permutation)))
        return AMA10_CORE_TRAIN_STREAM_ERR_OVERFLOW;
    next = (uint64_t *)realloc(stream->permutation,
        (size_t)stream->record_count * sizeof(*stream->permutation));
    if (!next) return AMA10_CORE_TRAIN_STREAM_ERR_MEMORY;
    stream->permutation = next;
    for (uint64_t i = 0u; i < stream->record_count; ++i)
        stream->permutation[i] = i;
    state = ts_epoch_seed(stream->seed, epoch);
    for (uint64_t i = stream->record_count; i > 1u; --i) {
        uint64_t j = ts_rng_bounded(&state, i);
        uint64_t temp = stream->permutation[i - 1u];
        stream->permutation[i - 1u] = stream->permutation[j];
        stream->permutation[j] = temp;
    }
    stream->rng_state = state;
    stream->epoch = epoch;
    stream->permutation_cursor = 0u;
    stream->token_cursor = 0u;
    stream->has_current_record = 0u;
    stream->record_boundary_pending = 0u;
    if (ts_permutation_digest(stream->permutation, stream->record_count,
                              stream->permutation_sha256) != 0)
        return AMA10_CORE_TRAIN_STREAM_ERR_MEMORY;
    return AMA10_CORE_TRAIN_STREAM_OK;
}

static void ts_release_current(ama10_core_train_stream_t *stream) {
    if (!stream) return;
    ama10_typed_sft_record_destroy(&stream->parsed);
    free(stream->raw_record);
    stream->raw_record = NULL;
    stream->raw_record_capacity = 0u;
    stream->has_current_record = 0u;
    stream->record_boundary_pending = 0u;
    stream->token_cursor = 0u;
    stream->current_record_id = 0u;
    stream->current_record_offset = 0u;
    stream->current_record_bytes = 0u;
}

static int ts_load_current(ama10_core_train_stream_t *stream) {
    uint64_t source_index;
    core_train_record_index_t *entry;
    uint8_t *raw;
    size_t length;
    int parsed;
    if (!stream || !stream->file || stream->has_current_record ||
        stream->permutation_cursor >= stream->record_count)
        return AMA10_CORE_TRAIN_STREAM_ERR_ARGUMENT;
    source_index = stream->permutation[stream->permutation_cursor];
    if (source_index >= stream->record_count)
        return AMA10_CORE_TRAIN_STREAM_ERR_CURSOR;
    entry = &stream->records[source_index];
    if (entry->byte_length > (uint64_t)SIZE_MAX ||
        entry->byte_length > (uint64_t)LONG_MAX ||
        entry->file_offset > (uint64_t)LONG_MAX)
        return AMA10_CORE_TRAIN_STREAM_ERR_OVERFLOW;
    length = (size_t)entry->byte_length;
    raw = (uint8_t *)malloc(length ? length : 1u);
    if (!raw) return AMA10_CORE_TRAIN_STREAM_ERR_MEMORY;
    if (fseek(stream->file, (long)entry->file_offset, SEEK_SET) != 0 ||
        fread(raw, 1u, length, stream->file) != length) {
        free(raw);
        return AMA10_CORE_TRAIN_STREAM_ERR_IO;
    }
    parsed = ama10_typed_sft_parse_record(raw, length, &stream->parsed);
    if (parsed != 1) {
        free(raw);
        return parsed == 0 ? AMA10_CORE_TRAIN_STREAM_ERR_FORMAT :
               AMA10_CORE_TRAIN_STREAM_ERR_MEMORY;
    }
    stream->raw_record = raw;
    stream->raw_record_capacity = length;
    stream->current_record_id = entry->record_id;
    stream->current_record_offset = entry->file_offset;
    stream->current_record_bytes = entry->byte_length;
    stream->token_cursor = 0u;
    stream->has_current_record = 1u;
    stream->record_boundary_pending = 0u;
    return AMA10_CORE_TRAIN_STREAM_OK;
}

static int ts_segment_reserve(ama10_core_train_stream_t *stream,
                              size_t capacity) {
    size_t ids_bytes, byte_bytes, meta_bytes;
    uint16_t *ids = NULL;
    uint8_t *mask = NULL, *boundary = NULL;
    uint64_t *record_ids = NULL, *file_offsets = NULL, *token_offsets = NULL;
    if (!stream || !capacity ||
        ts_mul_size(capacity, sizeof(uint16_t), &ids_bytes) != 0 ||
        ts_mul_size(capacity, sizeof(uint8_t), &byte_bytes) != 0 ||
        ts_mul_size(capacity, sizeof(uint64_t), &meta_bytes) != 0)
        return AMA10_CORE_TRAIN_STREAM_ERR_OVERFLOW;
    if (capacity <= stream->segment_capacity) return AMA10_CORE_TRAIN_STREAM_OK;
    ids = (uint16_t *)malloc(ids_bytes);
    mask = (uint8_t *)malloc(byte_bytes);
    boundary = (uint8_t *)malloc(byte_bytes);
    record_ids = (uint64_t *)malloc(meta_bytes);
    file_offsets = (uint64_t *)malloc(meta_bytes);
    token_offsets = (uint64_t *)malloc(meta_bytes);
    if (!ids || !mask || !boundary || !record_ids || !file_offsets || !token_offsets) {
        free(ids); free(mask); free(boundary);
        free(record_ids); free(file_offsets); free(token_offsets);
        return AMA10_CORE_TRAIN_STREAM_ERR_MEMORY;
    }
    free(stream->segment_ids); free(stream->segment_mask);
    free(stream->segment_boundaries); free(stream->segment_record_ids);
    free(stream->segment_file_offsets); free(stream->segment_token_offsets);
    stream->segment_ids = ids;
    stream->segment_mask = mask;
    stream->segment_boundaries = boundary;
    stream->segment_record_ids = record_ids;
    stream->segment_file_offsets = file_offsets;
    stream->segment_token_offsets = token_offsets;
    stream->segment_capacity = capacity;
    return AMA10_CORE_TRAIN_STREAM_OK;
}

int ama10_core_train_stream_open(
    ama10_core_train_stream_t **out_stream,
    const ama10_core_train_stream_config_t *config) {
    ama10_core_train_stream_t *stream;
    size_t path_length;
    long file_end;
    int rc;
    if (out_stream) *out_stream = NULL;
    if (!out_stream || !config || !config->path || !config->path[0])
        return AMA10_CORE_TRAIN_STREAM_ERR_ARGUMENT;
    if (ts_validate_train_path(config->path) != 0)
        return AMA10_CORE_TRAIN_STREAM_ERR_PATH;
    path_length = strlen(config->path);
    if (path_length >= AMA10_CORE_TRAIN_STREAM_MAX_PATH)
        return AMA10_CORE_TRAIN_STREAM_ERR_PATH;
    stream = (ama10_core_train_stream_t *)calloc(1u, sizeof(*stream));
    if (!stream) return AMA10_CORE_TRAIN_STREAM_ERR_MEMORY;
    memcpy(stream->path, config->path, path_length + 1u);
    stream->seed = config->seed;
    stream->file = fopen(config->path, "rb");
    if (!stream->file) {
        rc = AMA10_CORE_TRAIN_STREAM_ERR_OPEN;
        goto fail;
    }
    if (fseek(stream->file, 0L, SEEK_END) != 0 ||
        (file_end = ftell(stream->file)) < 0L ||
        fseek(stream->file, 0L, SEEK_SET) != 0) {
        rc = AMA10_CORE_TRAIN_STREAM_ERR_IO;
        goto fail;
    }
    if ((uint64_t)file_end > (uint64_t)LONG_MAX) {
        rc = AMA10_CORE_TRAIN_STREAM_ERR_OVERFLOW;
        goto fail;
    }
    rc = ts_build_index(stream);
    if (rc != AMA10_CORE_TRAIN_STREAM_OK) goto fail;
    rc = ts_make_permutation(stream, config->epoch);
    if (rc != AMA10_CORE_TRAIN_STREAM_OK) goto fail;
    *out_stream = stream;
    return AMA10_CORE_TRAIN_STREAM_OK;
fail:
    ama10_core_train_stream_close(&stream);
    return rc;
}

void ama10_core_train_stream_close(ama10_core_train_stream_t **stream_ptr) {
    ama10_core_train_stream_t *stream;
    if (!stream_ptr || !*stream_ptr) return;
    stream = *stream_ptr;
    if (stream->file) fclose(stream->file);
    ts_release_current(stream);
    free(stream->records);
    free(stream->permutation);
    free(stream->segment_ids); free(stream->segment_mask);
    free(stream->segment_boundaries); free(stream->segment_record_ids);
    free(stream->segment_file_offsets); free(stream->segment_token_offsets);
    memset(stream, 0, sizeof(*stream));
    free(stream);
    *stream_ptr = NULL;
}

int ama10_core_train_stream_get_info(
    const ama10_core_train_stream_t *stream,
    ama10_core_train_stream_info_t *out_info) {
    if (!stream || !out_info) return AMA10_CORE_TRAIN_STREAM_ERR_ARGUMENT;
    memset(out_info, 0, sizeof(*out_info));
    out_info->file_bytes = stream->file_bytes;
    out_info->record_count = stream->record_count;
    out_info->seed = stream->seed;
    out_info->epoch = stream->epoch;
    memcpy(out_info->source_sha256, stream->source_sha256, 32u);
    memcpy(out_info->permutation_sha256, stream->permutation_sha256, 32u);
    memcpy(out_info->path, stream->path, strlen(stream->path) + 1u);
    return AMA10_CORE_TRAIN_STREAM_OK;
}

int ama10_core_train_stream_get_cursor(
    const ama10_core_train_stream_t *stream,
    ama10_core_train_stream_cursor_t *out_cursor) {
    if (!stream || !out_cursor) return AMA10_CORE_TRAIN_STREAM_ERR_ARGUMENT;
    memset(out_cursor, 0, sizeof(*out_cursor));
    out_cursor->schema_version = AMA10_CORE_TRAIN_STREAM_CURSOR_SCHEMA;
    out_cursor->has_current_record = stream->has_current_record;
    out_cursor->record_boundary_pending = stream->record_boundary_pending;
    out_cursor->seed = stream->seed;
    out_cursor->epoch = stream->epoch;
    out_cursor->permutation_cursor = stream->permutation_cursor;
    out_cursor->token_cursor = stream->token_cursor;
    out_cursor->rng_state = stream->rng_state;
    out_cursor->record_count = stream->record_count;
    out_cursor->file_bytes = stream->file_bytes;
    memcpy(out_cursor->source_sha256, stream->source_sha256, 32u);
    memcpy(out_cursor->permutation_sha256, stream->permutation_sha256, 32u);
    return AMA10_CORE_TRAIN_STREAM_OK;
}

int ama10_core_train_stream_set_cursor(
    ama10_core_train_stream_t *stream,
    const ama10_core_train_stream_cursor_t *cursor) {
    int rc;
    uint8_t expected_permutation_sha[32];
    uint64_t expected_rng;
    if (!stream || !cursor ||
        cursor->schema_version != AMA10_CORE_TRAIN_STREAM_CURSOR_SCHEMA ||
        cursor->seed != stream->seed || cursor->record_count != stream->record_count ||
        cursor->file_bytes != stream->file_bytes ||
        memcmp(cursor->source_sha256, stream->source_sha256, 32u) != 0 ||
        cursor->permutation_cursor > stream->record_count ||
        cursor->has_current_record > 1u || cursor->record_boundary_pending > 1u)
        return AMA10_CORE_TRAIN_STREAM_ERR_CURSOR;
    ts_release_current(stream);
    rc = ts_make_permutation(stream, cursor->epoch);
    if (rc != AMA10_CORE_TRAIN_STREAM_OK) return rc;
    expected_rng = stream->rng_state;
    memcpy(expected_permutation_sha, stream->permutation_sha256, 32u);
    if (cursor->rng_state != expected_rng ||
        memcmp(cursor->permutation_sha256, expected_permutation_sha, 32u) != 0 ||
        (!cursor->has_current_record &&
         (cursor->token_cursor != 0u || cursor->record_boundary_pending != 0u)) ||
        (cursor->has_current_record &&
         cursor->permutation_cursor >= stream->record_count))
        return AMA10_CORE_TRAIN_STREAM_ERR_CURSOR;
    stream->permutation_cursor = cursor->permutation_cursor;
    if (cursor->has_current_record) {
        rc = ts_load_current(stream);
        if (rc != AMA10_CORE_TRAIN_STREAM_OK) return rc;
        if (cursor->token_cursor > stream->parsed.length ||
            (cursor->record_boundary_pending &&
             cursor->token_cursor != stream->parsed.length) ||
            (!cursor->record_boundary_pending &&
             cursor->token_cursor == stream->parsed.length)) {
            ts_release_current(stream);
            return AMA10_CORE_TRAIN_STREAM_ERR_CURSOR;
        }
        stream->token_cursor = cursor->token_cursor;
        stream->record_boundary_pending = cursor->record_boundary_pending;
    } else {
        stream->permutation_cursor = cursor->permutation_cursor;
    }
    return AMA10_CORE_TRAIN_STREAM_OK;
}

int ama10_core_train_stream_reset_epoch(
    ama10_core_train_stream_t *stream, uint64_t epoch) {
    if (!stream) return AMA10_CORE_TRAIN_STREAM_ERR_ARGUMENT;
    ts_release_current(stream);
    return ts_make_permutation(stream, epoch);
}

int ama10_core_train_stream_next_segment(
    ama10_core_train_stream_t *stream, size_t capacity,
    ama10_core_train_stream_segment_t *out_segment) {
    size_t written = 0u;
    int rc;
    if (!stream || !out_segment || !capacity)
        return AMA10_CORE_TRAIN_STREAM_ERR_ARGUMENT;
    memset(out_segment, 0, sizeof(*out_segment));
    rc = ts_segment_reserve(stream, capacity);
    if (rc != AMA10_CORE_TRAIN_STREAM_OK) return rc;
    while (written < capacity) {
        if (!stream->has_current_record) {
            if (stream->permutation_cursor >= stream->record_count) break;
            rc = ts_load_current(stream);
            if (rc != AMA10_CORE_TRAIN_STREAM_OK) return rc;
        }
        if (stream->token_cursor < stream->parsed.length) {
            size_t token = (size_t)stream->token_cursor;
            stream->segment_ids[written] = stream->parsed.ids[token];
            stream->segment_mask[written] = stream->parsed.assistant_target[token];
            stream->segment_boundaries[written] = 0u;
            stream->segment_record_ids[written] = stream->current_record_id;
            stream->segment_file_offsets[written] = stream->current_record_offset;
            stream->segment_token_offsets[written] = stream->token_cursor;
            stream->token_cursor++;
            if (stream->token_cursor == stream->parsed.length)
                stream->record_boundary_pending = 1u;
            written++;
            continue;
        }
        if (!stream->record_boundary_pending) {
            return AMA10_CORE_TRAIN_STREAM_ERR_CURSOR;
        }
        stream->segment_ids[written] = AMA10_TOK_EOS;
        stream->segment_mask[written] = 0u;
        stream->segment_boundaries[written] = 1u;
        stream->segment_record_ids[written] = stream->current_record_id;
        stream->segment_file_offsets[written] =
            stream->current_record_offset + stream->current_record_bytes;
        stream->segment_token_offsets[written] = (uint64_t)stream->parsed.length;
        written++;
        ts_release_current(stream);
        stream->permutation_cursor++;
    }
    out_segment->ids = stream->segment_ids;
    out_segment->assistant_target = stream->segment_mask;
    out_segment->record_boundary = stream->segment_boundaries;
    out_segment->record_ids = stream->segment_record_ids;
    out_segment->record_file_offsets = stream->segment_file_offsets;
    out_segment->record_token_offsets = stream->segment_token_offsets;
    out_segment->count = written;
    return written ? AMA10_CORE_TRAIN_STREAM_OK : AMA10_CORE_TRAIN_STREAM_END;
}

static void ts_hash_event(ama10_sha256_ctx_t *hash, uint16_t id,
                          uint8_t mask, uint8_t boundary,
                          uint64_t record_id, uint64_t file_offset,
                          uint64_t token_offset) {
    uint8_t bytes[28];
    ts_store_u16_le(bytes, id);
    bytes[2] = mask;
    bytes[3] = boundary;
    ts_store_u64_le(bytes + 4u, record_id);
    ts_store_u64_le(bytes + 12u, file_offset);
    ts_store_u64_le(bytes + 20u, token_offset);
    ama10_sha256_update(hash, bytes, sizeof(bytes));
}

static int ts_direct_hash_records(ama10_core_train_stream_t *stream,
                                  uint64_t count, uint8_t digest[32]) {
    ama10_sha256_ctx_t hash;
    if (!stream || !digest || count > stream->record_count) return -1;
    ama10_sha256_init(&hash);
    for (uint64_t i = 0u; i < count; ++i) {
        uint64_t source_index = stream->permutation[i];
        const core_train_record_index_t *entry;
        uint8_t *raw;
        ama10_typed_sft_record_t parsed;
        int rc;
        if (source_index >= stream->record_count) return -1;
        entry = &stream->records[source_index];
        if (entry->byte_length > (uint64_t)SIZE_MAX ||
            entry->file_offset > (uint64_t)LONG_MAX) return -1;
        raw = (uint8_t *)malloc((size_t)entry->byte_length);
        if (!raw) return -2;
        if (fseek(stream->file, (long)entry->file_offset, SEEK_SET) != 0 ||
            fread(raw, 1u, (size_t)entry->byte_length, stream->file) !=
                (size_t)entry->byte_length) {
            free(raw);
            return -3;
        }
        rc = ama10_typed_sft_parse_record(raw, (size_t)entry->byte_length,
                                         &parsed);
        free(raw);
        if (rc != 1) return rc == -1 ? -2 : -4;
        for (size_t token = 0u; token < parsed.length; ++token)
            ts_hash_event(&hash, parsed.ids[token], parsed.assistant_target[token],
                0u, entry->record_id, entry->file_offset, (uint64_t)token);
        ts_hash_event(&hash, AMA10_TOK_EOS, 0u, 1u, entry->record_id,
            entry->file_offset + entry->byte_length,
            (uint64_t)parsed.length);
        ama10_typed_sft_record_destroy(&parsed);
    }
    ama10_sha256_final(&hash, digest);
    return 0;
}

static int ts_stream_hash_records(ama10_core_train_stream_t *stream,
                                  uint64_t record_count,
                                  uint8_t digest[32]) {
    ama10_sha256_ctx_t hash;
    uint64_t boundaries = 0u;
    if (!stream || !digest || record_count > stream->record_count)
        return -1;
    ama10_sha256_init(&hash);
    while (boundaries < record_count) {
        ama10_core_train_stream_segment_t segment;
        int rc = ama10_core_train_stream_next_segment(stream, 37u, &segment);
        if (rc != AMA10_CORE_TRAIN_STREAM_OK) return -2;
        for (size_t i = 0u; i < segment.count && boundaries < record_count; ++i) {
            ts_hash_event(&hash, segment.ids[i], segment.assistant_target[i],
                segment.record_boundary[i], segment.record_ids[i],
                segment.record_file_offsets[i], segment.record_token_offsets[i]);
            if (segment.record_boundary[i]) boundaries++;
        }
    }
    ama10_sha256_final(&hash, digest);
    return 0;
}

static int ts_segments_equal(const ama10_core_train_stream_segment_t *a,
                             const ama10_core_train_stream_segment_t *b) {
    size_t count;
    if (!a || !b || a->count != b->count) return 0;
    count = a->count;
    return memcmp(a->ids, b->ids, count * sizeof(a->ids[0])) == 0 &&
           memcmp(a->assistant_target, b->assistant_target, count) == 0 &&
           memcmp(a->record_boundary, b->record_boundary, count) == 0 &&
           memcmp(a->record_ids, b->record_ids,
                  count * sizeof(a->record_ids[0])) == 0 &&
           memcmp(a->record_file_offsets, b->record_file_offsets,
                  count * sizeof(a->record_file_offsets[0])) == 0 &&
           memcmp(a->record_token_offsets, b->record_token_offsets,
                  count * sizeof(a->record_token_offsets[0])) == 0;
}

int ama10_core_train_stream_self_test(const char *train_path,
                                     uint64_t seed,
                                     uint64_t records_to_check) {
    ama10_core_train_stream_t *reference = NULL, *resume = NULL;
    ama10_core_train_stream_config_t config;
    ama10_core_train_stream_cursor_t cursor, changed_cursor;
    ama10_core_train_stream_segment_t segment_a, segment_b;
    uint8_t direct_hash[32], stream_hash[32];
    uint64_t checked;
    int rc = 1;
    memset(&config, 0, sizeof(config));
    config.path = train_path;
    config.seed = seed;
    config.epoch = 0u;
    if (ts_validate_train_path("runs/p4/shards/v3_c007_val_bytes.bin") == 0 ||
        ts_validate_train_path("runs/p4/shards/v3_c007_test_bytes.bin") == 0 ||
        ts_validate_train_path("runs/p4/shards/sealed_train_bytes.bin") == 0)
        goto done;
    if (ama10_core_train_stream_open(&reference, &config) !=
        AMA10_CORE_TRAIN_STREAM_OK) goto done;
    checked = records_to_check ? records_to_check : reference->record_count;
    if (checked > reference->record_count) checked = reference->record_count;
    if (!checked || ts_direct_hash_records(reference, checked, direct_hash) != 0)
        goto done;
    if (ts_make_permutation(reference, config.epoch) !=
        AMA10_CORE_TRAIN_STREAM_OK ||
        ts_stream_hash_records(reference, checked, stream_hash) != 0 ||
        memcmp(direct_hash, stream_hash, 32u) != 0) goto done;

    if (ama10_core_train_stream_reset_epoch(reference, config.epoch) !=
        AMA10_CORE_TRAIN_STREAM_OK) goto done;
    if (ama10_core_train_stream_next_segment(reference, 19u, &segment_a) !=
        AMA10_CORE_TRAIN_STREAM_OK) goto done;
    if (ama10_core_train_stream_get_cursor(reference, &cursor) !=
        AMA10_CORE_TRAIN_STREAM_OK) goto done;
    if (ama10_core_train_stream_next_segment(reference, 53u, &segment_a) !=
        AMA10_CORE_TRAIN_STREAM_OK) goto done;
    if (ama10_core_train_stream_open(&resume, &config) !=
        AMA10_CORE_TRAIN_STREAM_OK ||
        ama10_core_train_stream_set_cursor(resume, &cursor) !=
        AMA10_CORE_TRAIN_STREAM_OK ||
        ama10_core_train_stream_next_segment(resume, 53u, &segment_b) !=
        AMA10_CORE_TRAIN_STREAM_OK || !ts_segments_equal(&segment_a, &segment_b))
        goto done;
    changed_cursor = cursor;
    changed_cursor.source_sha256[0] ^= 1u;
    if (ama10_core_train_stream_set_cursor(resume, &changed_cursor) ==
        AMA10_CORE_TRAIN_STREAM_OK) goto done;
    rc = 0;
done:
    ama10_core_train_stream_close(&reference);
    ama10_core_train_stream_close(&resume);
    return rc;
}
