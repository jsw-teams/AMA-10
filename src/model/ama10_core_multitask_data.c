#include "ama10_core_multitask_data.h"
#include "ama10_sha256.h"

#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CORE_DATA_TEXT_MAGIC UINT32_C(0x31314d41)
#define CORE_DATA_HEADER_BYTES 24u
#define CORE_DATA_RGB224_BYTES ((size_t)224u * 224u * 3u)
#define CORE_DATA_RGB64_FRAME_BYTES ((size_t)64u * 64u * 3u)
#define CORE_DATA_HASH_CHUNK (1024u * 1024u)

typedef struct {
    FILE *file;
    uint32_t train_count;
    uint32_t heldout_count;
    uint32_t capacity;
    uint32_t cursor;
    uint64_t epoch;
    uint32_t *order;
    size_t record_bytes;
    uint64_t file_bytes;
    ama10_core_data_info_t info;
} core_data_file_t;

typedef struct {
    core_data_file_t base;
    FILE *aux_file;
    uint32_t width;
    uint32_t source_rows[2];
    uint8_t *raw_row;
    uint16_t *ids;
    uint8_t *mask;
    uint64_t ids_offset[2];
    uint64_t mask_offset[2];
} core_text_t;

typedef struct {
    core_data_file_t base;
    ama10_jepa_v224_sampler_t *sampler;
    ama10_jepa_v224_info_t pack_info;
    ama10_jepa_v224_pair_t pair;
} core_image_t;

typedef struct {
    core_data_file_t base;
    uint32_t max_frames;
    uint32_t mel_width;
    uint32_t text_capacity;
    uint32_t valid_frames;
    uint32_t speaker_id;
    uint8_t *text;
    uint8_t *raw_mel;
    float *mel;
} core_audio_t;

typedef struct {
    core_data_file_t base;
    uint32_t fixed_frames;
    uint32_t mel_width;
    uint32_t fft_bins;
    uint32_t valid_frames;
    size_t mel_values;
    size_t fft_values;
    uint8_t *raw_floats;
    float *mel;
    float *log_magnitude;
    float *phase_cos;
    float *phase_sin;
} core_tts_t;

typedef struct {
    core_data_file_t base;
    uint32_t frames;
    uint32_t height;
    uint32_t width;
    uint32_t channels;
    float parameters[4];
    uint8_t *raw_states;
    float *states;
    uint8_t *rgb;
} core_video_t;

typedef struct {
    core_data_file_t base;
    FILE *shard_file[2];
    uint64_t shard_bytes[2];
    uint64_t shard_windows[2];
    uint32_t shard_id[2];
    uint8_t raw[AMA10_CORE_RAW_TEXT_WINDOW_BYTES];
    uint16_t *ids;
    uint8_t *mask;
} core_raw_text_t;

struct ama10_core_multitask_data {
    core_text_t text;
    core_image_t image;
    core_audio_t audio;
    core_tts_t tts;
    core_video_t video;
    core_raw_text_t raw_text;
    uint64_t sampler_seed;
    int initialized;
};

static uint32_t core_data_u32le(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static uint16_t core_data_u16le(const uint8_t *p) {
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}

static int core_data_mul_u64(uint64_t a, uint64_t b, uint64_t *out) {
    if (!out || (b != 0u && a > UINT64_MAX / b)) return -1;
    *out = a * b;
    return 0;
}

static int core_data_add_u64(uint64_t a, uint64_t b, uint64_t *out) {
    if (!out || a > UINT64_MAX - b) return -1;
    *out = a + b;
    return 0;
}

static int core_data_mul_size(size_t a, size_t b, size_t *out) {
    if (!out || (b != 0u && a > SIZE_MAX / b)) return -1;
    *out = a * b;
    return 0;
}

static int core_data_file_size(FILE *file, uint64_t *out_size) {
    long end;
    if (!file || !out_size || fseek(file, 0L, SEEK_END) != 0 ||
        (end = ftell(file)) < 0L || fseek(file, 0L, SEEK_SET) != 0)
        return -1;
    *out_size = (uint64_t)(unsigned long)end;
    return 0;
}

static int core_data_seek(FILE *file, uint64_t offset) {
    if (!file || offset > (uint64_t)LONG_MAX) return -1;
    return fseek(file, (long)offset, SEEK_SET) == 0 ? 0 : -1;
}

static int core_data_file_sha(FILE *file, uint8_t out[32]) {
    uint8_t *buffer;
    ama10_sha256_ctx_t sha;
    if (!file || !out || fseek(file, 0L, SEEK_SET) != 0) return -1;
    buffer = (uint8_t *)malloc(CORE_DATA_HASH_CHUNK);
    if (!buffer) return -2;
    ama10_sha256_init(&sha);
    for (;;) {
        size_t got = fread(buffer, 1u, CORE_DATA_HASH_CHUNK, file);
        if (got) ama10_sha256_update(&sha, buffer, got);
        if (got < CORE_DATA_HASH_CHUNK) {
            if (ferror(file)) {
                free(buffer);
                return -3;
            }
            break;
        }
    }
    ama10_sha256_final(&sha, out);
    free(buffer);
    return fseek(file, 0L, SEEK_SET) == 0 ? 0 : -4;
}

static uint64_t core_data_rng_next(uint64_t *state) {
    uint64_t x = *state;
    if (!x) x = UINT64_C(0x9e3779b97f4a7c15);
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    return x * UINT64_C(0x2545f4914f6cdd1d);
}

static int core_data_order_init(core_data_file_t *base, uint64_t seed,
                                uint64_t epoch) {
    uint64_t state;
    if (!base || !base->train_count) return -1;
    if (!base->order) {
        base->order = (uint32_t *)malloc((size_t)base->train_count * sizeof(uint32_t));
        if (!base->order) return -2;
    }
    for (uint32_t i = 0u; i < base->train_count; ++i) base->order[i] = i;
    state = seed ^ (epoch + UINT64_C(0x9e3779b97f4a7c15));
    for (uint32_t i = base->train_count; i > 1u; --i) {
        uint32_t j = (uint32_t)(core_data_rng_next(&state) % i);
        uint32_t tmp = base->order[i - 1u];
        base->order[i - 1u] = base->order[j];
        base->order[j] = tmp;
    }
    base->cursor = 0u;
    base->epoch = epoch;
    return 0;
}

static void core_data_store_u64le(uint8_t out[8], uint64_t value);

static int core_data_init_file(core_data_file_t *base, const char *path,
                               ama10_core_data_kind_t kind,
                               uint32_t schema_version,
                               uint32_t train_count,
                               uint32_t heldout_count,
                               size_t record_bytes,
                               uint64_t expected_bytes) {
    size_t path_len;
    uint64_t actual;
    if (!base || !path || !path[0] || !train_count || !record_bytes ||
        !expected_bytes || (path_len = strlen(path)) >= sizeof(base->info.source_path))
        return AMA10_CORE_DATA_ERR_ARGUMENT;
    base->file = fopen(path, "rb");
    if (!base->file) return AMA10_CORE_DATA_ERR_OPEN;
    if (core_data_file_size(base->file, &actual) != 0 || actual != expected_bytes) {
        fclose(base->file);
        base->file = NULL;
        return AMA10_CORE_DATA_ERR_FORMAT;
    }
    if (core_data_file_sha(base->file, base->info.source_sha256) != 0) {
        fclose(base->file);
        base->file = NULL;
        return AMA10_CORE_DATA_ERR_IO;
    }
    base->train_count = train_count;
    base->heldout_count = heldout_count;
    base->capacity = train_count;
    base->record_bytes = record_bytes;
    base->file_bytes = actual;
    base->info.kind = kind;
    base->info.schema_version = schema_version;
    base->info.train_count = train_count;
    base->info.heldout_count = heldout_count;
    base->info.eligible_train_count = train_count;
    base->info.file_bytes = actual;
    memcpy(base->info.source_path, path, path_len + 1u);
    base->info.source_count = 1u;
    base->info.source_file_bytes[0] = actual;
    memcpy(base->info.source_paths[0], path, path_len + 1u);
    memcpy(base->info.source_sha256_parts[0], base->info.source_sha256, 32u);
    memcpy(base->info.source_revision, "local-file-sha256", sizeof("local-file-sha256"));
    return AMA10_CORE_DATA_OK;
}

static void core_data_file_close(core_data_file_t *base) {
    if (!base) return;
    if (base->file) fclose(base->file);
    free(base->order);
    memset(base, 0, sizeof(*base));
}

static int core_data_read_f32le(FILE *file, float *out, size_t count,
                                uint8_t *scratch, size_t scratch_bytes) {
    size_t bytes;
    if (!file || (!out && count) || !scratch ||
        core_data_mul_size(count, 4u, &bytes) != 0 || bytes > scratch_bytes ||
        fread(scratch, 1u, bytes, file) != bytes) return -1;
    for (size_t i = 0u; i < count; ++i) {
        uint32_t bits = core_data_u32le(scratch + i * 4u);
        memcpy(out + i, &bits, sizeof(bits));
        if (!isfinite(out[i])) return -2;
    }
    return 0;
}

static int core_data_open_text(core_text_t *text, const char *path,
                               const char *aux_path, uint64_t seed) {
    uint8_t header[12], length_le[8];
    uint32_t rows[2] = {0u, 0u}, width = 0u;
    uint64_t ids_bytes[2] = {0u, 0u}, file_bytes[2] = {0u, 0u};
    uint64_t total_rows, total_file_bytes;
    size_t row_ids_bytes, row_bytes;
    ama10_sha256_ctx_t aggregate_sha;
    int source_path_length;
    int rc;
    if (!text || !path || !path[0] || (aux_path && !aux_path[0]) ||
        (aux_path && strcmp(path, aux_path) == 0))
        return AMA10_CORE_DATA_ERR_ARGUMENT;
    memset(text, 0, sizeof(*text));
    text->base.file = fopen(path, "rb");
    if (!text->base.file) return AMA10_CORE_DATA_ERR_OPEN;
    if (fread(header, 1u, sizeof(header), text->base.file) != sizeof(header) ||
        core_data_u32le(header) != CORE_DATA_TEXT_MAGIC) {
        rc = AMA10_CORE_DATA_ERR_FORMAT;
        goto fail;
    }
    rows[0] = core_data_u32le(header + 4u);
    width = core_data_u32le(header + 8u);
    if (!rows[0] || width < 2u || width > 65536u ||
        core_data_mul_u64(rows[0], width, &total_rows) != 0 ||
        core_data_mul_u64(total_rows, 2u, &ids_bytes[0]) != 0 ||
        core_data_mul_u64(total_rows, 3u, &file_bytes[0]) != 0 ||
        core_data_add_u64(file_bytes[0], 12u, &file_bytes[0]) != 0 ||
        core_data_mul_size(width, 2u, &row_ids_bytes) != 0 ||
        core_data_mul_size(width, 3u, &row_bytes) != 0) {
        rc = AMA10_CORE_DATA_ERR_FORMAT;
        goto fail;
    }
    if (core_data_file_size(text->base.file, &total_file_bytes) != 0 ||
        total_file_bytes != file_bytes[0] ||
        fseek(text->base.file, 0L, SEEK_SET) != 0) {
        rc = AMA10_CORE_DATA_ERR_FORMAT;
        goto fail;
    }
    fclose(text->base.file);
    text->base.file = NULL;
    rc = core_data_init_file(&text->base, path, AMA10_CORE_DATA_TEXT, 1u,
                             rows[0], 0u, row_bytes, file_bytes[0]);
    if (rc != AMA10_CORE_DATA_OK) goto fail;
    text->source_rows[0] = rows[0];
    text->ids_offset[0] = 12u;
    text->mask_offset[0] = 12u + ids_bytes[0];
    total_rows = rows[0];
    total_file_bytes = file_bytes[0];
    if (aux_path) {
        text->aux_file = fopen(aux_path, "rb");
        if (!text->aux_file) {
            rc = AMA10_CORE_DATA_ERR_OPEN;
            goto fail;
        }
        if (fread(header, 1u, sizeof(header), text->aux_file) != sizeof(header) ||
            core_data_u32le(header) != CORE_DATA_TEXT_MAGIC) {
            rc = AMA10_CORE_DATA_ERR_FORMAT;
            goto fail;
        }
        rows[1] = core_data_u32le(header + 4u);
        if (!rows[1] || core_data_u32le(header + 8u) != width ||
            core_data_mul_u64(rows[1], width, &total_rows) != 0 ||
            core_data_mul_u64(total_rows, 2u, &ids_bytes[1]) != 0 ||
            core_data_mul_u64(total_rows, 3u, &file_bytes[1]) != 0 ||
            core_data_add_u64(file_bytes[1], 12u, &file_bytes[1]) != 0 ||
            core_data_file_size(text->aux_file, &total_rows) != 0 ||
            total_rows != file_bytes[1] ||
            core_data_file_sha(text->aux_file,
                text->base.info.source_sha256_parts[1]) != 0 ||
            fseek(text->aux_file, 0L, SEEK_SET) != 0) {
            rc = AMA10_CORE_DATA_ERR_FORMAT;
            goto fail;
        }
        if ((uint64_t)rows[1] > UINT32_MAX - rows[0] ||
            file_bytes[1] > UINT64_MAX - total_file_bytes ||
            strlen(aux_path) >= sizeof(text->base.info.source_paths[1])) {
            rc = AMA10_CORE_DATA_ERR_FORMAT;
            goto fail;
        }
        text->source_rows[1] = rows[1];
        text->ids_offset[1] = 12u;
        text->mask_offset[1] = 12u + ids_bytes[1];
        total_file_bytes += file_bytes[1];
        total_rows = (uint64_t)rows[0] + rows[1];
        memcpy(text->base.info.source_paths[1], aux_path,
               strlen(aux_path) + 1u);
        text->base.info.source_file_bytes[1] = file_bytes[1];
        text->base.info.source_count = 2u;
        source_path_length = snprintf(text->base.info.source_path,
            sizeof(text->base.info.source_path), "%s|%s", path, aux_path);
        if (source_path_length < 0 ||
            (size_t)source_path_length >=
                sizeof(text->base.info.source_path)) {
            rc = AMA10_CORE_DATA_ERR_ARGUMENT;
            goto fail;
        }
        ama10_sha256_init(&aggregate_sha);
        for (size_t s = 0u; s < 2u; ++s) {
            ama10_sha256_update(&aggregate_sha,
                text->base.info.source_sha256_parts[s], 32u);
            core_data_store_u64le(length_le, file_bytes[s]);
            ama10_sha256_update(&aggregate_sha, length_le, sizeof(length_le));
        }
        ama10_sha256_final(&aggregate_sha, text->base.info.source_sha256);
    }
    text->width = width;
    text->base.train_count = (uint32_t)total_rows;
    text->base.capacity = (uint32_t)total_rows;
    text->base.heldout_count = 0u;
    text->base.file_bytes = total_file_bytes;
    text->base.info.train_count = total_rows;
    text->base.info.heldout_count = 0u;
    text->base.info.eligible_train_count = total_rows;
    text->base.info.file_bytes = total_file_bytes;
    text->base.info.sequence_or_frame_capacity = width;
    text->base.info.feature_width = width;
    text->raw_row = (uint8_t *)malloc(row_ids_bytes);
    text->ids = (uint16_t *)malloc((size_t)width * sizeof(uint16_t));
    text->mask = (uint8_t *)malloc((size_t)width);
    if (!text->raw_row || !text->ids || !text->mask) {
        rc = AMA10_CORE_DATA_ERR_MEMORY;
        goto fail;
    }
    if (core_data_order_init(&text->base, seed, 0u) != 0) {
        rc = AMA10_CORE_DATA_ERR_MEMORY;
        goto fail;
    }
    return AMA10_CORE_DATA_OK;
fail:
    core_data_file_close(&text->base);
    if (text->aux_file) fclose(text->aux_file);
    free(text->raw_row);
    free(text->ids);
    free(text->mask);
    memset(text, 0, sizeof(*text));
    return rc;
}

static int core_data_open_image(core_image_t *image, const char *path,
                                uint64_t seed) {
    int rc;
    if (!image || !path) return AMA10_CORE_DATA_ERR_ARGUMENT;
    memset(image, 0, sizeof(*image));
    if (ama10_jepa_v224_open(&image->sampler, path, seed,
                              &image->pack_info) != 0)
        return AMA10_CORE_DATA_ERR_FORMAT;
    image->base.train_count = image->pack_info.train_count;
    image->base.heldout_count = image->pack_info.heldout_count;
    image->base.capacity = image->pack_info.eligible_train_count;
    image->base.file_bytes = image->pack_info.file_bytes;
    image->base.record_bytes = (size_t)image->pack_info.record_bytes;
    image->base.info.kind = AMA10_CORE_DATA_IMAGE;
    image->base.info.schema_version = AMA10_JEPA_V224_SCHEMA_VERSION;
    image->base.info.train_count = image->pack_info.train_count;
    image->base.info.heldout_count = image->pack_info.heldout_count;
    image->base.info.eligible_train_count = image->pack_info.eligible_train_count;
    image->base.info.file_bytes = image->pack_info.file_bytes;
    image->base.info.sequence_or_frame_capacity = AMA10_JEPA_V224_CAPTION_BYTES;
    image->base.info.feature_width = 3u;
    image->base.info.height = AMA10_JEPA_V224_HEIGHT;
    image->base.info.width = AMA10_JEPA_V224_WIDTH;
    image->base.info.channels = 3u;
    memcpy(image->base.info.source_sha256, image->pack_info.pack_sha256, 32u);
    if (strlen(path) >= sizeof(image->base.info.source_path)) {
        ama10_jepa_v224_close(&image->sampler);
        return AMA10_CORE_DATA_ERR_ARGUMENT;
    }
    memcpy(image->base.info.source_path, path, strlen(path) + 1u);
    image->base.info.source_count = 1u;
    image->base.info.source_file_bytes[0] = image->pack_info.file_bytes;
    memcpy(image->base.info.source_paths[0], path, strlen(path) + 1u);
    memcpy(image->base.info.source_sha256_parts[0],
           image->pack_info.pack_sha256, 32u);
    memcpy(image->base.info.source_revision, "local-file-sha256",
           sizeof("local-file-sha256"));
    if (image->base.capacity == 0u ||
        (rc = ama10_jepa_v224_reset_epoch(image->sampler, 0u)) != 0) {
        ama10_jepa_v224_close(&image->sampler);
        memset(&image->base, 0, sizeof(image->base));
        return AMA10_CORE_DATA_ERR_FORMAT;
    }
    return AMA10_CORE_DATA_OK;
}

static int core_data_open_audio(core_audio_t *audio, const char *path,
                                uint64_t seed) {
    uint8_t header[24];
    uint32_t rows, tests, max_frames, mel_width, text_capacity;
    uint64_t record_bytes, records, payload, expected;
    size_t mel_count, mel_bytes;
    int rc;
    if (!audio || !path) return AMA10_CORE_DATA_ERR_ARGUMENT;
    memset(audio, 0, sizeof(*audio));
    audio->base.file = fopen(path, "rb");
    if (!audio->base.file) return AMA10_CORE_DATA_ERR_OPEN;
    if (fread(header, 1u, sizeof(header), audio->base.file) != sizeof(header) ||
        memcmp(header, "A80S", 4u) != 0) {
        rc = AMA10_CORE_DATA_ERR_FORMAT;
        goto fail;
    }
    rows = core_data_u32le(header + 4u);
    tests = core_data_u32le(header + 8u);
    max_frames = core_data_u32le(header + 12u);
    mel_width = core_data_u32le(header + 16u);
    text_capacity = core_data_u32le(header + 20u);
    if (!rows || !max_frames || mel_width != 80u || text_capacity < 2u ||
        core_data_mul_u64(max_frames, mel_width, &payload) != 0 ||
        core_data_mul_u64(payload, 4u, &payload) != 0 ||
        core_data_add_u64(payload, 8u + text_capacity, &record_bytes) != 0 ||
        core_data_add_u64(rows, tests, &records) != 0 ||
        core_data_mul_u64(records, record_bytes, &expected) != 0 ||
        core_data_add_u64(expected, 24u, &expected) != 0 ||
        core_data_mul_size(max_frames, mel_width, &mel_count) != 0 ||
        core_data_mul_size(mel_count, sizeof(float), &mel_bytes) != 0) {
        rc = AMA10_CORE_DATA_ERR_FORMAT;
        goto fail;
    }
    if (fseek(audio->base.file, 0L, SEEK_SET) != 0) {
        rc = AMA10_CORE_DATA_ERR_IO;
        goto fail;
    }
    fclose(audio->base.file);
    audio->base.file = NULL;
    rc = core_data_init_file(&audio->base, path, AMA10_CORE_DATA_AUDIO, 1u,
                             rows, tests, (size_t)record_bytes, expected);
    if (rc != AMA10_CORE_DATA_OK) goto fail;
    audio->max_frames = max_frames;
    audio->mel_width = mel_width;
    audio->text_capacity = text_capacity;
    audio->text = (uint8_t *)malloc(text_capacity);
    audio->raw_mel = (uint8_t *)malloc(mel_bytes);
    audio->mel = (float *)malloc(mel_bytes);
    if (!audio->text || !audio->raw_mel || !audio->mel) {
        rc = AMA10_CORE_DATA_ERR_MEMORY;
        goto fail;
    }
    audio->base.info.sequence_or_frame_capacity = max_frames;
    audio->base.info.feature_width = mel_width;
    if (core_data_order_init(&audio->base, seed, 0u) != 0) {
        rc = AMA10_CORE_DATA_ERR_MEMORY;
        goto fail;
    }
    return AMA10_CORE_DATA_OK;
fail:
    core_data_file_close(&audio->base);
    free(audio->text);
    free(audio->raw_mel);
    free(audio->mel);
    memset(audio, 0, sizeof(*audio));
    return rc;
}

static int core_data_open_tts(core_tts_t *tts, const char *path,
                              uint64_t seed) {
    uint8_t header[24];
    uint32_t rows, tests, frames, mel_width, fft_bins;
    uint64_t record_bytes, records, expected;
    size_t mel_count, fft_count, total_count, scratch_bytes;
    int rc;
    if (!tts || !path) return AMA10_CORE_DATA_ERR_ARGUMENT;
    memset(tts, 0, sizeof(*tts));
    tts->base.file = fopen(path, "rb");
    if (!tts->base.file) return AMA10_CORE_DATA_ERR_OPEN;
    if (fread(header, 1u, sizeof(header), tts->base.file) != sizeof(header) ||
        memcmp(header, "VOCO", 4u) != 0) {
        rc = AMA10_CORE_DATA_ERR_FORMAT;
        goto fail;
    }
    rows = core_data_u32le(header + 4u);
    tests = core_data_u32le(header + 8u);
    frames = core_data_u32le(header + 12u);
    mel_width = core_data_u32le(header + 16u);
    fft_bins = core_data_u32le(header + 20u);
    if (!rows || !frames || mel_width != 80u || !fft_bins) {
        rc = AMA10_CORE_DATA_ERR_FORMAT;
        goto fail;
    }
    if (core_data_mul_u64(fft_bins, 3u, &record_bytes) != 0 ||
        core_data_add_u64(record_bytes, mel_width, &record_bytes) != 0 ||
        core_data_mul_u64(record_bytes, frames, &record_bytes) != 0 ||
        core_data_mul_u64(record_bytes, 4u, &record_bytes) != 0 ||
        core_data_add_u64(record_bytes, 4u, &record_bytes) != 0 ||
        core_data_add_u64(rows, tests, &records) != 0 ||
        core_data_mul_u64(records, record_bytes, &expected) != 0 ||
        core_data_add_u64(expected, 24u, &expected) != 0 ||
        core_data_mul_size(frames, mel_width, &mel_count) != 0 ||
        core_data_mul_size(frames, fft_bins, &fft_count) != 0 ||
        fft_count > SIZE_MAX / 3u ||
        (total_count = mel_count + 3u * fft_count) < mel_count ||
        core_data_mul_size(total_count, sizeof(float), &scratch_bytes) != 0) {
        rc = AMA10_CORE_DATA_ERR_FORMAT;
        goto fail;
    }
    if (fseek(tts->base.file, 0L, SEEK_SET) != 0) {
        rc = AMA10_CORE_DATA_ERR_IO;
        goto fail;
    }
    fclose(tts->base.file);
    tts->base.file = NULL;
    rc = core_data_init_file(&tts->base, path, AMA10_CORE_DATA_TTS, 1u,
                             rows, tests, (size_t)record_bytes, expected);
    if (rc != AMA10_CORE_DATA_OK) goto fail;
    tts->fixed_frames = frames;
    tts->mel_width = mel_width;
    tts->fft_bins = fft_bins;
    tts->mel_values = mel_count;
    tts->fft_values = fft_count;
    tts->raw_floats = (uint8_t *)malloc(scratch_bytes);
    tts->mel = (float *)malloc(mel_count * sizeof(float));
    tts->log_magnitude = (float *)malloc(fft_count * sizeof(float));
    tts->phase_cos = (float *)malloc(fft_count * sizeof(float));
    tts->phase_sin = (float *)malloc(fft_count * sizeof(float));
    if (!tts->raw_floats || !tts->mel || !tts->log_magnitude ||
        !tts->phase_cos || !tts->phase_sin) {
        rc = AMA10_CORE_DATA_ERR_MEMORY;
        goto fail;
    }
    tts->base.info.sequence_or_frame_capacity = frames;
    tts->base.info.feature_width = mel_width;
    tts->base.info.channels = fft_bins;
    if (core_data_order_init(&tts->base, seed, 0u) != 0) {
        rc = AMA10_CORE_DATA_ERR_MEMORY;
        goto fail;
    }
    return AMA10_CORE_DATA_OK;
fail:
    core_data_file_close(&tts->base);
    free(tts->raw_floats);
    free(tts->mel);
    free(tts->log_magnitude);
    free(tts->phase_cos);
    free(tts->phase_sin);
    memset(tts, 0, sizeof(*tts));
    return rc;
}

static int core_data_open_video(core_video_t *video, const char *path,
                                uint64_t seed) {
    uint8_t header[24];
    uint32_t rows, tests, frames, height, width;
    uint64_t state_values, rgb_values, record_bytes, records, expected;
    size_t state_count, rgb_bytes;
    size_t state_raw_bytes;
    int rc;
    if (!video || !path) return AMA10_CORE_DATA_ERR_ARGUMENT;
    memset(video, 0, sizeof(*video));
    video->base.file = fopen(path, "rb");
    if (!video->base.file) return AMA10_CORE_DATA_ERR_OPEN;
    if (fread(header, 1u, sizeof(header), video->base.file) != sizeof(header) ||
        memcmp(header, "P64R", 4u) != 0) {
        rc = AMA10_CORE_DATA_ERR_FORMAT;
        goto fail;
    }
    rows = core_data_u32le(header + 4u);
    tests = core_data_u32le(header + 8u);
    frames = core_data_u32le(header + 12u);
    height = core_data_u32le(header + 16u);
    width = core_data_u32le(header + 20u);
    if (!rows || !frames || height != 64u || width != 64u ||
        core_data_mul_u64(frames, 4u, &state_values) != 0 ||
        core_data_mul_u64(frames, height, &rgb_values) != 0 ||
        core_data_mul_u64(rgb_values, width, &rgb_values) != 0 ||
        core_data_mul_u64(rgb_values, 3u, &rgb_values) != 0 ||
        core_data_mul_u64(state_values, 4u, &record_bytes) != 0 ||
        core_data_add_u64(record_bytes, 16u, &record_bytes) != 0 ||
        core_data_add_u64(record_bytes, rgb_values, &record_bytes) != 0 ||
        core_data_add_u64(rows, tests, &records) != 0 ||
        core_data_mul_u64(records, record_bytes, &expected) != 0 ||
        core_data_add_u64(expected, 24u, &expected) != 0 ||
        core_data_mul_size(frames, 4u, &state_count) != 0 ||
        core_data_mul_size(state_count, sizeof(float), &state_raw_bytes) != 0 ||
        core_data_mul_size((size_t)frames, CORE_DATA_RGB64_FRAME_BYTES,
                           &rgb_bytes) != 0) {
        rc = AMA10_CORE_DATA_ERR_FORMAT;
        goto fail;
    }
    if (fseek(video->base.file, 0L, SEEK_SET) != 0) {
        rc = AMA10_CORE_DATA_ERR_IO;
        goto fail;
    }
    fclose(video->base.file);
    video->base.file = NULL;
    rc = core_data_init_file(&video->base, path,
                             AMA10_CORE_DATA_VIDEO_PHYSICS, 1u,
                             rows, tests, (size_t)record_bytes, expected);
    if (rc != AMA10_CORE_DATA_OK) goto fail;
    video->frames = frames;
    video->height = height;
    video->width = width;
    video->channels = 3u;
    video->raw_states = (uint8_t *)malloc(state_raw_bytes);
    video->states = (float *)malloc(state_raw_bytes);
    video->rgb = (uint8_t *)malloc(rgb_bytes);
    if (!video->raw_states || !video->states || !video->rgb) {
        rc = AMA10_CORE_DATA_ERR_MEMORY;
        goto fail;
    }
    video->base.info.sequence_or_frame_capacity = frames;
    video->base.info.feature_width = 4u;
    video->base.info.height = height;
    video->base.info.width = width;
    video->base.info.channels = 3u;
    if (core_data_order_init(&video->base, seed, 0u) != 0) {
        rc = AMA10_CORE_DATA_ERR_MEMORY;
        goto fail;
    }
    return AMA10_CORE_DATA_OK;
fail:
    core_data_file_close(&video->base);
    free(video->raw_states);
    free(video->states);
    free(video->rgb);
    memset(video, 0, sizeof(*video));
    return rc;
}

static const char *core_data_basename(const char *path) {
    const char *base = path;
    if (!path) return NULL;
    for (const char *p = path; *p; ++p)
        if (*p == '/' || *p == '\\') base = p + 1;
    return base;
}

static void core_data_store_u64le(uint8_t out[8], uint64_t value) {
    for (size_t i = 0u; i < 8u; ++i) out[i] = (uint8_t)(value >> (8u * i));
}

static int core_data_open_raw_text(core_raw_text_t *raw,
                                  const char *c007_path,
                                  const char *c008_path,
                                  uint64_t seed) {
    const char *paths[2] = {c007_path, c008_path};
    const char *expected_names[2] = {
        "v3_c007_train_bytes.bin", "v3_c008_train_bytes.bin"
    };
    uint64_t total_windows = 0u, total_bytes = 0u;
    ama10_sha256_ctx_t aggregate_sha;
    uint8_t length_le[8];
    int rc = AMA10_CORE_DATA_ERR_FORMAT;
    int composite_len;
    if (!raw || !paths[0] || !paths[1] || !paths[0][0] || !paths[1][0] ||
        strcmp(paths[0], paths[1]) == 0) return AMA10_CORE_DATA_ERR_ARGUMENT;
    memset(raw, 0, sizeof(*raw));
    raw->shard_id[0] = 7u;
    raw->shard_id[1] = 8u;
    for (size_t s = 0u; s < 2u; ++s) {
        const char *base_name = core_data_basename(paths[s]);
        uint64_t windows;
        size_t path_len;
        if (!base_name || strcmp(base_name, expected_names[s]) != 0 ||
            (path_len = strlen(paths[s])) >= sizeof(raw->base.info.source_paths[0])) {
            rc = AMA10_CORE_DATA_ERR_ARGUMENT;
            goto fail;
        }
        raw->shard_file[s] = fopen(paths[s], "rb");
        if (!raw->shard_file[s]) {
            rc = AMA10_CORE_DATA_ERR_OPEN;
            goto fail;
        }
        if (core_data_file_size(raw->shard_file[s], &raw->shard_bytes[s]) != 0 ||
            raw->shard_bytes[s] <= AMA10_CORE_RAW_TEXT_SEQUENCE_BYTES) {
            rc = AMA10_CORE_DATA_ERR_FORMAT;
            goto fail;
        }
        windows = (raw->shard_bytes[s] - 1u) /
                  AMA10_CORE_RAW_TEXT_SEQUENCE_BYTES;
        if (!windows || windows > UINT32_MAX - total_windows ||
            raw->shard_bytes[s] > UINT64_MAX - total_bytes ||
            core_data_file_sha(raw->shard_file[s],
                raw->base.info.source_sha256_parts[s]) != 0) {
            rc = AMA10_CORE_DATA_ERR_IO;
            goto fail;
        }
        raw->shard_windows[s] = windows;
        raw->base.info.source_file_bytes[s] = raw->shard_bytes[s];
        total_windows += windows;
        total_bytes += raw->shard_bytes[s];
        memcpy(raw->base.info.source_paths[s], paths[s], path_len + 1u);
    }
    if (fseek(raw->shard_file[0], 0L, SEEK_SET) != 0 ||
        fseek(raw->shard_file[1], 0L, SEEK_SET) != 0) {
        rc = AMA10_CORE_DATA_ERR_IO;
        goto fail;
    }
    raw->base.train_count = (uint32_t)total_windows;
    raw->base.heldout_count = 0u;
    raw->base.capacity = (uint32_t)total_windows;
    raw->base.record_bytes = AMA10_CORE_RAW_TEXT_WINDOW_BYTES;
    raw->base.file_bytes = total_bytes;
    raw->base.info.kind = AMA10_CORE_DATA_RAW_TEXT;
    raw->base.info.schema_version = 1u;
    raw->base.info.train_count = total_windows;
    raw->base.info.heldout_count = 0u;
    raw->base.info.eligible_train_count = total_windows;
    raw->base.info.file_bytes = total_bytes;
    raw->base.info.sequence_or_frame_capacity =
        AMA10_CORE_RAW_TEXT_WINDOW_BYTES;
    raw->base.info.feature_width = 1u;
    raw->base.info.source_count = 2u;
    ama10_sha256_init(&aggregate_sha);
    for (size_t s = 0u; s < 2u; ++s) {
        ama10_sha256_update(&aggregate_sha,
            raw->base.info.source_sha256_parts[s], 32u);
        core_data_store_u64le(length_le, raw->shard_bytes[s]);
        ama10_sha256_update(&aggregate_sha, length_le, sizeof(length_le));
    }
    ama10_sha256_final(&aggregate_sha, raw->base.info.source_sha256);
    composite_len = snprintf(raw->base.info.source_path,
                             sizeof(raw->base.info.source_path), "%s|%s",
                             paths[0], paths[1]);
    if (composite_len < 0 ||
        (size_t)composite_len >= sizeof(raw->base.info.source_path)) {
        rc = AMA10_CORE_DATA_ERR_ARGUMENT;
        goto fail;
    }
    memcpy(raw->base.info.source_revision, "local-file-sha256",
           sizeof("local-file-sha256"));
    raw->ids = (uint16_t *)malloc(
        (size_t)AMA10_CORE_RAW_TEXT_WINDOW_BYTES * sizeof(uint16_t));
    raw->mask = (uint8_t *)malloc(AMA10_CORE_RAW_TEXT_WINDOW_BYTES);
    if (!raw->ids || !raw->mask) {
        rc = AMA10_CORE_DATA_ERR_MEMORY;
        goto fail;
    }
    if (core_data_order_init(&raw->base, seed, 0u) != 0) {
        rc = AMA10_CORE_DATA_ERR_MEMORY;
        goto fail;
    }
    return AMA10_CORE_DATA_OK;
fail:
    core_data_file_close(&raw->base);
    for (size_t s = 0u; s < 2u; ++s) {
        if (raw->shard_file[s]) fclose(raw->shard_file[s]);
        raw->shard_file[s] = NULL;
    }
    free(raw->ids);
    free(raw->mask);
    raw->ids = NULL;
    raw->mask = NULL;
    return rc;
}

void ama10_core_multitask_data_default_config(
    ama10_core_multitask_data_config_t *config) {
    if (!config) return;
    memset(config, 0, sizeof(*config));
    config->typed_text_path =
        "runs/multimodal_prod/sft_c001_train_l4096_inclusive.am11m";
    config->typed_text_aux_path =
        "runs/multimodal_prod/smoltalk_apigen_train_l4096.am11m";
    config->v224_path = "runs/multimodal_prod/vision_flickr224.bin";
    config->a80s_path = "runs/multimodal_prod/speech_continuous_mel80.bin";
    config->voco_path = "runs/multimodal_prod/ljspeech_vocos_stft.bin";
    config->p64r_path = "runs/multimodal_prod/video_physics_64rgb.bin";
    config->raw_text_c007_path =
        "runs/p4_warehouse/shards_v3/v3_c007_train_bytes.bin";
    config->raw_text_c008_path =
        "runs/p4_warehouse/shards_v3/v3_c008_train_bytes.bin";
    config->sampler_seed = UINT64_C(0x20261217);
}

int ama10_core_multitask_data_open(
    ama10_core_multitask_data_t **out_data,
    const ama10_core_multitask_data_config_t *config) {
    ama10_core_multitask_data_t *data;
    uint32_t open_count = 0u;
    int rc;
    if (!out_data || !config) return AMA10_CORE_DATA_ERR_ARGUMENT;
    *out_data = NULL;
    data = (ama10_core_multitask_data_t *)calloc(1u, sizeof(*data));
    if (!data) return AMA10_CORE_DATA_ERR_MEMORY;
    data->sampler_seed = config->sampler_seed;
    if (config->typed_text_aux_path && !config->typed_text_path) {
        rc = AMA10_CORE_DATA_ERR_ARGUMENT;
        goto fail;
    }
    if (config->typed_text_path) {
        rc = core_data_open_text(&data->text, config->typed_text_path,
                                 config->typed_text_aux_path,
                                 config->sampler_seed ^ AMA10_CORE_DATA_TEXT);
        if (rc != AMA10_CORE_DATA_OK) goto fail;
        open_count++;
    }
    if (config->v224_path) {
        rc = core_data_open_image(&data->image, config->v224_path,
                                  config->sampler_seed ^ AMA10_CORE_DATA_IMAGE);
        if (rc != AMA10_CORE_DATA_OK) goto fail;
        open_count++;
    }
    if (config->a80s_path) {
        rc = core_data_open_audio(&data->audio, config->a80s_path,
                                  config->sampler_seed ^ AMA10_CORE_DATA_AUDIO);
        if (rc != AMA10_CORE_DATA_OK) goto fail;
        open_count++;
    }
    if (config->voco_path) {
        rc = core_data_open_tts(&data->tts, config->voco_path,
                                config->sampler_seed ^ AMA10_CORE_DATA_TTS);
        if (rc != AMA10_CORE_DATA_OK) goto fail;
        open_count++;
    }
    if (config->p64r_path) {
        rc = core_data_open_video(&data->video, config->p64r_path,
                                  config->sampler_seed ^ AMA10_CORE_DATA_VIDEO_PHYSICS);
        if (rc != AMA10_CORE_DATA_OK) goto fail;
        open_count++;
    }
    if ((config->raw_text_c007_path != NULL) !=
        (config->raw_text_c008_path != NULL)) {
        rc = AMA10_CORE_DATA_ERR_ARGUMENT;
        goto fail;
    }
    if (config->raw_text_c007_path) {
        rc = core_data_open_raw_text(&data->raw_text,
            config->raw_text_c007_path, config->raw_text_c008_path,
            config->sampler_seed ^ AMA10_CORE_DATA_RAW_TEXT);
        if (rc != AMA10_CORE_DATA_OK) goto fail;
        open_count++;
    }
    if (open_count == 0u) {
        rc = AMA10_CORE_DATA_ERR_ARGUMENT;
        goto fail;
    }
    data->initialized = 1;
    *out_data = data;
    return AMA10_CORE_DATA_OK;
fail:
    ama10_core_multitask_data_close(&data);
    return rc;
}

void ama10_core_multitask_data_close(
    ama10_core_multitask_data_t **data_ptr) {
    ama10_core_multitask_data_t *data;
    if (!data_ptr || !*data_ptr) return;
    data = *data_ptr;
    core_data_file_close(&data->text.base);
    if (data->text.aux_file) fclose(data->text.aux_file);
    free(data->text.raw_row);
    free(data->text.ids);
    free(data->text.mask);
    ama10_jepa_v224_close(&data->image.sampler);
    core_data_file_close(&data->audio.base);
    free(data->audio.text);
    free(data->audio.raw_mel);
    free(data->audio.mel);
    core_data_file_close(&data->tts.base);
    free(data->tts.raw_floats);
    free(data->tts.mel);
    free(data->tts.log_magnitude);
    free(data->tts.phase_cos);
    free(data->tts.phase_sin);
    core_data_file_close(&data->video.base);
    free(data->video.raw_states);
    free(data->video.states);
    free(data->video.rgb);
    core_data_file_close(&data->raw_text.base);
    for (size_t s = 0u; s < 2u; ++s)
        if (data->raw_text.shard_file[s]) fclose(data->raw_text.shard_file[s]);
    free(data->raw_text.ids);
    free(data->raw_text.mask);
    memset(data, 0, sizeof(*data));
    free(data);
    *data_ptr = NULL;
}

int ama10_core_multitask_data_get_info(
    const ama10_core_multitask_data_t *data,
    ama10_core_data_kind_t kind,
    ama10_core_data_info_t *out_info) {
    const core_data_file_t *base = NULL;
    if (!data || !data->initialized || !out_info) return AMA10_CORE_DATA_ERR_ARGUMENT;
    switch (kind) {
        case AMA10_CORE_DATA_TEXT: base = &data->text.base; break;
        case AMA10_CORE_DATA_IMAGE: base = &data->image.base; break;
        case AMA10_CORE_DATA_AUDIO: base = &data->audio.base; break;
        case AMA10_CORE_DATA_TTS: base = &data->tts.base; break;
        case AMA10_CORE_DATA_VIDEO_PHYSICS: base = &data->video.base; break;
        case AMA10_CORE_DATA_RAW_TEXT: base = &data->raw_text.base; break;
        default: return AMA10_CORE_DATA_ERR_ARGUMENT;
    }
    if (base->info.kind != kind) return AMA10_CORE_DATA_ERR_ARGUMENT;
    *out_info = base->info;
    return AMA10_CORE_DATA_OK;
}

int ama10_core_multitask_data_get_cursor(
    const ama10_core_multitask_data_t *data,
    ama10_core_data_kind_t kind,
    ama10_core_data_cursor_t *out_cursor) {
    const core_data_file_t *base = NULL;
    int image = 0;
    if (!data || !data->initialized || !out_cursor)
        return AMA10_CORE_DATA_ERR_ARGUMENT;
    switch (kind) {
        case AMA10_CORE_DATA_TEXT: base = &data->text.base; break;
        case AMA10_CORE_DATA_IMAGE: base = &data->image.base; image = 1; break;
        case AMA10_CORE_DATA_AUDIO: base = &data->audio.base; break;
        case AMA10_CORE_DATA_TTS: base = &data->tts.base; break;
        case AMA10_CORE_DATA_VIDEO_PHYSICS: base = &data->video.base; break;
        case AMA10_CORE_DATA_RAW_TEXT: base = &data->raw_text.base; break;
        default: return AMA10_CORE_DATA_ERR_ARGUMENT;
    }
    if (base->info.kind != kind || !base->info.schema_version)
        return AMA10_CORE_DATA_ERR_ARGUMENT;
    memset(out_cursor, 0, sizeof(*out_cursor));
    out_cursor->cursor_schema_version = AMA10_CORE_DATA_CURSOR_SCHEMA_VERSION;
    out_cursor->kind = kind;
    out_cursor->source_schema_version = base->info.schema_version;
    if (image) {
        if (ama10_jepa_v224_get_cursor(data->image.sampler,
                &out_cursor->image_cursor) != 0)
            return AMA10_CORE_DATA_ERR_IO;
        out_cursor->epoch = out_cursor->image_cursor.epoch;
        out_cursor->position = out_cursor->image_cursor.position;
        out_cursor->train_count = base->info.eligible_train_count;
        out_cursor->sampler_seed = out_cursor->image_cursor.seed;
    } else {
        if (!base->order || base->cursor > base->train_count)
            return AMA10_CORE_DATA_ERR_FORMAT;
        out_cursor->epoch = base->epoch;
        out_cursor->position = base->cursor;
        out_cursor->train_count = base->train_count;
        out_cursor->sampler_seed = data->sampler_seed ^ (uint64_t)kind;
    }
    return AMA10_CORE_DATA_OK;
}

int ama10_core_multitask_data_set_cursor(
    ama10_core_multitask_data_t *data,
    const ama10_core_data_cursor_t *cursor) {
    core_data_file_t *base = NULL;
    uint64_t expected_seed;
    int image = 0;
    if (!data || !data->initialized || !cursor ||
        cursor->cursor_schema_version != AMA10_CORE_DATA_CURSOR_SCHEMA_VERSION)
        return AMA10_CORE_DATA_ERR_ARGUMENT;
    switch (cursor->kind) {
        case AMA10_CORE_DATA_TEXT: base = &data->text.base; break;
        case AMA10_CORE_DATA_IMAGE: base = &data->image.base; image = 1; break;
        case AMA10_CORE_DATA_AUDIO: base = &data->audio.base; break;
        case AMA10_CORE_DATA_TTS: base = &data->tts.base; break;
        case AMA10_CORE_DATA_VIDEO_PHYSICS: base = &data->video.base; break;
        case AMA10_CORE_DATA_RAW_TEXT: base = &data->raw_text.base; break;
        default: return AMA10_CORE_DATA_ERR_ARGUMENT;
    }
    if (base->info.kind != cursor->kind ||
        base->info.schema_version != cursor->source_schema_version ||
        !base->info.eligible_train_count)
        return AMA10_CORE_DATA_ERR_FORMAT;
    if (image) {
        if (cursor->train_count != base->info.eligible_train_count ||
            cursor->position != cursor->image_cursor.position ||
            cursor->epoch != cursor->image_cursor.epoch ||
            cursor->sampler_seed != cursor->image_cursor.seed ||
            cursor->position > cursor->train_count ||
            ama10_jepa_v224_set_cursor(data->image.sampler,
                &cursor->image_cursor) != 0)
            return AMA10_CORE_DATA_ERR_VALUE;
        base->epoch = cursor->epoch;
        base->cursor = (uint32_t)cursor->position;
        return AMA10_CORE_DATA_OK;
    }
    expected_seed = data->sampler_seed ^ (uint64_t)cursor->kind;
    if (!base->order || cursor->train_count != base->train_count ||
        cursor->train_count != base->info.eligible_train_count ||
        cursor->position > cursor->train_count ||
        cursor->position > UINT32_MAX || cursor->sampler_seed != expected_seed)
        return AMA10_CORE_DATA_ERR_VALUE;
    if (core_data_order_init(base, expected_seed, cursor->epoch) != 0)
        return AMA10_CORE_DATA_ERR_MEMORY;
    base->cursor = (uint32_t)cursor->position;
    return AMA10_CORE_DATA_OK;
}

int ama10_core_multitask_data_reset_epoch(
    ama10_core_multitask_data_t *data,
    ama10_core_data_kind_t kind,
    uint64_t epoch) {
    core_data_file_t *base = NULL;
    int rc;
    if (!data || !data->initialized) return AMA10_CORE_DATA_ERR_ARGUMENT;
    switch (kind) {
        case AMA10_CORE_DATA_TEXT: base = &data->text.base; break;
        case AMA10_CORE_DATA_IMAGE: base = &data->image.base; break;
        case AMA10_CORE_DATA_AUDIO: base = &data->audio.base; break;
        case AMA10_CORE_DATA_TTS: base = &data->tts.base; break;
        case AMA10_CORE_DATA_VIDEO_PHYSICS: base = &data->video.base; break;
        case AMA10_CORE_DATA_RAW_TEXT: base = &data->raw_text.base; break;
        default: return AMA10_CORE_DATA_ERR_ARGUMENT;
    }
    if (base->info.kind != kind) return AMA10_CORE_DATA_ERR_ARGUMENT;
    if (kind == AMA10_CORE_DATA_IMAGE) {
        rc = ama10_jepa_v224_reset_epoch(data->image.sampler, epoch);
        if (rc == 0) {
            base->epoch = epoch;
            base->cursor = 0u;
        }
        return rc == 0 ? AMA10_CORE_DATA_OK : AMA10_CORE_DATA_ERR_IO;
    }
    return core_data_order_init(base, data->sampler_seed ^ (uint64_t)kind,
                                epoch) == 0 ? AMA10_CORE_DATA_OK :
                                             AMA10_CORE_DATA_ERR_MEMORY;
}

static int core_data_next_index(core_data_file_t *base, uint32_t *out_index) {
    if (!base || !out_index || !base->info.kind) return AMA10_CORE_DATA_ERR_ARGUMENT;
    if (base->cursor >= base->train_count) return AMA10_CORE_DATA_END;
    if (!base->order || base->cursor >= base->capacity) return AMA10_CORE_DATA_ERR_FORMAT;
    *out_index = base->order[base->cursor++];
    if (*out_index >= base->train_count) return AMA10_CORE_DATA_ERR_FORMAT;
    return AMA10_CORE_DATA_OK;
}

static int core_data_next_text(core_text_t *text,
                               ama10_core_data_sample_t *sample) {
    uint32_t index, source_id, source_row;
    uint64_t ids_bytes = (uint64_t)text->width * sizeof(uint16_t);
    uint64_t mask_bytes = text->width;
    uint64_t ids_offset, mask_offset;
    FILE *file;
    int rc = core_data_next_index(&text->base, &index);
    if (rc != AMA10_CORE_DATA_OK) return rc;
    if (index < text->source_rows[0]) {
        source_id = 0u;
        source_row = index;
        file = text->base.file;
    } else {
        source_id = 1u;
        source_row = index - text->source_rows[0];
        file = text->aux_file;
    }
    if (!file || source_row >= text->source_rows[source_id])
        return AMA10_CORE_DATA_ERR_FORMAT;
    ids_offset = text->ids_offset[source_id] + (uint64_t)source_row * ids_bytes;
    mask_offset = text->mask_offset[source_id] + (uint64_t)source_row * mask_bytes;
    if (core_data_seek(file, ids_offset) != 0 ||
        fread(text->raw_row, 1u, (size_t)ids_bytes, file) != ids_bytes ||
        core_data_seek(file, mask_offset) != 0 ||
        fread(text->mask, 1u, (size_t)mask_bytes, file) != mask_bytes)
        return AMA10_CORE_DATA_ERR_IO;
    for (uint32_t i = 0u; i < text->width; ++i) {
        text->ids[i] = core_data_u16le(text->raw_row + (size_t)i * 2u);
        if (text->ids[i] >= 320u || text->mask[i] > 1u)
            return AMA10_CORE_DATA_ERR_VALUE;
    }
    memset(sample, 0, sizeof(*sample));
    sample->kind = AMA10_CORE_DATA_TEXT;
    sample->record_id = index;
    sample->data.text.ids = text->ids;
    sample->data.text.assistant_mask = text->mask;
    sample->data.text.input_width = text->width;
    sample->data.text.source_id = source_id;
    sample->data.text.source_row_id = source_row;
    return AMA10_CORE_DATA_OK;
}

static void core_data_encode_raw_byte(uint8_t byte, uint16_t *out_id,
                                      uint8_t *out_mask) {
    if (byte == 0u) {
        *out_id = AMA10_TOK_MSG_END;
        *out_mask = 0u;
    } else {
        *out_id = byte;
        *out_mask = 1u;
    }
}

static int core_data_next_raw_text(core_raw_text_t *raw,
                                   ama10_core_data_sample_t *sample) {
    uint32_t global_index, shard_index;
    uint64_t local_window, offset;
    size_t got;
    FILE *file;
    int rc = core_data_next_index(&raw->base, &global_index);
    if (rc != AMA10_CORE_DATA_OK) return rc;
    if ((uint64_t)global_index < raw->shard_windows[0]) {
        shard_index = 0u;
        local_window = global_index;
    } else {
        shard_index = 1u;
        local_window = (uint64_t)global_index - raw->shard_windows[0];
    }
    if (shard_index >= 2u || local_window >= raw->shard_windows[shard_index] ||
        local_window > UINT64_MAX / AMA10_CORE_RAW_TEXT_SEQUENCE_BYTES)
        return AMA10_CORE_DATA_ERR_FORMAT;
    offset = local_window * AMA10_CORE_RAW_TEXT_SEQUENCE_BYTES;
    if (offset > raw->shard_bytes[shard_index] -
                     AMA10_CORE_RAW_TEXT_WINDOW_BYTES ||
        core_data_seek(raw->shard_file[shard_index], offset) != 0)
        return AMA10_CORE_DATA_ERR_IO;
    file = raw->shard_file[shard_index];
    got = fread(raw->raw, 1u, AMA10_CORE_RAW_TEXT_WINDOW_BYTES, file);
    if (got != AMA10_CORE_RAW_TEXT_WINDOW_BYTES) return AMA10_CORE_DATA_ERR_IO;
    for (uint32_t i = 0u; i < AMA10_CORE_RAW_TEXT_WINDOW_BYTES; ++i)
        core_data_encode_raw_byte(raw->raw[i], &raw->ids[i], &raw->mask[i]);
    memset(sample, 0, sizeof(*sample));
    sample->kind = AMA10_CORE_DATA_RAW_TEXT;
    sample->record_id = global_index;
    sample->data.raw_text.ids = raw->ids;
    sample->data.raw_text.assistant_mask = raw->mask;
    sample->data.raw_text.input_width = AMA10_CORE_RAW_TEXT_WINDOW_BYTES;
    sample->data.raw_text.shard_id = raw->shard_id[shard_index];
    sample->data.raw_text.byte_offset = offset;
    sample->data.raw_text.window_index = global_index;
    return AMA10_CORE_DATA_OK;
}

static int core_data_next_image(core_image_t *image,
                                ama10_core_data_sample_t *sample) {
    int rc = ama10_jepa_v224_next(image->sampler, &image->pair);
    if (rc > 0) return AMA10_CORE_DATA_END;
    if (rc != 0 || image->pair.split != AMA10_JEPA_V224_SPLIT_TRAIN ||
        image->pair.rgb_bytes != CORE_DATA_RGB224_BYTES ||
        !image->pair.rgb || !image->pair.caption_utf8)
        return AMA10_CORE_DATA_ERR_IO;
    memset(sample, 0, sizeof(*sample));
    sample->kind = AMA10_CORE_DATA_IMAGE;
    sample->record_id = image->pair.record_id;
    sample->split = image->pair.split;
    sample->data.image.rgb = image->pair.rgb;
    sample->data.image.rgb_bytes = image->pair.rgb_bytes;
    sample->data.image.caption_utf8 = image->pair.caption_utf8;
    sample->data.image.caption_bytes = image->pair.caption_bytes;
    sample->data.image.height = AMA10_JEPA_V224_HEIGHT;
    sample->data.image.width = AMA10_JEPA_V224_WIDTH;
    return AMA10_CORE_DATA_OK;
}

static int core_data_next_audio(core_audio_t *audio,
                                ama10_core_data_sample_t *sample) {
    uint32_t index, meta[2];
    uint64_t offset;
    size_t count;
    int rc = core_data_next_index(&audio->base, &index);
    if (rc != AMA10_CORE_DATA_OK) return rc;
    offset = CORE_DATA_HEADER_BYTES + (uint64_t)index * audio->base.record_bytes;
    if (core_data_seek(audio->base.file, offset) != 0 ||
        fread(meta, sizeof(uint32_t), 2u, audio->base.file) != 2u)
        return AMA10_CORE_DATA_ERR_IO;
    /* Pack floats are little-endian. Decode the two integer fields explicitly. */
    {
        uint8_t meta_le[8];
        memcpy(meta_le, meta, sizeof(meta_le));
        audio->valid_frames = core_data_u32le(meta_le);
        audio->speaker_id = core_data_u32le(meta_le + 4u);
    }
    if (!audio->valid_frames || audio->valid_frames > audio->max_frames ||
        fread(audio->text, 1u, audio->text_capacity, audio->base.file) != audio->text_capacity)
        return AMA10_CORE_DATA_ERR_FORMAT;
    audio->text[audio->text_capacity - 1u] = 0u;
    count = (size_t)audio->max_frames * audio->mel_width;
    if (core_data_read_f32le(audio->base.file, audio->mel, count,
                             audio->raw_mel,
                             count * sizeof(float)) != 0)
        return AMA10_CORE_DATA_ERR_IO;
    for (size_t i = 0u; i < (size_t)audio->valid_frames * audio->mel_width; ++i)
        if (!isfinite(audio->mel[i])) return AMA10_CORE_DATA_ERR_VALUE;
    memset(sample, 0, sizeof(*sample));
    sample->kind = AMA10_CORE_DATA_AUDIO;
    sample->record_id = index;
    sample->data.audio.mel = audio->mel;
    sample->data.audio.transcript_utf8 = audio->text;
    sample->data.audio.transcript_bytes = strlen((const char *)audio->text);
    sample->data.audio.valid_frames = audio->valid_frames;
    sample->data.audio.speaker_id = audio->speaker_id;
    sample->data.audio.max_frames = audio->max_frames;
    sample->data.audio.mel_width = audio->mel_width;
    return AMA10_CORE_DATA_OK;
}

static int core_data_next_tts(core_tts_t *tts,
                              ama10_core_data_sample_t *sample) {
    uint32_t index, frame_count;
    uint64_t offset;
    size_t at = 0u;
    int rc = core_data_next_index(&tts->base, &index);
    if (rc != AMA10_CORE_DATA_OK) return rc;
    offset = CORE_DATA_HEADER_BYTES + (uint64_t)index * tts->base.record_bytes;
    if (core_data_seek(tts->base.file, offset) != 0 ||
        fread(&frame_count, sizeof(frame_count), 1u, tts->base.file) != 1u)
        return AMA10_CORE_DATA_ERR_IO;
    {
        uint8_t frame_le[4];
        memcpy(frame_le, &frame_count, sizeof(frame_le));
        frame_count = core_data_u32le(frame_le);
    }
    if (!frame_count || frame_count > tts->fixed_frames ||
        core_data_read_f32le(tts->base.file, tts->mel, tts->mel_values,
                             tts->raw_floats,
                             tts->mel_values * sizeof(float)) != 0 ||
        (at = tts->mel_values) == 0u ||
        core_data_read_f32le(tts->base.file, tts->log_magnitude, tts->fft_values,
                             tts->raw_floats,
                             tts->fft_values * sizeof(float)) != 0 ||
        core_data_read_f32le(tts->base.file, tts->phase_cos, tts->fft_values,
                             tts->raw_floats,
                             tts->fft_values * sizeof(float)) != 0 ||
        core_data_read_f32le(tts->base.file, tts->phase_sin, tts->fft_values,
                             tts->raw_floats,
                             tts->fft_values * sizeof(float)) != 0)
        return AMA10_CORE_DATA_ERR_FORMAT;
    (void)at;
    memset(sample, 0, sizeof(*sample));
    sample->kind = AMA10_CORE_DATA_TTS;
    sample->record_id = index;
    sample->data.tts.mel = tts->mel;
    sample->data.tts.log_magnitude = tts->log_magnitude;
    sample->data.tts.phase_cos = tts->phase_cos;
    sample->data.tts.phase_sin = tts->phase_sin;
    sample->data.tts.transcript_utf8 = NULL;
    sample->data.tts.transcript_bytes = 0u;
    sample->data.tts.valid_frames = frame_count;
    sample->data.tts.fixed_frames = tts->fixed_frames;
    sample->data.tts.mel_width = tts->mel_width;
    sample->data.tts.fft_bins = tts->fft_bins;
    return AMA10_CORE_DATA_OK;
}

static int core_data_next_video(core_video_t *video,
                                ama10_core_data_sample_t *sample) {
    uint32_t index;
    uint64_t offset;
    uint8_t raw_params[16];
    size_t state_values = (size_t)video->frames * 4u;
    size_t state_bytes = state_values * sizeof(float);
    size_t rgb_bytes = (size_t)video->frames * CORE_DATA_RGB64_FRAME_BYTES;
    int rc = core_data_next_index(&video->base, &index);
    if (rc != AMA10_CORE_DATA_OK) return rc;
    offset = CORE_DATA_HEADER_BYTES + (uint64_t)index * video->base.record_bytes;
    if (core_data_seek(video->base.file, offset) != 0 ||
        fread(raw_params, 1u, sizeof(raw_params), video->base.file) != sizeof(raw_params) ||
        fread(video->raw_states, 1u, state_bytes, video->base.file) != state_bytes ||
        fread(video->rgb, 1u, rgb_bytes, video->base.file) != rgb_bytes)
        return AMA10_CORE_DATA_ERR_IO;
    for (size_t i = 0u; i < 4u; ++i) {
        uint32_t bits = core_data_u32le(raw_params + i * 4u);
        memcpy(&video->parameters[i], &bits, sizeof(bits));
        if (!isfinite(video->parameters[i])) return AMA10_CORE_DATA_ERR_VALUE;
    }
    for (size_t i = 0u; i < state_values; ++i) {
        uint32_t bits = core_data_u32le(video->raw_states + i * 4u);
        memcpy(&video->states[i], &bits, sizeof(bits));
        if (!isfinite(video->states[i])) return AMA10_CORE_DATA_ERR_VALUE;
    }
    memset(sample, 0, sizeof(*sample));
    sample->kind = AMA10_CORE_DATA_VIDEO_PHYSICS;
    sample->record_id = index;
    sample->data.video_physics.parameters = video->parameters;
    sample->data.video_physics.states = video->states;
    sample->data.video_physics.rgb_frames = video->rgb;
    sample->data.video_physics.frames = video->frames;
    sample->data.video_physics.height = video->height;
    sample->data.video_physics.width = video->width;
    sample->data.video_physics.channels = video->channels;
    return AMA10_CORE_DATA_OK;
}

int ama10_core_multitask_data_next(
    ama10_core_multitask_data_t *data,
    ama10_core_data_kind_t kind,
    ama10_core_data_sample_t *out_sample) {
    if (!data || !data->initialized || !out_sample)
        return AMA10_CORE_DATA_ERR_ARGUMENT;
    switch (kind) {
        case AMA10_CORE_DATA_TEXT:
            if (data->text.base.info.kind != kind) return AMA10_CORE_DATA_ERR_ARGUMENT;
            return core_data_next_text(&data->text, out_sample);
        case AMA10_CORE_DATA_IMAGE:
            if (data->image.base.info.kind != kind) return AMA10_CORE_DATA_ERR_ARGUMENT;
            return core_data_next_image(&data->image, out_sample);
        case AMA10_CORE_DATA_AUDIO:
            if (data->audio.base.info.kind != kind) return AMA10_CORE_DATA_ERR_ARGUMENT;
            return core_data_next_audio(&data->audio, out_sample);
        case AMA10_CORE_DATA_TTS:
            if (data->tts.base.info.kind != kind) return AMA10_CORE_DATA_ERR_ARGUMENT;
            return core_data_next_tts(&data->tts, out_sample);
        case AMA10_CORE_DATA_VIDEO_PHYSICS:
            if (data->video.base.info.kind != kind) return AMA10_CORE_DATA_ERR_ARGUMENT;
            return core_data_next_video(&data->video, out_sample);
        case AMA10_CORE_DATA_RAW_TEXT:
            if (data->raw_text.base.info.kind != kind) return AMA10_CORE_DATA_ERR_ARGUMENT;
            return core_data_next_raw_text(&data->raw_text, out_sample);
        default: return AMA10_CORE_DATA_ERR_ARGUMENT;
    }
}

int ama10_core_multitask_data_self_test(
    const ama10_core_multitask_data_config_t *config,
    uint32_t *out_sources_checked) {
    ama10_core_multitask_data_t *data = NULL;
    ama10_core_data_sample_t sample;
    uint32_t checked = 0u;
    int rc;
    if (!config || !out_sources_checked) return AMA10_CORE_DATA_ERR_ARGUMENT;
    *out_sources_checked = 0u;
    rc = ama10_core_multitask_data_open(&data, config);
    if (rc != AMA10_CORE_DATA_OK) return rc;
    static const ama10_core_data_kind_t kinds[] = {
        AMA10_CORE_DATA_TEXT, AMA10_CORE_DATA_IMAGE,
        AMA10_CORE_DATA_AUDIO, AMA10_CORE_DATA_TTS,
        AMA10_CORE_DATA_VIDEO_PHYSICS, AMA10_CORE_DATA_RAW_TEXT
    };
    for (size_t k = 0u; k < sizeof(kinds) / sizeof(kinds[0]); ++k) {
        int kind = (int)kinds[k];
        ama10_core_data_info_t info;
        if (ama10_core_multitask_data_get_info(data,
                (ama10_core_data_kind_t)kind, &info) != AMA10_CORE_DATA_OK)
            continue;
        if (!info.train_count || !info.eligible_train_count ||
            info.heldout_count > UINT64_MAX - info.train_count ||
            ama10_core_multitask_data_reset_epoch(data,
                (ama10_core_data_kind_t)kind, 0u) != AMA10_CORE_DATA_OK ||
            ama10_core_multitask_data_next(data,
                (ama10_core_data_kind_t)kind, &sample) != AMA10_CORE_DATA_OK ||
            sample.kind != (ama10_core_data_kind_t)kind) {
            ama10_core_multitask_data_close(&data);
            return AMA10_CORE_DATA_ERR_FORMAT;
        }
        switch (kind) {
            case AMA10_CORE_DATA_TEXT: {
                core_text_t *typed = &data->text;
                if (info.heldout_count != 0u || info.source_count == 0u ||
                    info.source_count > AMA10_CORE_DATA_MAX_SOURCES ||
                    info.train_count != (uint64_t)typed->source_rows[0] +
                        typed->source_rows[1] ||
                    info.source_file_bytes[0] == 0u ||
                    (info.source_count == 2u &&
                     (!typed->aux_file || !info.source_file_bytes[1])) ||
                    !sample.data.text.ids || !sample.data.text.assistant_mask ||
                    sample.data.text.input_width != info.sequence_or_frame_capacity ||
                    sample.data.text.source_id > 1u ||
                    sample.data.text.source_row_id >=
                        typed->source_rows[sample.data.text.source_id]) {
                    rc = -1;
                    break;
                }
                rc = 0;
                for (uint32_t i = 0u; i < sample.data.text.input_width; ++i) {
                    if (sample.data.text.ids[i] >= 320u ||
                        sample.data.text.assistant_mask[i] > 1u) {
                        rc = -1;
                        break;
                    }
                }
                if (rc == 0 && info.source_count == 2u) {
                    uint32_t order_pos = UINT32_MAX;
                    uint32_t second_global = typed->source_rows[0];
                    for (uint32_t i = 0u; i < typed->base.train_count; ++i) {
                        if (typed->base.order[i] == second_global) {
                            order_pos = i;
                            break;
                        }
                    }
                    if (order_pos == UINT32_MAX) {
                        rc = -1;
                    } else {
                        typed->base.cursor = order_pos;
                        rc = core_data_next_text(typed, &sample);
                        if (rc == AMA10_CORE_DATA_OK &&
                            (sample.data.text.source_id != 1u ||
                             sample.data.text.source_row_id >= typed->source_rows[1]))
                            rc = -1;
                        else if (rc == AMA10_CORE_DATA_OK)
                            rc = 0;
                    }
                }
                break;
            }
            case AMA10_CORE_DATA_IMAGE:
                if (sample.split != AMA10_JEPA_V224_SPLIT_TRAIN ||
                    sample.data.image.rgb_bytes != CORE_DATA_RGB224_BYTES ||
                    !sample.data.image.caption_utf8 || sample.record_id >= info.train_count) rc = -1;
                else rc = 0;
                break;
            case AMA10_CORE_DATA_AUDIO:
                if (!sample.data.audio.valid_frames || sample.data.audio.valid_frames > 256u ||
                    sample.data.audio.mel_width != 80u ||
                    !sample.data.audio.transcript_utf8 || sample.record_id >= info.train_count) rc = -1;
                else rc = 0;
                break;
            case AMA10_CORE_DATA_TTS:
                if (!sample.data.tts.valid_frames || sample.data.tts.mel_width != 80u ||
                    sample.data.tts.transcript_utf8 != NULL || sample.record_id >= info.train_count) rc = -1;
                else rc = 0;
                break;
            case AMA10_CORE_DATA_VIDEO_PHYSICS:
                if (sample.data.video_physics.frames != 8u ||
                    sample.data.video_physics.height != 64u ||
                    sample.record_id >= info.train_count) rc = -1;
                else rc = 0;
                break;
            case AMA10_CORE_DATA_RAW_TEXT: {
                core_raw_text_t *raw = &data->raw_text;
                int found_separator = 0;
                uint8_t *seen = NULL;
                uint32_t *saved_order = NULL;
                size_t permutation_bytes;
                uint32_t saw_c007 = 0u, saw_c008 = 0u;
                uint32_t source_slot = UINT32_MAX;
                rc = -1;
                if (info.source_count != 2u || info.heldout_count != 0u ||
                    info.train_count != raw->shard_windows[0] +
                                        raw->shard_windows[1] ||
                    info.source_file_bytes[0] != raw->shard_bytes[0] ||
                    info.source_file_bytes[1] != raw->shard_bytes[1] ||
                    sample.data.raw_text.input_width !=
                        AMA10_CORE_RAW_TEXT_WINDOW_BYTES ||
                    sample.record_id >= info.train_count ||
                    (sample.data.raw_text.shard_id != 7u &&
                     sample.data.raw_text.shard_id != 8u) ||
                    sample.data.raw_text.byte_offset %
                        AMA10_CORE_RAW_TEXT_SEQUENCE_BYTES != 0u) {
                    rc = -1;
                    break;
                }
                source_slot = sample.data.raw_text.shard_id == 7u ? 0u : 1u;
                if (sample.data.raw_text.byte_offset >
                        raw->shard_bytes[source_slot] -
                            AMA10_CORE_RAW_TEXT_WINDOW_BYTES) break;
                for (uint32_t i = 0u; i < sample.data.raw_text.input_width; ++i) {
                    uint16_t id = sample.data.raw_text.ids[i];
                    uint8_t mask = sample.data.raw_text.assistant_mask[i];
                    if ((id == AMA10_TOK_MSG_END && mask != 0u) ||
                        (id != AMA10_TOK_MSG_END &&
                         (id == 0u || id > 255u || mask != 1u))) break;
                    if (i + 1u == sample.data.raw_text.input_width) rc = 0;
                }
                if (rc == 0) {
                    size_t count = (size_t)raw->base.train_count;
                    if (count > SIZE_MAX / sizeof(uint32_t)) {
                        rc = -1;
                        break;
                    }
                    permutation_bytes = count * sizeof(uint32_t);
                    seen = (uint8_t *)calloc(count, sizeof(uint8_t));
                    saved_order = (uint32_t *)malloc(permutation_bytes);
                    if (!seen || !saved_order ||
                        ama10_core_multitask_data_reset_epoch(data,
                            AMA10_CORE_DATA_RAW_TEXT, 77u) != AMA10_CORE_DATA_OK) {
                        rc = -1;
                        free(seen);
                        free(saved_order);
                        break;
                    }
                    memcpy(saved_order, raw->base.order, permutation_bytes);
                    for (uint32_t i = 0u; i < raw->base.train_count; ++i) {
                        uint32_t index = raw->base.order[i];
                        if (index >= raw->base.train_count || seen[index]) {
                            rc = -1;
                            break;
                        }
                        seen[index] = 1u;
                        if ((uint64_t)index < raw->shard_windows[0]) saw_c007 = 1u;
                        else saw_c008 = 1u;
                    }
                    if (rc == 0 && (!saw_c007 || !saw_c008)) rc = -1;
                    if (rc == 0 &&
                        ama10_core_multitask_data_reset_epoch(data,
                            AMA10_CORE_DATA_RAW_TEXT, 77u) == AMA10_CORE_DATA_OK &&
                        memcmp(saved_order, raw->base.order,
                               permutation_bytes) == 0) {
                        rc = 0;
                    } else {
                        rc = -1;
                    }
                    free(seen);
                    free(saved_order);
                }
                if (rc == 0) {
                    const uint64_t scan_limit =
                        raw->shard_bytes[0] < UINT64_C(1024) * 1024u ?
                        raw->shard_bytes[0] : UINT64_C(1024) * 1024u;
                    for (uint64_t offset = 0u;
                         offset + AMA10_CORE_RAW_TEXT_WINDOW_BYTES <= scan_limit;
                         offset += AMA10_CORE_RAW_TEXT_SEQUENCE_BYTES) {
                        if (core_data_seek(raw->shard_file[0], offset) != 0 ||
                            fread(raw->raw, 1u,
                                AMA10_CORE_RAW_TEXT_WINDOW_BYTES,
                                raw->shard_file[0]) !=
                                    AMA10_CORE_RAW_TEXT_WINDOW_BYTES) {
                            rc = -1;
                            break;
                        }
                        for (uint32_t i = 0u;
                             i < AMA10_CORE_RAW_TEXT_WINDOW_BYTES; ++i) {
                            if (raw->raw[i] == 0u) {
                                for (uint32_t j = 0u;
                                     j < AMA10_CORE_RAW_TEXT_WINDOW_BYTES; ++j)
                                    core_data_encode_raw_byte(raw->raw[j],
                                        &raw->ids[j], &raw->mask[j]);
                                if (raw->ids[i] != AMA10_TOK_MSG_END ||
                                    raw->mask[i] != 0u) rc = -1;
                                else {
                                    rc = 0;
                                    found_separator = 1;
                                }
                                break;
                            }
                        }
                        if (found_separator || rc == -1) break;
                    }
                    if (!found_separator && rc != -1) rc = -1;
                }
                break;
            }
            default: rc = -1; break;
        }
        if (rc != 0) {
            ama10_core_multitask_data_close(&data);
            return AMA10_CORE_DATA_ERR_VALUE;
        }
        checked++;
    }
    ama10_core_multitask_data_close(&data);
    *out_sources_checked = checked;
    return checked ? AMA10_CORE_DATA_OK : AMA10_CORE_DATA_ERR_ARGUMENT;
}
