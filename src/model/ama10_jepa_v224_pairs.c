#include "ama10_jepa_v224_pairs.h"

#include "ama10_sha256.h"

#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define V224_HEADER_BYTES 24u
#define V224_RGB_BYTES ((uint64_t)AMA10_JEPA_V224_HEIGHT * AMA10_JEPA_V224_WIDTH * 3u)
#define V224_SHA_CHUNK (1024u * 1024u)
#define V224_PHASH_SIDE 32u
#define V224_PHASH_FREQ 8u

struct ama10_jepa_v224_sampler {
    FILE *fp;
    uint32_t n_train, n_heldout, height, width, caption_capacity;
    uint64_t record_bytes, file_bytes, seed, epoch, position;
    uint32_t excluded_train_count, eligible_train_count;
    uint8_t pack_sha256[32];
    uint8_t excluded_train_ids_sha256[32];
    uint8_t *excluded_train;
    uint32_t *order;
    uint8_t *rgb;
    uint8_t *caption;
    size_t caption_length;
    ama10_jepa_token_ref_t *context_refs;
    ama10_jepa_token_ref_t target_refs[AMA10_JEPA_V224_TARGET_REFS];
};

struct ama10_jepa_v224_heldout_reader {
    ama10_jepa_v224_sampler_t *sampler;
    uint8_t *rgb_sha256_by_ordinal;
    uint32_t next_ordinal;
};

typedef struct {
    uint8_t rgb_sha256[32];
    uint8_t caption_sha256[32];
    uint8_t caption[AMA10_JEPA_V224_CAPTION_BYTES];
    uint32_t caption_length;
    uint64_t phash;
} v224_record_signature_t;

static uint32_t v224_u32le(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static int v224_add_u64(uint64_t a, uint64_t b, uint64_t *out) {
    if (!out || UINT64_MAX - a < b) return -1;
    *out = a + b;
    return 0;
}

static int v224_mul_u64(uint64_t a, uint64_t b, uint64_t *out) {
    if (!out || (b != 0 && a > UINT64_MAX / b)) return -1;
    *out = a * b;
    return 0;
}

static int v224_mul_size(size_t a, size_t b, size_t *out) {
    if (!out || (b != 0 && a > SIZE_MAX / b)) return -1;
    *out = a * b;
    return 0;
}

static uint64_t v224_wall_time_ns(void) {
    struct timespec ts;
    if (timespec_get(&ts, TIME_UTC) != TIME_UTC || ts.tv_sec < 0) return 0;
    return (uint64_t)ts.tv_sec * UINT64_C(1000000000) + (uint64_t)ts.tv_nsec;
}

/*
 * Standard-C seek in signed-long increments. This also permits a record file
 * larger than LONG_MAX without relying on a platform-specific file API.
 */
static int v224_seek_abs(FILE *fp, uint64_t offset) {
    uint64_t step;
    if (!fp || fseek(fp, 0L, SEEK_SET) != 0) return -1;
    step = (uint64_t)LONG_MAX;
    while (offset > step) {
        if (fseek(fp, LONG_MAX, SEEK_CUR) != 0) return -2;
        offset -= step;
    }
    if (offset > (uint64_t)LONG_MAX) return -3;
    return fseek(fp, (long)offset, SEEK_CUR) == 0 ? 0 : -4;
}

static int v224_stream_size_sha(FILE *fp, uint64_t *out_size, uint8_t digest[32]) {
    uint8_t *buffer;
    uint64_t total = 0;
    ama10_sha256_ctx_t sha;
    if (!fp || !out_size || !digest) return -1;
    buffer = (uint8_t *)malloc(V224_SHA_CHUNK);
    if (!buffer) return -2;
    if (fseek(fp, 0L, SEEK_SET) != 0) { free(buffer); return -3; }
    ama10_sha256_init(&sha);
    for (;;) {
        size_t got = fread(buffer, 1, V224_SHA_CHUNK, fp);
        if (got != 0) {
            if (UINT64_MAX - total < (uint64_t)got) { free(buffer); return -4; }
            total += (uint64_t)got;
            ama10_sha256_update(&sha, buffer, got);
        }
        if (got < V224_SHA_CHUNK) {
            if (ferror(fp)) { free(buffer); return -5; }
            break;
        }
    }
    free(buffer);
    ama10_sha256_final(&sha, digest);
    *out_size = total;
    clearerr(fp);
    return fseek(fp, 0L, SEEK_SET) == 0 ? 0 : -6;
}

static uint64_t v224_rng_next(uint64_t *state) {
    uint64_t x = *state;
    if (x == 0) x = UINT64_C(0x9e3779b97f4a7c15);
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    return x * UINT64_C(0x2545f4914f6cdd1d);
}

static int v224_make_permutation(ama10_jepa_v224_sampler_t *s, uint64_t epoch) {
    uint64_t rng;
    uint32_t eligible = 0;
    if (!s || !s->order || !s->excluded_train || s->eligible_train_count == 0) return -1;
    for (uint32_t i = 0; i < s->n_train; ++i)
        if (!s->excluded_train[i]) s->order[eligible++] = i;
    if (eligible != s->eligible_train_count) return -2;
    rng = s->seed ^ (epoch * UINT64_C(0xd6e8feb86659fd93));
    if (rng == 0) rng = UINT64_C(0xa0761d6478bd642f);
    for (uint32_t i = eligible; i > 1; --i) {
        uint32_t j = (uint32_t)(v224_rng_next(&rng) % (uint64_t)i);
        uint32_t tmp = s->order[i - 1];
        s->order[i - 1] = s->order[j];
        s->order[j] = tmp;
    }
    s->epoch = epoch;
    s->position = 0;
    return 0;
}

static int v224_caption_validate(const uint8_t *caption, size_t capacity,
                                 size_t *out_length) {
    size_t len = 0, i = 0;
    if (!caption || !out_length || capacity < 2) return -1;
    while (len < capacity && caption[len] != 0) ++len;
    if (len == 0 || len == capacity) return -2;
    for (i = len + 1; i < capacity; ++i) if (caption[i] != 0) return -3;
    i = 0;
    while (i < len) {
        uint8_t c = caption[i];
        if (c <= 0x7fu) { ++i; continue; }
        if (c >= 0xc2u && c <= 0xdfu) {
            if (i + 1 >= len || caption[i + 1] < 0x80u || caption[i + 1] > 0xbfu) return -4;
            i += 2;
            continue;
        }
        if (c >= 0xe0u && c <= 0xefu) {
            if (i + 2 >= len) return -5;
            if (caption[i + 1] < 0x80u || caption[i + 1] > 0xbfu ||
                caption[i + 2] < 0x80u || caption[i + 2] > 0xbfu) return -6;
            if ((c == 0xe0u && caption[i + 1] < 0xa0u) ||
                (c == 0xedu && caption[i + 1] >= 0xa0u)) return -7;
            i += 3;
            continue;
        }
        if (c >= 0xf0u && c <= 0xf4u) {
            if (i + 3 >= len) return -8;
            if (caption[i + 1] < 0x80u || caption[i + 1] > 0xbfu ||
                caption[i + 2] < 0x80u || caption[i + 2] > 0xbfu ||
                caption[i + 3] < 0x80u || caption[i + 3] > 0xbfu) return -9;
            if ((c == 0xf0u && caption[i + 1] < 0x90u) ||
                (c == 0xf4u && caption[i + 1] >= 0x90u)) return -10;
            i += 4;
            continue;
        }
        return -11;
    }
    *out_length = len;
    return 0;
}

static int v224_read_record(ama10_jepa_v224_sampler_t *s, uint64_t index,
                            uint8_t *rgb, uint8_t *caption) {
    uint64_t offset, record_index;
    if (!s || !s->fp || !rgb || !caption || index >= (uint64_t)s->n_train + s->n_heldout) return -1;
    if (v224_mul_u64(index, s->record_bytes, &record_index) != 0 ||
        v224_add_u64(V224_HEADER_BYTES, record_index, &offset) != 0) return -2;
    if (v224_seek_abs(s->fp, offset) != 0) return -3;
    if (fread(rgb, 1, (size_t)V224_RGB_BYTES, s->fp) != (size_t)V224_RGB_BYTES) return -4;
    if (fread(caption, 1, s->caption_capacity, s->fp) != s->caption_capacity) return -5;
    return 0;
}

static int v224_read_caption_at(ama10_jepa_v224_sampler_t *s, uint64_t index,
                                uint8_t *caption) {
    uint64_t record_offset, caption_offset;
    if (!s || !s->fp || !caption || index >= (uint64_t)s->n_train + s->n_heldout) return -1;
    if (v224_mul_u64(index, s->record_bytes, &record_offset) != 0 ||
        v224_add_u64(V224_HEADER_BYTES, record_offset, &record_offset) != 0 ||
        v224_add_u64(record_offset, V224_RGB_BYTES, &caption_offset) != 0) return -2;
    if (v224_seek_abs(s->fp, caption_offset) != 0) return -3;
    return fread(caption, 1, s->caption_capacity, s->fp) == s->caption_capacity ? 0 : -4;
}

typedef struct {
    uint8_t bytes[AMA10_JEPA_V224_CAPTION_BYTES];
    uint8_t sha256[32];
    uint32_t length;
} v224_caption_signature_t;

static void v224_store_u32le(uint8_t out[4], uint32_t v) {
    out[0] = (uint8_t)v;
    out[1] = (uint8_t)(v >> 8);
    out[2] = (uint8_t)(v >> 16);
    out[3] = (uint8_t)(v >> 24);
}

static int v224_build_caption_filter(ama10_jepa_v224_sampler_t *s) {
    v224_caption_signature_t *heldout = NULL;
    uint8_t *caption = NULL;
    ama10_sha256_ctx_t exclusion_sha;
    size_t heldout_bytes;
    uint32_t excluded = 0;
    int rc = -1;
    if (!s || !s->excluded_train) return -1;
    if (v224_mul_size((size_t)s->n_heldout, sizeof(*heldout), &heldout_bytes) != 0) return -2;
    heldout = (v224_caption_signature_t *)calloc(1u, heldout_bytes);
    caption = (uint8_t *)malloc(s->caption_capacity);
    if (!heldout || !caption) { rc = -3; goto cleanup; }
    for (uint32_t i = 0; i < s->n_heldout; ++i) {
        size_t len;
        if (v224_read_caption_at(s, (uint64_t)s->n_train + i, heldout[i].bytes) != 0 ||
            v224_caption_validate(heldout[i].bytes, s->caption_capacity, &len) != 0) { rc = -4; goto cleanup; }
        heldout[i].length = (uint32_t)len;
        ama10_sha256_bytes(heldout[i].bytes, len, heldout[i].sha256);
    }
    ama10_sha256_init(&exclusion_sha);
    for (uint32_t id = 0; id < s->n_train; ++id) {
        size_t len;
        uint8_t digest[32];
        int duplicate = 0;
        if (v224_read_caption_at(s, id, caption) != 0 ||
            v224_caption_validate(caption, s->caption_capacity, &len) != 0) { rc = -5; goto cleanup; }
        ama10_sha256_bytes(caption, len, digest);
        for (uint32_t t = 0; t < s->n_heldout; ++t) {
            if (heldout[t].length == len && memcmp(heldout[t].sha256, digest, 32) == 0 &&
                memcmp(heldout[t].bytes, caption, len) == 0) { duplicate = 1; break; }
        }
        if (duplicate) {
            uint8_t id_le[4], len_le[4];
            s->excluded_train[id] = 1;
            ++excluded;
            v224_store_u32le(id_le, id);
            v224_store_u32le(len_le, (uint32_t)len);
            ama10_sha256_update(&exclusion_sha, id_le, sizeof(id_le));
            ama10_sha256_update(&exclusion_sha, len_le, sizeof(len_le));
            ama10_sha256_update(&exclusion_sha, caption, len);
        }
    }
    if (excluded >= s->n_train) { rc = -6; goto cleanup; }
    s->excluded_train_count = excluded;
    s->eligible_train_count = s->n_train - excluded;
    ama10_sha256_final(&exclusion_sha, s->excluded_train_ids_sha256);
    rc = 0;
cleanup:
    free(heldout);
    free(caption);
    return rc;
}

static int v224_make_pair(ama10_jepa_v224_sampler_t *s, uint32_t record_id,
                          ama10_jepa_v224_pair_t *out) {
    ama10_jepa_target_query_t q;
    size_t cap_len;
    ama10_sha256_ctx_t record_sha;
    if (!s || !out || record_id >= s->n_train) return -1;
    if (v224_read_record(s, record_id, s->rgb, s->caption) != 0) return -2;
    if (v224_caption_validate(s->caption, s->caption_capacity, &cap_len) != 0) return -3;
    s->caption_length = cap_len;
    memset(&q, 0, sizeof(q));
    q.schema_version = AMA10_JEPA_QUERY_SCHEMA_VERSION;
    q.source_modality_mask = AMA10_JEPA_QUERY_MODALITY_BIT(AMA10_JEPA_QUERY_TEXT);
    q.target_modality = AMA10_JEPA_QUERY_IMAGE;
    q.target_rank = 2;
    q.source_extent[AMA10_JEPA_QUERY_TEXT][0] = (uint32_t)cap_len;
    q.target_extent[0] = AMA10_JEPA_V224_TARGET_GRID;
    q.target_extent[1] = AMA10_JEPA_V224_TARGET_GRID;
    q.target_size[0] = AMA10_JEPA_V224_TARGET_GRID;
    q.target_size[1] = AMA10_JEPA_V224_TARGET_GRID;
    for (size_t i = 0; i < cap_len; ++i) {
        memset(&s->context_refs[i], 0, sizeof(s->context_refs[i]));
        s->context_refs[i].modality = AMA10_JEPA_QUERY_TEXT;
        s->context_refs[i].coordinate[0] = (uint32_t)i;
    }
    for (uint32_t row = 0; row < AMA10_JEPA_V224_TARGET_GRID; ++row) {
        for (uint32_t col = 0; col < AMA10_JEPA_V224_TARGET_GRID; ++col) {
            size_t ix = (size_t)row * AMA10_JEPA_V224_TARGET_GRID + col;
            memset(&s->target_refs[ix], 0, sizeof(s->target_refs[ix]));
            s->target_refs[ix].modality = AMA10_JEPA_QUERY_IMAGE;
            s->target_refs[ix].coordinate[0] = row;
            s->target_refs[ix].coordinate[1] = col;
        }
    }
    if (ama10_jepa_target_query_validate(&q) != AMA10_JEPA_QUERY_OK ||
        ama10_jepa_target_pair_validate(&q, s->context_refs, cap_len,
                                        s->target_refs, AMA10_JEPA_V224_TARGET_REFS) != AMA10_JEPA_QUERY_OK) return -4;
    memset(out, 0, sizeof(*out));
    out->schema_version = AMA10_JEPA_V224_SCHEMA_VERSION;
    out->split = AMA10_JEPA_V224_SPLIT_TRAIN;
    out->record_id = record_id;
    out->rgb = s->rgb;
    out->rgb_bytes = (size_t)V224_RGB_BYTES;
    out->caption_utf8 = s->caption;
    out->caption_bytes = cap_len;
    out->context_refs = s->context_refs;
    out->context_ref_count = cap_len;
    out->target_refs = s->target_refs;
    out->target_ref_count = AMA10_JEPA_V224_TARGET_REFS;
    out->query = q;
    if (ama10_jepa_target_query_encode(&q, out->query_features) != AMA10_JEPA_QUERY_OK) return -5;
    ama10_sha256_init(&record_sha);
    ama10_sha256_update(&record_sha, s->rgb, (size_t)V224_RGB_BYTES);
    ama10_sha256_update(&record_sha, s->caption, s->caption_capacity);
    ama10_sha256_final(&record_sha, out->record_sha256);
    return 0;
}

int ama10_jepa_v224_open(ama10_jepa_v224_sampler_t **out,
                         const char *pack_path, uint64_t sampler_seed,
                         ama10_jepa_v224_info_t *out_info) {
    ama10_jepa_v224_sampler_t *s = NULL;
    uint8_t header[V224_HEADER_BYTES];
    uint64_t records, payload_bytes, expected_bytes, actual_bytes;
    size_t order_bytes, context_bytes;
    if (!out || !pack_path) return -1;
    *out = NULL;
    s = (ama10_jepa_v224_sampler_t *)calloc(1, sizeof(*s));
    if (!s) return -2;
    s->fp = fopen(pack_path, "rb");
    if (!s->fp) { free(s); return -3; }
    if (fread(header, 1, sizeof(header), s->fp) != sizeof(header) || memcmp(header, "V224", 4) != 0) {
        ama10_jepa_v224_close(&s); return -4;
    }
    s->n_train = v224_u32le(header + 4);
    s->n_heldout = v224_u32le(header + 8);
    s->height = v224_u32le(header + 12);
    s->width = v224_u32le(header + 16);
    s->caption_capacity = v224_u32le(header + 20);
    if (s->n_train == 0 || s->n_heldout == 0 ||
        s->height != AMA10_JEPA_V224_HEIGHT || s->width != AMA10_JEPA_V224_WIDTH ||
        s->caption_capacity != AMA10_JEPA_V224_CAPTION_BYTES) {
        ama10_jepa_v224_close(&s); return -5;
    }
    if (v224_add_u64(V224_RGB_BYTES, s->caption_capacity, &s->record_bytes) != 0 ||
        v224_add_u64(s->n_train, s->n_heldout, &records) != 0 ||
        v224_mul_u64(records, s->record_bytes, &payload_bytes) != 0 ||
        v224_add_u64(V224_HEADER_BYTES, payload_bytes, &expected_bytes) != 0) {
        ama10_jepa_v224_close(&s); return -6;
    }
    if (v224_stream_size_sha(s->fp, &actual_bytes, s->pack_sha256) != 0 || actual_bytes != expected_bytes) {
        ama10_jepa_v224_close(&s); return -7;
    }
    s->file_bytes = actual_bytes;
    s->seed = sampler_seed ? sampler_seed : UINT64_C(0x6a09e667f3bcc909);
    if (v224_mul_size((size_t)s->n_train, sizeof(*s->order), &order_bytes) != 0 ||
        v224_mul_size((size_t)s->caption_capacity, sizeof(*s->context_refs), &context_bytes) != 0) {
        ama10_jepa_v224_close(&s); return -8;
    }
    s->order = (uint32_t *)malloc(order_bytes);
    s->rgb = (uint8_t *)malloc((size_t)V224_RGB_BYTES);
    s->caption = (uint8_t *)malloc(s->caption_capacity);
    s->context_refs = (ama10_jepa_token_ref_t *)malloc(context_bytes);
    if (s->context_refs) memset(s->context_refs, 0, context_bytes);
    s->excluded_train = (uint8_t *)calloc(s->n_train, 1u);
    if (!s->order || !s->rgb || !s->caption || !s->context_refs || !s->excluded_train) {
        ama10_jepa_v224_close(&s); return -9;
    }
    if (v224_build_caption_filter(s) != 0) { ama10_jepa_v224_close(&s); return -10; }
    if (v224_make_permutation(s, 0) != 0) { ama10_jepa_v224_close(&s); return -11; }
    if (out_info) {
        memset(out_info, 0, sizeof(*out_info));
        out_info->train_count = s->n_train;
        out_info->heldout_count = s->n_heldout;
        out_info->height = s->height;
        out_info->width = s->width;
        out_info->caption_capacity = s->caption_capacity;
        out_info->record_bytes = s->record_bytes;
        out_info->file_bytes = s->file_bytes;
        memcpy(out_info->pack_sha256, s->pack_sha256, 32);
        out_info->caption_filter_version = AMA10_JEPA_V224_CAPTION_FILTER_VERSION;
        out_info->excluded_train_count = s->excluded_train_count;
        out_info->eligible_train_count = s->eligible_train_count;
        memcpy(out_info->excluded_train_ids_sha256, s->excluded_train_ids_sha256, 32);
    }
    *out = s;
    return 0;
}

void ama10_jepa_v224_close(ama10_jepa_v224_sampler_t **sampler) {
    ama10_jepa_v224_sampler_t *s;
    if (!sampler || !*sampler) return;
    s = *sampler;
    if (s->fp) fclose(s->fp);
    free(s->order);
    free(s->excluded_train);
    free(s->rgb);
    free(s->caption);
    free(s->context_refs);
    memset(s, 0, sizeof(*s));
    free(s);
    *sampler = NULL;
}

int ama10_jepa_v224_heldout_open(
    ama10_jepa_v224_heldout_reader_t **out, const char *pack_path,
    uint32_t expected_heldout_count,
    const uint8_t expected_pack_sha256[32],
    const uint8_t expected_heldout_records_sha256[32]) {
    ama10_jepa_v224_heldout_reader_t *reader = NULL;
    ama10_jepa_v224_info_t info;
    ama10_sha256_ctx_t heldout_sha;
    uint8_t digest[32];
    size_t rgb_hash_bytes;
    int rc = -1;
    if (!out) return -1;
    *out = NULL;
    if (!pack_path || !expected_pack_sha256 ||
        !expected_heldout_records_sha256 ||
        expected_heldout_count != AMA10_JEPA_V224_EXPECTED_HELDOUT_COUNT)
        return -1;
    memset(&info, 0, sizeof(info));
    reader = (ama10_jepa_v224_heldout_reader_t *)calloc(1u, sizeof(*reader));
    if (!reader) return -2;
    if (ama10_jepa_v224_open(&reader->sampler, pack_path, 0, &info) != 0) {
        rc = -3;
        goto fail;
    }
    if (info.heldout_count != expected_heldout_count) {
        rc = -4;
        goto fail;
    }
    if (memcmp(info.pack_sha256, expected_pack_sha256, 32) != 0) {
        rc = -5;
        goto fail;
    }
    if (v224_mul_size((size_t)info.heldout_count, 32u, &rgb_hash_bytes) != 0) {
        rc = -6;
        goto fail;
    }
    reader->rgb_sha256_by_ordinal = (uint8_t *)malloc(rgb_hash_bytes);
    if (!reader->rgb_sha256_by_ordinal) {
        rc = -6;
        goto fail;
    }

    /*
     * Match the pack manifest's existing heldout_records_sha256 definition:
     * ordered raw RGB bytes followed by the full fixed-capacity caption field.
     * Caption bytes stay private and are only validated before hashing.
     */
    ama10_sha256_init(&heldout_sha);
    for (uint32_t i = 0; i < info.heldout_count; ++i) {
        uint64_t record_id = (uint64_t)info.train_count + i;
        size_t caption_length;
        if (v224_read_record(reader->sampler, record_id,
                             reader->sampler->rgb,
                             reader->sampler->caption) != 0 ||
            v224_caption_validate(reader->sampler->caption,
                                  reader->sampler->caption_capacity,
                                  &caption_length) != 0) {
            rc = -7;
            goto fail;
        }
        (void)caption_length;
        ama10_sha256_bytes(reader->sampler->rgb,
                           (size_t)V224_RGB_BYTES,
                           reader->rgb_sha256_by_ordinal + (size_t)i * 32u);
        ama10_sha256_update(&heldout_sha, reader->sampler->rgb,
                            (size_t)V224_RGB_BYTES);
        ama10_sha256_update(&heldout_sha, reader->sampler->caption,
                            reader->sampler->caption_capacity);
    }
    ama10_sha256_final(&heldout_sha, digest);
    if (memcmp(digest, expected_heldout_records_sha256, 32) != 0) {
        rc = -8;
        goto fail;
    }
    *out = reader;
    return 0;

fail:
    if (reader) {
        ama10_jepa_v224_close(&reader->sampler);
        free(reader->rgb_sha256_by_ordinal);
        free(reader);
    }
    return rc;
}

void ama10_jepa_v224_heldout_close(
    ama10_jepa_v224_heldout_reader_t **reader_ptr) {
    ama10_jepa_v224_heldout_reader_t *reader;
    if (!reader_ptr || !*reader_ptr) return;
    reader = *reader_ptr;
    ama10_jepa_v224_close(&reader->sampler);
    free(reader->rgb_sha256_by_ordinal);
    memset(reader, 0, sizeof(*reader));
    free(reader);
    *reader_ptr = NULL;
}

uint32_t ama10_jepa_v224_heldout_count(
    const ama10_jepa_v224_heldout_reader_t *reader) {
    if (!reader || !reader->sampler ||
        reader->sampler->n_heldout != AMA10_JEPA_V224_EXPECTED_HELDOUT_COUNT)
        return 0;
    return reader->sampler->n_heldout;
}

int ama10_jepa_v224_heldout_read_record(
    ama10_jepa_v224_heldout_reader_t *reader, uint64_t record_id,
    ama10_jepa_v224_heldout_rgb_t *out_rgb) {
    ama10_jepa_v224_heldout_rgb_t result;
    ama10_jepa_v224_sampler_t *s;
    size_t caption_length;
    uint8_t rgb_sha256[32];
    uint32_t ordinal;
    if (!reader || !(s = reader->sampler) || !out_rgb) return -1;
    if (s->n_heldout != AMA10_JEPA_V224_EXPECTED_HELDOUT_COUNT) return -2;
    if (record_id < (uint64_t)s->n_train) return -3;
    if (record_id >= (uint64_t)s->n_train + s->n_heldout) return -4;
    ordinal = (uint32_t)(record_id - s->n_train);
    if (v224_read_record(s, record_id, s->rgb, s->caption) != 0) return -5;
    if (v224_caption_validate(s->caption, s->caption_capacity,
                              &caption_length) != 0) return -6;
    (void)caption_length;
    ama10_sha256_bytes(s->rgb, (size_t)V224_RGB_BYTES, rgb_sha256);
    if (!reader->rgb_sha256_by_ordinal ||
        memcmp(rgb_sha256,
               reader->rgb_sha256_by_ordinal + (size_t)ordinal * 32u,
               sizeof(rgb_sha256)) != 0) return -7;

    memset(&result, 0, sizeof(result));
    result.split = AMA10_JEPA_V224_SPLIT_HELDOUT;
    result.record_id = record_id;
    result.rgb = s->rgb;
    result.rgb_bytes = (size_t)V224_RGB_BYTES;
    memcpy(result.rgb_sha256, rgb_sha256, sizeof(rgb_sha256));
    *out_rgb = result;
    return 0;
}

int ama10_jepa_v224_heldout_next(
    ama10_jepa_v224_heldout_reader_t *reader,
    ama10_jepa_v224_heldout_rgb_t *out_rgb) {
    uint64_t record_id;
    int rc;
    if (!reader || !reader->sampler || !out_rgb) return -1;
    if (reader->next_ordinal >= reader->sampler->n_heldout) return 1;
    record_id = (uint64_t)reader->sampler->n_train + reader->next_ordinal;
    rc = ama10_jepa_v224_heldout_read_record(reader, record_id, out_rgb);
    if (rc == 0) ++reader->next_ordinal;
    return rc;
}

int ama10_jepa_v224_heldout_reader_self_test(
    ama10_jepa_v224_heldout_reader_t *reader) {
    ama10_jepa_v224_heldout_rgb_t view, untouched;
    uint8_t digest[32];
    uint32_t saved_ordinal;
    uint64_t first_id, second_id, last_id, end_id;
    int rc = -1;
    if (!reader || !reader->sampler ||
        reader->sampler->n_heldout != AMA10_JEPA_V224_EXPECTED_HELDOUT_COUNT ||
        reader->sampler->n_train == 0) return -1;
    first_id = reader->sampler->n_train;
    second_id = first_id + 1u;
    last_id = first_id + reader->sampler->n_heldout - 1u;
    end_id = first_id + reader->sampler->n_heldout;

    memset(&untouched, 0xa5, sizeof(untouched));
    view = untouched;
    if (ama10_jepa_v224_heldout_read_record(reader, first_id - 1u, &view) == 0 ||
        memcmp(&view, &untouched, sizeof(view)) != 0) return -2;
    if (ama10_jepa_v224_heldout_read_record(reader, end_id, &view) == 0 ||
        memcmp(&view, &untouched, sizeof(view)) != 0) return -3;

    if (ama10_jepa_v224_heldout_read_record(reader, first_id, &view) != 0 ||
        view.split != AMA10_JEPA_V224_SPLIT_HELDOUT ||
        view.record_id != first_id || view.rgb == NULL ||
        view.rgb_bytes != (size_t)V224_RGB_BYTES) return -4;
    ama10_sha256_bytes(view.rgb, view.rgb_bytes, digest);
    if (memcmp(digest, view.rgb_sha256, sizeof(digest)) != 0) return -5;
    if (ama10_jepa_v224_heldout_read_record(reader, last_id, &view) != 0 ||
        view.split != AMA10_JEPA_V224_SPLIT_HELDOUT ||
        view.record_id != last_id || view.rgb == NULL ||
        view.rgb_bytes != (size_t)V224_RGB_BYTES) return -6;
    ama10_sha256_bytes(view.rgb, view.rgb_bytes, digest);
    if (memcmp(digest, view.rgb_sha256, sizeof(digest)) != 0) return -7;

    saved_ordinal = reader->next_ordinal;
    reader->next_ordinal = 0;
    if (ama10_jepa_v224_heldout_next(reader, &view) != 0 ||
        view.record_id != first_id || view.split != AMA10_JEPA_V224_SPLIT_HELDOUT ||
        ama10_jepa_v224_heldout_next(reader, &view) != 0 ||
        view.record_id != second_id || view.split != AMA10_JEPA_V224_SPLIT_HELDOUT) {
        rc = -8;
        goto restore;
    }
    reader->next_ordinal = reader->sampler->n_heldout;
    view = untouched;
    if (ama10_jepa_v224_heldout_next(reader, &view) != 1 ||
        memcmp(&view, &untouched, sizeof(view)) != 0) {
        rc = -9;
        goto restore;
    }
    rc = 0;
restore:
    reader->next_ordinal = saved_ordinal;
    return rc;
}

int ama10_jepa_v224_reset_epoch(ama10_jepa_v224_sampler_t *sampler,
                                uint64_t epoch) {
    return v224_make_permutation(sampler, epoch);
}

int ama10_jepa_v224_next(ama10_jepa_v224_sampler_t *sampler,
                         ama10_jepa_v224_pair_t *out_pair) {
    uint32_t index;
    if (!sampler || !out_pair) return -1;
    if (sampler->position >= sampler->eligible_train_count) return 1;
    index = sampler->order[sampler->position];
    if (index >= sampler->n_train || sampler->excluded_train[index] ||
        v224_make_pair(sampler, index, out_pair) != 0) return -2;
    ++sampler->position;
    return 0;
}

int ama10_jepa_v224_get_cursor(const ama10_jepa_v224_sampler_t *sampler,
                               ama10_jepa_v224_cursor_t *out_cursor) {
    if (!sampler || !out_cursor) return -1;
    memset(out_cursor, 0, sizeof(*out_cursor));
    out_cursor->schema_version = AMA10_JEPA_V224_SCHEMA_VERSION;
    out_cursor->seed = sampler->seed;
    out_cursor->epoch = sampler->epoch;
    out_cursor->position = sampler->position;
    memcpy(out_cursor->pack_sha256, sampler->pack_sha256, 32);
    out_cursor->caption_filter_version = AMA10_JEPA_V224_CAPTION_FILTER_VERSION;
    out_cursor->excluded_train_count = sampler->excluded_train_count;
    out_cursor->eligible_train_count = sampler->eligible_train_count;
    memcpy(out_cursor->excluded_train_ids_sha256, sampler->excluded_train_ids_sha256, 32);
    return 0;
}

int ama10_jepa_v224_set_cursor(ama10_jepa_v224_sampler_t *sampler,
                               const ama10_jepa_v224_cursor_t *cursor) {
    if (!sampler || !cursor || cursor->schema_version != AMA10_JEPA_V224_SCHEMA_VERSION ||
        cursor->seed != sampler->seed || cursor->position > sampler->eligible_train_count ||
        cursor->caption_filter_version != AMA10_JEPA_V224_CAPTION_FILTER_VERSION ||
        cursor->excluded_train_count != sampler->excluded_train_count ||
        cursor->eligible_train_count != sampler->eligible_train_count ||
        memcmp(cursor->pack_sha256, sampler->pack_sha256, 32) != 0 ||
        memcmp(cursor->excluded_train_ids_sha256, sampler->excluded_train_ids_sha256, 32) != 0) return -1;
    if (v224_make_permutation(sampler, cursor->epoch) != 0) return -2;
    sampler->position = cursor->position;
    return 0;
}

static int v224_json_uint(const char *json, const char *key, uint64_t *out) {
    char pattern[96];
    const char *p;
    char *end;
    unsigned long long v;
    if (!json || !key || !out || snprintf(pattern, sizeof(pattern), "\"%s\"", key) < 0) return -1;
    p = strstr(json, pattern);
    if (!p || !(p = strchr(p, ':'))) return -2;
    ++p;
    while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') ++p;
    v = strtoull(p, &end, 10);
    if (end == p) return -3;
    *out = (uint64_t)v;
    return 0;
}

static int v224_json_sha256(const char *json, const char *key, uint8_t out[32]) {
    char pattern[96];
    const char *p;
    if (!json || !key || !out || snprintf(pattern, sizeof(pattern), "\"%s\"", key) < 0) return -1;
    p = strstr(json, pattern);
    if (!p || !(p = strchr(p, ':')) || !(p = strchr(p, '"'))) return -2;
    ++p;
    for (size_t i = 0; i < 32; ++i) {
        unsigned hi, lo;
        char a = p[2 * i], b = p[2 * i + 1];
        if (!a || !b) return -3;
        hi = a >= '0' && a <= '9' ? (unsigned)(a - '0') :
             a >= 'a' && a <= 'f' ? (unsigned)(a - 'a' + 10) :
             a >= 'A' && a <= 'F' ? (unsigned)(a - 'A' + 10) : 16u;
        lo = b >= '0' && b <= '9' ? (unsigned)(b - '0') :
             b >= 'a' && b <= 'f' ? (unsigned)(b - 'a' + 10) :
             b >= 'A' && b <= 'F' ? (unsigned)(b - 'A' + 10) : 16u;
        if (hi > 15u || lo > 15u) return -4;
        out[i] = (uint8_t)((hi << 4) | lo);
    }
    return p[64] == '"' ? 0 : -5;
}

static int v224_read_manifest(const char *path, uint64_t *train, uint64_t *heldout,
                              uint8_t expected_heldout_sha[32]) {
    FILE *fp;
    char *json;
    long size;
    int rc;
    if (!path || !train || !heldout || !expected_heldout_sha) return -1;
    fp = fopen(path, "rb");
    if (!fp) return -2;
    if (fseek(fp, 0L, SEEK_END) != 0 || (size = ftell(fp)) < 0 || size > 65536L || fseek(fp, 0L, SEEK_SET) != 0) {
        fclose(fp); return -3;
    }
    json = (char *)malloc((size_t)size + 1u);
    if (!json) { fclose(fp); return -4; }
    if (fread(json, 1, (size_t)size, fp) != (size_t)size) { free(json); fclose(fp); return -5; }
    json[size] = 0;
    fclose(fp);
    rc = v224_json_uint(json, "train_count", train);
    if (rc == 0) rc = v224_json_uint(json, "test_count", heldout);
    if (rc == 0) rc = v224_json_sha256(json, "heldout_records_sha256", expected_heldout_sha);
    free(json);
    return rc;
}

static int v224_cmp_double(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static uint64_t v224_phash(const uint8_t *rgb) {
    static const double pi = 3.14159265358979323846264338327950288;
    double basis[V224_PHASH_FREQ][V224_PHASH_SIDE];
    double gray[V224_PHASH_SIDE][V224_PHASH_SIDE];
    double horizontal[V224_PHASH_SIDE][V224_PHASH_FREQ];
    double coeff[64], ac[63];
    size_t ai = 0;
    if (!rgb) return 0;
    for (unsigned u = 0; u < V224_PHASH_FREQ; ++u)
        for (unsigned x = 0; x < V224_PHASH_SIDE; ++x)
            basis[u][x] = cos(pi * ((double)x + 0.5) * (double)u / (double)V224_PHASH_SIDE);
    for (unsigned y = 0; y < V224_PHASH_SIDE; ++y) {
        for (unsigned x = 0; x < V224_PHASH_SIDE; ++x) {
            uint64_t sum = 0;
            for (unsigned dy = 0; dy < 7; ++dy) {
                for (unsigned dx = 0; dx < 7; ++dx) {
                    size_t p = ((size_t)(y * 7u + dy) * AMA10_JEPA_V224_WIDTH + (x * 7u + dx)) * 3u;
                    sum += (uint64_t)77u * rgb[p] + (uint64_t)150u * rgb[p + 1] + (uint64_t)29u * rgb[p + 2];
                }
            }
            gray[y][x] = (double)(sum / 49u) / 256.0;
        }
    }
    for (unsigned y = 0; y < V224_PHASH_SIDE; ++y)
        for (unsigned u = 0; u < V224_PHASH_FREQ; ++u) {
            double sum = 0.0;
            for (unsigned x = 0; x < V224_PHASH_SIDE; ++x) sum += gray[y][x] * basis[u][x];
            horizontal[y][u] = sum;
        }
    for (unsigned v = 0; v < V224_PHASH_FREQ; ++v)
        for (unsigned u = 0; u < V224_PHASH_FREQ; ++u) {
            double sum = 0.0;
            for (unsigned y = 0; y < V224_PHASH_SIDE; ++y) sum += horizontal[y][u] * basis[v][y];
            coeff[v * V224_PHASH_FREQ + u] = sum;
            if (v != 0 || u != 0) ac[ai++] = sum;
        }
    qsort(ac, 63, sizeof(ac[0]), v224_cmp_double);
    {
        const double median = ac[31];
        uint64_t hash = 0;
        for (unsigned i = 0; i < 64; ++i) if (coeff[i] > median) hash |= UINT64_C(1) << i;
        return hash;
    }
}

static unsigned v224_popcount64(uint64_t x) {
    x -= (x >> 1) & UINT64_C(0x5555555555555555);
    x = (x & UINT64_C(0x3333333333333333)) + ((x >> 2) & UINT64_C(0x3333333333333333));
    x = (x + (x >> 4)) & UINT64_C(0x0f0f0f0f0f0f0f0f);
    return (unsigned)((x * UINT64_C(0x0101010101010101)) >> 56);
}

static int v224_load_train_signature(ama10_jepa_v224_sampler_t *s, uint64_t id,
                                     uint8_t *rgb, uint8_t *caption,
                                     uint8_t rgb_sha[32], uint8_t caption_sha[32],
                                     size_t *caption_length) {
    if (v224_read_record(s, id, rgb, caption) != 0 ||
        v224_caption_validate(caption, s->caption_capacity, caption_length) != 0) return -1;
    ama10_sha256_bytes(rgb, (size_t)V224_RGB_BYTES, rgb_sha);
    ama10_sha256_bytes(caption, *caption_length, caption_sha);
    return 0;
}

static int v224_cursor_self_test(ama10_jepa_v224_sampler_t *s) {
    ama10_jepa_v224_cursor_t start, after_first, bad;
    ama10_jepa_v224_pair_t first, second, replay, a, b;
    uint8_t first_sha[32], second_sha[32];
    if (!s || ama10_jepa_v224_reset_epoch(s, 0) != 0 ||
        ama10_jepa_v224_get_cursor(s, &start) != 0 || start.position != 0 ||
        ama10_jepa_v224_next(s, &first) != 0 || first.split != AMA10_JEPA_V224_SPLIT_TRAIN ||
        ama10_jepa_v224_get_cursor(s, &after_first) != 0 || after_first.position != 1 ||
        ama10_jepa_v224_next(s, &second) != 0) return -1;
    memcpy(first_sha, first.record_sha256, sizeof(first_sha));
    memcpy(second_sha, second.record_sha256, sizeof(second_sha));
    if (ama10_jepa_v224_set_cursor(s, &after_first) != 0 ||
        ama10_jepa_v224_next(s, &replay) != 0 || replay.record_id != second.record_id ||
        memcmp(replay.record_sha256, second_sha, sizeof(second_sha)) != 0) return -2;
    bad = after_first;
    bad.position = (uint64_t)s->eligible_train_count + 1u;
    if (ama10_jepa_v224_set_cursor(s, &bad) == 0) return -3;
    bad = after_first;
    bad.pack_sha256[0] ^= 1u;
    if (ama10_jepa_v224_set_cursor(s, &bad) == 0) return -4;
    if (ama10_jepa_v224_reset_epoch(s, 11) != 0 || ama10_jepa_v224_next(s, &a) != 0 ||
        ama10_jepa_v224_reset_epoch(s, 11) != 0 || ama10_jepa_v224_next(s, &b) != 0 ||
        a.record_id != b.record_id || memcmp(a.record_sha256, b.record_sha256, 32) != 0) return -5;
    if (ama10_jepa_v224_reset_epoch(s, 0) != 0 || ama10_jepa_v224_next(s, &replay) != 0 ||
        replay.record_id != first.record_id || memcmp(replay.record_sha256, first_sha, 32) != 0) return -6;
    return 0;
}

int ama10_jepa_v224_self_test(const char *pack_path, const char *manifest_path,
                              ama10_jepa_v224_selftest_report_t *out_report) {
    ama10_jepa_v224_sampler_t *s = NULL;
    ama10_jepa_v224_info_t info;
    ama10_jepa_v224_selftest_report_t report;
    ama10_jepa_v224_pair_t pair;
    v224_record_signature_t *train = NULL;
    uint8_t *visited = NULL, *test_rgb = NULL, *test_caption = NULL, *train_rgb = NULL;
    uint64_t manifest_train = 0, manifest_heldout = 0;
    uint8_t expected_heldout_sha[32];
    ama10_sha256_ctx_t heldout_sha;
    size_t actual_caption_len = 0;
    int rc = -1;
    size_t train_signature_bytes;
    clock_t start, end;
    uint64_t wall_start, wall_end;
    memset(&report, 0, sizeof(report));
    memset(&info, 0, sizeof(info));
    start = clock();
    wall_start = v224_wall_time_ns();
    if (!pack_path || !manifest_path || !out_report) return -1;
    if (v224_read_manifest(manifest_path, &manifest_train, &manifest_heldout, expected_heldout_sha) != 0) return -2;
    if (ama10_jepa_v224_open(&s, pack_path, UINT64_C(0x564e3232344a4550), &info) != 0) return -3;
    if (manifest_train != info.train_count || manifest_heldout != info.heldout_count) { rc = -4; goto cleanup; }
    memcpy(report.pack_sha256, info.pack_sha256, 32);
    memcpy(report.expected_heldout_sha256, expected_heldout_sha, 32);
    memcpy(report.excluded_train_ids_sha256, info.excluded_train_ids_sha256, 32);
    if (v224_cursor_self_test(s) != 0) { rc = -14; goto cleanup; }
    printf("[V224-CURSOR-TEST] PASS deterministic_epoch=11 replay=exact pack+filter_bound=checked eligible=%u\n", info.eligible_train_count);
    if (ama10_jepa_v224_reset_epoch(s, 0) != 0) { rc = -17; goto cleanup; }
    if (v224_mul_size((size_t)info.train_count, sizeof(*train), &train_signature_bytes) != 0) { rc = -5; goto cleanup; }
    train = (v224_record_signature_t *)calloc(1u, train_signature_bytes);
    visited = (uint8_t *)calloc(info.train_count, 1u);
    test_rgb = (uint8_t *)malloc((size_t)V224_RGB_BYTES);
    train_rgb = (uint8_t *)malloc((size_t)V224_RGB_BYTES);
    test_caption = (uint8_t *)malloc(info.caption_capacity);
    if (!train || !visited || !test_rgb || !train_rgb || !test_caption) { rc = -6; goto cleanup; }
    report.estimated_peak_bytes = (uint64_t)info.train_count * sizeof(*train) +
        (uint64_t)info.train_count + 3u * V224_RGB_BYTES + info.caption_capacity +
        (uint64_t)info.train_count * sizeof(uint32_t) +
        (uint64_t)info.train_count +
        (uint64_t)info.caption_capacity * sizeof(ama10_jepa_token_ref_t) +
        AMA10_JEPA_V224_TARGET_REFS * sizeof(ama10_jepa_token_ref_t);
    report.eligible_train_records = info.eligible_train_count;
    report.excluded_train_records = info.excluded_train_count;

    for (uint32_t i = 0; i < info.eligible_train_count; ++i) {
        uint64_t id;
        if (ama10_jepa_v224_next(s, &pair) != 0 || pair.split != AMA10_JEPA_V224_SPLIT_TRAIN ||
            pair.record_id >= info.train_count || s->excluded_train[pair.record_id] ||
            visited[pair.record_id]) { rc = -7; goto cleanup; }
        id = pair.record_id;
        visited[id] = 1;
        ++report.pairs_validated;
        if (pair.rgb != s->rgb || pair.caption_utf8 != s->caption || pair.rgb_bytes != (size_t)V224_RGB_BYTES ||
            v224_caption_validate(pair.caption_utf8, s->caption_capacity, &actual_caption_len) != 0 ||
            actual_caption_len != pair.caption_bytes) { rc = -8; goto cleanup; }
        ama10_sha256_bytes(pair.rgb, pair.rgb_bytes, train[id].rgb_sha256);
        ama10_sha256_bytes(pair.caption_utf8, pair.caption_bytes, train[id].caption_sha256);
        train[id].caption_length = (uint32_t)pair.caption_bytes;
        memset(train[id].caption, 0, sizeof(train[id].caption));
        memcpy(train[id].caption, pair.caption_utf8, pair.caption_bytes);
        train[id].phash = v224_phash(pair.rgb);
    }
    if (ama10_jepa_v224_next(s, &pair) != 1 || report.pairs_validated != info.eligible_train_count) { rc = -9; goto cleanup; }
    for (uint32_t i = 0; i < info.train_count; ++i) {
        if (visited[i] == s->excluded_train[i]) { rc = -10; goto cleanup; }
        if (s->excluded_train[i]) {
            if (v224_read_record(s, i, s->rgb, s->caption) != 0 ||
                v224_caption_validate(s->caption, info.caption_capacity, &actual_caption_len) != 0) { rc = -15; goto cleanup; }
            ama10_sha256_bytes(s->rgb, (size_t)V224_RGB_BYTES, train[i].rgb_sha256);
            ama10_sha256_bytes(s->caption, actual_caption_len, train[i].caption_sha256);
            train[i].caption_length = (uint32_t)actual_caption_len;
            memset(train[i].caption, 0, sizeof(train[i].caption));
            memcpy(train[i].caption, s->caption, actual_caption_len);
            train[i].phash = v224_phash(s->rgb);
            ++report.training_records_scanned;
        }
    }
    report.training_records_scanned += report.pairs_validated;
    if (report.training_records_scanned != info.train_count) { rc = -16; goto cleanup; }

    ama10_sha256_init(&heldout_sha);
    for (uint32_t t = 0; t < info.heldout_count; ++t) {
        uint64_t heldout_id = (uint64_t)info.train_count + t;
        uint8_t rgb_sha[32], caption_sha[32];
        size_t cap_len;
        uint64_t test_phash;
        if (v224_read_record(s, heldout_id, test_rgb, test_caption) != 0 ||
            v224_caption_validate(test_caption, info.caption_capacity, &cap_len) != 0) { rc = -12; goto cleanup; }
        ama10_sha256_update(&heldout_sha, test_rgb, (size_t)V224_RGB_BYTES);
        ama10_sha256_update(&heldout_sha, test_caption, info.caption_capacity);
        ama10_sha256_bytes(test_rgb, (size_t)V224_RGB_BYTES, rgb_sha);
        ama10_sha256_bytes(test_caption, cap_len, caption_sha);
        test_phash = v224_phash(test_rgb);
        ++report.heldout_records_hashed;
        for (uint32_t tr = 0; tr < info.train_count; ++tr) {
            int exact_rgb = 0, exact_caption = 0;
            unsigned distance = v224_popcount64(train[tr].phash ^ test_phash);
            if (memcmp(train[tr].rgb_sha256, rgb_sha, 32) == 0) {
                size_t unused_len = 0;
                uint8_t unused_sha[32];
                if (v224_load_train_signature(s, tr, train_rgb, s->caption, unused_sha,
                                              unused_sha, &unused_len) == 0 &&
                    memcmp(train_rgb, test_rgb, (size_t)V224_RGB_BYTES) == 0) exact_rgb = 1;
            }
            if (train[tr].caption_length == cap_len &&
                memcmp(train[tr].caption_sha256, caption_sha, 32) == 0 &&
                memcmp(train[tr].caption, test_caption, cap_len) == 0) exact_caption = 1;
            if (exact_rgb || exact_caption || distance <= 4u) {
                printf("[V224-LEAK-AUDIT] train_id=%u heldout_id=%llu rgb_sha_exact=%d caption_exact=%d phash_hamming=%u\n",
                       tr, (unsigned long long)heldout_id, exact_rgb, exact_caption, distance);
            }
            if (exact_rgb) ++report.exact_rgb_matches;
            if (exact_caption) ++report.exact_caption_matches;
            if (distance <= 4u) ++report.phash_near_matches;
        }
    }
    {
        uint8_t digest[32];
        ama10_sha256_final(&heldout_sha, digest);
        if (memcmp(digest, expected_heldout_sha, 32) != 0) { rc = -13; goto cleanup; }
        memcpy(report.heldout_sha256, digest, 32);
        report.heldout_hash_matches_manifest = 1;
    }
    printf("[V224-JEPA-PAIR-SELF-TEST] PASS train_scanned=%llu/%u pairs=%llu/%u eligible=%u excluded=%u heldout_read_only=%llu heldout_sha256=manifest-match pack_sha256=verified\n",
           (unsigned long long)report.training_records_scanned, info.train_count,
           (unsigned long long)report.pairs_validated, info.eligible_train_count,
           info.eligible_train_count, info.excluded_train_count,
           (unsigned long long)report.heldout_records_hashed);
    printf("[V224-LEAK-AUDIT-SUMMARY] exact_rgb=%llu exact_caption=%llu phash_hamming_le4=%llu estimated_peak=%.2f MiB\n",
           (unsigned long long)report.exact_rgb_matches,
           (unsigned long long)report.exact_caption_matches,
           (unsigned long long)report.phash_near_matches,
           (double)report.estimated_peak_bytes / 1048576.0);
    printf("[V224-FILTER-MANIFEST] version=%u excluded=%u eligible=%u excluded_ids_sha256=",
           AMA10_JEPA_V224_CAPTION_FILTER_VERSION, info.excluded_train_count, info.eligible_train_count);
    for (size_t i = 0; i < sizeof(info.excluded_train_ids_sha256); ++i)
        printf("%02x", info.excluded_train_ids_sha256[i]);
    printf("\n");
    rc = 0;
cleanup:
    free(train);
    free(visited);
    free(test_rgb);
    free(test_caption);
    free(train_rgb);
    ama10_jepa_v224_close(&s);
    end = clock();
    wall_end = v224_wall_time_ns();
    report.elapsed_clock_ticks = (uint64_t)(end - start);
    report.elapsed_nanoseconds = wall_end >= wall_start ? wall_end - wall_start : 0;
    *out_report = report;
    if (rc == 0) printf("[V224-JEPA-PAIR-TIMING] wall_seconds=%.3f cpu_seconds=%.3f clock_ticks=%llu\n",
                        (double)report.elapsed_nanoseconds / 1e9,
                        (double)(end - start) / (double)CLOCKS_PER_SEC,
                        (unsigned long long)report.elapsed_clock_ticks);
    if (rc != 0) fprintf(stderr, "[V224-JEPA-PAIR-SELF-TEST] FAIL rc=%d\n", rc);
    return rc;
}
