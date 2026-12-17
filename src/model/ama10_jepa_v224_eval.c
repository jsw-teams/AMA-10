#if !defined(_WIN32) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif

#include "ama10_jepa_v224_eval.h"

#include "ama10_sha256.h"

#include <errno.h>
#include <float.h>
#include <inttypes.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#if defined(_WIN32)
#include <fcntl.h>
#include <io.h>
#include <process.h>
#define ama_open _open
#define ama_close _close
#define ama_write _write
#define ama_sync _commit
#define ama_fdopen _fdopen
#define ama_getpid _getpid
#ifndef O_BINARY
#define O_BINARY _O_BINARY
#endif
#ifndef AMA_FILE_MODE
#define AMA_FILE_MODE (_S_IREAD | _S_IWRITE)
#endif
#else
#include <fcntl.h>
#include <unistd.h>
#define ama_open open
#define ama_close close
#define ama_write write
#define ama_sync fsync
#define ama_fdopen fdopen
#define ama_getpid getpid
#ifndef O_BINARY
#define O_BINARY 0
#endif
#ifndef AMA_FILE_MODE
#define AMA_FILE_MODE 0600
#endif
#endif

#define C2EV_MAGIC "C2EV"
#define C2EV_VERSION 3u
#define C2EV_HEADER_BYTES 40u
#define C2EV_WIDTH 224u
#define C2EV_HEIGHT 224u
#define C2EV_MAX_REF_COUNT 64u
#define C2EV_REF_BYTES 512u
#define C2EV_PIXEL_BYTES (C2EV_WIDTH * C2EV_HEIGHT * 3u)
#define C2EV_RECORD_PREFIX_BYTES 12u

static int eval_size_mul(size_t a, size_t b, size_t *out) {
    if (!out || (a != 0u && b > SIZE_MAX / a)) return -1;
    *out = a * b;
    return 0;
}
#define C2EV_RECORD_SIZE(ref_count) (C2EV_RECORD_PREFIX_BYTES + C2EV_PIXEL_BYTES + (size_t)(ref_count) * C2EV_REF_BYTES)
#define C2EV_MAX_RECORD_BYTES (C2EV_RECORD_PREFIX_BYTES + C2EV_PIXEL_BYTES + C2EV_MAX_REF_COUNT * C2EV_REF_BYTES)
#define C2EV_FOOTER_MAX_BYTES (8u * 1024u * 1024u)
#define C2EV_EXPECTED_SPLIT_COUNT 2000u
#define C2EV_JSON_MAX_FIELDS 64u
#define C2EV_JSON_KEY_CAP 128u
#define C2EV_JSON_VALUE_CAP 1024u
#define C2EV_IO_CHUNK 65536u
#define C2EV_PATH_CAP 1024u
#define C2EV_RETRIEVAL_DIM 768u
#define C2EV_RETRIEVAL_PATCHES 49u
#define C2EV_RETRIEVAL_MIN_SAMPLE 16u
#define C2EV_RETRIEVAL_BOOTSTRAP_REPS 10000u
#define C2EV_RETRIEVAL_PERMUTATION_REPS 256u
#define C2EV_RETRIEVAL_BOOTSTRAP_SEED UINT64_C(0x414d413130424f4f)
#define C2EV_RETRIEVAL_PERMUTATION_SEED UINT64_C(0x414d413130504552)

static const uint8_t C2EV_TEST_PROMPT[] = AMA10_JEPA_V224_C2EV_CANONICAL_PROMPT;
static const uint8_t C2EV_RETRIEVAL_REF_SALT[] = "AMA10-JEPA-V224-PAIR-REF-v1";
static const uint8_t C2EV_RETRIEVAL_SAMPLE_SALT[] = "AMA10-JEPA-V224-PAIR-SAMPLE-v1";
static const uint8_t C2EV_RETRIEVAL_CANDIDATE_SALT[] = "AMA10-JEPA-V224-PAIR-CANDIDATE-v1";

typedef struct {
    uint32_t dev_count;
    uint32_t final_count;
    uint32_t footer_bytes;
    uint32_t min_ref_count;
    uint32_t max_ref_count;
    uint64_t dev_bytes;
    uint64_t final_bytes;
    uint64_t dev_offset;
    uint64_t final_offset;
    uint64_t footer_offset;
    uint64_t file_bytes;
    char source_revision[41];
    char overall_sha256[65];
    char dev_sha256[65];
    char final_sha256[65];
    char source_question_sha256[65];
} c2ev_layout_t;

typedef struct {
    const uint8_t *bytes;
    size_t length;
    size_t position;
} json_cursor_t;

typedef struct {
    uint64_t first_offset;
    uint64_t end_offset;
    uint64_t bytes_read;
    char payload_sha256[65];
    int initialized;
} c2ev_read_trace_t;

typedef struct {
    uint64_t id;
    uint8_t sample_key[32];
    uint8_t candidate_key[32];
    uint32_t ref_count;
    uint32_t selected_ref_index;
    uint32_t selected_caption_bytes;
    uint32_t selected;
    uint32_t processed;
    uint32_t vector_index;
    double prediction_patch_dispersion;
    double teacher_patch_dispersion;
} c2ev_retrieval_item_t;

typedef struct {
    c2ev_retrieval_item_t *items;
    uint32_t count;
    uint32_t cursor;
    uint32_t max_context_bytes;
    uint32_t all_ref_count_min;
    uint32_t all_ref_count_max;
    uint32_t all_caption_bytes_min;
    uint32_t all_caption_bytes_max;
    uint32_t selected_caption_bytes_min;
    uint32_t selected_caption_bytes_max;
    uint32_t all_refs_over_context;
    uint32_t selected_refs_over_context;
    uint64_t all_ref_slots;
    uint32_t error;
} c2ev_retrieval_scan_context_t;

typedef struct {
    ama10_jepa_v224_train_t *trainer;
    c2ev_retrieval_item_t *items; /* sorted by id for lookup */
    uint32_t item_count;
    uint32_t selected_count;
    double *prediction_vectors;
    double *teacher_vectors;
    float *prediction_scratch;
    float *teacher_scratch;
    uint64_t sensitivity_probe_id;
    ama10_jepa_v224_query_sensitivity_t *sensitivity_report;
    uint32_t sensitivity_probe_calls;
    uint32_t processed;
    uint32_t error;
} c2ev_retrieval_forward_context_t;

typedef struct {
    double r1;
    double r5;
    double mrr;
} c2ev_retrieval_triplet_t;

typedef struct {
    uint64_t state;
    uint64_t increment;
} c2ev_retrieval_rng_t;

typedef int (*c2ev_record_fn)(uint64_t record_id, const uint8_t *rgb,
                              const uint8_t *reference_slots,
                              uint32_t reference_count, void *context);

static uint32_t load_u32_le(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static uint64_t load_u64_le(const uint8_t *p) {
    uint64_t value = 0;
    for (unsigned i = 0; i < 8; ++i) value |= (uint64_t)p[i] << (8u * i);
    return value;
}

static void store_u32_le(uint8_t *p, uint32_t value) {
    for (unsigned i = 0; i < 4; ++i) p[i] = (uint8_t)(value >> (8u * i));
}

static void store_u64_le(uint8_t *p, uint64_t value) {
    for (unsigned i = 0; i < 8; ++i) p[i] = (uint8_t)(value >> (8u * i));
}

static int seek_u64(FILE *fp, uint64_t offset) {
    if (!fp || offset > (uint64_t)LONG_MAX) return -1;
    return fseek(fp, (long)offset, SEEK_SET) == 0 ? 0 : -1;
}

static int hex_value(uint8_t c) {
    if (c >= (uint8_t)'0' && c <= (uint8_t)'9') return (int)(c - (uint8_t)'0');
    if (c >= (uint8_t)'a' && c <= (uint8_t)'f') return (int)(c - (uint8_t)'a') + 10;
    if (c >= (uint8_t)'A' && c <= (uint8_t)'F') return (int)(c - (uint8_t)'A') + 10;
    return -1;
}

static int is_hex_digest(const char *value, size_t digits) {
    if (!value || strlen(value) != digits) return 0;
    for (size_t i = 0; i < digits; ++i)
        if (hex_value((uint8_t)value[i]) < 0) return 0;
    return 1;
}

static int digest_matches_hex(const uint8_t digest[32], const char *expected_hex) {
    if (!digest || !is_hex_digest(expected_hex, 64)) return 0;
    for (size_t i = 0; i < 32; ++i) {
        int high = hex_value((uint8_t)expected_hex[2u * i]);
        int low = hex_value((uint8_t)expected_hex[2u * i + 1u]);
        if ((uint8_t)((high << 4) | low) != digest[i]) return 0;
    }
    return 1;
}

static void digest_to_hex(const uint8_t digest[32], char out[65]) {
    static const char digits[] = "0123456789abcdef";
    for (size_t i = 0; i < 32; ++i) {
        out[2u * i] = digits[digest[i] >> 4];
        out[2u * i + 1u] = digits[digest[i] & 15u];
    }
    out[64] = '\0';
}

static int utf8_valid(const uint8_t *s, size_t n) {
    size_t i = 0;
    if (!s && n) return 0;
    while (i < n) {
        uint8_t a = s[i++];
        if (a <= 0x7fu) continue;
        if (a >= 0xc2u && a <= 0xdfu) {
            if (i >= n || (s[i] & 0xc0u) != 0x80u) return 0;
            ++i;
        } else if (a >= 0xe0u && a <= 0xefu) {
            uint8_t b, c;
            if (i + 1u >= n) return 0;
            b = s[i]; c = s[i + 1u];
            if ((b & 0xc0u) != 0x80u || (c & 0xc0u) != 0x80u) return 0;
            if ((a == 0xe0u && b < 0xa0u) || (a == 0xedu && b >= 0xa0u)) return 0;
            i += 2u;
        } else if (a >= 0xf0u && a <= 0xf4u) {
            uint8_t b, c, d;
            if (i + 2u >= n) return 0;
            b = s[i]; c = s[i + 1u]; d = s[i + 2u];
            if ((b & 0xc0u) != 0x80u || (c & 0xc0u) != 0x80u ||
                (d & 0xc0u) != 0x80u) return 0;
            if ((a == 0xf0u && b < 0x90u) || (a == 0xf4u && b >= 0x90u)) return 0;
            i += 3u;
        } else return 0;
    }
    return 1;
}

static void json_skip_ws(json_cursor_t *c) {
    while (c->position < c->length) {
        uint8_t ch = c->bytes[c->position];
        if (ch != ' ' && ch != '\t' && ch != '\r' && ch != '\n') break;
        ++c->position;
    }
}

static int json_append_utf8(uint32_t cp, char *out, size_t cap, size_t *used) {
    uint8_t bytes[4];
    size_t n;
    if (cp == 0) return -1;
    if (cp <= 0x7fu) { bytes[0] = (uint8_t)cp; n = 1; }
    else if (cp <= 0x7ffu) {
        bytes[0] = (uint8_t)(0xc0u | (cp >> 6));
        bytes[1] = (uint8_t)(0x80u | (cp & 0x3fu)); n = 2;
    } else if (cp <= 0xffffu) {
        bytes[0] = (uint8_t)(0xe0u | (cp >> 12));
        bytes[1] = (uint8_t)(0x80u | ((cp >> 6) & 0x3fu));
        bytes[2] = (uint8_t)(0x80u | (cp & 0x3fu)); n = 3;
    } else if (cp <= 0x10ffffu) {
        bytes[0] = (uint8_t)(0xf0u | (cp >> 18));
        bytes[1] = (uint8_t)(0x80u | ((cp >> 12) & 0x3fu));
        bytes[2] = (uint8_t)(0x80u | ((cp >> 6) & 0x3fu));
        bytes[3] = (uint8_t)(0x80u | (cp & 0x3fu)); n = 4;
    } else return -1;
    if (out && (*used > cap || n > cap - *used)) return -1;
    if (out) memcpy(out + *used, bytes, n);
    *used += n;
    return 0;
}

static int json_hex4(json_cursor_t *c, uint32_t *value) {
    uint32_t result = 0;
    if (c->length - c->position < 4u) return -1;
    for (unsigned i = 0; i < 4; ++i) {
        int digit = hex_value(c->bytes[c->position++]);
        if (digit < 0) return -1;
        result = (result << 4) | (uint32_t)digit;
    }
    *value = result;
    return 0;
}

static int json_string(json_cursor_t *c, char *out, size_t cap) {
    size_t used = 0;
    if (c->position >= c->length || c->bytes[c->position++] != '"') return -1;
    while (c->position < c->length) {
        uint8_t ch = c->bytes[c->position++];
        if (ch == '"') {
            if (out) {
                if (used >= cap) return -1;
                out[used] = '\0';
            }
            return 0;
        }
        if (ch < 0x20u) return -1;
        if (ch == '\\') {
            uint32_t cp;
            if (c->position >= c->length) return -1;
            ch = c->bytes[c->position++];
            switch (ch) {
                case '"': case '\\': case '/': cp = ch; break;
                case 'b': cp = '\b'; break;
                case 'f': cp = '\f'; break;
                case 'n': cp = '\n'; break;
                case 'r': cp = '\r'; break;
                case 't': cp = '\t'; break;
                case 'u':
                    if (json_hex4(c, &cp) != 0) return -1;
                    if (cp >= 0xd800u && cp <= 0xdbffu) {
                        uint32_t low;
                        if (c->length - c->position < 6u ||
                            c->bytes[c->position] != '\\' || c->bytes[c->position + 1u] != 'u') return -1;
                        c->position += 2u;
                        if (json_hex4(c, &low) != 0 || low < 0xdc00u || low > 0xdfffu) return -1;
                        cp = 0x10000u + ((cp - 0xd800u) << 10) + (low - 0xdc00u);
                    } else if (cp >= 0xdc00u && cp <= 0xdfffu) return -1;
                    break;
                default: return -1;
            }
            if (json_append_utf8(cp, out, cap, &used) != 0) return -1;
        } else if (ch < 0x80u) {
            if (out) {
                if (used >= cap) return -1;
                out[used] = (char)ch;
            }
            ++used;
        } else {
            size_t start = c->position - 1u;
            size_t width = (ch >= 0xc2u && ch <= 0xdfu) ? 2u :
                           (ch >= 0xe0u && ch <= 0xefu) ? 3u :
                           (ch >= 0xf0u && ch <= 0xf4u) ? 4u : 0u;
            if (!width || c->length - start < width ||
                !utf8_valid(c->bytes + start, width)) return -1;
            c->position = start + width;
            if (out) {
                if (used > cap || width > cap - used) return -1;
                memcpy(out + used, c->bytes + start, width);
            }
            used += width;
        }
        if (out && used >= cap) return -1;
    }
    return -1;
}

static int json_uint64(json_cursor_t *c, uint64_t *value) {
    uint64_t result = 0;
    size_t digits = 0;
    if (c->position >= c->length || c->bytes[c->position] < '0' || c->bytes[c->position] > '9') return -1;
    if (c->bytes[c->position] == '0' && c->position + 1u < c->length &&
        c->bytes[c->position + 1u] >= '0' && c->bytes[c->position + 1u] <= '9') return -1;
    while (c->position < c->length) {
        uint8_t ch = c->bytes[c->position];
        if (ch < '0' || ch > '9') break;
        if (result > (UINT64_MAX - (uint64_t)(ch - '0')) / 10u) return -1;
        result = result * 10u + (uint64_t)(ch - '0');
        ++c->position; ++digits;
    }
    if (!digits) return -1;
    *value = result;
    return 0;
}

typedef struct {
    uint32_t seen;
    uint32_t schema_version;
    uint32_t dev_count;
    uint32_t final_count;
    uint32_t max_reference_count;
    uint32_t selected_reference_count_min;
    uint32_t selected_reference_count_max;
    uint64_t dev_records_bytes;
    uint64_t final_test_records_bytes;
    char revision[65];
    char overall_sha[65];
    char dev_sha[65];
    char final_sha[65];
    char source_question_sha[65];
} c2ev_footer_t;

enum {
    F_FORMAT = 1u << 0,
    F_VERSION = 1u << 1,
    F_REVISION = 1u << 2,
    F_SPLIT = 1u << 3,
    F_DATASET = 1u << 4,
    F_DEV_COUNT = 1u << 5,
    F_FINAL_COUNT = 1u << 6,
    F_OVERALL_SHA = 1u << 7,
    F_DEV_SHA = 1u << 8,
    F_FINAL_SHA = 1u << 9,
    F_FINAL_ROLE = 1u << 10,
    F_FLICKR_ROLE = 1u << 11,
    F_SOURCE_QUESTION_SHA = 1u << 12,
    F_MAX_REFERENCE_COUNT = 1u << 13,
    F_SELECTED_REFERENCE_COUNT_MIN = 1u << 14,
    F_SELECTED_REFERENCE_COUNT_MAX = 1u << 15,
    F_DEV_RECORDS_BYTES = 1u << 16,
    F_FINAL_RECORDS_BYTES = 1u << 17
};

static int parse_footer_json(const uint8_t *bytes, size_t length, c2ev_footer_t *out) {
    json_cursor_t c;
    char seen_keys[C2EV_JSON_MAX_FIELDS][C2EV_JSON_KEY_CAP];
    size_t key_count = 0;
    uint32_t required = F_FORMAT | F_VERSION | F_REVISION | F_SPLIT | F_DATASET |
                        F_DEV_COUNT | F_FINAL_COUNT | F_OVERALL_SHA | F_DEV_SHA |
                        F_FINAL_SHA | F_FINAL_ROLE | F_FLICKR_ROLE | F_SOURCE_QUESTION_SHA |
                        F_MAX_REFERENCE_COUNT | F_SELECTED_REFERENCE_COUNT_MIN |
                        F_SELECTED_REFERENCE_COUNT_MAX | F_DEV_RECORDS_BYTES |
                        F_FINAL_RECORDS_BYTES;
    if (!bytes || !out || length == 0 || !utf8_valid(bytes, length)) return -1;
    memset(out, 0, sizeof(*out));
    c.bytes = bytes; c.length = length; c.position = 0;
    json_skip_ws(&c);
    if (c.position >= c.length || c.bytes[c.position++] != '{') return -1;
    json_skip_ws(&c);
    while (c.position < c.length && c.bytes[c.position] != '}') {
        char key[C2EV_JSON_KEY_CAP], value[C2EV_JSON_VALUE_CAP];
        uint64_t number = 0;
        uint32_t bit = 0;
        int is_string = 0;
        if (key_count >= C2EV_JSON_MAX_FIELDS || json_string(&c, key, sizeof(key)) != 0) return -1;
        for (size_t i = 0; i < key_count; ++i)
            if (strcmp(seen_keys[i], key) == 0) return -1;
        memcpy(seen_keys[key_count++], key, strlen(key) + 1u);
        json_skip_ws(&c);
        if (c.position >= c.length || c.bytes[c.position++] != ':') return -1;
        json_skip_ws(&c);
        if (c.position < c.length && c.bytes[c.position] == '"') {
            if (json_string(&c, value, sizeof(value)) != 0) return -1;
            is_string = 1;
        } else if (json_uint64(&c, &number) != 0) return -1;

        if (strcmp(key, "format") == 0) {
            bit = F_FORMAT;
            if (!is_string || strcmp(value, "C2EV") != 0) return -1;
        } else if (strcmp(key, "schema_version") == 0) {
            bit = F_VERSION;
            if (is_string || number > UINT32_MAX) return -1;
            out->schema_version = (uint32_t)number;
        } else if (strcmp(key, "source_revision") == 0) {
            bit = F_REVISION;
            if (!is_string || strlen(value) >= sizeof(out->revision)) return -1;
            memcpy(out->revision, value, strlen(value) + 1u);
        } else if (strcmp(key, "source_split") == 0) {
            bit = F_SPLIT;
            if (!is_string || strcmp(value, "val") != 0) return -1;
        } else if (strcmp(key, "dataset_id") == 0) {
            bit = F_DATASET;
            if (!is_string || strcmp(value, "lmms-lab-encoder/COCO-Caption") != 0) return -1;
        } else if (strcmp(key, "dev_count") == 0) {
            bit = F_DEV_COUNT;
            if (is_string || number > UINT32_MAX) return -1;
            out->dev_count = (uint32_t)number;
        } else if (strcmp(key, "final_test_count") == 0) {
            bit = F_FINAL_COUNT;
            if (is_string || number > UINT32_MAX) return -1;
            out->final_count = (uint32_t)number;
        } else if (strcmp(key, "max_reference_count") == 0) {
            bit = F_MAX_REFERENCE_COUNT;
            if (is_string || number > UINT32_MAX) return -1;
            out->max_reference_count = (uint32_t)number;
        } else if (strcmp(key, "selected_reference_count_min") == 0) {
            bit = F_SELECTED_REFERENCE_COUNT_MIN;
            if (is_string || number > UINT32_MAX) return -1;
            out->selected_reference_count_min = (uint32_t)number;
        } else if (strcmp(key, "selected_reference_count_max") == 0) {
            bit = F_SELECTED_REFERENCE_COUNT_MAX;
            if (is_string || number > UINT32_MAX) return -1;
            out->selected_reference_count_max = (uint32_t)number;
        } else if (strcmp(key, "dev_records_bytes") == 0) {
            bit = F_DEV_RECORDS_BYTES;
            if (is_string) return -1;
            out->dev_records_bytes = number;
        } else if (strcmp(key, "final_test_records_bytes") == 0) {
            bit = F_FINAL_RECORDS_BYTES;
            if (is_string) return -1;
            out->final_test_records_bytes = number;
        } else if (strcmp(key, "record_payload_sha256") == 0) {
            bit = F_OVERALL_SHA;
            if (!is_string || strlen(value) >= sizeof(out->overall_sha)) return -1;
            memcpy(out->overall_sha, value, strlen(value) + 1u);
        } else if (strcmp(key, "dev_payload_sha256") == 0) {
            bit = F_DEV_SHA;
            if (!is_string || strlen(value) >= sizeof(out->dev_sha)) return -1;
            memcpy(out->dev_sha, value, strlen(value) + 1u);
        } else if (strcmp(key, "final_test_payload_sha256") == 0) {
            bit = F_FINAL_SHA;
            if (!is_string || strlen(value) >= sizeof(out->final_sha)) return -1;
            memcpy(out->final_sha, value, strlen(value) + 1u);
        } else if (strcmp(key, "source_question_sha256") == 0) {
            bit = F_SOURCE_QUESTION_SHA;
            if (!is_string || strlen(value) >= sizeof(out->source_question_sha)) return -1;
            memcpy(out->source_question_sha, value, strlen(value) + 1u);
        } else if (strcmp(key, "final_test_role") == 0) {
            bit = F_FINAL_ROLE;
            if (!is_string || strcmp(value, "sealed_final_test") != 0) return -1;
        } else if (strcmp(key, "flickr8k_400_role") == 0) {
            bit = F_FLICKR_ROLE;
            if (!is_string || strcmp(value, "historical_diagnostic_only") != 0) return -1;
        }
        if (bit) {
            if (out->seen & bit) return -1;
            out->seen |= bit;
        }
        json_skip_ws(&c);
        if (c.position >= c.length) return -1;
        if (c.bytes[c.position] == ',') {
            ++c.position; json_skip_ws(&c);
            if (c.position < c.length && c.bytes[c.position] == '}') return -1;
        } else if (c.bytes[c.position] != '}') return -1;
    }
    if (c.position >= c.length || c.bytes[c.position++] != '}') return -1;
    json_skip_ws(&c);
    if (c.position != c.length || (out->seen & required) != required) return -1;
    if (out->schema_version != C2EV_VERSION || out->dev_count == 0 || out->final_count == 0 ||
        out->max_reference_count != C2EV_MAX_REF_COUNT ||
        out->selected_reference_count_min == 0 ||
        out->selected_reference_count_min > out->selected_reference_count_max ||
        out->selected_reference_count_max > C2EV_MAX_REF_COUNT ||
        out->dev_records_bytes == 0 || out->final_test_records_bytes == 0 ||
        !is_hex_digest(out->revision, 40) || !is_hex_digest(out->overall_sha, 64) ||
        !is_hex_digest(out->dev_sha, 64) || !is_hex_digest(out->final_sha, 64) ||
        !is_hex_digest(out->source_question_sha, 64)) return -1;
    return 0;
}

static int read_layout(FILE *fp, c2ev_layout_t *layout, int require_production_counts) {
    uint8_t header[C2EV_HEADER_BYTES];
    uint64_t body_bytes, minimum_record_bytes, maximum_record_bytes;
    long end;
    uint32_t version, width, height, ref_count, ref_bytes, record_bytes;
    uint8_t *footer = NULL;
    c2ev_footer_t parsed;
    int rc = -1;
    if (!fp || !layout) return -1;
    memset(layout, 0, sizeof(*layout));
    if (fseek(fp, 0, SEEK_END) != 0 || (end = ftell(fp)) < (long)C2EV_HEADER_BYTES ||
        fseek(fp, 0, SEEK_SET) != 0) return -2;
    if (fread(header, 1, sizeof(header), fp) != sizeof(header) ||
        memcmp(header, C2EV_MAGIC, 4) != 0) return -3;
    version = load_u32_le(header + 4);
    width = load_u32_le(header + 8);
    height = load_u32_le(header + 12);
    layout->dev_count = load_u32_le(header + 16);
    layout->final_count = load_u32_le(header + 20);
    ref_count = load_u32_le(header + 24);
    ref_bytes = load_u32_le(header + 28);
    record_bytes = load_u32_le(header + 32);
    layout->footer_bytes = load_u32_le(header + 36);
    if (version == 2u) return -9;
    if (version != C2EV_VERSION || width != C2EV_WIDTH || height != C2EV_HEIGHT ||
        ref_count != C2EV_MAX_REF_COUNT || ref_bytes != C2EV_REF_BYTES ||
        record_bytes != 0u || layout->dev_count == 0 || layout->final_count == 0 ||
        layout->footer_bytes == 0 || layout->footer_bytes > C2EV_FOOTER_MAX_BYTES ||
        (require_production_counts &&
         (layout->dev_count != C2EV_EXPECTED_SPLIT_COUNT ||
          layout->final_count != C2EV_EXPECTED_SPLIT_COUNT))) return -4;
    layout->file_bytes = (uint64_t)end;
    if (layout->footer_bytes > layout->file_bytes - C2EV_HEADER_BYTES) return -5;
    layout->footer_offset = layout->file_bytes - layout->footer_bytes;
    if (layout->footer_offset < C2EV_HEADER_BYTES) return -5;
    body_bytes = layout->footer_offset - C2EV_HEADER_BYTES;
    layout->dev_offset = C2EV_HEADER_BYTES;
    footer = (uint8_t *)malloc(layout->footer_bytes);
    if (!footer) return -6;
    if (seek_u64(fp, layout->footer_offset) != 0 ||
        fread(footer, 1, layout->footer_bytes, fp) != layout->footer_bytes) { rc = -7; goto cleanup; }
    if (parse_footer_json(footer, layout->footer_bytes, &parsed) != 0 ||
        parsed.dev_count != layout->dev_count || parsed.final_count != layout->final_count ||
        parsed.dev_records_bytes > UINT64_MAX - parsed.final_test_records_bytes ||
        parsed.dev_records_bytes + parsed.final_test_records_bytes != body_bytes) {
        rc = -8; goto cleanup;
    }
    minimum_record_bytes = C2EV_RECORD_PREFIX_BYTES + C2EV_PIXEL_BYTES + C2EV_REF_BYTES;
    maximum_record_bytes = C2EV_MAX_RECORD_BYTES;
    if ((uint64_t)layout->dev_count > UINT64_MAX / minimum_record_bytes ||
        (uint64_t)layout->final_count > UINT64_MAX / minimum_record_bytes ||
        parsed.dev_records_bytes < (uint64_t)layout->dev_count * minimum_record_bytes ||
        parsed.final_test_records_bytes < (uint64_t)layout->final_count * minimum_record_bytes ||
        parsed.dev_records_bytes > (uint64_t)layout->dev_count * maximum_record_bytes ||
        parsed.final_test_records_bytes > (uint64_t)layout->final_count * maximum_record_bytes) {
        rc = -8; goto cleanup;
    }
    layout->dev_bytes = parsed.dev_records_bytes;
    layout->final_bytes = parsed.final_test_records_bytes;
    layout->min_ref_count = parsed.selected_reference_count_min;
    layout->max_ref_count = parsed.selected_reference_count_max;
    layout->final_offset = layout->dev_offset + layout->dev_bytes;
    memcpy(layout->source_revision, parsed.revision, sizeof(layout->source_revision));
    memcpy(layout->overall_sha256, parsed.overall_sha, sizeof(layout->overall_sha256));
    memcpy(layout->dev_sha256, parsed.dev_sha, sizeof(layout->dev_sha256));
    memcpy(layout->final_sha256, parsed.final_sha, sizeof(layout->final_sha256));
    memcpy(layout->source_question_sha256, parsed.source_question_sha,
           sizeof(layout->source_question_sha256));
    rc = 0;
cleanup:
    free(footer);
    return rc;
}

static int prompt_matches_source_question(const c2ev_layout_t *layout,
                                         const uint8_t *prompt_bytes,
                                         size_t prompt_bytes_len) {
    uint8_t prompt_digest[32];
    if (!layout || (!prompt_bytes && prompt_bytes_len) ||
        !is_hex_digest(layout->source_question_sha256, 64)) return -1;
    ama10_sha256_bytes(prompt_bytes, prompt_bytes_len, prompt_digest);
    return digest_matches_hex(prompt_digest, layout->source_question_sha256) ? 0 : -1;
}

static int validate_reference_slots(const uint8_t *refs, uint32_t count) {
    if (!refs || count == 0 || count > C2EV_MAX_REF_COUNT) return -1;
    for (size_t r = 0; r < count; ++r) {
        const uint8_t *slot = refs + r * C2EV_REF_BYTES;
        const uint8_t *nul = (const uint8_t *)memchr(slot, 0, C2EV_REF_BYTES);
        size_t text_bytes;
        if (!nul) return -1;
        text_bytes = (size_t)(nul - slot);
        if (text_bytes == 0 || !utf8_valid(slot, text_bytes)) return -1;
        for (size_t i = text_bytes; i < C2EV_REF_BYTES; ++i)
            if (slot[i] != 0) return -1;
    }
    return 0;
}

static int validate_record(const uint8_t *record, size_t record_bytes,
                           uint64_t *record_id, uint32_t *reference_count) {
    uint32_t count;
    size_t expected_bytes;
    if (!record || record_bytes < C2EV_RECORD_PREFIX_BYTES + C2EV_PIXEL_BYTES ||
        !record_id || !reference_count) return -1;
    count = load_u32_le(record + 8u);
    if (count == 0 || count > C2EV_MAX_REF_COUNT) return -1;
    expected_bytes = C2EV_RECORD_PREFIX_BYTES + C2EV_PIXEL_BYTES +
                     (size_t)count * C2EV_REF_BYTES;
    if (record_bytes != expected_bytes) return -1;
    *record_id = load_u64_le(record);
    *reference_count = count;
    return validate_reference_slots(
        record + C2EV_RECORD_PREFIX_BYTES + C2EV_PIXEL_BYTES, count);
}

static int id_compare(const void *a, const void *b) {
    uint64_t x = *(const uint64_t *)a;
    uint64_t y = *(const uint64_t *)b;
    return x < y ? -1 : x > y ? 1 : 0;
}

static int scan_split(FILE *fp, const c2ev_layout_t *layout,
                      ama10_jepa_v224_eval_split_t split,
                      c2ev_record_fn callback, void *callback_context,
                      c2ev_read_trace_t *trace) {
    uint64_t offset, count, block_bytes, block_end;
    const char *expected_hex;
    uint8_t *record = NULL;
    uint64_t *ids = NULL;
    ama10_sha256_ctx_t hash;
    uint8_t got[32];
    char got_hex[65];
    int rc = -1;
    if (!fp || !layout) return -1;
    if (split == AMA10_JEPA_V224_EVAL_DEV) {
        offset = layout->dev_offset;
        count = layout->dev_count;
        block_bytes = layout->dev_bytes;
        expected_hex = layout->dev_sha256;
    } else if (split == AMA10_JEPA_V224_EVAL_SEALED_FINAL) {
        offset = layout->final_offset;
        count = layout->final_count;
        block_bytes = layout->final_bytes;
        expected_hex = layout->final_sha256;
    } else return -1;
    if (count > SIZE_MAX / sizeof(*ids) || block_bytes > UINT64_MAX - offset ||
        seek_u64(fp, offset) != 0) return -2;
    block_end = offset + block_bytes;
    record = (uint8_t *)malloc(C2EV_MAX_RECORD_BYTES);
    ids = (uint64_t *)malloc((size_t)count * sizeof(*ids));
    if (!record || !ids) { rc = -3; goto cleanup; }
    ama10_sha256_init(&hash);
    if (trace) memset(trace, 0, sizeof(*trace));
    for (uint64_t i = 0; i < count; ++i) {
        long position = ftell(fp);
        uint64_t before;
        uint32_t ref_count;
        size_t record_bytes;
        if (position < 0 || (uint64_t)position < offset ||
            (uint64_t)position > block_end) { rc = -4; goto cleanup; }
        before = (uint64_t)position;
        if (fread(record, 1, C2EV_RECORD_PREFIX_BYTES, fp) !=
            C2EV_RECORD_PREFIX_BYTES) { rc = -4; goto cleanup; }
        ref_count = load_u32_le(record + 8u);
        if (ref_count == 0 || ref_count > C2EV_MAX_REF_COUNT) { rc = -5; goto cleanup; }
        record_bytes = C2EV_RECORD_PREFIX_BYTES + C2EV_PIXEL_BYTES +
                       (size_t)ref_count * C2EV_REF_BYTES;
        if ((uint64_t)record_bytes > block_end - before ||
            fread(record + C2EV_RECORD_PREFIX_BYTES, 1,
                  record_bytes - C2EV_RECORD_PREFIX_BYTES, fp) !=
                  record_bytes - C2EV_RECORD_PREFIX_BYTES) { rc = -4; goto cleanup; }
        if (trace) {
            if (!trace->initialized) { trace->first_offset = before; trace->initialized = 1; }
            trace->end_offset = before + record_bytes;
            trace->bytes_read += record_bytes;
        }
        ama10_sha256_update(&hash, record, record_bytes);
        if (validate_record(record, record_bytes, &ids[i], &ref_count) != 0 ||
            ref_count < layout->min_ref_count || ref_count > layout->max_ref_count) {
            rc = -5; goto cleanup;
        }
        if (callback && callback(ids[i], record + C2EV_RECORD_PREFIX_BYTES,
                record + C2EV_RECORD_PREFIX_BYTES + C2EV_PIXEL_BYTES,
                ref_count, callback_context) != 0) { rc = -6; goto cleanup; }
    }
    {
        long end_position = ftell(fp);
        if (end_position < 0 || (uint64_t)end_position != block_end) {
            rc = -5; goto cleanup;
        }
    }
    qsort(ids, (size_t)count, sizeof(*ids), id_compare);
    for (uint64_t i = 1; i < count; ++i)
        if (ids[i] == ids[i - 1u]) { rc = -7; goto cleanup; }
    ama10_sha256_final(&hash, got);
    digest_to_hex(got, got_hex);
    if (!digest_matches_hex(got, expected_hex)) { rc = -8; goto cleanup; }
    if (trace) memcpy(trace->payload_sha256, got_hex, sizeof(trace->payload_sha256));
    rc = 0;
cleanup:
    if (record) free(record);
    if (ids) free(ids);
    return rc;
}

int ama10_jepa_v224_eval_validate_c2ev_dev(
    const char *c2ev_path,
    const uint8_t *prompt_bytes,
    size_t prompt_bytes_len,
    ama10_jepa_v224_c2ev_dev_validation_report_t *report) {
    FILE *input = NULL;
    c2ev_layout_t layout;
    c2ev_read_trace_t trace;
    int rc = -1;
    if (report) memset(report, 0, sizeof(*report));
    if (!c2ev_path || !*c2ev_path || !report ||
        (!prompt_bytes && prompt_bytes_len != 0) || prompt_bytes_len > (size_t)INT_MAX)
        return -1;
    input = fopen(c2ev_path, "rb");
    if (!input) return -2;
    rc = read_layout(input, &layout, 1);
    if (rc != 0) {
        if (rc == -9)
            fprintf(stderr, "[C2EV-DEV-VALIDATE] C2EV v2 is unsupported; regenerate the pack with schema v3\n");
        rc = -3;
        goto cleanup;
    }
    if (prompt_matches_source_question(&layout, prompt_bytes, prompt_bytes_len) != 0) {
        rc = -4;
        goto cleanup;
    }
    if (scan_split(input, &layout, AMA10_JEPA_V224_EVAL_DEV,
                   NULL, NULL, &trace) != 0 ||
        !trace.initialized || trace.first_offset != layout.dev_offset ||
        trace.end_offset != layout.final_offset || trace.bytes_read != layout.dev_bytes) {
        rc = -5;
        goto cleanup;
    }
    report->records_validated = layout.dev_count;
    report->bytes_validated = trace.bytes_read;
    report->first_record_offset = trace.first_offset;
    report->end_record_offset = trace.end_offset;
    memcpy(report->dev_payload_sha256, trace.payload_sha256,
           sizeof(report->dev_payload_sha256));
    rc = 0;
cleanup:
    if (input) fclose(input);
    return rc;
}

typedef struct {
    ama10_jepa_v224_c2ev_dev_rgb_fn callback;
    void *context;
} c2ev_dev_rgb_visitor_t;

static int c2ev_dev_rgb_bridge(uint64_t record_id, const uint8_t *rgb,
                               const uint8_t *reference_slots,
                               uint32_t reference_count, void *context) {
    c2ev_dev_rgb_visitor_t *visitor = (c2ev_dev_rgb_visitor_t *)context;
    (void)reference_slots;
    if (!visitor || !visitor->callback || !rgb || reference_count == 0u)
        return -1;
    return visitor->callback(record_id, rgb, C2EV_PIXEL_BYTES,
                             visitor->context);
}

int ama10_jepa_v224_c2ev_visit_dev_rgb(
    const char *c2ev_path,
    const uint8_t *prompt_bytes,
    size_t prompt_bytes_len,
    ama10_jepa_v224_c2ev_dev_rgb_fn callback,
    void *callback_context,
    ama10_jepa_v224_c2ev_dev_validation_report_t *report) {
    FILE *input = NULL;
    c2ev_layout_t layout;
    c2ev_read_trace_t trace;
    ama10_jepa_v224_c2ev_dev_validation_report_t staged;
    c2ev_dev_rgb_visitor_t visitor;
    int rc = -1;
    if (!report) return -1;
    memset(report, 0, sizeof(*report));
    memset(&staged, 0, sizeof(staged));
    memset(&visitor, 0, sizeof(visitor));
    if (!c2ev_path || !*c2ev_path || (!prompt_bytes && prompt_bytes_len != 0u) ||
        prompt_bytes_len > (size_t)INT_MAX || (!callback && callback_context))
        return -1;
    visitor.callback = callback;
    visitor.context = callback_context;
    input = fopen(c2ev_path, "rb");
    if (!input) return -2;
    rc = read_layout(input, &layout, 1);
    if (rc != 0) { rc = -3; goto cleanup; }
    if (prompt_matches_source_question(&layout, prompt_bytes,
                                       prompt_bytes_len) != 0) {
        rc = -4; goto cleanup;
    }
    if (scan_split(input, &layout, AMA10_JEPA_V224_EVAL_DEV,
            callback ? c2ev_dev_rgb_bridge : NULL,
            callback ? &visitor : NULL, &trace) != 0 ||
        !trace.initialized || trace.first_offset != layout.dev_offset ||
        trace.end_offset != layout.final_offset ||
        trace.bytes_read != layout.dev_bytes) {
        rc = -5; goto cleanup;
    }
    staged.records_validated = layout.dev_count;
    staged.bytes_validated = trace.bytes_read;
    staged.first_record_offset = trace.first_offset;
    staged.end_record_offset = trace.end_offset;
    memcpy(staged.dev_payload_sha256, trace.payload_sha256,
           sizeof(staged.dev_payload_sha256));
    *report = staged;
    rc = 0;
cleanup:
    if (input) fclose(input);
    return rc;
}

static void retrieval_hash_id(uint64_t id, const uint8_t *salt, size_t salt_bytes,
                              uint8_t digest[32]) {
    uint8_t input[8u + 64u];
    if (salt_bytes > sizeof(input) - 8u) {
        memset(digest, 0, 32u);
        return;
    }
    store_u64_le(input, id);
    memcpy(input + 8u, salt, salt_bytes);
    ama10_sha256_bytes(input, 8u + salt_bytes, digest);
}

static uint32_t retrieval_reference_index(uint64_t id, uint32_t ref_count) {
    uint8_t digest[32];
    uint32_t remainder = 0;
    if (ref_count == 0 || ref_count > C2EV_MAX_REF_COUNT) return UINT32_MAX;
    retrieval_hash_id(id, C2EV_RETRIEVAL_REF_SALT,
                      sizeof(C2EV_RETRIEVAL_REF_SALT) - 1u, digest);
    for (size_t i = 0; i < sizeof(digest); ++i)
        remainder = (remainder * 256u + digest[i]) % ref_count;
    return remainder;
}

static int digest_compare(const uint8_t a[32], const uint8_t b[32]) {
    int result = memcmp(a, b, 32u);
    return result < 0 ? -1 : result > 0 ? 1 : 0;
}

static int retrieval_sample_compare(const void *a, const void *b) {
    const c2ev_retrieval_item_t *x = (const c2ev_retrieval_item_t *)a;
    const c2ev_retrieval_item_t *y = (const c2ev_retrieval_item_t *)b;
    int key = digest_compare(x->sample_key, y->sample_key);
    if (key) return key;
    return x->id < y->id ? -1 : x->id > y->id ? 1 : 0;
}

static int retrieval_id_compare(const void *a, const void *b) {
    const c2ev_retrieval_item_t *x = (const c2ev_retrieval_item_t *)a;
    const c2ev_retrieval_item_t *y = (const c2ev_retrieval_item_t *)b;
    return x->id < y->id ? -1 : x->id > y->id ? 1 : 0;
}

static int retrieval_candidate_compare(const void *a, const void *b) {
    const c2ev_retrieval_item_t *x = (const c2ev_retrieval_item_t *)a;
    const c2ev_retrieval_item_t *y = (const c2ev_retrieval_item_t *)b;
    int key = digest_compare(x->candidate_key, y->candidate_key);
    if (key) return key;
    return x->id < y->id ? -1 : x->id > y->id ? 1 : 0;
}

static uint32_t retrieval_slot_bytes(const uint8_t *slot) {
    const uint8_t *nul;
    if (!slot) return UINT32_MAX;
    nul = (const uint8_t *)memchr(slot, 0, C2EV_REF_BYTES);
    if (!nul || nul == slot) return UINT32_MAX;
    return (uint32_t)(nul - slot);
}

static int retrieval_collect_metadata(uint64_t record_id, const uint8_t *rgb,
                                      const uint8_t *reference_slots,
                                      uint32_t reference_count, void *context) {
    c2ev_retrieval_scan_context_t *scan =
        (c2ev_retrieval_scan_context_t *)context;
    c2ev_retrieval_item_t *item;
    uint32_t selected_index, selected_bytes;
    if (!scan || !scan->items || !rgb || !record_id ||
        !reference_slots || reference_count == 0 ||
        reference_count > C2EV_MAX_REF_COUNT || scan->cursor >= scan->count ||
        validate_reference_slots(reference_slots, reference_count) != 0) return -1;
    item = &scan->items[scan->cursor];
    memset(item, 0, sizeof(*item));
    item->id = record_id;
    item->ref_count = reference_count;
    selected_index = retrieval_reference_index(record_id, reference_count);
    if (selected_index >= reference_count) return -1;
    item->selected_ref_index = selected_index;
    selected_bytes = 0;
    for (uint32_t i = 0; i < reference_count; ++i) {
        uint32_t bytes = retrieval_slot_bytes(reference_slots + (size_t)i * C2EV_REF_BYTES);
        if (bytes == UINT32_MAX) return -1;
        if (bytes < scan->all_caption_bytes_min) scan->all_caption_bytes_min = bytes;
        if (bytes > scan->all_caption_bytes_max) scan->all_caption_bytes_max = bytes;
        if (bytes > scan->max_context_bytes) ++scan->all_refs_over_context;
        if (i == selected_index) selected_bytes = bytes;
    }
    if (selected_bytes == 0) return -1;
    item->selected_caption_bytes = selected_bytes;
    if (reference_count < scan->all_ref_count_min)
        scan->all_ref_count_min = reference_count;
    if (reference_count > scan->all_ref_count_max)
        scan->all_ref_count_max = reference_count;
    scan->all_ref_slots += reference_count;
    retrieval_hash_id(record_id, C2EV_RETRIEVAL_SAMPLE_SALT,
                      sizeof(C2EV_RETRIEVAL_SAMPLE_SALT) - 1u,
                      item->sample_key);
    retrieval_hash_id(record_id, C2EV_RETRIEVAL_CANDIDATE_SALT,
                      sizeof(C2EV_RETRIEVAL_CANDIDATE_SALT) - 1u,
                      item->candidate_key);
    ++scan->cursor;
    return 0;
}

static c2ev_retrieval_item_t *retrieval_find_id(c2ev_retrieval_item_t *items,
                                               uint32_t count, uint64_t id) {
    uint32_t lo = 0, hi = count;
    while (lo < hi) {
        uint32_t mid = lo + (hi - lo) / 2u;
        if (items[mid].id < id) lo = mid + 1u;
        else hi = mid;
    }
    return lo < count && items[lo].id == id ? &items[lo] : NULL;
}

static int retrieval_forward_selected(uint64_t record_id, const uint8_t *rgb,
                                      const uint8_t *reference_slots,
                                      uint32_t reference_count, void *context) {
    c2ev_retrieval_forward_context_t *forward =
        (c2ev_retrieval_forward_context_t *)context;
    c2ev_retrieval_item_t *item;
    const uint8_t *caption;
    uint32_t caption_bytes;
    const size_t expected_floats = (size_t)C2EV_RETRIEVAL_PATCHES *
                                   C2EV_RETRIEVAL_DIM;
    if (!forward || !rgb || !reference_slots ||
        validate_reference_slots(reference_slots, reference_count) != 0) return -1;
    item = retrieval_find_id(forward->items, forward->item_count, record_id);
    if (!item || item->ref_count != reference_count) return -1;
    if (!item->selected) return 0;
    if (item->processed || item->selected_ref_index >= reference_count ||
        item->vector_index >= forward->selected_count) return -1;
    caption = reference_slots + (size_t)item->selected_ref_index * C2EV_REF_BYTES;
    caption_bytes = retrieval_slot_bytes(caption);
    if (caption_bytes != item->selected_caption_bytes || caption_bytes == UINT32_MAX)
        return -1;
    if (record_id == forward->sensitivity_probe_id) {
        if (forward->sensitivity_probe_calls != 0u ||
            !forward->sensitivity_report ||
            ama10_jepa_v224_query_sensitivity_probe(
                forward->trainer, rgb, C2EV_PIXEL_BYTES, caption, caption_bytes,
                forward->sensitivity_report) != 0) return -1;
        ++forward->sensitivity_probe_calls;
    }
    if (ama10_jepa_v224_forward_readonly(
            forward->trainer, rgb, C2EV_PIXEL_BYTES, caption, caption_bytes,
            forward->prediction_scratch, expected_floats,
            forward->teacher_scratch, expected_floats) != 0) return -1;
    {
        double prediction_means[C2EV_RETRIEVAL_DIM];
        double teacher_means[C2EV_RETRIEVAL_DIM];
        double prediction_dispersion = 0.0;
        double teacher_dispersion = 0.0;
        double *prediction = forward->prediction_vectors +
            (size_t)item->vector_index * C2EV_RETRIEVAL_DIM;
        double *teacher = forward->teacher_vectors +
            (size_t)item->vector_index * C2EV_RETRIEVAL_DIM;
        for (size_t d = 0; d < C2EV_RETRIEVAL_DIM; ++d) {
            double psum = 0.0, tsum = 0.0;
            for (size_t p = 0; p < C2EV_RETRIEVAL_PATCHES; ++p) {
                float pv = forward->prediction_scratch[p * C2EV_RETRIEVAL_DIM + d];
                float tv = forward->teacher_scratch[p * C2EV_RETRIEVAL_DIM + d];
                if (!isfinite(pv) || !isfinite(tv)) return -1;
                psum += (double)pv;
                tsum += (double)tv;
            }
            prediction_means[d] = psum / (double)C2EV_RETRIEVAL_PATCHES;
            teacher_means[d] = tsum / (double)C2EV_RETRIEVAL_PATCHES;
            prediction[d] = prediction_means[d];
            teacher[d] = teacher_means[d];
        }
        for (size_t p = 0; p < C2EV_RETRIEVAL_PATCHES; ++p) {
            for (size_t d = 0; d < C2EV_RETRIEVAL_DIM; ++d) {
                double pd = (double)forward->prediction_scratch[
                    p * C2EV_RETRIEVAL_DIM + d] - prediction_means[d];
                double td = (double)forward->teacher_scratch[
                    p * C2EV_RETRIEVAL_DIM + d] - teacher_means[d];
                prediction_dispersion += pd * pd;
                teacher_dispersion += td * td;
            }
        }
        item->prediction_patch_dispersion =
            prediction_dispersion / (double)C2EV_RETRIEVAL_PATCHES;
        item->teacher_patch_dispersion =
            teacher_dispersion / (double)C2EV_RETRIEVAL_PATCHES;
        if (!isfinite(item->prediction_patch_dispersion) ||
            !isfinite(item->teacher_patch_dispersion)) return -1;
    }
    item->processed = 1u;
    ++forward->processed;
    return 0;
}

static int retrieval_compute_embedding_stats(
    c2ev_retrieval_item_t *items, uint32_t count, double *vectors,
    int prediction_side, ama10_jepa_v224_embedding_stats_t *out) {
    double means[C2EV_RETRIEVAL_DIM];
    double norm_sum = 0.0, norm_sq_sum = 0.0;
    double norm_min = DBL_MAX, norm_max = 0.0;
    double variance_trace = 0.0, covariance_frobenius_sq = 0.0;
    double dispersion_sum = 0.0, dispersion_sq_sum = 0.0;
    double cosine_sum = 0.0, cosine_sq_sum = 0.0;
    double cosine_min = DBL_MAX, cosine_max = -DBL_MAX;
    uint64_t pair_count;
    if (!items || count < 2u || !vectors || !out) return -1;
    memset(out, 0, sizeof(*out));
    for (size_t d = 0; d < C2EV_RETRIEVAL_DIM; ++d) {
        double sum = 0.0;
        for (uint32_t i = 0; i < count; ++i) {
            double value = vectors[(size_t)items[i].vector_index * C2EV_RETRIEVAL_DIM + d];
            if (!isfinite(value)) return -1;
            sum += value;
        }
        means[d] = sum / (double)count;
    }
    for (uint32_t i = 0; i < count; ++i) {
        const double *vector = vectors +
            (size_t)items[i].vector_index * C2EV_RETRIEVAL_DIM;
        double norm_sq = 0.0;
        double dispersion = prediction_side ? items[i].prediction_patch_dispersion :
                                              items[i].teacher_patch_dispersion;
        for (size_t d = 0; d < C2EV_RETRIEVAL_DIM; ++d)
            norm_sq += vector[d] * vector[d];
        if (!isfinite(norm_sq) || norm_sq <= 0.0 || !isfinite(dispersion) || dispersion < 0.0)
            return -1;
        {
            double norm = sqrt(norm_sq);
            if (!isfinite(norm) || norm <= DBL_MIN) return -1;
            norm_sum += norm;
            norm_sq_sum += norm * norm;
            if (norm < norm_min) norm_min = norm;
            if (norm > norm_max) norm_max = norm;
        }
        dispersion_sum += dispersion;
        dispersion_sq_sum += dispersion * dispersion;
    }
    for (size_t d = 0; d < C2EV_RETRIEVAL_DIM; ++d) {
        double coordinate_variance = 0.0;
        for (uint32_t i = 0; i < count; ++i) {
            double delta = vectors[(size_t)items[i].vector_index * C2EV_RETRIEVAL_DIM + d] -
                           means[d];
            coordinate_variance += delta * delta;
        }
        coordinate_variance /= (double)(count - 1u);
        variance_trace += coordinate_variance;
    }
    for (size_t d1 = 0; d1 < C2EV_RETRIEVAL_DIM; ++d1) {
        for (size_t d2 = d1; d2 < C2EV_RETRIEVAL_DIM; ++d2) {
            double covariance = 0.0;
            for (uint32_t i = 0; i < count; ++i) {
                const double *vector = vectors +
                    (size_t)items[i].vector_index * C2EV_RETRIEVAL_DIM;
                covariance += (vector[d1] - means[d1]) * (vector[d2] - means[d2]);
            }
            covariance /= (double)(count - 1u);
            covariance_frobenius_sq += covariance * covariance * (d1 == d2 ? 1.0 : 2.0);
        }
    }
    out->norm_mean = norm_sum / (double)count;
    out->norm_sd = sqrt(fmax(0.0, norm_sq_sum / (double)count -
                                  out->norm_mean * out->norm_mean));
    out->norm_min = norm_min;
    out->norm_max = norm_max;
    out->total_centered_variance = variance_trace;
    out->mean_coordinate_variance = variance_trace / (double)C2EV_RETRIEVAL_DIM;
    out->effective_rank_pr = covariance_frobenius_sq > 0.0 ?
        variance_trace * variance_trace / covariance_frobenius_sq : 0.0;
    if (out->effective_rank_pr > (double)(count - 1u))
        out->effective_rank_pr = (double)(count - 1u);
    out->patch_dispersion_mean = dispersion_sum / (double)count;
    out->patch_dispersion_sd = sqrt(fmax(0.0, dispersion_sq_sum / (double)count -
                                               out->patch_dispersion_mean *
                                               out->patch_dispersion_mean));
    for (uint32_t i = 0; i < count; ++i) {
        double *vector = vectors + (size_t)items[i].vector_index * C2EV_RETRIEVAL_DIM;
        double norm_sq = 0.0;
        for (size_t d = 0; d < C2EV_RETRIEVAL_DIM; ++d)
            norm_sq += vector[d] * vector[d];
        {
            double norm = sqrt(norm_sq);
            if (!isfinite(norm) || norm <= DBL_MIN) return -1;
            for (size_t d = 0; d < C2EV_RETRIEVAL_DIM; ++d) vector[d] /= norm;
        }
    }
    pair_count = ((uint64_t)count * (uint64_t)(count - 1u)) / 2u;
    if (pair_count == 0) return -1;
    for (uint32_t i = 0; i < count; ++i) {
        const double *a = vectors + (size_t)items[i].vector_index * C2EV_RETRIEVAL_DIM;
        for (uint32_t j = i + 1u; j < count; ++j) {
            const double *b = vectors + (size_t)items[j].vector_index * C2EV_RETRIEVAL_DIM;
            double cosine = 0.0;
            for (size_t d = 0; d < C2EV_RETRIEVAL_DIM; ++d) cosine += a[d] * b[d];
            if (!isfinite(cosine)) return -1;
            if (cosine > 1.0 && cosine < 1.0 + 1e-12) cosine = 1.0;
            if (cosine < -1.0 && cosine > -1.0 - 1e-12) cosine = -1.0;
            if (cosine < cosine_min) cosine_min = cosine;
            if (cosine > cosine_max) cosine_max = cosine;
            cosine_sum += cosine;
            cosine_sq_sum += cosine * cosine;
        }
    }
    out->pairwise_cosine_mean = cosine_sum / (double)pair_count;
    out->pairwise_cosine_sd = sqrt(fmax(0.0, cosine_sq_sum / (double)pair_count -
                                              out->pairwise_cosine_mean *
                                              out->pairwise_cosine_mean));
    out->pairwise_cosine_min = cosine_min;
    out->pairwise_cosine_max = cosine_max;
    if (!isfinite(out->norm_mean) || !isfinite(out->norm_sd) ||
        !isfinite(out->total_centered_variance) ||
        !isfinite(out->effective_rank_pr) ||
        !isfinite(out->pairwise_cosine_mean) ||
        !isfinite(out->patch_dispersion_mean)) return -1;
    return 0;
}

static int retrieval_double_compare(const void *a, const void *b) {
    double x = *(const double *)a;
    double y = *(const double *)b;
    return x < y ? -1 : x > y ? 1 : 0;
}

static void retrieval_metric_from_ranks(const uint32_t *ranks, uint32_t count,
                                        c2ev_retrieval_triplet_t *metrics) {
    double r1 = 0.0, r5 = 0.0, mrr = 0.0;
    for (uint32_t i = 0; i < count; ++i) {
        if (ranks[i] <= 1u) r1 += 1.0;
        if (ranks[i] <= 5u) r5 += 1.0;
        mrr += 1.0 / (double)ranks[i];
    }
    metrics->r1 = r1 / (double)count;
    metrics->r5 = r5 / (double)count;
    metrics->mrr = mrr / (double)count;
}

static void retrieval_quantiles(double *samples, uint32_t count,
                                double *lower, double *upper) {
    size_t lo, hi;
    qsort(samples, count, sizeof(*samples), retrieval_double_compare);
    lo = (size_t)floor(0.025 * (double)(count - 1u));
    hi = (size_t)floor(0.975 * (double)(count - 1u));
    *lower = samples[lo];
    *upper = samples[hi];
}

static uint32_t retrieval_rng_next(c2ev_retrieval_rng_t *rng) {
    uint64_t old_state = rng->state;
    uint32_t xorshifted, rotation;
    rng->state = old_state * UINT64_C(6364136223846793005) + rng->increment;
    xorshifted = (uint32_t)(((old_state >> 18u) ^ old_state) >> 27u);
    rotation = (uint32_t)(old_state >> 59u);
    return (xorshifted >> rotation) | (xorshifted << ((uint32_t)(-rotation) & 31u));
}

static uint32_t retrieval_rng_bounded(c2ev_retrieval_rng_t *rng, uint32_t bound) {
    uint32_t threshold, value;
    if (bound == 0u) return 0u;
    threshold = (uint32_t)(0u - bound) % bound;
    do { value = retrieval_rng_next(rng); } while (value < threshold);
    return value % bound;
}

static void retrieval_rng_seed(c2ev_retrieval_rng_t *rng, uint64_t seed) {
    rng->state = 0u;
    rng->increment = (seed << 1u) | 1u;
    (void)retrieval_rng_next(rng);
    rng->state += seed ^ UINT64_C(0x9e3779b97f4a7c15);
    (void)retrieval_rng_next(rng);
}

static void retrieval_store_metrics(const c2ev_retrieval_triplet_t *point,
                                    double *bootstrap_values,
                                    ama10_jepa_v224_retrieval_metrics_t *out) {
    double low, high;
    out->r1 = point->r1;
    out->r5 = point->r5;
    out->mrr = point->mrr;
    retrieval_quantiles(bootstrap_values, C2EV_RETRIEVAL_BOOTSTRAP_REPS,
                        &low, &high);
    out->r1_ci95_low = low;
    out->r1_ci95_high = high;
    retrieval_quantiles(bootstrap_values + C2EV_RETRIEVAL_BOOTSTRAP_REPS,
                        C2EV_RETRIEVAL_BOOTSTRAP_REPS, &low, &high);
    out->r5_ci95_low = low;
    out->r5_ci95_high = high;
    retrieval_quantiles(bootstrap_values + 2u * C2EV_RETRIEVAL_BOOTSTRAP_REPS,
                        C2EV_RETRIEVAL_BOOTSTRAP_REPS, &low, &high);
    out->mrr_ci95_low = low;
    out->mrr_ci95_high = high;
}

static void retrieval_store_baseline(double *values,
                                     ama10_jepa_v224_permutation_baseline_t *out) {
    double low, high, sum = 0.0;
    for (uint32_t i = 0; i < C2EV_RETRIEVAL_PERMUTATION_REPS; ++i)
        sum += values[i];
    out->r1_mean = sum / (double)C2EV_RETRIEVAL_PERMUTATION_REPS;
    retrieval_quantiles(values, C2EV_RETRIEVAL_PERMUTATION_REPS, &low, &high);
    out->r1_p2_5 = low;
    out->r1_p97_5 = high;
    values += C2EV_RETRIEVAL_PERMUTATION_REPS;
    sum = 0.0;
    for (uint32_t i = 0; i < C2EV_RETRIEVAL_PERMUTATION_REPS; ++i)
        sum += values[i];
    out->r5_mean = sum / (double)C2EV_RETRIEVAL_PERMUTATION_REPS;
    retrieval_quantiles(values, C2EV_RETRIEVAL_PERMUTATION_REPS, &low, &high);
    out->r5_p2_5 = low;
    out->r5_p97_5 = high;
    values += C2EV_RETRIEVAL_PERMUTATION_REPS;
    sum = 0.0;
    for (uint32_t i = 0; i < C2EV_RETRIEVAL_PERMUTATION_REPS; ++i)
        sum += values[i];
    out->mrr_mean = sum / (double)C2EV_RETRIEVAL_PERMUTATION_REPS;
    retrieval_quantiles(values, C2EV_RETRIEVAL_PERMUTATION_REPS, &low, &high);
    out->mrr_p2_5 = low;
    out->mrr_p97_5 = high;
}

static int retrieval_build_metrics(
    c2ev_retrieval_item_t *items, uint32_t count,
    const double *prediction_vectors, const double *teacher_vectors,
    ama10_jepa_v224_paired_retrieval_report_t *report) {
    double *scores = NULL, *bootstrap_values = NULL, *permutation_values = NULL;
    uint32_t *text_to_image_ranks = NULL, *image_to_text_ranks = NULL;
    uint32_t *permutation = NULL, *inverse_permutation = NULL;
    c2ev_retrieval_triplet_t point_t2i, point_i2t;
    c2ev_retrieval_rng_t bootstrap_rng, permutation_rng;
    size_t score_count, bootstrap_count, permutation_count;
    int rc = -1;
    if (!items || count < C2EV_RETRIEVAL_MIN_SAMPLE || !prediction_vectors ||
        !teacher_vectors || !report ||
        (size_t)count > SIZE_MAX / (size_t)count) return -1;
    score_count = (size_t)count * (size_t)count;
    if (score_count > SIZE_MAX / sizeof(*scores)) return -1;
    bootstrap_count = (size_t)6u * C2EV_RETRIEVAL_BOOTSTRAP_REPS;
    permutation_count = (size_t)6u * C2EV_RETRIEVAL_PERMUTATION_REPS;
    if (bootstrap_count > SIZE_MAX / sizeof(*bootstrap_values) ||
        permutation_count > SIZE_MAX / sizeof(*permutation_values)) return -1;
    scores = (double *)malloc(score_count * sizeof(*scores));
    text_to_image_ranks = (uint32_t *)malloc((size_t)count * sizeof(*text_to_image_ranks));
    image_to_text_ranks = (uint32_t *)malloc((size_t)count * sizeof(*image_to_text_ranks));
    bootstrap_values = (double *)malloc(bootstrap_count * sizeof(*bootstrap_values));
    permutation_values = (double *)malloc(permutation_count * sizeof(*permutation_values));
    permutation = (uint32_t *)malloc((size_t)count * sizeof(*permutation));
    inverse_permutation = (uint32_t *)malloc((size_t)count * sizeof(*inverse_permutation));
    if (!scores || !text_to_image_ranks || !image_to_text_ranks ||
        !bootstrap_values || !permutation_values || !permutation ||
        !inverse_permutation) { rc = -2; goto cleanup; }

    /* Items have already been ordered by the fixed candidate digest/id key. */
    for (uint32_t i = 0; i < count; ++i) {
        const double *prediction = prediction_vectors +
            (size_t)items[i].vector_index * C2EV_RETRIEVAL_DIM;
        for (uint32_t j = 0; j < count; ++j) {
            const double *teacher = teacher_vectors +
                (size_t)items[j].vector_index * C2EV_RETRIEVAL_DIM;
            double score = 0.0;
            for (size_t d = 0; d < C2EV_RETRIEVAL_DIM; ++d)
                score += prediction[d] * teacher[d];
            if (!isfinite(score)) { rc = -3; goto cleanup; }
            scores[(size_t)i * count + j] = score;
        }
    }
    for (uint32_t i = 0; i < count; ++i) {
        uint32_t rank_t2i = 1u, rank_i2t = 1u;
        const double true_t2i = scores[(size_t)i * count + i];
        const double true_i2t = true_t2i;
        for (uint32_t j = 0; j < count; ++j) {
            if (j == i) continue;
            double candidate_t2i = scores[(size_t)i * count + j];
            double candidate_i2t = scores[(size_t)j * count + i];
            if (candidate_t2i > true_t2i || (candidate_t2i == true_t2i && j < i))
                ++rank_t2i;
            if (candidate_i2t > true_i2t || (candidate_i2t == true_i2t && j < i))
                ++rank_i2t;
        }
        text_to_image_ranks[i] = rank_t2i;
        image_to_text_ranks[i] = rank_i2t;
    }
    retrieval_metric_from_ranks(text_to_image_ranks, count, &point_t2i);
    retrieval_metric_from_ranks(image_to_text_ranks, count, &point_i2t);

    retrieval_rng_seed(&bootstrap_rng, C2EV_RETRIEVAL_BOOTSTRAP_SEED);
    for (uint32_t rep = 0; rep < C2EV_RETRIEVAL_BOOTSTRAP_REPS; ++rep) {
        uint32_t t1 = 0, t5 = 0, i1 = 0, i5 = 0;
        double tmrr = 0.0, imrr = 0.0;
        for (uint32_t draw = 0; draw < count; ++draw) {
            uint32_t index = retrieval_rng_bounded(&bootstrap_rng, count);
            uint32_t tr = text_to_image_ranks[index];
            uint32_t ir = image_to_text_ranks[index];
            if (tr <= 1u) ++t1;
            if (tr <= 5u) ++t5;
            tmrr += 1.0 / (double)tr;
            if (ir <= 1u) ++i1;
            if (ir <= 5u) ++i5;
            imrr += 1.0 / (double)ir;
        }
        bootstrap_values[rep] = (double)t1 / count;
        bootstrap_values[C2EV_RETRIEVAL_BOOTSTRAP_REPS + rep] = (double)t5 / count;
        bootstrap_values[2u * C2EV_RETRIEVAL_BOOTSTRAP_REPS + rep] = tmrr / count;
        bootstrap_values[3u * C2EV_RETRIEVAL_BOOTSTRAP_REPS + rep] = (double)i1 / count;
        bootstrap_values[4u * C2EV_RETRIEVAL_BOOTSTRAP_REPS + rep] = (double)i5 / count;
        bootstrap_values[5u * C2EV_RETRIEVAL_BOOTSTRAP_REPS + rep] = imrr / count;
    }
    retrieval_store_metrics(&point_t2i, bootstrap_values, &report->text_to_image);
    retrieval_store_metrics(&point_i2t,
        bootstrap_values + 3u * C2EV_RETRIEVAL_BOOTSTRAP_REPS,
        &report->image_to_text);

    retrieval_rng_seed(&permutation_rng, C2EV_RETRIEVAL_PERMUTATION_SEED);
    for (uint32_t rep = 0; rep < C2EV_RETRIEVAL_PERMUTATION_REPS; ++rep) {
        uint32_t tr1 = 0, tr5 = 0, ir1 = 0, ir5 = 0;
        double tmrr = 0.0, imrr = 0.0;
        for (uint32_t i = 0; i < count; ++i) permutation[i] = i;
        for (uint32_t i = count; i > 1u; --i) {
            uint32_t j = retrieval_rng_bounded(&permutation_rng, i);
            uint32_t temp = permutation[i - 1u];
            permutation[i - 1u] = permutation[j];
            permutation[j] = temp;
        }
        for (uint32_t i = 0; i < count; ++i)
            inverse_permutation[permutation[i]] = i;
        for (uint32_t i = 0; i < count; ++i) {
            uint32_t true_image = permutation[i];
            double true_score = scores[(size_t)i * count + true_image];
            uint32_t rank = 1u;
            for (uint32_t j = 0; j < count; ++j) {
                double candidate;
                if (j == true_image) continue;
                candidate = scores[(size_t)i * count + j];
                if (candidate > true_score || (candidate == true_score && j < true_image))
                    ++rank;
            }
            if (rank <= 1u) ++tr1;
            if (rank <= 5u) ++tr5;
            tmrr += 1.0 / (double)rank;
        }
        for (uint32_t image = 0; image < count; ++image) {
            uint32_t true_text = inverse_permutation[image];
            double true_score = scores[(size_t)true_text * count + image];
            uint32_t rank = 1u;
            for (uint32_t text = 0; text < count; ++text) {
                double candidate;
                if (text == true_text) continue;
                candidate = scores[(size_t)text * count + image];
                if (candidate > true_score || (candidate == true_score && text < true_text))
                    ++rank;
            }
            if (rank <= 1u) ++ir1;
            if (rank <= 5u) ++ir5;
            imrr += 1.0 / (double)rank;
        }
        permutation_values[rep] = (double)tr1 / count;
        permutation_values[C2EV_RETRIEVAL_PERMUTATION_REPS + rep] = (double)tr5 / count;
        permutation_values[2u * C2EV_RETRIEVAL_PERMUTATION_REPS + rep] = tmrr / count;
        permutation_values[3u * C2EV_RETRIEVAL_PERMUTATION_REPS + rep] = (double)ir1 / count;
        permutation_values[4u * C2EV_RETRIEVAL_PERMUTATION_REPS + rep] = (double)ir5 / count;
        permutation_values[5u * C2EV_RETRIEVAL_PERMUTATION_REPS + rep] = imrr / count;
    }
    retrieval_store_baseline(permutation_values, &report->random_text_to_image);
    retrieval_store_baseline(permutation_values +
        3u * C2EV_RETRIEVAL_PERMUTATION_REPS, &report->random_image_to_text);
    report->bootstrap_replicates = C2EV_RETRIEVAL_BOOTSTRAP_REPS;
    report->permutation_replicates = C2EV_RETRIEVAL_PERMUTATION_REPS;
    report->bootstrap_seed = C2EV_RETRIEVAL_BOOTSTRAP_SEED;
    report->permutation_seed = C2EV_RETRIEVAL_PERMUTATION_SEED;
    rc = 0;
cleanup:
    free(scores);
    free(text_to_image_ranks);
    free(image_to_text_ranks);
    free(bootstrap_values);
    free(permutation_values);
    free(permutation);
    free(inverse_permutation);
    return rc;
}

int ama10_jepa_v224_eval_paired_retrieval_dev(
    ama10_jepa_v224_train_t *trainer,
    const char *c2ev_path,
    const ama10_jepa_v224_retrieval_options_t *options,
    ama10_jepa_v224_paired_retrieval_report_t *report) {
    FILE *input = NULL;
    c2ev_layout_t layout;
    c2ev_read_trace_t metadata_trace, forward_trace;
    c2ev_retrieval_item_t *items = NULL, *selected_items = NULL;
    double *prediction_vectors = NULL, *teacher_vectors = NULL;
    float *prediction_scratch = NULL, *teacher_scratch = NULL;
    c2ev_retrieval_scan_context_t scan;
    c2ev_retrieval_forward_context_t forward;
    ama10_jepa_v224_readonly_limits_t limits;
    uint32_t sample_count;
    uint64_t sensitivity_probe_id = 0u;
    size_t vector_values, scratch_values, vector_bytes, scratch_bytes;
    int rc = -1;
    if (report) memset(report, 0, sizeof(*report));
    if (!trainer || !c2ev_path || !*c2ev_path || !options || !report ||
        (options->sample_count != 0u &&
         (options->sample_count < C2EV_RETRIEVAL_MIN_SAMPLE ||
          options->sample_count > C2EV_EXPECTED_SPLIT_COUNT))) return -1;
    if (ama10_jepa_v224_get_readonly_limits(trainer, &limits) != 0 ||
        limits.max_caption_bytes == 0 ||
        limits.max_caption_bytes > AMA10_JEPA_V224_READONLY_MAX_CAPTION_BYTES ||
        limits.query_count != C2EV_RETRIEVAL_PATCHES ||
        limits.latent_width != C2EV_RETRIEVAL_DIM) return -2;
    input = fopen(c2ev_path, "rb");
    if (!input) return -3;
    if (read_layout(input, &layout, 1) != 0 ||
        layout.dev_count != C2EV_EXPECTED_SPLIT_COUNT) {
        rc = -4;
        goto cleanup;
    }
    items = (c2ev_retrieval_item_t *)calloc(layout.dev_count, sizeof(*items));
    selected_items = (c2ev_retrieval_item_t *)malloc(
        (size_t)layout.dev_count * sizeof(*selected_items));
    if (!items || !selected_items) { rc = -5; goto cleanup; }
    memset(&scan, 0, sizeof(scan));
    scan.items = items;
    scan.count = layout.dev_count;
    scan.max_context_bytes = (uint32_t)limits.max_caption_bytes;
    scan.all_ref_count_min = UINT32_MAX;
    scan.all_caption_bytes_min = UINT32_MAX;
    scan.selected_caption_bytes_min = UINT32_MAX;
    if (scan_split(input, &layout, AMA10_JEPA_V224_EVAL_DEV,
                   retrieval_collect_metadata, &scan, &metadata_trace) != 0 ||
        scan.cursor != layout.dev_count || !metadata_trace.initialized ||
        metadata_trace.first_offset != layout.dev_offset ||
        metadata_trace.end_offset != layout.final_offset ||
        metadata_trace.bytes_read != layout.dev_bytes) {
        rc = -6;
        goto cleanup;
    }
    sample_count = options->sample_count == 0u ? layout.dev_count : options->sample_count;
    if (sample_count > layout.dev_count) { rc = -1; goto cleanup; }
    qsort(items, layout.dev_count, sizeof(*items), retrieval_sample_compare);
    sensitivity_probe_id = items[0].id;
    for (uint32_t i = 0; i < sample_count; ++i) {
        items[i].selected = 1u;
        if (items[i].selected_caption_bytes < scan.selected_caption_bytes_min)
            scan.selected_caption_bytes_min = items[i].selected_caption_bytes;
        if (items[i].selected_caption_bytes > scan.selected_caption_bytes_max)
            scan.selected_caption_bytes_max = items[i].selected_caption_bytes;
        if (items[i].selected_caption_bytes > scan.max_context_bytes)
            ++scan.selected_refs_over_context;
    }
    qsort(items, layout.dev_count, sizeof(*items), retrieval_id_compare);
    {
        uint32_t vector_index = 0;
        for (uint32_t i = 0; i < layout.dev_count; ++i)
            if (items[i].selected) items[i].vector_index = vector_index++;
        if (vector_index != sample_count) { rc = -7; goto cleanup; }
    }
    report->dev_record_count = layout.dev_count;
    report->sampled_image_count = sample_count;
    report->dev_ref_count_min = scan.all_ref_count_min;
    report->dev_ref_count_max = scan.all_ref_count_max;
    report->all_ref_caption_bytes_min = scan.all_caption_bytes_min;
    report->all_ref_caption_bytes_max = scan.all_caption_bytes_max;
    report->selected_caption_bytes_min = scan.selected_caption_bytes_min;
    report->selected_caption_bytes_max = scan.selected_caption_bytes_max;
    report->all_ref_captions_over_context = scan.all_refs_over_context;
    report->selected_captions_over_context = scan.selected_refs_over_context;
    report->effective_context_bytes = scan.max_context_bytes;
    report->embedding_dim = C2EV_RETRIEVAL_DIM;
    report->patch_tokens = C2EV_RETRIEVAL_PATCHES;
    report->dev_payload_bytes = metadata_trace.bytes_read;
    memcpy(report->dev_payload_sha256, metadata_trace.payload_sha256,
           sizeof(report->dev_payload_sha256));
    report->bootstrap_replicates = C2EV_RETRIEVAL_BOOTSTRAP_REPS;
    report->permutation_replicates = C2EV_RETRIEVAL_PERMUTATION_REPS;
    report->bootstrap_seed = C2EV_RETRIEVAL_BOOTSTRAP_SEED;
    report->permutation_seed = C2EV_RETRIEVAL_PERMUTATION_SEED;
    /* All selected strings are checked before the first trainer forward. */
    if (scan.selected_refs_over_context != 0u) { rc = -8; goto cleanup; }
    if (eval_size_mul((size_t)sample_count, C2EV_RETRIEVAL_DIM,
                      &vector_values) != 0 ||
        eval_size_mul((size_t)C2EV_RETRIEVAL_PATCHES, C2EV_RETRIEVAL_DIM,
                      &scratch_values) != 0 ||
        eval_size_mul(vector_values, sizeof(*prediction_vectors),
                      &vector_bytes) != 0 ||
        eval_size_mul(scratch_values, sizeof(*prediction_scratch),
                      &scratch_bytes) != 0) {
        rc = -5;
        goto cleanup;
    }
    prediction_vectors = (double *)malloc(vector_bytes);
    teacher_vectors = (double *)malloc(vector_bytes);
    prediction_scratch = (float *)malloc(scratch_bytes);
    teacher_scratch = (float *)malloc(scratch_bytes);
    if (!prediction_vectors || !teacher_vectors || !prediction_scratch ||
        !teacher_scratch) { rc = -5; goto cleanup; }
    memset(&forward, 0, sizeof(forward));
    forward.trainer = trainer;
    forward.items = items;
    forward.item_count = layout.dev_count;
    forward.selected_count = sample_count;
    forward.prediction_vectors = prediction_vectors;
    forward.teacher_vectors = teacher_vectors;
    forward.prediction_scratch = prediction_scratch;
    forward.teacher_scratch = teacher_scratch;
    forward.sensitivity_probe_id = sensitivity_probe_id;
    forward.sensitivity_report = &report->query_sensitivity;
    if (scan_split(input, &layout, AMA10_JEPA_V224_EVAL_DEV,
                   retrieval_forward_selected, &forward, &forward_trace) != 0 ||
        forward.processed != sample_count || forward.sensitivity_probe_calls != 1u ||
        !forward_trace.initialized ||
        forward_trace.first_offset != layout.dev_offset ||
        forward_trace.end_offset != layout.final_offset ||
        forward_trace.bytes_read != layout.dev_bytes ||
        strcmp(forward_trace.payload_sha256, metadata_trace.payload_sha256) != 0) {
        rc = -9;
        goto cleanup;
    }
    report->query_sensitivity_valid = 1u;
    qsort(items, layout.dev_count, sizeof(*items), retrieval_candidate_compare);
    {
        uint32_t selected_cursor = 0;
        for (uint32_t i = 0; i < layout.dev_count; ++i)
            if (items[i].selected) selected_items[selected_cursor++] = items[i];
        if (selected_cursor != sample_count) { rc = -10; goto cleanup; }
    }
    if (retrieval_compute_embedding_stats(selected_items, sample_count, prediction_vectors,
            1, &report->predicted_image_latent) != 0 ||
        retrieval_compute_embedding_stats(selected_items, sample_count, teacher_vectors,
            0, &report->image_teacher_latent) != 0 ||
        retrieval_build_metrics(selected_items, sample_count, prediction_vectors,
            teacher_vectors, report) != 0) {
        rc = -10;
        goto cleanup;
    }
    rc = 0;
cleanup:
    if (input) fclose(input);
    free(items);
    free(selected_items);
    free(prediction_vectors);
    free(teacher_vectors);
    free(prediction_scratch);
    free(teacher_scratch);
    return rc;
}

static int retrieval_baseline_fields_valid(
    const ama10_jepa_v224_permutation_baseline_t *baseline) {
    const double values[] = {
        baseline->r1_mean, baseline->r1_p2_5, baseline->r1_p97_5,
        baseline->r5_mean, baseline->r5_p2_5, baseline->r5_p97_5,
        baseline->mrr_mean, baseline->mrr_p2_5, baseline->mrr_p97_5
    };
    for (size_t i = 0; i < sizeof(values) / sizeof(values[0]); ++i)
        if (!isfinite(values[i]) || values[i] < 0.0 || values[i] > 1.0) return 0;
    return baseline->r1_p2_5 <= baseline->r1_p97_5 &&
           baseline->r5_p2_5 <= baseline->r5_p97_5 &&
           baseline->mrr_p2_5 <= baseline->mrr_p97_5;
}

static int retrieval_metrics_self_test(void) {
    const uint32_t count = C2EV_RETRIEVAL_MIN_SAMPLE;
    c2ev_retrieval_item_t items[C2EV_RETRIEVAL_MIN_SAMPLE];
    ama10_jepa_v224_paired_retrieval_report_t report, repeated_report;
    double *prediction = NULL, *teacher = NULL;
    size_t values = (size_t)count * C2EV_RETRIEVAL_DIM;
    uint32_t ref_a, ref_b;
    double expected_random_mrr = 0.0;
    int rc = -1;
    prediction = (double *)calloc(values, sizeof(*prediction));
    teacher = (double *)calloc(values, sizeof(*teacher));
    if (!prediction || !teacher) goto cleanup;
    memset(items, 0, sizeof(items));
    memset(&report, 0, sizeof(report));
    ref_a = retrieval_reference_index(UINT64_C(0x1020304050607080), 7u);
    ref_b = retrieval_reference_index(UINT64_C(0x1020304050607080), 7u);
    if (ref_a >= 7u || ref_a != ref_b) goto cleanup;
    for (uint32_t i = 0; i < count; ++i) {
        items[i].id = (uint64_t)i + 1u;
        items[i].vector_index = i;
        retrieval_hash_id(items[i].id, C2EV_RETRIEVAL_CANDIDATE_SALT,
                          sizeof(C2EV_RETRIEVAL_CANDIDATE_SALT) - 1u,
                          items[i].candidate_key);
        prediction[(size_t)i * C2EV_RETRIEVAL_DIM + i] = 1.0;
        teacher[(size_t)i * C2EV_RETRIEVAL_DIM + i] = 1.0;
    }
    qsort(items, count, sizeof(*items), retrieval_candidate_compare);
    for (uint32_t i = 0; i < count; ++i) {
        double *p = prediction + (size_t)items[i].vector_index * C2EV_RETRIEVAL_DIM;
        double *t = teacher + (size_t)items[i].vector_index * C2EV_RETRIEVAL_DIM;
        items[i].prediction_patch_dispersion = 0.0;
        items[i].teacher_patch_dispersion = 0.0;
        p[items[i].vector_index] = 1.0;
        t[items[i].vector_index] = 1.0;
    }
    if (retrieval_compute_embedding_stats(items, count, prediction, 1,
            &report.predicted_image_latent) != 0 ||
        retrieval_compute_embedding_stats(items, count, teacher, 0,
            &report.image_teacher_latent) != 0 ||
        retrieval_build_metrics(items, count, prediction, teacher, &report) != 0 ||
        fabs(report.text_to_image.r1 - 1.0) > 1e-12 ||
        fabs(report.text_to_image.r5 - 1.0) > 1e-12 ||
        fabs(report.text_to_image.mrr - 1.0) > 1e-12 ||
        fabs(report.text_to_image.r1_ci95_low - 1.0) > 1e-12 ||
        fabs(report.text_to_image.r1_ci95_high - 1.0) > 1e-12 ||
        fabs(report.text_to_image.r5_ci95_low - 1.0) > 1e-12 ||
        fabs(report.text_to_image.r5_ci95_high - 1.0) > 1e-12 ||
        fabs(report.text_to_image.mrr_ci95_low - 1.0) > 1e-12 ||
        fabs(report.text_to_image.mrr_ci95_high - 1.0) > 1e-12 ||
        fabs(report.image_to_text.r1 - 1.0) > 1e-12 ||
        fabs(report.image_to_text.r5 - 1.0) > 1e-12 ||
        fabs(report.image_to_text.mrr - 1.0) > 1e-12 ||
        fabs(report.image_to_text.r1_ci95_low - 1.0) > 1e-12 ||
        fabs(report.image_to_text.r1_ci95_high - 1.0) > 1e-12 ||
        fabs(report.image_to_text.r5_ci95_low - 1.0) > 1e-12 ||
        fabs(report.image_to_text.r5_ci95_high - 1.0) > 1e-12 ||
        fabs(report.image_to_text.mrr_ci95_low - 1.0) > 1e-12 ||
        fabs(report.image_to_text.mrr_ci95_high - 1.0) > 1e-12 ||
        fabs(report.predicted_image_latent.norm_mean - 1.0) > 1e-12 ||
        fabs(report.predicted_image_latent.effective_rank_pr -
             (double)(count - 1u)) > 1e-9 ||
        fabs(report.predicted_image_latent.pairwise_cosine_mean) > 1e-12 ||
        fabs(report.predicted_image_latent.patch_dispersion_mean) > 1e-12) goto cleanup;

    /* Identical vectors exercise deterministic digest/id ordering for ties. */
    for (uint32_t i = 0; i < count; ++i) {
        double *p = prediction + (size_t)i * C2EV_RETRIEVAL_DIM;
        double *t = teacher + (size_t)i * C2EV_RETRIEVAL_DIM;
        memset(p, 0, C2EV_RETRIEVAL_DIM * sizeof(*p));
        memset(t, 0, C2EV_RETRIEVAL_DIM * sizeof(*t));
        p[0] = 1.0;
        t[0] = 1.0;
    }
    memset(&report, 0, sizeof(report));
    memset(&repeated_report, 0, sizeof(repeated_report));
    if (retrieval_build_metrics(items, count, prediction, teacher, &report) != 0 ||
        fabs(report.text_to_image.r1 - 1.0 / (double)count) > 1e-12 ||
        fabs(report.text_to_image.r5 - 5.0 / (double)count) > 1e-12 ||
        fabs(report.image_to_text.r1 - 1.0 / (double)count) > 1e-12 ||
        fabs(report.image_to_text.r5 - 5.0 / (double)count) > 1e-12 ||
        !retrieval_baseline_fields_valid(&report.random_text_to_image) ||
        !retrieval_baseline_fields_valid(&report.random_image_to_text)) goto cleanup;
    for (uint32_t i = 1; i <= count; ++i) expected_random_mrr += 1.0 / (double)i;
    expected_random_mrr /= (double)count;
    if (fabs(report.random_text_to_image.r1_mean - 1.0 / (double)count) > 1e-12 ||
        fabs(report.random_text_to_image.r1_p2_5 - 1.0 / (double)count) > 1e-12 ||
        fabs(report.random_text_to_image.r1_p97_5 - 1.0 / (double)count) > 1e-12 ||
        fabs(report.random_text_to_image.r5_mean - 5.0 / (double)count) > 1e-12 ||
        fabs(report.random_text_to_image.r5_p2_5 - 5.0 / (double)count) > 1e-12 ||
        fabs(report.random_text_to_image.r5_p97_5 - 5.0 / (double)count) > 1e-12 ||
        fabs(report.random_text_to_image.mrr_mean - expected_random_mrr) > 1e-12 ||
        fabs(report.random_text_to_image.mrr_p2_5 - expected_random_mrr) > 1e-12 ||
        fabs(report.random_text_to_image.mrr_p97_5 - expected_random_mrr) > 1e-12 ||
        fabs(report.random_image_to_text.r1_mean - 1.0 / (double)count) > 1e-12 ||
        fabs(report.random_image_to_text.r1_p2_5 - 1.0 / (double)count) > 1e-12 ||
        fabs(report.random_image_to_text.r1_p97_5 - 1.0 / (double)count) > 1e-12 ||
        fabs(report.random_image_to_text.r5_mean - 5.0 / (double)count) > 1e-12 ||
        fabs(report.random_image_to_text.r5_p2_5 - 5.0 / (double)count) > 1e-12 ||
        fabs(report.random_image_to_text.r5_p97_5 - 5.0 / (double)count) > 1e-12 ||
        fabs(report.random_image_to_text.mrr_mean - expected_random_mrr) > 1e-12 ||
        fabs(report.random_image_to_text.mrr_p2_5 - expected_random_mrr) > 1e-12 ||
        fabs(report.random_image_to_text.mrr_p97_5 - expected_random_mrr) > 1e-12 ||
        retrieval_build_metrics(items, count, prediction, teacher, &repeated_report) != 0 ||
        memcmp(&report.random_text_to_image, &repeated_report.random_text_to_image,
               sizeof(report.random_text_to_image)) != 0 ||
        memcmp(&report.random_image_to_text, &repeated_report.random_image_to_text,
               sizeof(report.random_image_to_text)) != 0) goto cleanup;
    rc = 0;
cleanup:
    free(prediction);
    free(teacher);
    return rc;
}

static int path_is_directory(const char *path) {
    struct stat st;
    if (!path || !*path || stat(path, &st) != 0) return 0;
#if defined(_WIN32)
    return (st.st_mode & _S_IFDIR) != 0;
#else
    return S_ISDIR(st.st_mode) != 0;
#endif
}

static int path_exists(const char *path) {
    struct stat st;
    return path && *path && stat(path, &st) == 0;
}

static int join_path(char *out, size_t capacity, const char *dir, const char *name) {
    size_t n;
    int sep;
    int written;
    if (!out || !capacity || !dir || !*dir || !name || !*name) return -1;
    n = strlen(dir);
    sep = dir[n - 1u] != '/' && dir[n - 1u] != '\\';
    written = snprintf(out, capacity, "%s%s%s", dir, sep ? "/" : "", name);
    if (written < 0 || (size_t)written >= capacity) return -1;
    return 0;
}

static int write_fd_all(int fd, const uint8_t *bytes, size_t length) {
    size_t done = 0;
    while (done < length) {
        size_t remaining = length - done;
        unsigned chunk = remaining > (size_t)INT_MAX ? (unsigned)INT_MAX : (unsigned)remaining;
        int written = ama_write(fd, bytes + done, chunk);
        if (written <= 0) return -1;
        done += (size_t)written;
    }
    return 0;
}

static int claim_one_shot_marker(const char *path, const c2ev_layout_t *layout,
                                const ama10_jepa_v224_eval_options_t *options) {
    uint8_t prompt_digest[32];
    char prompt_hex[65], marker[512];
    int n, fd, rc = -1;
    if (!path || !*path || !layout || !options) return -1;
    ama10_sha256_bytes(options->prompt_bytes, options->prompt_bytes_len, prompt_digest);
    digest_to_hex(prompt_digest, prompt_hex);
    n = snprintf(marker, sizeof(marker),
        "C2EV3-SEALED-ONE-SHOT\tsource_revision=%s\toverall_sha256=%s\tfinal_test_sha256=%s\tprompt_sha256=%s\tseed=%" PRIu64 "\n",
        layout->source_revision, layout->overall_sha256, layout->final_sha256,
        prompt_hex, options->seed);
    if (n < 0 || (size_t)n >= sizeof(marker)) return -2;
    fd = ama_open(path, O_WRONLY | O_CREAT | O_EXCL | O_BINARY, AMA_FILE_MODE);
    if (fd < 0) return -3;
    if (write_fd_all(fd, (const uint8_t *)marker, (size_t)n) == 0 && ama_sync(fd) == 0)
        rc = 0;
    if (ama_close(fd) != 0) rc = -4;
    /* An exclusive marker remains after any post-claim error, consuming the attempt. */
    return rc;
}

typedef struct {
    ama10_multimodal_v224_session_t *session;
    const ama10_jepa_v224_eval_options_t *options;
    FILE *output;
    uint8_t *caption;
    size_t caption_capacity;
    uint64_t bytes_written;
    uint32_t records_written;
    uint32_t invalid_utf8;
} tsv_writer_t;

static int write_ascii(tsv_writer_t *writer, const void *bytes, size_t length) {
    if (!writer || !writer->output || !bytes || length == 0) return -1;
    if (fwrite(bytes, 1, length, writer->output) != length) return -1;
    writer->bytes_written += length;
    return 0;
}

static int write_caption_record(uint64_t record_id, const uint8_t *rgb,
                                const uint8_t *reference_slots,
                                uint32_t reference_count, void *context) {
    static const char hex[] = "0123456789abcdef";
    static const char newline = '\n';
    tsv_writer_t *writer = (tsv_writer_t *)context;
    char prefix[64];
    char hex_caption[8192];
    size_t caption_bytes = 0;
    int utf8_ok = 0;
    int prefix_len;
    uint64_t record_seed;
    if (!writer || !writer->session || !writer->options || !rgb ||
        validate_reference_slots(reference_slots, reference_count) != 0) return -1;
    record_seed = writer->options->seed ^ record_id;
    if (ama10_multimodal_v224_session_caption_rgb(
            writer->session, rgb, C2EV_PIXEL_BYTES,
            writer->options->prompt_bytes, writer->options->prompt_bytes_len,
            writer->options->max_new_bytes, writer->options->temperature,
            record_seed, (char *)writer->caption, writer->caption_capacity,
            &caption_bytes, &utf8_ok) != 0 ||
        caption_bytes > (size_t)writer->options->max_new_bytes ||
        caption_bytes > sizeof(hex_caption) / 2u) return -1;
    prefix_len = snprintf(prefix, sizeof(prefix), "%" PRIu64 "\t%d\t", record_id, utf8_ok ? 1 : 0);
    if (prefix_len < 0 || (size_t)prefix_len >= sizeof(prefix) ||
        write_ascii(writer, prefix, (size_t)prefix_len) != 0) return -1;
    for (size_t i = 0; i < caption_bytes; ++i) {
        uint8_t value = writer->caption[i];
        hex_caption[2u * i] = hex[value >> 4];
        hex_caption[2u * i + 1u] = hex[value & 15u];
    }
    if (caption_bytes && write_ascii(writer, hex_caption, caption_bytes * 2u) != 0) return -1;
    if (write_ascii(writer, &newline, 1u) != 0) return -1;
    ++writer->records_written;
    if (!utf8_ok) ++writer->invalid_utf8;
    return 0;
}

static int make_output_paths(const ama10_jepa_v224_eval_options_t *options,
                             char target[C2EV_PATH_CAP], char temporary[C2EV_PATH_CAP]) {
    const char *filename;
    int n;
    if (!options || !path_is_directory(options->out_dir)) return -1;
    filename = options->split == AMA10_JEPA_V224_EVAL_DEV ?
               "c2ev_dev.tsv" : "c2ev_sealed_final.tsv";
    if (join_path(target, C2EV_PATH_CAP, options->out_dir, filename) != 0) return -1;
    n = snprintf(temporary, C2EV_PATH_CAP, "%s.tmp", target);
    if (n < 0 || (size_t)n >= C2EV_PATH_CAP) return -1;
    if (path_exists(target) || path_exists(temporary)) return -2;
    return 0;
}

static FILE *open_new_tsv(const char *path) {
    int fd = ama_open(path, O_WRONLY | O_CREAT | O_EXCL | O_BINARY, AMA_FILE_MODE);
    FILE *fp;
    if (fd < 0) return NULL;
    fp = ama_fdopen(fd, "wb");
    if (!fp) { ama_close(fd); remove(path); return NULL; }
    return fp;
}

static int validate_eval_options(ama10_unified_t *model,
                                 const ama10_jepa_v224_eval_options_t *options) {
    if (!model || !model->weights_valid || !options ||
        !options->c2ev_path || !*options->c2ev_path ||
        !options->mmb2_path || !*options->mmb2_path ||
        !options->out_dir || !*options->out_dir ||
        (!options->prompt_bytes && options->prompt_bytes_len != 0) ||
        options->prompt_bytes_len > (size_t)INT_MAX ||
        options->max_new_bytes <= 0 || options->max_new_bytes > 4096 ||
        !isfinite(options->temperature) || options->temperature < 0.0f ||
        options->temperature > 2.0f) return -1;
    if (options->split == AMA10_JEPA_V224_EVAL_DEV) {
        if (options->one_shot_marker_path && *options->one_shot_marker_path) return -2;
    } else if (options->split == AMA10_JEPA_V224_EVAL_SEALED_FINAL) {
        if (!options->one_shot_marker_path || !*options->one_shot_marker_path) return -2;
    } else return -2;
    return 0;
}

int ama10_jepa_v224_eval_c2ev(
    ama10_unified_t *model,
    const ama10_jepa_v224_eval_options_t *options,
    ama10_jepa_v224_eval_report_t *report) {
    FILE *input = NULL, *output = NULL;
    ama10_multimodal_v224_session_t *session = NULL;
    c2ev_layout_t layout;
    tsv_writer_t writer;
    char target[C2EV_PATH_CAP], temporary[C2EV_PATH_CAP];
    uint8_t *caption = NULL;
    static const char tsv_header[] = "id\tutf8_valid\thex_caption\n";
    int rc, output_claimed = 0;
    if (report) memset(report, 0, sizeof(*report));
    rc = validate_eval_options(model, options);
    if (rc != 0 || !report) return -1;
    if (make_output_paths(options, target, temporary) != 0) return -2;
    input = fopen(options->c2ev_path, "rb");
    if (!input) return -3;
    rc = read_layout(input, &layout, 1);
    if (rc != 0) {
        if (rc == -9)
            fprintf(stderr, "[C2EV-EVAL] C2EV v2 is unsupported; regenerate the pack with schema v3\n");
        rc = -4; goto cleanup;
    }
    /* Bind the exact prompt bytes before opening inference or consuming a
       sealed-final marker. The marker itself records these same caller bytes. */
    if (prompt_matches_source_question(&layout, options->prompt_bytes,
                                       options->prompt_bytes_len) != 0) {
        rc = -4; goto cleanup;
    }
    if (options->split == AMA10_JEPA_V224_EVAL_SEALED_FINAL &&
        (path_exists(options->one_shot_marker_path) ||
         strcmp(options->one_shot_marker_path, target) == 0 ||
         strcmp(options->one_shot_marker_path, temporary) == 0 ||
         strcmp(options->one_shot_marker_path, options->c2ev_path) == 0)) {
        rc = -4; goto cleanup;
    }

    /* The persistent V224 session is opened once and reused across the split. */
    if (ama10_multimodal_v224_session_open(&session, model, options->mmb2_path) != 0) {
        rc = -5; goto cleanup;
    }
    /* Claim the final attempt before reading any sealed-final record bytes. */
    if (options->split == AMA10_JEPA_V224_EVAL_SEALED_FINAL &&
        claim_one_shot_marker(options->one_shot_marker_path, &layout, options) != 0) {
        rc = -6; goto cleanup;
    }
    /* Hash/validate only the selected block before any generated output is written. */
    if (scan_split(input, &layout, options->split, NULL, NULL, NULL) != 0) {
        rc = -7; goto cleanup;
    }
    output = open_new_tsv(temporary);
    if (!output) { rc = -8; goto cleanup; }
    output_claimed = 1;
    if (fwrite(tsv_header, 1, sizeof(tsv_header) - 1u, output) != sizeof(tsv_header) - 1u) {
        rc = -9; goto cleanup;
    }
    caption = (uint8_t *)malloc((size_t)options->max_new_bytes + 1u);
    if (!caption) { rc = -10; goto cleanup; }
    memset(&writer, 0, sizeof(writer));
    writer.session = session;
    writer.options = options;
    writer.output = output;
    writer.caption = caption;
    writer.caption_capacity = (size_t)options->max_new_bytes + 1u;
    writer.bytes_written = sizeof(tsv_header) - 1u;
    /* Second read is confined to the same split and re-hashed to detect changes
       between verification and inference. Temp output is discarded on mismatch. */
    if (scan_split(input, &layout, options->split,
                   write_caption_record, &writer, NULL) != 0) {
        rc = -11; goto cleanup;
    }
    if (fflush(output) != 0) { rc = -12; goto cleanup; }
#if defined(_WIN32)
    if (_commit(_fileno(output)) != 0) { rc = -12; goto cleanup; }
#else
    if (fsync(fileno(output)) != 0) { rc = -12; goto cleanup; }
#endif
    if (fclose(output) != 0) { output = NULL; rc = -12; goto cleanup; }
    output = NULL;
    if (path_exists(target) || rename(temporary, target) != 0) { rc = -13; goto cleanup; }
    output_claimed = 0;
    report->records_written = writer.records_written;
    report->invalid_utf8_captions = writer.invalid_utf8;
    report->tsv_bytes = writer.bytes_written;
    memcpy(report->output_path, target, strlen(target) + 1u);
    rc = 0;
cleanup:
    if (output) fclose(output);
    if (output_claimed) remove(temporary);
    if (caption) free(caption);
    if (session) ama10_multimodal_v224_session_close(&session);
    if (input) fclose(input);
    return rc;
}

static int make_selftest_path(char *path, size_t capacity, const char *suffix) {
    const char *base = getenv("TEMP");
    int n;
    if (!base || !*base) base = getenv("TMPDIR");
    if (!base || !*base) base = ".";
    n = snprintf(path, capacity, "%s%sama10_c2ev_eval_%ld_%s.tmp",
                 base, (base[strlen(base) - 1u] == '/' || base[strlen(base) - 1u] == '\\') ? "" : "/",
                 (long)ama_getpid(), suffix);
    return n < 0 || (size_t)n >= capacity ? -1 : 0;
}

static FILE *create_exclusive_file(const char *path) {
    int fd = ama_open(path, O_WRONLY | O_CREAT | O_EXCL | O_BINARY, AMA_FILE_MODE);
    FILE *fp;
    if (fd < 0) return NULL;
    fp = ama_fdopen(fd, "wb");
    if (!fp) { ama_close(fd); remove(path); }
    return fp;
}

static void fill_test_record(uint8_t *record, uint32_t ref_count,
                             uint64_t id, uint8_t image_value,
                             const char *caption) {
    uint8_t *rgb = record + C2EV_RECORD_PREFIX_BYTES;
    uint8_t *refs = rgb + C2EV_PIXEL_BYTES;
    size_t caption_bytes = strlen(caption);
    memset(record, 0, C2EV_RECORD_SIZE(ref_count));
    store_u64_le(record, id);
    store_u32_le(record + 8u, ref_count);
    memset(rgb, image_value, C2EV_PIXEL_BYTES);
    for (size_t i = 0; i < ref_count; ++i)
        memcpy(refs + i * C2EV_REF_BYTES, caption, caption_bytes);
}

static int write_synthetic_pack(const char *path, uint8_t **out_body,
                                c2ev_layout_t *expected) {
    uint8_t header[C2EV_HEADER_BYTES];
    uint8_t *body = NULL;
    uint8_t overall[32], dev[32], final[32], question[32];
    char overall_hex[65], dev_hex[65], final_hex[65], question_hex[65];
    char footer[2048];
    const uint32_t dev_count = 2, final_count = 1;
    const uint32_t dev_ref0 = 5u, dev_ref1 = 6u, final_ref = 6u;
    const size_t dev_record0_bytes = C2EV_RECORD_SIZE(dev_ref0);
    const size_t dev_record1_bytes = C2EV_RECORD_SIZE(dev_ref1);
    const size_t final_record_bytes = C2EV_RECORD_SIZE(final_ref);
    const size_t dev_bytes = dev_record0_bytes + dev_record1_bytes;
    const size_t body_bytes = dev_bytes + final_record_bytes;
    int footer_len, rc = -1;
    int created = 0;
    FILE *fp = NULL;
    body = (uint8_t *)malloc(body_bytes);
    if (!body) return -1;
    fill_test_record(body, dev_ref0, 11u, 0x11u, "synthetic dev reference");
    fill_test_record(body + dev_record0_bytes, dev_ref1, 22u, 0x22u,
                     "second dev reference");
    fill_test_record(body + dev_bytes, final_ref, 99u, 0x99u,
                     "sealed reference");
    ama10_sha256_bytes(body, body_bytes, overall);
    ama10_sha256_bytes(body, dev_bytes, dev);
    ama10_sha256_bytes(body + dev_bytes, final_record_bytes, final);
    ama10_sha256_bytes(C2EV_TEST_PROMPT, sizeof(C2EV_TEST_PROMPT) - 1u, question);
    digest_to_hex(overall, overall_hex);
    digest_to_hex(dev, dev_hex);
    digest_to_hex(final, final_hex);
    digest_to_hex(question, question_hex);
    footer_len = snprintf(footer, sizeof(footer),
        "{\"format\":\"C2EV\",\"schema_version\":3,"
        "\"dataset_id\":\"lmms-lab-encoder/COCO-Caption\","
        "\"source_revision\":\"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\","
        "\"source_split\":\"val\",\"dev_count\":2,\"final_test_count\":1,"
        "\"max_reference_count\":64,\"selected_reference_count_min\":5,"
        "\"selected_reference_count_max\":6,\"dev_records_bytes\":%llu,"
        "\"final_test_records_bytes\":%llu,"
        "\"record_payload_sha256\":\"%s\",\"dev_payload_sha256\":\"%s\","
        "\"final_test_payload_sha256\":\"%s\","
        "\"source_question_sha256\":\"%s\","
        "\"final_test_role\":\"sealed_final_test\","
        "\"flickr8k_400_role\":\"historical_diagnostic_only\"}",
        (unsigned long long)dev_bytes, (unsigned long long)final_record_bytes,
        overall_hex, dev_hex, final_hex, question_hex);
    if (footer_len < 0 || (size_t)footer_len >= sizeof(footer) ||
        (size_t)footer_len > C2EV_FOOTER_MAX_BYTES) goto cleanup;
    memset(header, 0, sizeof(header));
    memcpy(header, C2EV_MAGIC, 4);
    store_u32_le(header + 4, C2EV_VERSION);
    store_u32_le(header + 8, C2EV_WIDTH);
    store_u32_le(header + 12, C2EV_HEIGHT);
    store_u32_le(header + 16, dev_count);
    store_u32_le(header + 20, final_count);
    store_u32_le(header + 24, C2EV_MAX_REF_COUNT);
    store_u32_le(header + 28, C2EV_REF_BYTES);
    store_u32_le(header + 32, 0u);
    store_u32_le(header + 36, (uint32_t)footer_len);
    fp = create_exclusive_file(path);
    if (!fp) goto cleanup;
    created = 1;
    if (fwrite(header, 1, sizeof(header), fp) != sizeof(header) ||
        fwrite(body, 1, body_bytes, fp) != body_bytes ||
        fwrite(footer, 1, (size_t)footer_len, fp) != (size_t)footer_len ||
        fflush(fp) != 0) goto cleanup;
#if defined(_WIN32)
    if (_commit(_fileno(fp)) != 0) goto cleanup;
#else
    if (fsync(fileno(fp)) != 0) goto cleanup;
#endif
    if (fclose(fp) != 0) { fp = NULL; goto cleanup; }
    fp = NULL;
    if (out_body) { *out_body = body; body = NULL; }
    if (expected) {
        expected->dev_count = dev_count;
        expected->final_count = final_count;
        expected->min_ref_count = 5u;
        expected->max_ref_count = 6u;
        expected->dev_bytes = dev_bytes;
        expected->final_bytes = final_record_bytes;
        expected->dev_offset = C2EV_HEADER_BYTES;
        expected->final_offset = C2EV_HEADER_BYTES + dev_bytes;
        expected->footer_offset = C2EV_HEADER_BYTES + body_bytes;
        expected->file_bytes = expected->footer_offset + (uint64_t)footer_len;
        memcpy(expected->source_revision, "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa", 41);
        memcpy(expected->overall_sha256, overall_hex, sizeof(overall_hex));
        memcpy(expected->dev_sha256, dev_hex, sizeof(dev_hex));
        memcpy(expected->final_sha256, final_hex, sizeof(final_hex));
        memcpy(expected->source_question_sha256, question_hex, sizeof(question_hex));
    }
    rc = 0;
cleanup:
    if (fp) fclose(fp);
    if (body) free(body);
    if (rc != 0 && created) remove(path);
    return rc;
}

typedef struct {
    uint32_t records;
    uint32_t refs5;
    uint32_t refs6;
} c2ev_selftest_reference_trace_t;

static int selftest_reference_callback(uint64_t record_id, const uint8_t *rgb,
                                       const uint8_t *reference_slots,
                                       uint32_t reference_count, void *context) {
    c2ev_selftest_reference_trace_t *trace =
        (c2ev_selftest_reference_trace_t *)context;
    if (!record_id || !rgb || !trace ||
        validate_reference_slots(reference_slots, reference_count) != 0) return -1;
    if (reference_count == 5u) ++trace->refs5;
    else if (reference_count == 6u) ++trace->refs6;
    else return -1;
    ++trace->records;
    return 0;
}

typedef struct {
    uint32_t records;
    uint64_t ids[2];
    uint8_t first_pixel[2];
} c2ev_selftest_rgb_trace_t;

static int selftest_rgb_callback(uint64_t record_id, const uint8_t *rgb,
                                 size_t rgb_bytes, void *context) {
    c2ev_selftest_rgb_trace_t *trace = (c2ev_selftest_rgb_trace_t *)context;
    if (!trace || !rgb || rgb_bytes != C2EV_PIXEL_BYTES ||
        trace->records >= 2u || (record_id != 11u && record_id != 22u)) return -1;
    trace->ids[trace->records] = record_id;
    trace->first_pixel[trace->records] = rgb[0];
    ++trace->records;
    return 0;
}

int ama10_jepa_v224_eval_self_test(void) {
    char pack_path[C2EV_PATH_CAP], marker_path[C2EV_PATH_CAP];
    char marker[512], expected_marker_field[96], question_hex[65];
    uint8_t *body = NULL;
    c2ev_layout_t layout, expected;
    c2ev_read_trace_t trace;
    c2ev_selftest_reference_trace_t references;
    c2ev_selftest_rgb_trace_t rgb_trace;
    FILE *fp = NULL, *marker_fp = NULL;
    uint8_t original, bad_count[4];
    int marker_created = 0, pack_created = 0, rc = -1;
    ama10_jepa_v224_eval_options_t options;
    static const uint8_t mismatched_prompt[] =
        "Please carefully observe this image and describe it.";
    if (ama10_sha256_self_test() != 0 || retrieval_metrics_self_test() != 0 ||
        make_selftest_path(pack_path, sizeof(pack_path), "pack") != 0 ||
        make_selftest_path(marker_path, sizeof(marker_path), "marker") != 0) return -1;
    if (write_synthetic_pack(pack_path, &body, &expected) != 0) goto cleanup;
    pack_created = 1;
    fp = fopen(pack_path, "rb");
    if (!fp || read_layout(fp, &layout, 0) != 0) goto cleanup;
    memset(&references, 0, sizeof(references));
    memset(&rgb_trace, 0, sizeof(rgb_trace));
    if (layout.dev_offset != expected.dev_offset ||
        layout.final_offset != expected.final_offset ||
        layout.footer_offset != expected.footer_offset ||
        layout.file_bytes != expected.file_bytes ||
        layout.dev_bytes != expected.dev_bytes ||
        layout.final_bytes != expected.final_bytes ||
        layout.min_ref_count != 5u || layout.max_ref_count != 6u ||
        strcmp(layout.source_question_sha256, expected.source_question_sha256) != 0 ||
        scan_split(fp, &layout, AMA10_JEPA_V224_EVAL_DEV,
                   selftest_reference_callback, &references, &trace) != 0 ||
        trace.first_offset != layout.dev_offset ||
        trace.end_offset != layout.final_offset ||
        trace.bytes_read != layout.dev_bytes || references.records != 2u ||
        references.refs5 != 1u || references.refs6 != 1u) goto cleanup;
    {
        c2ev_dev_rgb_visitor_t visitor;
        memset(&visitor, 0, sizeof(visitor));
        visitor.callback = selftest_rgb_callback;
        visitor.context = &rgb_trace;
        if (scan_split(fp, &layout, AMA10_JEPA_V224_EVAL_DEV,
                c2ev_dev_rgb_bridge, &visitor, &trace) != 0 ||
            trace.end_offset != expected.final_offset ||
            trace.bytes_read != expected.dev_bytes || rgb_trace.records != 2u ||
        rgb_trace.ids[0] != 11u || rgb_trace.ids[1] != 22u ||
            rgb_trace.first_pixel[0] != 0x11u ||
            rgb_trace.first_pixel[1] != 0x22u) goto cleanup;
    }
    memset(&references, 0, sizeof(references));
    if (scan_split(fp, &layout, AMA10_JEPA_V224_EVAL_SEALED_FINAL,
                   selftest_reference_callback, &references, &trace) != 0 ||
        trace.first_offset != layout.final_offset ||
        trace.end_offset != layout.footer_offset ||
        trace.bytes_read != layout.final_bytes || references.records != 1u ||
        references.refs5 != 0u || references.refs6 != 1u) goto cleanup;
    memset(&options, 0, sizeof(options));
    options.prompt_bytes = C2EV_TEST_PROMPT;
    options.prompt_bytes_len = sizeof(C2EV_TEST_PROMPT) - 1u;
    options.seed = UINT64_C(0x123456789abcdef0);
    if (prompt_matches_source_question(&layout, options.prompt_bytes,
                                       options.prompt_bytes_len) != 0 ||
        prompt_matches_source_question(&layout, mismatched_prompt,
                                       sizeof(mismatched_prompt) - 1u) == 0 ||
        path_exists(marker_path)) goto cleanup;
    {
        uint8_t question_digest[32];
        ama10_sha256_bytes(options.prompt_bytes, options.prompt_bytes_len, question_digest);
        digest_to_hex(question_digest, question_hex);
    }
    if (claim_one_shot_marker(marker_path, &layout, &options) != 0) goto cleanup;
    marker_created = 1;
    marker_fp = fopen(marker_path, "rb");
    if (!marker_fp) goto cleanup;
    if (!fgets(marker, sizeof(marker), marker_fp)) goto cleanup;
    if (fclose(marker_fp) != 0) { marker_fp = NULL; goto cleanup; }
    marker_fp = NULL;
    if (snprintf(expected_marker_field, sizeof(expected_marker_field),
                 "prompt_sha256=%s", question_hex) < 0 ||
        strstr(marker, expected_marker_field) == NULL) goto cleanup;
    if (claim_one_shot_marker(marker_path, &layout, &options) == 0) goto cleanup;
    fclose(fp); fp = NULL;

    /* A v2 pack must fail with the dedicated unsupported-version result. */
    fp = fopen(pack_path, "r+b");
    if (!fp || seek_u64(fp, 4u) != 0 || fputc(2, fp) == EOF || fflush(fp) != 0) goto cleanup;
    fclose(fp); fp = NULL;
    fp = fopen(pack_path, "rb");
    if (!fp || read_layout(fp, &layout, 0) != -9) goto cleanup;
    fclose(fp); fp = NULL;
    fp = fopen(pack_path, "r+b");
    if (!fp || seek_u64(fp, 4u) != 0 || fputc((int)C2EV_VERSION, fp) == EOF ||
        fflush(fp) != 0) goto cleanup;
    fclose(fp); fp = NULL;

    /* An out-of-bound record count is rejected before any reference read. */
    fp = fopen(pack_path, "r+b");
    if (!fp || seek_u64(fp, expected.dev_offset + 8u) != 0) goto cleanup;
    store_u32_le(bad_count, C2EV_MAX_REF_COUNT + 1u);
    if (fwrite(bad_count, 1, sizeof(bad_count), fp) != sizeof(bad_count) ||
        fflush(fp) != 0) goto cleanup;
    fclose(fp); fp = NULL;
    fp = fopen(pack_path, "rb");
    if (!fp || read_layout(fp, &layout, 0) != 0 ||
        scan_split(fp, &layout, AMA10_JEPA_V224_EVAL_DEV,
                   NULL, NULL, &trace) == 0) goto cleanup;
    fclose(fp); fp = NULL;
    fp = fopen(pack_path, "r+b");
    if (!fp || seek_u64(fp, expected.dev_offset + 8u) != 0 ||
        fwrite(body + 8u, 1, sizeof(bad_count), fp) != sizeof(bad_count) ||
        fflush(fp) != 0) goto cleanup;
    fclose(fp); fp = NULL;

    /* Corrupting the final block leaves dev readable and breaks final SHA. */
    fp = fopen(pack_path, "r+b");
    if (!fp || seek_u64(fp, layout.final_offset + C2EV_RECORD_PREFIX_BYTES + 17u) != 0)
        goto cleanup;
    original = body[(size_t)(layout.final_offset - C2EV_HEADER_BYTES) +
                    C2EV_RECORD_PREFIX_BYTES + 17u];
    if (fputc((int)(original ^ 0x01u), fp) == EOF || fflush(fp) != 0) goto cleanup;
    fclose(fp); fp = NULL;
    fp = fopen(pack_path, "rb");
    if (!fp || read_layout(fp, &layout, 0) != 0) goto cleanup;
    if (scan_split(fp, &layout, AMA10_JEPA_V224_EVAL_DEV, NULL, NULL, &trace) != 0 ||
        trace.end_offset != layout.final_offset) goto cleanup;
    if (scan_split(fp, &layout, AMA10_JEPA_V224_EVAL_SEALED_FINAL,
                   NULL, NULL, &trace) == 0) goto cleanup;
    puts("[C2EV-EVAL-SELF-TEST] PASS v3 variable refs, paired retrieval math, prompt binding, DEV-only reads, split SHA, v2 rejection, and one-shot marker");
    rc = 0;
cleanup:
    if (marker_fp) fclose(marker_fp);
    if (fp) fclose(fp);
    if (body) free(body);
    if (marker_created) remove(marker_path);
    if (pack_created) remove(pack_path);
    return rc;
}
