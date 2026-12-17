/* V224 split-bound text-to-image JEPA pairs (metadata + borrowed payload views). */
#ifndef AMA10_JEPA_V224_PAIRS_H
#define AMA10_JEPA_V224_PAIRS_H

#include "ama10_jepa_query.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define AMA10_JEPA_V224_SCHEMA_VERSION 1u
#define AMA10_JEPA_V224_HEIGHT 224u
#define AMA10_JEPA_V224_WIDTH 224u
#define AMA10_JEPA_V224_CAPTION_BYTES 128u
#define AMA10_JEPA_V224_TARGET_GRID 7u
#define AMA10_JEPA_V224_TARGET_REFS 49u
#define AMA10_JEPA_V224_CAPTION_FILTER_VERSION 1u
#define AMA10_JEPA_V224_EXPECTED_HELDOUT_COUNT 400u

typedef enum {
    AMA10_JEPA_V224_SPLIT_TRAIN = 1,
    AMA10_JEPA_V224_SPLIT_HELDOUT = 2
} ama10_jepa_v224_split_t;

typedef struct ama10_jepa_v224_sampler ama10_jepa_v224_sampler_t;
typedef struct ama10_jepa_v224_heldout_reader ama10_jepa_v224_heldout_reader_t;

/*
 * Read-only HELDOUT image view. This type deliberately has no caption, token
 * refs, or query fields and is not interchangeable with a training pair.
 * rgb is borrowed from the reader and remains valid only until its next read,
 * next(), or close().
 */
typedef struct {
    ama10_jepa_v224_split_t split;
    uint64_t record_id;
    const uint8_t *rgb;
    size_t rgb_bytes;
    uint8_t rgb_sha256[32];
} ama10_jepa_v224_heldout_rgb_t;

/*
 * One pair binds a training record ID, split, payload, typed query, and refs.
 * Payload and ref pointers are borrowed from the sampler and remain valid only
 * until its next() call or destroy(). The public training API never yields
 * HELDOUT records. Held-out RGB access uses the separate reader and view type
 * below, which has no caption, refs, or query fields.
 */
typedef struct {
    uint32_t schema_version;
    ama10_jepa_v224_split_t split;
    uint64_t record_id;
    const uint8_t *rgb;
    size_t rgb_bytes;
    const uint8_t *caption_utf8;
    size_t caption_bytes;
    const ama10_jepa_token_ref_t *context_refs;
    size_t context_ref_count;
    const ama10_jepa_token_ref_t *target_refs;
    size_t target_ref_count;
    ama10_jepa_target_query_t query;
    float query_features[AMA10_JEPA_QUERY_FEATURES];
    uint8_t record_sha256[32];
} ama10_jepa_v224_pair_t;

/* Cursor is bound to exact pack bytes, sampler seed, and caption-filter result. */
typedef struct {
    uint32_t schema_version;
    uint64_t seed;
    uint64_t epoch;
    uint64_t position;
    uint8_t pack_sha256[32];
    uint32_t caption_filter_version;
    uint32_t excluded_train_count;
    uint32_t eligible_train_count;
    uint8_t excluded_train_ids_sha256[32];
} ama10_jepa_v224_cursor_t;

typedef struct {
    uint32_t train_count;
    uint32_t heldout_count;
    uint32_t height;
    uint32_t width;
    uint32_t caption_capacity;
    uint64_t record_bytes;
    uint64_t file_bytes;
    uint8_t pack_sha256[32];
    uint32_t caption_filter_version;
    uint32_t excluded_train_count;
    uint32_t eligible_train_count;
    uint8_t excluded_train_ids_sha256[32];
} ama10_jepa_v224_info_t;

typedef struct {
    uint64_t training_records_scanned;
    uint64_t pairs_validated;
    uint64_t eligible_train_records;
    uint64_t excluded_train_records;
    uint64_t heldout_records_hashed;
    uint64_t exact_rgb_matches;
    uint64_t exact_caption_matches;
    uint64_t phash_near_matches;
    uint64_t heldout_hash_matches_manifest;
    uint64_t elapsed_clock_ticks;
    uint64_t elapsed_nanoseconds;
    uint64_t estimated_peak_bytes;
    uint8_t pack_sha256[32];
    uint8_t heldout_sha256[32];
    uint8_t expected_heldout_sha256[32];
    uint8_t excluded_train_ids_sha256[32];
} ama10_jepa_v224_selftest_report_t;

/*
 * Open validates V224 magic, dimensions, checked size arithmetic, exact file
 * length, and computes a streaming SHA-256 over the complete pack. It reads
 * held-out captions as metadata to build the exact-caption filter, but never
 * produces held-out pairs. Filter version/count/hash are returned in out_info.
 * It allocates the train index permutation and one record's payload/ref buffers.
 */
int ama10_jepa_v224_open(ama10_jepa_v224_sampler_t **out,
                         const char *pack_path, uint64_t sampler_seed,
                         ama10_jepa_v224_info_t *out_info);
void ama10_jepa_v224_close(ama10_jepa_v224_sampler_t **sampler);

/* Deterministic Fisher-Yates permutation over eligible train IDs only. */
int ama10_jepa_v224_reset_epoch(ama10_jepa_v224_sampler_t *sampler,
                                uint64_t epoch);
int ama10_jepa_v224_next(ama10_jepa_v224_sampler_t *sampler,
                         ama10_jepa_v224_pair_t *out_pair);
int ama10_jepa_v224_get_cursor(const ama10_jepa_v224_sampler_t *sampler,
                               ama10_jepa_v224_cursor_t *out_cursor);
int ama10_jepa_v224_set_cursor(ama10_jepa_v224_sampler_t *sampler,
                               const ama10_jepa_v224_cursor_t *cursor);

/*
 * Open a separate, read-only view of the fixed 400-record HELDOUT split.
 * Open verifies the complete pack SHA, exact heldout count, and the manifest's
 * heldout_records_sha256 (ordered RGB bytes followed by the full fixed-width
 * caption field for each record). Captions are validated and hashed internally
 * but never returned. Expected digests must be 32-byte SHA-256 values.
 */
int ama10_jepa_v224_heldout_open(
    ama10_jepa_v224_heldout_reader_t **out, const char *pack_path,
    uint32_t expected_heldout_count,
    const uint8_t expected_pack_sha256[32],
    const uint8_t expected_heldout_records_sha256[32]);
void ama10_jepa_v224_heldout_close(
    ama10_jepa_v224_heldout_reader_t **reader);

/* Number of records, fixed at AMA10_JEPA_V224_EXPECTED_HELDOUT_COUNT. */
uint32_t ama10_jepa_v224_heldout_count(
    const ama10_jepa_v224_heldout_reader_t *reader);

/*
 * Read by raw pack record ID; training IDs and out-of-range IDs are rejected.
 * The sequential reader traverses the HELDOUT records in ascending record ID
 * and returns 1 after the final record. Errors leave out_rgb unchanged.
 */
int ama10_jepa_v224_heldout_read_record(
    ama10_jepa_v224_heldout_reader_t *reader, uint64_t record_id,
    ama10_jepa_v224_heldout_rgb_t *out_rgb);
int ama10_jepa_v224_heldout_next(
    ama10_jepa_v224_heldout_reader_t *reader,
    ama10_jepa_v224_heldout_rgb_t *out_rgb);

/* Lightweight boundary/isolation check; does not expose caption bytes. */
int ama10_jepa_v224_heldout_reader_self_test(
    ama10_jepa_v224_heldout_reader_t *reader);

/*
 * Full local-pack acceptance. Scans every train record and validates its pair;
 * reads held-out records only for SHA and cross-split duplicate diagnostics,
 * never constructs a held-out pair. The manifest supplies expected counts and
 * heldout_records_sha256. Exact caption matches against held-out captions are
 * excluded with generic byte equality (filter v1); the source pack is unchanged.
 * The audit still reports exact RGB SHA, exact captions, and 64-bit DCT pHash
 * Hamming distance <= 4 for every raw training row, including exclusions.
 */
int ama10_jepa_v224_self_test(const char *pack_path, const char *manifest_path,
                              ama10_jepa_v224_selftest_report_t *out_report);

#ifdef __cplusplus
}
#endif

#endif /* AMA10_JEPA_V224_PAIRS_H */
