#ifndef AMA10_CORE_TRAIN_STREAM_DATA_H
#define AMA10_CORE_TRAIN_STREAM_DATA_H

#include "ama10_typed_sft.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define AMA10_CORE_TRAIN_STREAM_CURSOR_SCHEMA 1u
#define AMA10_CORE_TRAIN_STREAM_MAX_PATH 512u

typedef enum {
    AMA10_CORE_TRAIN_STREAM_OK = 0,
    AMA10_CORE_TRAIN_STREAM_END = 1,
    AMA10_CORE_TRAIN_STREAM_ERR_ARGUMENT = -1,
    AMA10_CORE_TRAIN_STREAM_ERR_PATH = -2,
    AMA10_CORE_TRAIN_STREAM_ERR_OPEN = -3,
    AMA10_CORE_TRAIN_STREAM_ERR_IO = -4,
    AMA10_CORE_TRAIN_STREAM_ERR_MEMORY = -5,
    AMA10_CORE_TRAIN_STREAM_ERR_FORMAT = -6,
    AMA10_CORE_TRAIN_STREAM_ERR_CURSOR = -7,
    AMA10_CORE_TRAIN_STREAM_ERR_OVERFLOW = -8
} ama10_core_train_stream_status_t;

typedef struct {
    const char *path;       /* One explicit NUL-delimited train source. */
    uint64_t seed;
    uint64_t epoch;
} ama10_core_train_stream_config_t;

typedef struct {
    uint64_t file_bytes;
    uint64_t record_count;
    uint64_t seed;
    uint64_t epoch;
    uint8_t source_sha256[32];
    uint8_t permutation_sha256[32];
    char path[AMA10_CORE_TRAIN_STREAM_MAX_PATH];
} ama10_core_train_stream_info_t;

/* Cursor states can be serialized verbatim by the enclosing training-state
 * writer. The permutation is regenerated from seed+epoch and checked against
 * permutation_sha256 on restore. Positions identify the current record and
 * token, so a checkpoint may fall in the middle of a record or at its EOS. */
typedef struct {
    uint32_t schema_version;
    uint32_t has_current_record;
    uint32_t record_boundary_pending;
    uint32_t reserved;
    uint64_t seed;
    uint64_t epoch;
    uint64_t permutation_cursor;
    uint64_t token_cursor;
    uint64_t rng_state;
    uint64_t record_count;
    uint64_t file_bytes;
    uint8_t source_sha256[32];
    uint8_t permutation_sha256[32];
} ama10_core_train_stream_cursor_t;

/* All output pointers are borrowed until the next call. Records remain
 * NUL-delimited and are parsed through the same grammar as the AM11M packer.
 * A masked TOK_EOS is appended after every source record and flagged in
 * record_boundary; token and assistant-target-mask arrays otherwise match the
 * canonical typed parser exactly. Per-token offsets name the original record,
 * its uint64 file offset, and the parsed-token offset within that record. */
typedef struct {
    const uint16_t *ids;
    const uint8_t *assistant_target;
    const uint8_t *record_boundary;
    const uint64_t *record_ids;
    const uint64_t *record_file_offsets;
    const uint64_t *record_token_offsets;
    size_t count;
} ama10_core_train_stream_segment_t;

typedef struct ama10_core_train_stream ama10_core_train_stream_t;

/* Opens one explicitly named train file. Basenames containing `_val`,
 * `_test`, or `sealed` are rejected; the basename must contain `train`. */
int ama10_core_train_stream_open(
    ama10_core_train_stream_t **out_stream,
    const ama10_core_train_stream_config_t *config);
void ama10_core_train_stream_close(ama10_core_train_stream_t **stream);
int ama10_core_train_stream_get_info(
    const ama10_core_train_stream_t *stream,
    ama10_core_train_stream_info_t *out_info);
int ama10_core_train_stream_get_cursor(
    const ama10_core_train_stream_t *stream,
    ama10_core_train_stream_cursor_t *out_cursor);
int ama10_core_train_stream_set_cursor(
    ama10_core_train_stream_t *stream,
    const ama10_core_train_stream_cursor_t *cursor);
int ama10_core_train_stream_reset_epoch(
    ama10_core_train_stream_t *stream, uint64_t epoch);

/* Fills at most capacity IDs from the deterministic shuffled train
 * permutation. A final partial segment is returned with OK; the next call
 * returns END. No validation/test rows are present in the index. */
int ama10_core_train_stream_next_segment(
    ama10_core_train_stream_t *stream, size_t capacity,
    ama10_core_train_stream_segment_t *out_segment);

/* CPU-only check against a real train-only source. `records_to_check==0`
 * checks the whole source; otherwise it checks that many shuffled records.
 * Verifies segmented reconstruction, metadata/mask alignment, cursor replay,
 * and rejection of a cursor bound to another source hash. */
int ama10_core_train_stream_self_test(const char *train_path,
                                     uint64_t seed,
                                     uint64_t records_to_check);

#ifdef __cplusplus
}
#endif

#endif /* AMA10_CORE_TRAIN_STREAM_DATA_H */
