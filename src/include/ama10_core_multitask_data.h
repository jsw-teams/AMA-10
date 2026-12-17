#ifndef AMA10_CORE_MULTITASK_DATA_H
#define AMA10_CORE_MULTITASK_DATA_H

#include "ama10_jepa_v224_pairs.h"
#include "ama10_typed_sft.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    AMA10_CORE_DATA_TEXT = 1,
    AMA10_CORE_DATA_IMAGE = 2,
    AMA10_CORE_DATA_AUDIO = 3,
    AMA10_CORE_DATA_TTS = 4,
    AMA10_CORE_DATA_VIDEO_PHYSICS = 5,
    AMA10_CORE_DATA_RAW_TEXT = 6
} ama10_core_data_kind_t;

#define AMA10_CORE_DATA_MAX_SOURCES 2u
#define AMA10_CORE_RAW_TEXT_WINDOW_BYTES 4097u
#define AMA10_CORE_RAW_TEXT_SEQUENCE_BYTES 4096u
#define AMA10_CORE_DATA_CURSOR_SCHEMA_VERSION 1u

typedef enum {
    AMA10_CORE_DATA_OK = 0,
    AMA10_CORE_DATA_END = 1,
    AMA10_CORE_DATA_ERR_ARGUMENT = -1,
    AMA10_CORE_DATA_ERR_OPEN = -2,
    AMA10_CORE_DATA_ERR_FORMAT = -3,
    AMA10_CORE_DATA_ERR_IO = -4,
    AMA10_CORE_DATA_ERR_MEMORY = -5,
    AMA10_CORE_DATA_ERR_VALUE = -6
} ama10_core_data_status_t;

typedef struct {
    const char *typed_text_path; /* AM11M IDs+assistant mask, training rows only */
    const char *typed_text_aux_path; /* optional second AM11M train-only source */
    const char *v224_path;       /* V224; uses its split-bound train sampler */
    const char *a80s_path;       /* A80S; next() indexes records [0,n_train) */
    const char *voco_path;       /* VOCO; next() indexes records [0,n_train) */
    const char *p64r_path;       /* P64R; next() indexes records [0,n_train) */
    const char *raw_text_c007_path; /* continuous train bytes; no header */
    const char *raw_text_c008_path; /* continuous train bytes; no header */
    uint64_t sampler_seed;
} ama10_core_multitask_data_config_t;

typedef struct {
    ama10_core_data_kind_t kind;
    uint32_t schema_version;
    uint64_t train_count;
    uint64_t heldout_count;
    uint64_t eligible_train_count;
    uint64_t file_bytes;
    uint32_t sequence_or_frame_capacity;
    uint32_t feature_width;
    uint32_t height;
    uint32_t width;
    uint32_t channels;
    uint32_t source_count;
    uint64_t source_file_bytes[AMA10_CORE_DATA_MAX_SOURCES];
    uint8_t source_sha256[32];
    uint8_t source_sha256_parts[AMA10_CORE_DATA_MAX_SOURCES][32];
    char source_path[512];
    char source_paths[AMA10_CORE_DATA_MAX_SOURCES][512];
    /* Upstream revisions are only populated when the source format binds one;
       local fixed-layout packs use "local-file-sha256". */
    char source_revision[96];
} ama10_core_data_info_t;

/* Reconstructs a train-only sampler position against the same source bytes.
 * image_cursor carries the V224 pack/filter binding for image data; it is zero
 * for the other data kinds. sampler_seed is the effective per-kind seed. */
typedef struct {
    uint32_t cursor_schema_version;
    ama10_core_data_kind_t kind;
    uint32_t source_schema_version;
    uint64_t epoch;
    uint64_t position;
    uint64_t train_count;
    uint64_t sampler_seed;
    ama10_jepa_v224_cursor_t image_cursor;
} ama10_core_data_cursor_t;

typedef struct {
    ama10_core_data_kind_t kind;
    uint64_t record_id;
    ama10_jepa_v224_split_t split; /* IMAGE always returns TRAIN */
    union {
        struct {
            const uint16_t *ids; /* row-major [input_width] */
            const uint8_t *assistant_mask; /* [input_width], from AM11M */
            uint32_t input_width; /* model input length is input_width-1 */
            uint32_t source_id;
            uint32_t source_row_id;
        } text;
        struct {
            const uint16_t *ids; /* bytes 1..255, NUL -> MSG_END, row-major [4097] */
            const uint8_t *assistant_mask; /* 1 for bytes; 0 at NUL separators */
            uint32_t input_width;
            uint32_t shard_id; /* 7 or 8 for the configured production shards */
            uint64_t byte_offset; /* offset within the source shard */
            uint64_t window_index; /* shuffled global train-window index */
        } raw_text;
        struct {
            const uint8_t *rgb; /* RGB [height,width,3] */
            size_t rgb_bytes;
            const uint8_t *caption_utf8;
            size_t caption_bytes;
            uint32_t height;
            uint32_t width;
        } image;
        struct {
            const float *mel; /* valid_frames rows, 80 columns */
            const uint8_t *transcript_utf8;
            size_t transcript_bytes;
            uint32_t valid_frames;
            uint32_t speaker_id;
            uint32_t max_frames;
            uint32_t mel_width;
        } audio;
        struct {
            const float *mel; /* fixed_frames x mel_width */
            const float *log_magnitude; /* fixed_frames x fft_bins */
            const float *phase_cos; /* same shape as log_magnitude */
            const float *phase_sin; /* same shape as log_magnitude */
            const uint8_t *transcript_utf8; /* VOCO has no transcript; NULL */
            size_t transcript_bytes;
            uint32_t valid_frames;
            uint32_t fixed_frames;
            uint32_t mel_width;
            uint32_t fft_bins;
        } tts;
        struct {
            const float *parameters; /* four source parameters */
            const float *states; /* [frames,4] */
            const uint8_t *rgb_frames; /* [frames,height,width,3] */
            uint32_t frames;
            uint32_t height;
            uint32_t width;
            uint32_t channels;
        } video_physics;
    } data;
} ama10_core_data_sample_t;

typedef struct ama10_core_multitask_data ama10_core_multitask_data_t;

void ama10_core_multitask_data_default_config(
    ama10_core_multitask_data_config_t *config);
int ama10_core_multitask_data_open(
    ama10_core_multitask_data_t **out_data,
    const ama10_core_multitask_data_config_t *config);
void ama10_core_multitask_data_close(
    ama10_core_multitask_data_t **data);
int ama10_core_multitask_data_get_info(
    const ama10_core_multitask_data_t *data,
    ama10_core_data_kind_t kind,
    ama10_core_data_info_t *out_info);
int ama10_core_multitask_data_get_cursor(
    const ama10_core_multitask_data_t *data,
    ama10_core_data_kind_t kind,
    ama10_core_data_cursor_t *out_cursor);
int ama10_core_multitask_data_set_cursor(
    ama10_core_multitask_data_t *data,
    const ama10_core_data_cursor_t *cursor);
int ama10_core_multitask_data_reset_epoch(
    ama10_core_multitask_data_t *data,
    ama10_core_data_kind_t kind,
    uint64_t epoch);
/* Returns DATA_OK with a borrowed sample, DATA_END at the end of the current
 * training epoch, or a negative status. No function yields held-out records. */
int ama10_core_multitask_data_next(
    ama10_core_multitask_data_t *data,
    ama10_core_data_kind_t kind,
    ama10_core_data_sample_t *out_sample);

/* CPU parser qualification against the local production packs. It reads the
 * first train record of every opened source, verifies split/count/finite
 * invariants, checks raw-text shuffle coverage/replay, and confirms NUL to
 * MSG_END mask-zero encoding without entering any model training path. */
int ama10_core_multitask_data_self_test(
    const ama10_core_multitask_data_config_t *config,
    uint32_t *out_sources_checked);

#ifdef __cplusplus
}
#endif

#endif /* AMA10_CORE_MULTITASK_DATA_H */
