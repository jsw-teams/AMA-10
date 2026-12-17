#ifndef AMA10_CORE_SAMPLE_ENCODER_H
#define AMA10_CORE_SAMPLE_ENCODER_H

#include "ama10_core.h"
#include "ama10_core_event_adapter.h"
#include "ama10_core_multitask_data.h"

#ifdef __cplusplus
extern "C" {
#endif

#define AMA10_CORE_SAMPLE_MAX_SEGMENTS 32u
#define AMA10_CORE_SAMPLE_INPUT_WIDTH 192u
#define AMA10_CORE_SAMPLE_TARGET_WIDTH AMA10_CORE_AUDIO_SPECTRUM_WIDTH
#define AMA10_CORE_SAMPLE_PHYSICAL_INPUT_WIDTH AMA10_CORE_PHYSICAL_INPUTS
#define AMA10_CORE_SAMPLE_CTC_MAX_LABELS 160u

typedef enum {
    AMA10_CORE_SAMPLE_TEXT_CAUSAL = 1,
    AMA10_CORE_SAMPLE_IMAGE_CAPTION = 2,
    AMA10_CORE_SAMPLE_IMAGE_FLOW = 3,
    AMA10_CORE_SAMPLE_AUDIO_ASR = 4,
    AMA10_CORE_SAMPLE_AUDIO_MEL_FLOW = 5,
    AMA10_CORE_SAMPLE_VOCO_SPECTROGRAM = 6,
    AMA10_CORE_SAMPLE_VIDEO_PHYSICS = 7
} ama10_core_sample_task_t;

enum {
    AMA10_CORE_SAMPLE_LOSS_TOKEN_CE = 1u << 0,
    AMA10_CORE_SAMPLE_LOSS_CTC = 1u << 1,
    AMA10_CORE_SAMPLE_LOSS_CONTINUOUS = 1u << 2,
    AMA10_CORE_SAMPLE_LOSS_TARGET_HEAD_MISSING = 1u << 3
};

enum {
    AMA10_CORE_SAMPLE_POST_PHASE_UNIT_NORMALIZE = 1u << 0,
    AMA10_CORE_SAMPLE_POST_COMPLEX_ISTFT = 1u << 1
};

typedef enum {
    AMA10_CORE_SAMPLE_TARGET_NONE = 0,
    AMA10_CORE_SAMPLE_TARGET_IMAGE_VELOCITY = 1,
    AMA10_CORE_SAMPLE_TARGET_MEL_VELOCITY = 2,
    AMA10_CORE_SAMPLE_TARGET_STFT_PHASE = 3,
    AMA10_CORE_SAMPLE_TARGET_PHYSICAL_STATE = 4
} ama10_core_sample_target_kind_t;

typedef enum {
    AMA10_CORE_SAMPLE_OK = 0,
    AMA10_CORE_SAMPLE_ERR_ARGUMENT = -1,
    AMA10_CORE_SAMPLE_ERR_KIND = -2,
    AMA10_CORE_SAMPLE_ERR_FORMAT = -3,
    AMA10_CORE_SAMPLE_ERR_CAPACITY = -4,
    AMA10_CORE_SAMPLE_ERR_MEMORY = -5,
    AMA10_CORE_SAMPLE_ERR_NONFINITE = -6,
    AMA10_CORE_SAMPLE_ERR_LABEL = -7
} ama10_core_sample_status_t;

/* One homogeneous host-staging run. `token_ids` applies to TOKEN runs; other
 * runs expose packed, row-major FP32 features with `feature_width` columns.
 * `features`, `queries` and `position_ids` are host pointers, not OpenCL
 * handles: callers H2D stage features and queries before adapter_forward.
 * Token IDs go through token lookup; positions are monotonically increasing
 * global event offsets passed to adapter_forward. */
typedef struct {
    ama10_core_event_kind_t kind;
    uint32_t event_offset;
    uint32_t event_count;
    uint32_t feature_width;
    size_t feature_value_count;
    const uint32_t *token_ids;
    const float *features;
    const float *queries;
    const uint32_t *position_ids;
} ama10_core_sample_segment_t;

typedef struct {
    ama10_core_sample_task_t task;
    ama10_core_data_kind_t source_kind;
    uint64_t record_id;
    uint32_t event_count;
    uint32_t segment_count;
    uint32_t event_capacity;
    uint32_t required_position_extent;
    uint32_t target_row_stride;
    size_t feature_value_count;
    size_t query_value_count;
    size_t target_value_capacity;
    ama10_core_sample_segment_t segments[AMA10_CORE_SAMPLE_MAX_SEGMENTS];
    const uint32_t *token_targets; /* shifted one position from token inputs */
    const uint8_t *token_target_mask; /* exact target assistant mask */
    const float *continuous_targets; /* [event_count,771], target_width used */
    const uint32_t *continuous_target_mask; /* [event_count] */
    ama10_core_sample_target_kind_t continuous_target_kind;
    uint32_t continuous_target_width;
    uint32_t continuous_tensor_id; /* 0 means no current manifest tensor fits */
    uint32_t manifest_head_compatible;
    uint32_t ctc_event_offset;
    uint32_t ctc_event_count;
    const uint32_t *ctc_target_ids;
    uint32_t ctc_target_length;
    uint32_t loss_flags;
    uint32_t postprocess_flags;
    uint32_t waveform_sample_rate_hz;
    uint32_t spectrum_fft_size;
    uint32_t spectrum_hop;
    float flow_time;
    uint64_t noise_seed;
} ama10_core_prepared_sample_t;

/* Workspace owns all returned host-staging pointers until the next
 * prepare/destroy call. Event capacity is bounded by caller intent (normally
 * 4096 and at most AMA10_CORE_MAX_POSITIONS). Feature rows are compact per
 * segment. Targets use a fixed 771-float
 * row for VOCO's exact [logmag257, phase_cos257, phase_sin257] layout. The
 * source writer derives these from a 512-point complex RFFT with a 200-sample
 * hop; log magnitude is log(max(mag,1e-5)), and phase is real/imag divided by
 * max(mag,1e-6). Near-silent bins can have phase norm below one; normalize the
 * predicted phase vector before complex iSTFT. */
typedef struct {
    uint32_t event_capacity;
    uint64_t noise_seed;
    uint32_t full_event_count;
    uint32_t event_count;
    uint32_t segment_count;
    size_t feature_values_used;
    uint32_t *token_ids;
    uint32_t *token_targets;
    uint8_t *token_target_mask;
    uint8_t *assistant_target_mark;
    float *feature_storage;
    float *queries;
    uint32_t *position_ids;
    float *continuous_targets;
    uint32_t *continuous_target_mask;
    uint32_t ctc_target_ids_storage[AMA10_CORE_SAMPLE_CTC_MAX_LABELS];
    ama10_core_prepared_sample_t prepared;
    int initialized;
} ama10_core_sample_encoder_t;

int ama10_core_sample_encoder_init(ama10_core_sample_encoder_t *encoder,
                                   uint32_t event_capacity,
                                   uint64_t noise_seed);
void ama10_core_sample_encoder_set_noise_seed(
    ama10_core_sample_encoder_t *encoder, uint64_t noise_seed);
void ama10_core_sample_encoder_destroy(ama10_core_sample_encoder_t *encoder);

/* Converts one train-only sample into ordered homogeneous event runs. IMAGE
 * is rejected unless split==TRAIN. Rectified-flow noise is deterministic from
 * (noise_seed,record_id,task); source RGB/mel targets remain the real sample.
 * No data is synthesized or written back. */
int ama10_core_sample_encoder_prepare(
    ama10_core_sample_encoder_t *encoder,
    const ama10_core_data_sample_t *sample,
    ama10_core_sample_task_t task,
    const ama10_core_prepared_sample_t **out_prepared);

/* CPU-only boundary test for sequence shifting, patch ordering, deterministic
 * flow construction, CTC transcript extraction, exact 771/4-wide targets,
 * and task-to-manifest head compatibility. It does not train or access files. */
int ama10_core_sample_encoder_self_test(void);

#ifdef __cplusplus
}
#endif

#endif /* AMA10_CORE_SAMPLE_ENCODER_H */
