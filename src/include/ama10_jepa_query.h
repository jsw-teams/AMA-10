/* Versioned metadata-only JEPA target queries and pair validation. */
#ifndef AMA10_JEPA_QUERY_H
#define AMA10_JEPA_QUERY_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define AMA10_JEPA_QUERY_SCHEMA_VERSION 1u
#define AMA10_JEPA_QUERY_FEATURES 64u
#define AMA10_JEPA_QUERY_AXES 3u
#define AMA10_JEPA_QUERY_MODALITIES 4u
#define AMA10_JEPA_QUERY_ACTION_MAX 4u
#define AMA10_JEPA_QUERY_MAX_PAIR_REFS 32768u /* Combined context + target cap. */

typedef enum {
    AMA10_JEPA_QUERY_TEXT = 0,
    AMA10_JEPA_QUERY_IMAGE = 1,
    AMA10_JEPA_QUERY_AUDIO = 2,
    AMA10_JEPA_QUERY_VIDEO = 3
} ama10_jepa_query_modality_t;

#define AMA10_JEPA_QUERY_MODALITY_BIT(m) ((uint8_t)(1u << (unsigned)(m)))
#define AMA10_JEPA_QUERY_MODALITY_MASK \
    ((uint8_t)((1u << AMA10_JEPA_QUERY_MODALITIES) - 1u))

typedef enum {
    AMA10_JEPA_QUERY_HORIZON_NONE = 0,
    AMA10_JEPA_QUERY_HORIZON_TEXT_BYTE = 1,
    AMA10_JEPA_QUERY_HORIZON_IMAGE_PATCH = 2,
    AMA10_JEPA_QUERY_HORIZON_AUDIO_FRAME = 3,
    AMA10_JEPA_QUERY_HORIZON_VIDEO_FRAME = 4
} ama10_jepa_query_horizon_unit_t;

typedef enum {
    AMA10_JEPA_QUERY_ACTION_NONE = 0,
    AMA10_JEPA_QUERY_ACTION_CONTINUOUS_VECTOR = 1,
    /* Reserved in schema v1. Categorical actions require a later learned ABI. */
    AMA10_JEPA_QUERY_ACTION_DISCRETE_RESERVED = 2
} ama10_jepa_query_action_kind_t;

/*
 * Coordinates are unsigned, half-open, and modality typed:
 *   text:  axis 0 = byte offset
 *   image: axes 0,1 = patch row,column
 *   audio: axes 0,1 = mel frame,mel bin
 *   video: axes 0,1,2 = frame,row,column
 * Axes beyond a modality's rank must be exactly zero.
 *
 * source_extent[modality][axis] is nonzero only for source modalities in the
 * bitmask. extent/origin/size describe the target modality and query region.
 * If the target modality is also a source modality, its source extent must
 * exactly equal target_extent. Pair validation requires every declared source
 * modality to appear in at least one context token reference.
 * For same-modality text/audio/video prediction, horizon is the nonnegative
 * gap in axis-0 units from one past the greatest visible context coordinate
 * to target_origin[0]. If the target modality is absent from the source mask,
 * or the target is an image, horizon_unit must be NONE and horizon zero.
 * Pair validation recomputes and checks this gap from the supplied visible
 * context token references; descriptor-only validation cannot check it.
 * Schema v1 accepts only no action or a 1..4 dimensional, context-known
 * continuous control vector. Values are finite and normalized to [-1,1].
 * Categorical action kinds are reserved and rejected until a learned,
 * versioned categorical embedding exists. Only the first action_count entries
 * are used; remaining entries and action_code must be zero.
 */
typedef struct {
    uint32_t schema_version;
    uint8_t source_modality_mask;
    uint8_t target_modality;
    uint8_t target_rank;
    uint8_t horizon_unit;
    uint32_t source_extent[AMA10_JEPA_QUERY_MODALITIES][AMA10_JEPA_QUERY_AXES];
    uint32_t target_extent[AMA10_JEPA_QUERY_AXES];
    uint32_t target_origin[AMA10_JEPA_QUERY_AXES];
    uint32_t target_size[AMA10_JEPA_QUERY_AXES];
    uint32_t horizon;
    uint8_t action_kind;
    uint8_t action_count;
    uint16_t reserved;
    uint32_t action_code;
    float action_values[AMA10_JEPA_QUERY_ACTION_MAX];
} ama10_jepa_target_query_t;

/* A token reference contains coordinates only; it cannot carry model payload. */
typedef struct {
    uint8_t modality;
    uint8_t reserved[3];
    uint32_t coordinate[AMA10_JEPA_QUERY_AXES];
} ama10_jepa_token_ref_t;

typedef enum {
    AMA10_JEPA_QUERY_OK = 0,
    AMA10_JEPA_QUERY_ERR_ARGUMENT = -1,
    AMA10_JEPA_QUERY_ERR_SCHEMA = -2,
    AMA10_JEPA_QUERY_ERR_MODALITY = -3,
    AMA10_JEPA_QUERY_ERR_AXIS = -4,
    AMA10_JEPA_QUERY_ERR_REGION = -5,
    AMA10_JEPA_QUERY_ERR_HORIZON = -6,
    AMA10_JEPA_QUERY_ERR_ACTION = -7,
    AMA10_JEPA_QUERY_ERR_FEATURE = -8,
    AMA10_JEPA_QUERY_ERR_PAIR_SIZE = -9,
    AMA10_JEPA_QUERY_ERR_TOKEN = -10,
    AMA10_JEPA_QUERY_ERR_TARGET_OUTSIDE = -11,
    AMA10_JEPA_QUERY_ERR_COORDINATE_OVERLAP = -12,
    AMA10_JEPA_QUERY_ERR_DUPLICATE = -13,
    AMA10_JEPA_QUERY_ERR_MEMORY = -14
} ama10_jepa_query_status_t;

/* Validate descriptor fields; horizon/context agreement is checked by pair validation. */
int ama10_jepa_target_query_validate(const ama10_jepa_target_query_t *query);

/*
 * CPU metadata encoder only; it does not imply an OpenCL feature kernel or
 * CPU/GPU numerical-parity result. Encode descriptor metadata into this
 * 64-float candidate layout:
 *   0..3   target modality one-hot (text,image,audio,video)
 *   4..7   source modality bit-presence (same order)
 *   8..10  target rank one-hot (1D,2D,3D)
 *   11..15 horizon unit one-hot (none,text-byte,image-patch,audio-frame,
 *          video-frame; image-patch is reserved in schema v1)
 *   16..17 action kind one-hot (none,continuous vector)
 *   18..53 axis-major, then extent/origin-fraction/size-fraction, four values
 *          per scalar: x, sin(pi*x), cos(pi*x), sin(pi*x/2). Extent is
 *          log1p(extent)/log1p(UINT32_MAX); origin fraction is origin/(extent-1)
 *          (zero when extent is one); size fraction is size/extent. Missing
 *          axes encode x=-1 in all three scalar groups as an explicit sentinel.
 *   54..57 horizon uses the same four-value map after log1p normalization.
 *   58..61 normalized continuous action values in [-1,1] (unused values zero).
 *   62     action_count/4 (zero for no action).
 *   63     constant bias feature 1.
 * This is a candidate encoding, not a claim that 64 is the final query width.
 */
int ama10_jepa_target_query_encode(const ama10_jepa_target_query_t *query,
                                   float out_features[AMA10_JEPA_QUERY_FEATURES]);

/*
 * Validate a context/target pair without accepting payload pointers.
 * Every target ref must be in the query region; context refs must be valid
 * source coordinates and avoid that region when they share its modality.
 * Duplicate (modality,coordinate) references anywhere in the pair are rejected.
 */
int ama10_jepa_target_pair_validate(const ama10_jepa_target_query_t *query,
                                    const ama10_jepa_token_ref_t *context_refs,
                                    size_t context_count,
                                    const ama10_jepa_token_ref_t *target_refs,
                                    size_t target_count);

/* Pure-C deterministic validation/encoding self-test. Returns 0 on success. */
int ama10_jepa_query_self_test(void);

#ifdef __cplusplus
}
#endif

#endif
