#ifndef AMA10_CORE_VISION_PAIRS_H
#define AMA10_CORE_VISION_PAIRS_H

#include "ama10_core.h"
#include "ama10_jepa_v224_pairs.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define AMA10_CORE_VISION_PAIR_SCHEMA 2u
#define AMA10_CORE_VISION_PATCH_SIDE 8u
#define AMA10_CORE_VISION_PATCH_GRID 28u
#define AMA10_CORE_VISION_PATCH_COUNT \
    (AMA10_CORE_VISION_PATCH_GRID * AMA10_CORE_VISION_PATCH_GRID)
#define AMA10_CORE_VISION_PATCH_FLOATS \
    (AMA10_CORE_VISION_PATCH_SIDE * AMA10_CORE_VISION_PATCH_SIDE * 3u)
#define AMA10_CORE_VISION_MAX_VISIBLE_PATCHES 4u
#define AMA10_CORE_VISION_MIN_TARGET_MANHATTAN 4u

/* Per-event query layout (normalized patch centers in [0,1]):
   0..3 context modality one-hot; 4..7 target modality one-hot;
   8 visible count / 4; 9 one-step prediction horizon;
   10..11 current event (x,y); 12..13 target (x,y);
   14..15 target minus current event (dx,dy); 16..17 context centroid (x,y);
   18..25 four target-minus-context (dx,dy) pairs in sorted patch-ID order,
   with unused pairs zero; 26..27 target minus context-centroid (dx,dy);
   28..29 minimum/maximum Manhattan separation, normalized by grid maximum 54;
   30 current event ordinal / (visible_count-1), or zero for one event;
   31 number of later events / 4. `sample.query` is event ordinal zero. */
enum {
    AMA10_CORE_VISION_Q_CONTEXT_MODALITY = 0,
    AMA10_CORE_VISION_Q_TARGET_MODALITY = 4,
    AMA10_CORE_VISION_Q_VISIBLE_COUNT = 8,
    AMA10_CORE_VISION_Q_HORIZON = 9,
    AMA10_CORE_VISION_Q_EVENT_POSITION = 10,
    AMA10_CORE_VISION_Q_TARGET_POSITION = 12,
    AMA10_CORE_VISION_Q_EVENT_OFFSET = 14,
    AMA10_CORE_VISION_Q_CONTEXT_CENTROID = 16,
    AMA10_CORE_VISION_Q_CONTEXT_OFFSET = 18,
    AMA10_CORE_VISION_Q_CENTROID_OFFSET = 26,
    AMA10_CORE_VISION_Q_MIN_SEPARATION = 28,
    AMA10_CORE_VISION_Q_MAX_SEPARATION = 29,
    AMA10_CORE_VISION_Q_EVENT_ORDINAL = 30,
    AMA10_CORE_VISION_Q_REMAINING_EVENTS = 31
};

typedef struct {
    uint32_t schema_version;
    uint64_t record_id;
    uint64_t seed;
    uint32_t visible_count;
    uint16_t visible_patch_id[AMA10_CORE_VISION_MAX_VISIBLE_PATCHES];
    uint16_t target_patch_id;
    float visible_rgb[AMA10_CORE_VISION_MAX_VISIBLE_PATCHES]
                     [AMA10_CORE_VISION_PATCH_FLOATS];
    float target_rgb[AMA10_CORE_VISION_PATCH_FLOATS];
    float query[AMA10_CORE_QUERY];
} ama10_core_vision_sample_t;

/* Converts one V224 training pair into an CORE image JEPA sample. Only the
   pair schema, split, record ID and RGB bytes are read. Caption fields are
   deliberately ignored and are neither validated nor copied. On failure,
   `out_sample` is left unchanged. */
int ama10_core_vision_pair_from_v224(
    const ama10_jepa_v224_pair_t *pair,
    uint64_t seed,
    ama10_core_vision_sample_t *out_sample);

/* Converts the separate read-only HELDOUT RGB view using the same deterministic
   patch/query construction. It never constructs a training pair, and failure
   leaves out_sample unchanged. */
int ama10_core_vision_sample_from_heldout_rgb(
    const ama10_jepa_v224_heldout_rgb_t *heldout_rgb,
    uint64_t seed,
    ama10_core_vision_sample_t *out_sample);

/* Builds the query for one visible patch event. `visible_index` follows the
   sample's stable ascending raster patch-ID order. Failure leaves out_query
   unchanged. Target-branch callers continue to provide their zero query. */
int ama10_core_vision_event_query(
    const ama10_core_vision_sample_t *sample,
    uint32_t visible_index,
    float out_query[AMA10_CORE_QUERY]);

/* CPU-only self-test; no OpenCL initialization or file access. */
int ama10_core_vision_pairs_self_test(void);

#ifdef __cplusplus
}
#endif

#endif /* AMA10_CORE_VISION_PAIRS_H */
