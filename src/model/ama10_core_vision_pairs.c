#include "ama10_core_vision_pairs.h"

#include <math.h>
#include <string.h>

#define COREV_RGB_BYTES ((size_t)AMA10_JEPA_V224_HEIGHT * \
                         (size_t)AMA10_JEPA_V224_WIDTH * 3u)
#define COREV_GRID AMA10_CORE_VISION_PATCH_GRID
#define COREV_PATCHES AMA10_CORE_VISION_PATCH_COUNT
#define COREV_MIN_GAP AMA10_CORE_VISION_MIN_TARGET_MANHATTAN
#define COREV_MAX_MANHATTAN (2u * (COREV_GRID - 1u))

_Static_assert(AMA10_JEPA_V224_HEIGHT == AMA10_JEPA_V224_WIDTH,
               "CORE V224 adapter expects a square image");
_Static_assert(AMA10_JEPA_V224_HEIGHT ==
                   AMA10_CORE_VISION_PATCH_SIDE * AMA10_CORE_VISION_PATCH_GRID,
               "CORE image patches must tile V224 exactly");
_Static_assert(AMA10_CORE_QUERY == 32u,
               "CORE vision query schema requires 32 features");
_Static_assert(AMA10_CORE_VISION_PATCH_FLOATS == 192u,
               "CORE vision patch stem expects 192 RGB values");

static uint64_t corev_splitmix64_next(uint64_t *state) {
    uint64_t z;
    *state += UINT64_C(0x9e3779b97f4a7c15);
    z = *state;
    z = (z ^ (z >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)) * UINT64_C(0x94d049bb133111eb);
    return z ^ (z >> 31);
}

static uint64_t corev_mix_record_id(uint64_t record_id) {
    record_id ^= record_id >> 30;
    record_id *= UINT64_C(0xbf58476d1ce4e5b9);
    record_id ^= record_id >> 27;
    record_id *= UINT64_C(0x94d049bb133111eb);
    return record_id ^ (record_id >> 31);
}

static uint32_t corev_gcd(uint32_t a, uint32_t b) {
    while (b != 0u) {
        uint32_t remainder = a % b;
        a = b;
        b = remainder;
    }
    return a;
}

static uint32_t corev_manhattan(uint32_t a, uint32_t b) {
    uint32_t ax = a % COREV_GRID, ay = a / COREV_GRID;
    uint32_t bx = b % COREV_GRID, by = b / COREV_GRID;
    uint32_t dx = ax > bx ? ax - bx : bx - ax;
    uint32_t dy = ay > by ? ay - by : by - ay;
    return dx + dy;
}

static float corev_coord_center(uint32_t coordinate) {
    return ((float)coordinate + 0.5f) / (float)COREV_GRID;
}

static float corev_rgb_normalize(uint8_t value) {
    return ((float)value / 127.5f) - 1.0f;
}

static void corev_copy_patch(const uint8_t *rgb, uint32_t patch_id,
                             float out[AMA10_CORE_VISION_PATCH_FLOATS]) {
    uint32_t patch_x = patch_id % COREV_GRID;
    uint32_t patch_y = patch_id / COREV_GRID;
    size_t cursor = 0;
    for (uint32_t y = 0; y < AMA10_CORE_VISION_PATCH_SIDE; ++y) {
        size_t pixel_row = ((size_t)patch_y * AMA10_CORE_VISION_PATCH_SIDE + y) *
                           (size_t)AMA10_JEPA_V224_WIDTH;
        for (uint32_t x = 0; x < AMA10_CORE_VISION_PATCH_SIDE; ++x) {
            size_t pixel = (pixel_row + (size_t)patch_x *
                            AMA10_CORE_VISION_PATCH_SIDE + x) * 3u;
            out[cursor++] = corev_rgb_normalize(rgb[pixel]);
            out[cursor++] = corev_rgb_normalize(rgb[pixel + 1u]);
            out[cursor++] = corev_rgb_normalize(rgb[pixel + 2u]);
        }
    }
}

static int corev_choose_patch_ids(uint64_t record_id, uint64_t seed,
                                  uint32_t *out_visible_count,
                                  uint16_t out_visible_ids[AMA10_CORE_VISION_MAX_VISIBLE_PATCHES],
                                  uint16_t *out_target_id) {
    uint64_t state;
    uint32_t target, visible_count, start, stride;
    uint32_t found = 0;
    if (!out_visible_count || !out_visible_ids || !out_target_id) return -1;

    state = seed ^ corev_mix_record_id(record_id + UINT64_C(0xd1b54a32d192ed03));
    (void)corev_splitmix64_next(&state);
    visible_count = 1u + (uint32_t)(corev_splitmix64_next(&state) %
                                      AMA10_CORE_VISION_MAX_VISIBLE_PATCHES);
    target = (uint32_t)(corev_splitmix64_next(&state) % COREV_PATCHES);
    start = (uint32_t)(corev_splitmix64_next(&state) % COREV_PATCHES);
    stride = 1u + (uint32_t)(corev_splitmix64_next(&state) % (COREV_PATCHES - 1u));
    while (corev_gcd(stride, COREV_PATCHES) != 1u) {
        ++stride;
        if (stride >= COREV_PATCHES) stride = 1u;
    }

    for (uint32_t step = 0; step < COREV_PATCHES && found < visible_count; ++step) {
        uint32_t candidate = (start + step * stride) % COREV_PATCHES;
        if (candidate == target ||
            corev_manhattan(candidate, target) < COREV_MIN_GAP) continue;
        out_visible_ids[found++] = (uint16_t)candidate;
    }
    if (found != visible_count) return -2;
    for (uint32_t i = 1u; i < visible_count; ++i) {
        uint16_t value = out_visible_ids[i];
        uint32_t j = i;
        while (j > 0u && out_visible_ids[j - 1u] > value) {
            out_visible_ids[j] = out_visible_ids[j - 1u];
            --j;
        }
        out_visible_ids[j] = value;
    }
    *out_visible_count = visible_count;
    *out_target_id = (uint16_t)target;
    return 0;
}

static int corev_sample_structure_valid(
    const ama10_core_vision_sample_t *sample) {
    if (!sample || sample->schema_version != AMA10_CORE_VISION_PAIR_SCHEMA ||
        sample->visible_count == 0u ||
        sample->visible_count > AMA10_CORE_VISION_MAX_VISIBLE_PATCHES ||
        sample->target_patch_id >= COREV_PATCHES) return 0;
    for (uint32_t i = 0; i < sample->visible_count; ++i) {
        uint32_t patch = sample->visible_patch_id[i];
        if (patch >= COREV_PATCHES || patch == sample->target_patch_id ||
            corev_manhattan(patch, sample->target_patch_id) < COREV_MIN_GAP ||
            (i != 0u && sample->visible_patch_id[i - 1u] >= patch)) return 0;
    }
    return 1;
}

static int corev_build_event_query(
    const ama10_core_vision_sample_t *sample,
    uint32_t visible_index,
    float out_query[AMA10_CORE_QUERY]) {
    float target_x = corev_coord_center(sample->target_patch_id % COREV_GRID);
    float target_y = corev_coord_center(sample->target_patch_id / COREV_GRID);
    float context_x_sum = 0.0f, context_y_sum = 0.0f;
    uint32_t min_distance = UINT32_MAX, max_distance = 0u;
    uint32_t event_id = sample->visible_patch_id[visible_index];
    float event_x = corev_coord_center(event_id % COREV_GRID);
    float event_y = corev_coord_center(event_id / COREV_GRID);
    float staged[AMA10_CORE_QUERY] = {0.0f};

    /* Context and target are both image modality (modality id 1). */
    staged[AMA10_CORE_VISION_Q_CONTEXT_MODALITY + 1u] = 1.0f;
    staged[AMA10_CORE_VISION_Q_TARGET_MODALITY + 1u] = 1.0f;
    staged[AMA10_CORE_VISION_Q_VISIBLE_COUNT] =
        (float)sample->visible_count /
        (float)AMA10_CORE_VISION_MAX_VISIBLE_PATCHES;
    staged[AMA10_CORE_VISION_Q_HORIZON] = 1.0f;
    staged[AMA10_CORE_VISION_Q_EVENT_POSITION] = event_x;
    staged[AMA10_CORE_VISION_Q_EVENT_POSITION + 1u] = event_y;
    staged[AMA10_CORE_VISION_Q_TARGET_POSITION] = target_x;
    staged[AMA10_CORE_VISION_Q_TARGET_POSITION + 1u] = target_y;
    staged[AMA10_CORE_VISION_Q_EVENT_OFFSET] = target_x - event_x;
    staged[AMA10_CORE_VISION_Q_EVENT_OFFSET + 1u] = target_y - event_y;

    for (uint32_t i = 0; i < sample->visible_count; ++i) {
        uint32_t id = sample->visible_patch_id[i];
        float x = corev_coord_center(id % COREV_GRID);
        float y = corev_coord_center(id / COREV_GRID);
        uint32_t distance = corev_manhattan(id, sample->target_patch_id);
        size_t delta = AMA10_CORE_VISION_Q_CONTEXT_OFFSET + (size_t)i * 2u;
        staged[delta] = target_x - x;
        staged[delta + 1u] = target_y - y;
        context_x_sum += x;
        context_y_sum += y;
        if (distance < min_distance) min_distance = distance;
        if (distance > max_distance) max_distance = distance;
    }
    context_x_sum /= (float)sample->visible_count;
    context_y_sum /= (float)sample->visible_count;
    staged[AMA10_CORE_VISION_Q_CONTEXT_CENTROID] = context_x_sum;
    staged[AMA10_CORE_VISION_Q_CONTEXT_CENTROID + 1u] = context_y_sum;
    staged[AMA10_CORE_VISION_Q_CENTROID_OFFSET] = target_x - context_x_sum;
    staged[AMA10_CORE_VISION_Q_CENTROID_OFFSET + 1u] = target_y - context_y_sum;
    staged[AMA10_CORE_VISION_Q_MIN_SEPARATION] =
        (float)min_distance / (float)COREV_MAX_MANHATTAN;
    staged[AMA10_CORE_VISION_Q_MAX_SEPARATION] =
        (float)max_distance / (float)COREV_MAX_MANHATTAN;
    staged[AMA10_CORE_VISION_Q_EVENT_ORDINAL] = sample->visible_count > 1u ?
        (float)visible_index / (float)(sample->visible_count - 1u) : 0.0f;
    staged[AMA10_CORE_VISION_Q_REMAINING_EVENTS] =
        (float)(sample->visible_count - visible_index - 1u) /
        (float)AMA10_CORE_VISION_MAX_VISIBLE_PATCHES;
    for (uint32_t i = 0; i < AMA10_CORE_QUERY; ++i)
        if (!isfinite(staged[i]) || staged[i] < -1.0f || staged[i] > 1.0f)
            return -1;
    memcpy(out_query, staged, sizeof(staged));
    return 0;
}

static int corev_sample_values_valid(const ama10_core_vision_sample_t *sample) {
    if (!corev_sample_structure_valid(sample)) return 0;
    for (uint32_t i = 0; i < sample->visible_count; ++i) {
        const float *patch = sample->visible_rgb[i];
        for (size_t j = 0; j < AMA10_CORE_VISION_PATCH_FLOATS; ++j)
            if (!isfinite(patch[j]) || patch[j] < -1.0f || patch[j] > 1.0f) return 0;
    }
    for (size_t j = 0; j < AMA10_CORE_VISION_PATCH_FLOATS; ++j)
        if (!isfinite(sample->target_rgb[j]) || sample->target_rgb[j] < -1.0f ||
            sample->target_rgb[j] > 1.0f) return 0;
    for (size_t j = 0; j < AMA10_CORE_QUERY; ++j)
        if (!isfinite(sample->query[j]) || sample->query[j] < -1.0f ||
            sample->query[j] > 1.0f) return 0;
    return 1;
}

static int corev_sample_rgb(uint64_t record_id, uint64_t seed,
                            const uint8_t *rgb,
                            ama10_core_vision_sample_t *out_sample) {
    ama10_core_vision_sample_t staged;
    if (!rgb || !out_sample) return -1;

    memset(&staged, 0, sizeof(staged));
    staged.schema_version = AMA10_CORE_VISION_PAIR_SCHEMA;
    staged.record_id = record_id;
    staged.seed = seed;
    if (corev_choose_patch_ids(record_id, seed, &staged.visible_count,
            staged.visible_patch_id, &staged.target_patch_id) != 0) return -5;
    for (uint32_t i = 0; i < staged.visible_count; ++i) {
        uint32_t visible = staged.visible_patch_id[i];
        if (visible == staged.target_patch_id ||
            corev_manhattan(visible, staged.target_patch_id) < COREV_MIN_GAP) return -5;
        corev_copy_patch(rgb, visible, staged.visible_rgb[i]);
    }
    corev_copy_patch(rgb, staged.target_patch_id, staged.target_rgb);
    if (corev_build_event_query(&staged, 0u, staged.query) != 0) return -6;
    if (!corev_sample_values_valid(&staged)) return -6;
    *out_sample = staged;
    return 0;
}

int ama10_core_vision_pair_from_v224(
    const ama10_jepa_v224_pair_t *pair,
    uint64_t seed,
    ama10_core_vision_sample_t *out_sample) {
    if (!pair || !out_sample) return -1;
    if (pair->schema_version != AMA10_JEPA_V224_SCHEMA_VERSION) return -2;
    if (pair->split != AMA10_JEPA_V224_SPLIT_TRAIN) return -3;
    if (!pair->rgb || pair->rgb_bytes != COREV_RGB_BYTES) return -4;
    return corev_sample_rgb(pair->record_id, seed, pair->rgb, out_sample);
}

int ama10_core_vision_sample_from_heldout_rgb(
    const ama10_jepa_v224_heldout_rgb_t *heldout_rgb,
    uint64_t seed,
    ama10_core_vision_sample_t *out_sample) {
    if (!heldout_rgb || !out_sample) return -1;
    if (heldout_rgb->split != AMA10_JEPA_V224_SPLIT_HELDOUT) return -2;
    if (!heldout_rgb->rgb || heldout_rgb->rgb_bytes != COREV_RGB_BYTES)
        return -3;
    return corev_sample_rgb(heldout_rgb->record_id, seed,
                            heldout_rgb->rgb, out_sample);
}

int ama10_core_vision_event_query(
    const ama10_core_vision_sample_t *sample,
    uint32_t visible_index,
    float out_query[AMA10_CORE_QUERY]) {
    float staged[AMA10_CORE_QUERY];
    if (!out_query || !corev_sample_structure_valid(sample) ||
        visible_index >= sample->visible_count) return -1;
    if (corev_build_event_query(sample, visible_index, staged) != 0) return -2;
    memcpy(out_query, staged, sizeof(staged));
    return 0;
}

int ama10_core_vision_pairs_self_test(void) {
    static uint8_t rgb[COREV_RGB_BYTES];
    ama10_jepa_v224_pair_t pair;
    ama10_jepa_v224_heldout_rgb_t heldout_rgb;
    ama10_core_vision_sample_t first, repeated, rejected, sentinel, heldout_sample;
    ama10_core_vision_sample_t multi_sample, single_sample;
    const uint64_t seed = UINT64_C(0x414d553556495349);
    float query0[AMA10_CORE_QUERY], query0_repeat[AMA10_CORE_QUERY];
    float query1[AMA10_CORE_QUERY], rejected_query[AMA10_CORE_QUERY];
    float query_sentinel[AMA10_CORE_QUERY];
    memset(&pair, 0, sizeof(pair));
    for (size_t i = 0; i < sizeof(rgb); ++i) rgb[i] = (uint8_t)((i * 37u + 11u) & 0xffu);
    pair.schema_version = AMA10_JEPA_V224_SCHEMA_VERSION;
    pair.split = AMA10_JEPA_V224_SPLIT_TRAIN;
    pair.record_id = UINT64_C(0x1020304050607080);
    pair.rgb = rgb;
    pair.rgb_bytes = sizeof(rgb);
    /* A zeroed text payload is sufficient: this image-only adapter never
       reads the pair's text fields. */
    if (ama10_core_vision_pair_from_v224(&pair, seed, &first) != 0 ||
        ama10_core_vision_pair_from_v224(&pair, seed, &repeated) != 0 ||
        memcmp(&first, &repeated, sizeof(first)) != 0) return -1;
    if (first.schema_version != AMA10_CORE_VISION_PAIR_SCHEMA ||
        first.record_id != pair.record_id || first.seed != seed ||
        first.visible_count == 0u ||
        first.visible_count > AMA10_CORE_VISION_MAX_VISIBLE_PATCHES ||
        first.target_patch_id >= COREV_PATCHES) return -2;
    for (uint32_t i = 0; i < first.visible_count; ++i) {
        if (first.visible_patch_id[i] >= COREV_PATCHES ||
            first.visible_patch_id[i] == first.target_patch_id ||
            (i != 0u && first.visible_patch_id[i - 1u] >= first.visible_patch_id[i]) ||
            corev_manhattan(first.visible_patch_id[i], first.target_patch_id) <
                COREV_MIN_GAP) return -3;
    }
    if (!corev_sample_values_valid(&first) ||
        first.query[AMA10_CORE_VISION_Q_CONTEXT_MODALITY + 1u] != 1.0f ||
        first.query[AMA10_CORE_VISION_Q_TARGET_MODALITY + 1u] != 1.0f ||
        first.query[AMA10_CORE_VISION_Q_VISIBLE_COUNT] !=
            (float)first.visible_count / (float)AMA10_CORE_VISION_MAX_VISIBLE_PATCHES ||
        first.query[AMA10_CORE_VISION_Q_HORIZON] != 1.0f ||
        ama10_core_vision_event_query(&first, 0u, query0) != 0 ||
        ama10_core_vision_event_query(&first, 0u, query0_repeat) != 0 ||
        memcmp(query0, query0_repeat, sizeof(query0)) != 0 ||
        memcmp(query0, first.query, sizeof(query0)) != 0) return -4;
    multi_sample = first;
    single_sample = first;
    {
        uint32_t found = 0u;
        for (uint32_t patch = 0; patch < COREV_PATCHES && found < 2u; ++patch) {
            if (patch == first.target_patch_id ||
                corev_manhattan(patch, first.target_patch_id) < COREV_MIN_GAP)
                continue;
            multi_sample.visible_patch_id[found++] = (uint16_t)patch;
        }
        if (found != 2u) return -4;
        multi_sample.visible_count = 2u;
        single_sample.visible_count = 1u;
        single_sample.visible_patch_id[0] = multi_sample.visible_patch_id[0];
    }
    if (ama10_core_vision_event_query(&multi_sample, 0u, query0) != 0 ||
        ama10_core_vision_event_query(&multi_sample, 0u, query0_repeat) != 0 ||
        ama10_core_vision_event_query(&multi_sample, 1u, query1) != 0 ||
        memcmp(query0, query0_repeat, sizeof(query0)) != 0 ||
        memcmp(query0, query1, sizeof(query0)) == 0 ||
        ama10_core_vision_event_query(&single_sample, 0u, query0_repeat) != 0 ||
        query0_repeat[AMA10_CORE_VISION_Q_EVENT_ORDINAL] != 0.0f ||
        query0_repeat[AMA10_CORE_VISION_Q_REMAINING_EVENTS] != 0.0f) return -4;
    for (uint32_t i = 0; i < AMA10_CORE_QUERY; ++i)
        if (!isfinite(query0[i]) || query0[i] < -1.0f || query0[i] > 1.0f ||
            !isfinite(query1[i]) || query1[i] < -1.0f || query1[i] > 1.0f) return -4;
    if (query0[AMA10_CORE_VISION_Q_EVENT_POSITION] !=
            corev_coord_center(multi_sample.visible_patch_id[0] % COREV_GRID) ||
        query0[AMA10_CORE_VISION_Q_EVENT_POSITION + 1u] !=
            corev_coord_center(multi_sample.visible_patch_id[0] / COREV_GRID) ||
        query1[AMA10_CORE_VISION_Q_EVENT_POSITION] !=
            corev_coord_center(multi_sample.visible_patch_id[1] % COREV_GRID) ||
        query1[AMA10_CORE_VISION_Q_EVENT_POSITION + 1u] !=
            corev_coord_center(multi_sample.visible_patch_id[1] / COREV_GRID)) return -4;
    memset(query_sentinel, 0xa5, sizeof(query_sentinel));
    memcpy(rejected_query, query_sentinel, sizeof(rejected_query));
    if (ama10_core_vision_event_query(&multi_sample, multi_sample.visible_count,
            rejected_query) != -1) return -4;
    if (memcmp(rejected_query, query_sentinel, sizeof(rejected_query)) != 0)
        return -4;

    memset(&heldout_rgb, 0, sizeof(heldout_rgb));
    heldout_rgb.split = AMA10_JEPA_V224_SPLIT_HELDOUT;
    heldout_rgb.record_id = pair.record_id;
    heldout_rgb.rgb = rgb;
    heldout_rgb.rgb_bytes = sizeof(rgb);
    if (ama10_core_vision_sample_from_heldout_rgb(&heldout_rgb, seed,
            &heldout_sample) != 0 ||
        memcmp(&first, &heldout_sample, sizeof(first)) != 0) return -9;
    memset(&sentinel, 0xa5, sizeof(sentinel));
    rejected = sentinel;
    heldout_rgb.split = AMA10_JEPA_V224_SPLIT_TRAIN;
    if (ama10_core_vision_sample_from_heldout_rgb(&heldout_rgb, seed,
            &rejected) != -2 ||
        memcmp(&rejected, &sentinel, sizeof(rejected)) != 0) return -10;

    memset(&sentinel, 0xa5, sizeof(sentinel));
    rejected = sentinel;
    pair.split = AMA10_JEPA_V224_SPLIT_HELDOUT;
    if (ama10_core_vision_pair_from_v224(&pair, seed, &rejected) != -3 ||
        memcmp(&rejected, &sentinel, sizeof(rejected)) != 0) return -5;
    pair.split = AMA10_JEPA_V224_SPLIT_TRAIN;
    pair.rgb_bytes = sizeof(rgb) - 1u;
    if (ama10_core_vision_pair_from_v224(&pair, seed, &rejected) != -4 ||
        memcmp(&rejected, &sentinel, sizeof(rejected)) != 0) return -6;
    pair.rgb_bytes = sizeof(rgb);
    pair.schema_version = AMA10_JEPA_V224_SCHEMA_VERSION + 1u;
    if (ama10_core_vision_pair_from_v224(&pair, seed, &rejected) != -2 ||
        memcmp(&rejected, &sentinel, sizeof(rejected)) != 0) return -7;

    /* Endpoint bytes must map exactly to the declared normalization range. */
    memset(rgb, 0, sizeof(rgb));
    {
        uint32_t patch = first.visible_patch_id[0];
        size_t pixel = (((size_t)(patch / COREV_GRID) *
                         AMA10_CORE_VISION_PATCH_SIDE) *
                        AMA10_JEPA_V224_WIDTH +
                        (size_t)(patch % COREV_GRID) *
                        AMA10_CORE_VISION_PATCH_SIDE) * 3u;
        rgb[pixel] = 0u;
        rgb[pixel + 1u] = 255u;
        rgb[pixel + 2u] = 127u;
        pair.schema_version = AMA10_JEPA_V224_SCHEMA_VERSION;
        if (ama10_core_vision_pair_from_v224(&pair, seed, &first) != 0 ||
            !corev_sample_values_valid(&first) ||
            first.visible_rgb[0][0] != -1.0f ||
            first.visible_rgb[0][1] != 1.0f ||
            first.visible_rgb[0][2] != corev_rgb_normalize(127u)) return -8;
    }
    return 0;
}
