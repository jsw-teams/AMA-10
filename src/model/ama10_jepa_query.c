#include "ama10_jepa_query.h"

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define AMA10_JEPA_QUERY_PI 3.14159265358979323846264338327950288
#define AMA10_JEPA_QUERY_FEATURE_GEOMETRY 18u
#define AMA10_JEPA_QUERY_FEATURE_HORIZON 54u
#define AMA10_JEPA_QUERY_FEATURE_ACTION 58u
#define AMA10_JEPA_QUERY_FEATURE_ACTION_COUNT 62u
#define AMA10_JEPA_QUERY_FEATURE_BIAS 63u
#define AMA10_JEPA_QUERY_AXIS_SCALARS 3u
#define AMA10_JEPA_QUERY_AXIS_FEATURES 4u

typedef struct {
    ama10_jepa_token_ref_t ref;
    uint8_t occupied;
} ama10_jepa_ref_slot_t;

static unsigned query_rank(uint8_t modality) {
    switch (modality) {
        case AMA10_JEPA_QUERY_TEXT: return 1u;
        case AMA10_JEPA_QUERY_IMAGE: return 2u;
        case AMA10_JEPA_QUERY_AUDIO: return 2u;
        case AMA10_JEPA_QUERY_VIDEO: return 3u;
        default: return 0u;
    }
}

static uint8_t expected_horizon_unit(const ama10_jepa_target_query_t *q) {
    uint8_t modality = q->target_modality;
    if (modality == AMA10_JEPA_QUERY_IMAGE ||
        (q->source_modality_mask & (uint8_t)(1u << modality)) == 0u)
        return AMA10_JEPA_QUERY_HORIZON_NONE;
    switch (modality) {
        case AMA10_JEPA_QUERY_TEXT: return AMA10_JEPA_QUERY_HORIZON_TEXT_BYTE;
        case AMA10_JEPA_QUERY_AUDIO: return AMA10_JEPA_QUERY_HORIZON_AUDIO_FRAME;
        case AMA10_JEPA_QUERY_VIDEO: return AMA10_JEPA_QUERY_HORIZON_VIDEO_FRAME;
        default: return UINT8_MAX;
    }
}

static int axis_tail_is_zero(const uint32_t values[AMA10_JEPA_QUERY_AXES],
                             unsigned rank) {
    unsigned axis;
    for (axis = rank; axis < AMA10_JEPA_QUERY_AXES; ++axis) {
        if (values[axis] != 0u) return 0;
    }
    return 1;
}

static int action_tail_is_zero(const float values[AMA10_JEPA_QUERY_ACTION_MAX],
                               unsigned first_unused) {
    unsigned i;
    for (i = first_unused; i < AMA10_JEPA_QUERY_ACTION_MAX; ++i) {
        if (values[i] != 0.0f) return 0;
    }
    return 1;
}

int ama10_jepa_target_query_validate(const ama10_jepa_target_query_t *q) {
    unsigned modality, axis, rank;
    uint8_t expected_unit;
    if (!q) return AMA10_JEPA_QUERY_ERR_ARGUMENT;
    if (q->schema_version != AMA10_JEPA_QUERY_SCHEMA_VERSION)
        return AMA10_JEPA_QUERY_ERR_SCHEMA;
    if ((q->source_modality_mask & AMA10_JEPA_QUERY_MODALITY_MASK) == 0u ||
        (q->source_modality_mask & (uint8_t)~AMA10_JEPA_QUERY_MODALITY_MASK) != 0u ||
        q->target_modality >= AMA10_JEPA_QUERY_MODALITIES)
        return AMA10_JEPA_QUERY_ERR_MODALITY;
    rank = query_rank(q->target_modality);
    if (rank == 0u || q->target_rank != rank) return AMA10_JEPA_QUERY_ERR_AXIS;

    for (modality = 0; modality < AMA10_JEPA_QUERY_MODALITIES; ++modality) {
        unsigned source_rank = query_rank((uint8_t)modality);
        int present = (q->source_modality_mask & (uint8_t)(1u << modality)) != 0u;
        for (axis = 0; axis < AMA10_JEPA_QUERY_AXES; ++axis) {
            uint32_t extent = q->source_extent[modality][axis];
            if (present) {
                if (axis < source_rank) {
                    if (extent == 0u) return AMA10_JEPA_QUERY_ERR_AXIS;
                } else if (extent != 0u) {
                    return AMA10_JEPA_QUERY_ERR_AXIS;
                }
            } else if (extent != 0u) {
                return AMA10_JEPA_QUERY_ERR_AXIS;
            }
        }
    }

    if (!axis_tail_is_zero(q->target_extent, rank) ||
        !axis_tail_is_zero(q->target_origin, rank) ||
        !axis_tail_is_zero(q->target_size, rank))
        return AMA10_JEPA_QUERY_ERR_AXIS;
    if ((q->source_modality_mask & (uint8_t)(1u << q->target_modality)) != 0u) {
        for (axis = 0; axis < AMA10_JEPA_QUERY_AXES; ++axis) {
            if (q->source_extent[q->target_modality][axis] != q->target_extent[axis])
                return AMA10_JEPA_QUERY_ERR_AXIS;
        }
    }
    for (axis = 0; axis < rank; ++axis) {
        uint64_t end = (uint64_t)q->target_origin[axis] +
                       (uint64_t)q->target_size[axis];
        if (q->target_extent[axis] == 0u || q->target_size[axis] == 0u ||
            q->target_origin[axis] >= q->target_extent[axis] ||
            end > (uint64_t)q->target_extent[axis])
            return AMA10_JEPA_QUERY_ERR_REGION;
    }

    expected_unit = expected_horizon_unit(q);
    if (expected_unit == UINT8_MAX || q->horizon_unit != expected_unit ||
        (q->horizon_unit == AMA10_JEPA_QUERY_HORIZON_NONE && q->horizon != 0u))
        return AMA10_JEPA_QUERY_ERR_HORIZON;

    if (q->reserved != 0u) return AMA10_JEPA_QUERY_ERR_ACTION;
    if (q->action_kind == AMA10_JEPA_QUERY_ACTION_NONE) {
        if (q->action_count != 0u || q->action_code != 0u ||
            !action_tail_is_zero(q->action_values, 0u))
            return AMA10_JEPA_QUERY_ERR_ACTION;
    } else if (q->action_kind == AMA10_JEPA_QUERY_ACTION_CONTINUOUS_VECTOR) {
        if (q->action_count == 0u || q->action_count > AMA10_JEPA_QUERY_ACTION_MAX ||
            q->action_code != 0u || !action_tail_is_zero(q->action_values, q->action_count))
            return AMA10_JEPA_QUERY_ERR_ACTION;
        for (axis = 0; axis < q->action_count; ++axis) {
            float value = q->action_values[axis];
            if (!isfinite(value) || value < -1.0f || value > 1.0f)
                return AMA10_JEPA_QUERY_ERR_ACTION;
        }
    } else {
        return AMA10_JEPA_QUERY_ERR_ACTION;
    }
    return AMA10_JEPA_QUERY_OK;
}

static double normalized_extent(uint32_t extent) {
    return log1p((double)extent) / log1p((double)UINT32_MAX);
}

static void encode_scalar(double x, float *out) {
    out[0] = (float)x;
    out[1] = (float)sin(AMA10_JEPA_QUERY_PI * x);
    out[2] = (float)cos(AMA10_JEPA_QUERY_PI * x);
    out[3] = (float)sin(0.5 * AMA10_JEPA_QUERY_PI * x);
}

int ama10_jepa_target_query_encode(const ama10_jepa_target_query_t *q,
                                   float out[AMA10_JEPA_QUERY_FEATURES]) {
    unsigned axis, scalar, modality, i, j;
    unsigned rank;
    int rc;
    double horizon_x;
    if (!out) return AMA10_JEPA_QUERY_ERR_ARGUMENT;
    rc = ama10_jepa_target_query_validate(q);
    if (rc != AMA10_JEPA_QUERY_OK) return rc;
    memset(out, 0, AMA10_JEPA_QUERY_FEATURES * sizeof(*out));

    out[(unsigned)q->target_modality] = 1.0f;
    for (modality = 0; modality < AMA10_JEPA_QUERY_MODALITIES; ++modality)
        out[4u + modality] =
            (q->source_modality_mask & (uint8_t)(1u << modality)) ? 1.0f : 0.0f;
    rank = q->target_rank;
    out[8u + rank - 1u] = 1.0f;
    out[11u + q->horizon_unit] = 1.0f;
    if (q->action_kind == AMA10_JEPA_QUERY_ACTION_NONE) out[16] = 1.0f;
    else out[17] = 1.0f;

    /* Each axis has extent, origin fraction, and size fraction, each four-wide. */
    for (axis = 0; axis < AMA10_JEPA_QUERY_AXES; ++axis) {
        double values[AMA10_JEPA_QUERY_AXIS_SCALARS];
        if (axis < rank) {
            uint32_t extent = q->target_extent[axis];
            values[0] = normalized_extent(extent);
            values[1] = extent <= 1u ? 0.0 :
                        (double)q->target_origin[axis] / (double)(extent - 1u);
            values[2] = (double)q->target_size[axis] / (double)extent;
        } else {
            /* A nonzero sentinel makes absent axes distinct from coordinate zero. */
            values[0] = -1.0;
            values[1] = -1.0;
            values[2] = -1.0;
        }
        for (scalar = 0; scalar < AMA10_JEPA_QUERY_AXIS_SCALARS; ++scalar) {
            size_t offset = (size_t)AMA10_JEPA_QUERY_FEATURE_GEOMETRY +
                ((size_t)axis * AMA10_JEPA_QUERY_AXIS_SCALARS + scalar) *
                AMA10_JEPA_QUERY_AXIS_FEATURES;
            encode_scalar(values[scalar], &out[offset]);
        }
    }

    horizon_x = normalized_extent(q->horizon);
    encode_scalar(horizon_x, &out[AMA10_JEPA_QUERY_FEATURE_HORIZON]);

    if (q->action_kind == AMA10_JEPA_QUERY_ACTION_NONE) {
        for (j = 0; j < AMA10_JEPA_QUERY_ACTION_MAX; ++j)
            out[AMA10_JEPA_QUERY_FEATURE_ACTION + j] = 0.0f;
    } else {
        for (i = 0; i < q->action_count; ++i)
            out[AMA10_JEPA_QUERY_FEATURE_ACTION + i] = q->action_values[i];
    }
    out[AMA10_JEPA_QUERY_FEATURE_ACTION_COUNT] =
        (float)q->action_count / (float)AMA10_JEPA_QUERY_ACTION_MAX;
    out[AMA10_JEPA_QUERY_FEATURE_BIAS] = 1.0f;
    for (i = 0; i < AMA10_JEPA_QUERY_FEATURES; ++i) {
        if (!isfinite(out[i])) return AMA10_JEPA_QUERY_ERR_FEATURE;
    }
    return AMA10_JEPA_QUERY_OK;
}

static int ref_reserved_is_zero(const ama10_jepa_token_ref_t *ref) {
    return ref->reserved[0] == 0u && ref->reserved[1] == 0u && ref->reserved[2] == 0u;
}

static int ref_equal(const ama10_jepa_token_ref_t *a,
                     const ama10_jepa_token_ref_t *b) {
    unsigned axis;
    if (a->modality != b->modality) return 0;
    for (axis = 0; axis < AMA10_JEPA_QUERY_AXES; ++axis) {
        if (a->coordinate[axis] != b->coordinate[axis]) return 0;
    }
    return 1;
}

static uint64_t ref_hash(const ama10_jepa_token_ref_t *ref) {
    uint64_t h = UINT64_C(1469598103934665603);
    unsigned axis;
    h ^= (uint64_t)ref->modality;
    h *= UINT64_C(1099511628211);
    for (axis = 0; axis < AMA10_JEPA_QUERY_AXES; ++axis) {
        h ^= (uint64_t)ref->coordinate[axis];
        h *= UINT64_C(1099511628211);
    }
    h ^= h >> 33;
    h *= UINT64_C(0xff51afd7ed558ccd);
    h ^= h >> 33;
    h *= UINT64_C(0xc4ceb9fe1a85ec53);
    h ^= h >> 33;
    return h;
}

static int insert_ref(ama10_jepa_ref_slot_t *table, size_t capacity,
                      const ama10_jepa_token_ref_t *ref) {
    size_t index = (size_t)(ref_hash(ref) & (uint64_t)(capacity - 1u));
    size_t probes;
    for (probes = 0; probes < capacity; ++probes) {
        ama10_jepa_ref_slot_t *slot = &table[index];
        if (!slot->occupied) {
            slot->ref = *ref;
            slot->occupied = 1u;
            return AMA10_JEPA_QUERY_OK;
        }
        if (ref_equal(&slot->ref, ref)) return AMA10_JEPA_QUERY_ERR_DUPLICATE;
        index = (index + 1u) & (capacity - 1u);
    }
    return AMA10_JEPA_QUERY_ERR_PAIR_SIZE;
}

static int token_ref_valid_for_source(const ama10_jepa_target_query_t *q,
                                      const ama10_jepa_token_ref_t *ref) {
    unsigned rank, axis;
    if (ref->modality >= AMA10_JEPA_QUERY_MODALITIES || !ref_reserved_is_zero(ref))
        return 0;
    if ((q->source_modality_mask & (uint8_t)(1u << ref->modality)) == 0u) return 0;
    rank = query_rank(ref->modality);
    for (axis = 0; axis < rank; ++axis) {
        if (ref->coordinate[axis] >= q->source_extent[ref->modality][axis]) return 0;
    }
    for (axis = rank; axis < AMA10_JEPA_QUERY_AXES; ++axis) {
        if (ref->coordinate[axis] != 0u) return 0;
    }
    return 1;
}

static int point_inside_target_region(const ama10_jepa_target_query_t *q,
                                      const ama10_jepa_token_ref_t *ref) {
    unsigned axis;
    if (ref->modality != q->target_modality) return 0;
    for (axis = 0; axis < q->target_rank; ++axis) {
        uint64_t end = (uint64_t)q->target_origin[axis] + q->target_size[axis];
        uint32_t coordinate = ref->coordinate[axis];
        if (coordinate < q->target_origin[axis] || (uint64_t)coordinate >= end)
            return 0;
    }
    return 1;
}

static int token_ref_valid_for_target(const ama10_jepa_target_query_t *q,
                                      const ama10_jepa_token_ref_t *ref) {
    unsigned axis;
    if (ref->modality != q->target_modality || !ref_reserved_is_zero(ref)) return 0;
    for (axis = 0; axis < q->target_rank; ++axis) {
        if (ref->coordinate[axis] >= q->target_extent[axis]) return 0;
    }
    for (axis = q->target_rank; axis < AMA10_JEPA_QUERY_AXES; ++axis) {
        if (ref->coordinate[axis] != 0u) return 0;
    }
    return point_inside_target_region(q, ref);
}

int ama10_jepa_target_pair_validate(const ama10_jepa_target_query_t *q,
                                    const ama10_jepa_token_ref_t *context_refs,
                                    size_t context_count,
                                    const ama10_jepa_token_ref_t *target_refs,
                                    size_t target_count) {
    size_t total, desired, capacity = 1u, i;
    uint64_t latest_context_boundary = 0u;
    uint8_t observed_source_mask = 0u;
    int has_same_modality_context = 0;
    ama10_jepa_ref_slot_t *table;
    int rc;
    rc = ama10_jepa_target_query_validate(q);
    if (rc != AMA10_JEPA_QUERY_OK) return rc;
    if (!context_refs || !target_refs || context_count == 0u || target_count == 0u)
        return AMA10_JEPA_QUERY_ERR_ARGUMENT;
    if (context_count > AMA10_JEPA_QUERY_MAX_PAIR_REFS ||
        target_count > AMA10_JEPA_QUERY_MAX_PAIR_REFS ||
        context_count > SIZE_MAX - target_count)
        return AMA10_JEPA_QUERY_ERR_PAIR_SIZE;
    total = context_count + target_count;
    if (total > AMA10_JEPA_QUERY_MAX_PAIR_REFS || total > SIZE_MAX / 2u)
        return AMA10_JEPA_QUERY_ERR_PAIR_SIZE;
    desired = total * 2u;
    while (capacity < desired) {
        if (capacity > SIZE_MAX / 2u) return AMA10_JEPA_QUERY_ERR_PAIR_SIZE;
        capacity *= 2u;
    }
    if (capacity > SIZE_MAX / sizeof(*table)) return AMA10_JEPA_QUERY_ERR_PAIR_SIZE;
    table = (ama10_jepa_ref_slot_t *)calloc(capacity, sizeof(*table));
    if (!table) return AMA10_JEPA_QUERY_ERR_MEMORY;

    for (i = 0; i < context_count; ++i) {
        const ama10_jepa_token_ref_t *ref = &context_refs[i];
        if (!token_ref_valid_for_source(q, ref)) {
            rc = AMA10_JEPA_QUERY_ERR_TOKEN;
            goto done;
        }
        observed_source_mask |= (uint8_t)(1u << ref->modality);
        if (point_inside_target_region(q, ref)) {
            rc = AMA10_JEPA_QUERY_ERR_COORDINATE_OVERLAP;
            goto done;
        }
        if (ref->modality == q->target_modality) {
            uint64_t boundary = (uint64_t)ref->coordinate[0] + 1u;
            if (!has_same_modality_context || boundary > latest_context_boundary)
                latest_context_boundary = boundary;
            has_same_modality_context = 1;
        }
        rc = insert_ref(table, capacity, ref);
        if (rc != AMA10_JEPA_QUERY_OK) goto done;
    }
    if (observed_source_mask != q->source_modality_mask) {
        rc = AMA10_JEPA_QUERY_ERR_MODALITY;
        goto done;
    }
    if (q->horizon_unit != AMA10_JEPA_QUERY_HORIZON_NONE) {
        uint64_t target_start = q->target_origin[0];
        uint64_t gap;
        if (!has_same_modality_context || target_start < latest_context_boundary) {
            rc = AMA10_JEPA_QUERY_ERR_HORIZON;
            goto done;
        }
        gap = target_start - latest_context_boundary;
        if (gap != (uint64_t)q->horizon) {
            rc = AMA10_JEPA_QUERY_ERR_HORIZON;
            goto done;
        }
    }
    for (i = 0; i < target_count; ++i) {
        const ama10_jepa_token_ref_t *ref = &target_refs[i];
        if (!token_ref_valid_for_target(q, ref)) {
            rc = AMA10_JEPA_QUERY_ERR_TARGET_OUTSIDE;
            goto done;
        }
        rc = insert_ref(table, capacity, ref);
        if (rc != AMA10_JEPA_QUERY_OK) goto done;
    }
    rc = AMA10_JEPA_QUERY_OK;
done:
    free(table);
    return rc;
}

static ama10_jepa_target_query_t self_test_text_query(void) {
    ama10_jepa_target_query_t q;
    memset(&q, 0, sizeof(q));
    q.schema_version = AMA10_JEPA_QUERY_SCHEMA_VERSION;
    q.source_modality_mask = AMA10_JEPA_QUERY_MODALITY_BIT(AMA10_JEPA_QUERY_TEXT);
    q.target_modality = AMA10_JEPA_QUERY_TEXT;
    q.target_rank = 1u;
    q.horizon_unit = AMA10_JEPA_QUERY_HORIZON_TEXT_BYTE;
    q.source_extent[AMA10_JEPA_QUERY_TEXT][0] = 32u;
    q.target_extent[0] = 32u;
    q.target_origin[0] = 16u;
    q.target_size[0] = 8u;
    q.horizon = 4u;
    q.action_kind = AMA10_JEPA_QUERY_ACTION_NONE;
    return q;
}

static ama10_jepa_token_ref_t self_test_ref(uint8_t modality,
                                           uint32_t a, uint32_t b, uint32_t c) {
    ama10_jepa_token_ref_t ref;
    memset(&ref, 0, sizeof(ref));
    ref.modality = modality;
    ref.coordinate[0] = a;
    ref.coordinate[1] = b;
    ref.coordinate[2] = c;
    return ref;
}

int ama10_jepa_query_self_test(void) {
    ama10_jepa_target_query_t q = self_test_text_query();
    ama10_jepa_token_ref_t context[3], target[2];
    float features[AMA10_JEPA_QUERY_FEATURES];
    unsigned i, nonzero = 0u;
    int rc;

    context[0] = self_test_ref(AMA10_JEPA_QUERY_TEXT, 0u, 0u, 0u);
    context[1] = self_test_ref(AMA10_JEPA_QUERY_TEXT, 7u, 0u, 0u);
    context[2] = self_test_ref(AMA10_JEPA_QUERY_TEXT, 11u, 0u, 0u);
    target[0] = self_test_ref(AMA10_JEPA_QUERY_TEXT, 16u, 0u, 0u);
    target[1] = self_test_ref(AMA10_JEPA_QUERY_TEXT, 23u, 0u, 0u);
    if (ama10_jepa_target_query_validate(&q) != AMA10_JEPA_QUERY_OK ||
        ama10_jepa_target_query_encode(&q, features) != AMA10_JEPA_QUERY_OK ||
        ama10_jepa_target_pair_validate(&q, context, 3u, target, 2u) != AMA10_JEPA_QUERY_OK)
        return -1;
    q.horizon = 3u;
    if (ama10_jepa_target_pair_validate(&q, context, 3u, target, 2u) !=
        AMA10_JEPA_QUERY_ERR_HORIZON) return -22;
    q.horizon = 4u;
    for (i = 0; i < AMA10_JEPA_QUERY_FEATURES; ++i) {
        if (!isfinite(features[i])) return -2;
        if (features[i] != 0.0f) ++nonzero;
    }
    if (nonzero < 40u || features[0] != 1.0f || features[8] != 1.0f ||
        features[58] != 0.0f || features[62] != 0.0f ||
        features[63] != 1.0f) return -3;

    {
        ama10_jepa_target_query_t bad = q;
        bad.schema_version += 1u;
        if (ama10_jepa_target_query_validate(&bad) != AMA10_JEPA_QUERY_ERR_SCHEMA) return -4;
        bad = q; bad.target_origin[1] = 1u;
        if (ama10_jepa_target_query_validate(&bad) != AMA10_JEPA_QUERY_ERR_AXIS) return -5;
        bad = q; bad.target_origin[0] = UINT32_MAX;
        if (ama10_jepa_target_query_validate(&bad) != AMA10_JEPA_QUERY_ERR_REGION) return -6;
        bad = q; bad.target_extent[0] = UINT32_MAX;
        bad.source_extent[AMA10_JEPA_QUERY_TEXT][0] = UINT32_MAX;
        bad.target_origin[0] = UINT32_MAX - 2u; bad.target_size[0] = 5u;
        if (ama10_jepa_target_query_validate(&bad) != AMA10_JEPA_QUERY_ERR_REGION) return -19;
        bad = q; bad.source_extent[AMA10_JEPA_QUERY_IMAGE][0] = 4u;
        if (ama10_jepa_target_query_validate(&bad) != AMA10_JEPA_QUERY_ERR_AXIS) return -7;
        bad = q; bad.horizon_unit = AMA10_JEPA_QUERY_HORIZON_AUDIO_FRAME;
        if (ama10_jepa_target_query_validate(&bad) != AMA10_JEPA_QUERY_ERR_HORIZON) return -8;
        bad = q; bad.target_rank = 2u;
        if (ama10_jepa_target_query_validate(&bad) != AMA10_JEPA_QUERY_ERR_AXIS) return -23;
        bad = q; bad.action_kind = AMA10_JEPA_QUERY_ACTION_CONTINUOUS_VECTOR;
        bad.action_count = 1u; bad.action_values[0] = NAN;
        if (ama10_jepa_target_query_validate(&bad) != AMA10_JEPA_QUERY_ERR_ACTION) return -9;
        bad.action_values[0] = INFINITY;
        if (ama10_jepa_target_query_validate(&bad) != AMA10_JEPA_QUERY_ERR_ACTION) return -24;
        bad = q; bad.action_kind = AMA10_JEPA_QUERY_ACTION_DISCRETE_RESERVED;
        if (ama10_jepa_target_query_validate(&bad) != AMA10_JEPA_QUERY_ERR_ACTION) return -18;
    }

    {
        ama10_jepa_token_ref_t bad_context[3];
        memcpy(bad_context, context, sizeof(context));
        bad_context[2] = self_test_ref(AMA10_JEPA_QUERY_TEXT, 17u, 0u, 0u);
        if (ama10_jepa_target_pair_validate(&q, bad_context, 3u, target, 2u) !=
            AMA10_JEPA_QUERY_ERR_COORDINATE_OVERLAP) return -10;
        bad_context[2] = bad_context[1];
        if (ama10_jepa_target_pair_validate(&q, bad_context, 3u, target, 2u) !=
            AMA10_JEPA_QUERY_ERR_DUPLICATE) return -11;
    }
    {
        ama10_jepa_token_ref_t bad_target[2];
        bad_target[0] = target[0]; bad_target[1] = target[0];
        if (ama10_jepa_target_pair_validate(&q, context, 3u, bad_target, 2u) !=
            AMA10_JEPA_QUERY_ERR_DUPLICATE) return -12;
        bad_target[0] = target[0];
        bad_target[1] = self_test_ref(AMA10_JEPA_QUERY_TEXT, 24u, 0u, 0u);
        if (ama10_jepa_target_pair_validate(&q, context, 3u, bad_target, 2u) !=
            AMA10_JEPA_QUERY_ERR_TARGET_OUTSIDE) return -13;
        bad_target[1] = self_test_ref(AMA10_JEPA_QUERY_TEXT, 23u, 1u, 0u);
        if (ama10_jepa_target_pair_validate(&q, context, 3u, bad_target, 2u) !=
            AMA10_JEPA_QUERY_ERR_TARGET_OUTSIDE) return -14;
    }

    /* Cross-modal coordinates have separate units and do not collide. */
    {
        ama10_jepa_target_query_t image;
        ama10_jepa_token_ref_t image_context[2], image_target[1];
        memset(&image, 0, sizeof(image));
        image.schema_version = AMA10_JEPA_QUERY_SCHEMA_VERSION;
        image.source_modality_mask = AMA10_JEPA_QUERY_MODALITY_BIT(AMA10_JEPA_QUERY_TEXT) |
                                     AMA10_JEPA_QUERY_MODALITY_BIT(AMA10_JEPA_QUERY_IMAGE);
        image.target_modality = AMA10_JEPA_QUERY_IMAGE;
        image.target_rank = 2u;
        image.horizon_unit = AMA10_JEPA_QUERY_HORIZON_NONE;
        image.source_extent[AMA10_JEPA_QUERY_TEXT][0] = 8u;
        image.source_extent[AMA10_JEPA_QUERY_IMAGE][0] = 4u;
        image.source_extent[AMA10_JEPA_QUERY_IMAGE][1] = 4u;
        image.target_extent[0] = 4u; image.target_extent[1] = 4u;
        image.target_origin[0] = 1u; image.target_origin[1] = 1u;
        image.target_size[0] = 2u; image.target_size[1] = 2u;
        image_context[0] = self_test_ref(AMA10_JEPA_QUERY_TEXT, 1u, 0u, 0u);
        image_context[1] = self_test_ref(AMA10_JEPA_QUERY_IMAGE, 0u, 0u, 0u);
        image_target[0] = self_test_ref(AMA10_JEPA_QUERY_IMAGE, 1u, 1u, 0u);
        rc = ama10_jepa_target_pair_validate(&image, image_context, 2u, image_target, 1u);
        if (rc != AMA10_JEPA_QUERY_OK) return -15;
        /* A declared source modality must have at least one visible ref. */
        if (ama10_jepa_target_pair_validate(&image, image_context, 1u,
                                             image_target, 1u) !=
            AMA10_JEPA_QUERY_ERR_MODALITY) return -26;
        /* Same-modality source and target coordinates share one extent domain. */
        image.source_extent[AMA10_JEPA_QUERY_IMAGE][1] = 5u;
        if (ama10_jepa_target_query_validate(&image) != AMA10_JEPA_QUERY_ERR_AXIS)
            return -27;
    }

    {
        ama10_jepa_target_query_t audio, video;
        ama10_jepa_token_ref_t audio_context[1], audio_target[1];
        ama10_jepa_token_ref_t video_context[1], video_target[1];
        memset(&audio, 0, sizeof(audio));
        audio.schema_version = AMA10_JEPA_QUERY_SCHEMA_VERSION;
        audio.source_modality_mask = AMA10_JEPA_QUERY_MODALITY_BIT(AMA10_JEPA_QUERY_AUDIO);
        audio.target_modality = AMA10_JEPA_QUERY_AUDIO;
        audio.target_rank = 2u;
        audio.horizon_unit = AMA10_JEPA_QUERY_HORIZON_AUDIO_FRAME;
        audio.source_extent[AMA10_JEPA_QUERY_AUDIO][0] = 16u;
        audio.source_extent[AMA10_JEPA_QUERY_AUDIO][1] = 80u;
        audio.target_extent[0] = 16u; audio.target_extent[1] = 80u;
        audio.target_origin[0] = 8u; audio.target_origin[1] = 32u;
        audio.target_size[0] = 4u; audio.target_size[1] = 16u;
        audio.horizon = 4u;
        audio_context[0] = self_test_ref(AMA10_JEPA_QUERY_AUDIO, 3u, 32u, 0u);
        audio_target[0] = self_test_ref(AMA10_JEPA_QUERY_AUDIO, 8u, 32u, 0u);
        if (ama10_jepa_target_pair_validate(&audio, audio_context, 1u,
                                             audio_target, 1u) != AMA10_JEPA_QUERY_OK)
            return -20;

        memset(&video, 0, sizeof(video));
        video.schema_version = AMA10_JEPA_QUERY_SCHEMA_VERSION;
        video.source_modality_mask = AMA10_JEPA_QUERY_MODALITY_BIT(AMA10_JEPA_QUERY_VIDEO);
        video.target_modality = AMA10_JEPA_QUERY_VIDEO;
        video.target_rank = 3u;
        video.horizon_unit = AMA10_JEPA_QUERY_HORIZON_VIDEO_FRAME;
        video.source_extent[AMA10_JEPA_QUERY_VIDEO][0] = 8u;
        video.source_extent[AMA10_JEPA_QUERY_VIDEO][1] = 4u;
        video.source_extent[AMA10_JEPA_QUERY_VIDEO][2] = 4u;
        video.target_extent[0] = 8u; video.target_extent[1] = 4u; video.target_extent[2] = 4u;
        video.target_origin[0] = 4u; video.target_origin[1] = 1u; video.target_origin[2] = 1u;
        video.target_size[0] = 2u; video.target_size[1] = 2u; video.target_size[2] = 2u;
        video.horizon = 3u;
        video_context[0] = self_test_ref(AMA10_JEPA_QUERY_VIDEO, 0u, 1u, 1u);
        video_target[0] = self_test_ref(AMA10_JEPA_QUERY_VIDEO, 4u, 1u, 1u);
        if (ama10_jepa_target_pair_validate(&video, video_context, 1u,
                                             video_target, 1u) != AMA10_JEPA_QUERY_OK)
            return -21;
    }

    /* Exercise the v1 typed continuous action feature path. */
    q.action_kind = AMA10_JEPA_QUERY_ACTION_CONTINUOUS_VECTOR;
    q.action_count = 2u;
    q.action_values[0] = 0.25f;
    q.action_values[1] = -0.5f;
    if (ama10_jepa_target_query_encode(&q, features) != AMA10_JEPA_QUERY_OK ||
        features[16] != 0.0f || features[17] != 1.0f ||
        features[58] != 0.25f || features[59] != -0.5f ||
        features[62] != 0.5f) return -16;
    if (ama10_jepa_target_pair_validate(&q, context,
            (size_t)AMA10_JEPA_QUERY_MAX_PAIR_REFS, target, 1u) !=
        AMA10_JEPA_QUERY_ERR_PAIR_SIZE) return -25;
    return 0;
}
