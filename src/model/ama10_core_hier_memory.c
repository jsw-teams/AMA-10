#include "ama10_core_hier_memory.h"

#include <math.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

#define HM_CW AMA10_CORE_WIDTH
#define HM_MW AMA10_CORE_HM_WIDTH
#define HM_RECENT AMA10_CORE_HM_RECENT_CELLS
#define HM_LEVELS AMA10_CORE_HM_LEVELS
#define HM_PER_LEVEL AMA10_CORE_HM_PER_LEVEL
#define HM_MAX_READS (HM_RECENT + HM_LEVELS * HM_PER_LEVEL)
#define HM_SCALE (1.0f / 11.313708498984761f)

_Static_assert(sizeof(float) == 4u, "hierarchical memory requires FP32");
_Static_assert(sizeof(ama10_core_hier_memory_state_t) <= UINT32_MAX,
               "hierarchical memory state must fit schema byte count");
_Static_assert(sizeof(ama10_core_hier_memory_aux_t) <= UINT32_MAX,
               "hierarchical memory aux must fit schema byte count");
_Static_assert(sizeof(ama10_core_hier_page_span_t) == 24u,
               "OpenCL page span layout must stay three uint64 fields");

typedef struct {
    uint32_t kind; /* 0 = recent, 1 = dyadic */
    uint32_t level;
    uint32_t slot;
} hm_read_ref_t;

typedef struct {
    float query[HM_MW];
    float key[HM_MW];
    float value[HM_MW];
    float read[HM_MW];
    float score[HM_MAX_READS];
    float probability[HM_MAX_READS];
    hm_read_ref_t ref[HM_MAX_READS];
    uint32_t read_count;
} hm_cell_tape_t;

static int hm_mul_size(size_t a, size_t b, size_t *out) {
    if (!out || (b && a > SIZE_MAX / b)) return -1;
    *out = a * b;
    return 0;
}

static int hm_floats_finite(const float *values, size_t count) {
    if (!values && count) return 0;
    for (size_t i = 0u; i < count; ++i)
        if (!isfinite(values[i])) return 0;
    return 1;
}

static uint64_t hm_bytes_are_zero(const void *data, size_t bytes) {
    const uint8_t *p = (const uint8_t *)data;
    uint8_t v = 0u;
    if (!data) return 0u;
    for (size_t i = 0u; i < bytes; ++i) v |= p[i];
    return v == 0u;
}

static float hm_sigmoid(float x) {
    if (x >= 0.0f) return 1.0f / (1.0f + expf(-x));
    {
        float e = expf(x);
        return e / (1.0f + e);
    }
}

static uint64_t hm_rng_next(uint64_t *state) {
    uint64_t x = *state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    return x * UINT64_C(2685821657736338717);
}

static float hm_rng_uniform(uint64_t *state, float scale) {
    uint32_t bits = (uint32_t)(hm_rng_next(state) >> 40);
    float u = (float)bits * (1.0f / 16777216.0f);
    return (2.0f * u - 1.0f) * scale;
}

static int hm_params_valid(const ama10_core_hier_memory_params_t *params) {
    return params &&
        hm_floats_finite(&params->query[0][0], HM_MW * HM_CW) &&
        hm_floats_finite(&params->key[0][0], HM_MW * HM_CW) &&
        hm_floats_finite(&params->value[0][0], HM_MW * HM_CW) &&
        hm_floats_finite(&params->output[0][0], HM_CW * HM_MW) &&
        hm_floats_finite(params->merge_decay_logit, HM_CW);
}

static int hm_page_spans_valid(
    const ama10_core_hier_memory_state_t *state, uint64_t cell_offset,
    uint32_t cell_count, const ama10_core_hier_page_span_t *spans,
    uint32_t page_count) {
    uint64_t stream_end, prior_end = 0u;
    if (!state || !cell_count || (page_count && !spans) ||
        cell_offset > UINT64_MAX - cell_count) return 0;
    stream_end = cell_offset + cell_count;
    if ((uint64_t)page_count > (uint64_t)cell_count + 1u ||
        state->next_cell_ordinal != cell_offset ||
        state->next_supercell_ordinal > UINT64_MAX - page_count) return 0;
    for (uint32_t p = 0u; p < page_count; ++p) {
        uint64_t end;
        if (!spans[p].cell_count ||
            spans[p].first_cell_ordinal >
                UINT64_MAX - spans[p].cell_count ||
            spans[p].page_ordinal != state->next_supercell_ordinal + p)
            return 0;
        end = spans[p].first_cell_ordinal + spans[p].cell_count;
        if ((end < cell_offset || (end == cell_offset && p != 0u)) ||
            end > stream_end ||
            (p && spans[p].first_cell_ordinal < prior_end)) return 0;
        prior_end = end;
    }
    return 1;
}

static int hm_host_args_valid(
    const ama10_core_hier_memory_params_t *params,
    const ama10_core_hier_memory_state_t *state, uint64_t cell_offset,
    const float *cells, uint32_t cell_count,
    const ama10_core_hier_page_span_t *page_spans,
    const float *page_features, uint32_t page_count, const float *outputs) {
    size_t cell_values, page_values;
    return hm_params_valid(params) &&
        ama10_core_hier_memory_state_validate(state) == 0 && cells && outputs &&
        (!page_count || page_features) &&
        hm_page_spans_valid(state, cell_offset, cell_count, page_spans,
                            page_count) &&
        hm_mul_size(cell_count, HM_CW, &cell_values) == 0 &&
        hm_mul_size(page_count, HM_CW, &page_values) == 0 &&
        cell_values <= SIZE_MAX / sizeof(float) &&
        page_values <= SIZE_MAX / sizeof(float) &&
        hm_floats_finite(cells, cell_values) &&
        hm_floats_finite(page_features, page_values);
}

static void hm_project(const float *weights, const float *input,
                       float *output, uint32_t output_width,
                       uint32_t input_width) {
    for (uint32_t o = 0u; o < output_width; ++o) {
        const float *row = weights + (size_t)o * input_width;
        float sum = 0.0f;
        for (uint32_t i = 0u; i < input_width; ++i)
            sum += row[i] * input[i];
        output[o] = sum;
    }
}

static void hm_ring_write_recent(ama10_core_hier_memory_state_t *state,
                                 const float *key, const float *value) {
    uint32_t slot = state->recent_head;
    memcpy(state->recent_key[slot], key, HM_MW * sizeof(float));
    memcpy(state->recent_value[slot], value, HM_MW * sizeof(float));
    state->recent_head = (slot + 1u) % HM_RECENT;
    if (state->recent_count < HM_RECENT) ++state->recent_count;
}

static void hm_ring_write_dyadic(
    ama10_core_hier_memory_state_t *state, uint32_t level,
    const float *summary, const ama10_core_hier_memory_params_t *params) {
    uint32_t slot = state->dyadic_head[level];
    hm_project(&params->key[0][0], summary, state->dyadic_key[level][slot],
               HM_MW, HM_CW);
    hm_project(&params->value[0][0], summary,
               state->dyadic_value[level][slot], HM_MW, HM_CW);
    state->dyadic_head[level] = (slot + 1u) % HM_PER_LEVEL;
    if (state->dyadic_count[level] < HM_PER_LEVEL)
        ++state->dyadic_count[level];
}

static int hm_merge_page(ama10_core_hier_memory_state_t *state,
                         const ama10_core_hier_memory_params_t *params,
                         const float *page_feature) {
    float merged[HM_CW];
    const float *input = page_feature;
    hm_ring_write_dyadic(state, 0u, input, params);
    for (uint32_t level = 1u; level < HM_LEVELS; ++level) {
        uint64_t expected = UINT64_C(1) << (level - 1u);
        if (!state->block_page_count[level]) {
            memcpy(state->open_block[level], input, HM_CW * sizeof(float));
            state->block_page_count[level] = expected;
            break;
        }
        if (state->block_page_count[level] != expected) return -1;
        for (uint32_t d = 0u; d < HM_CW; ++d) {
            float decay = hm_sigmoid(params->merge_decay_logit[d]);
            merged[d] = decay * state->open_block[level][d] +
                        (1.0f - decay) * input[d];
        }
        state->block_page_count[level] = 0u;
        memset(state->open_block[level], 0, HM_CW * sizeof(float));
        hm_ring_write_dyadic(state, level, merged, params);
        input = merged;
    }
    ++state->next_supercell_ordinal;
    return 0;
}

static uint32_t hm_collect_reads(
    const ama10_core_hier_memory_state_t *state,
    const ama10_core_hier_memory_params_t *params,
    const float *query, hm_cell_tape_t *tape) {
    uint32_t n = 0u;
    float max_score = -INFINITY, total = 0.0f;
    for (uint32_t r = 0u; r < state->recent_count; ++r) {
        uint32_t slot = (state->recent_head + HM_RECENT -
                         state->recent_count + r) % HM_RECENT;
        float score = 0.0f;
        for (uint32_t d = 0u; d < HM_MW; ++d)
            score += query[d] * state->recent_key[slot][d];
        score *= HM_SCALE;
        tape->score[n] = score;
        tape->ref[n].kind = 0u;
        tape->ref[n].level = 0u;
        tape->ref[n].slot = slot;
        if (score > max_score) max_score = score;
        ++n;
    }
    for (uint32_t l = 0u; l < HM_LEVELS; ++l) {
        for (uint32_t r = 0u; r < state->dyadic_count[l]; ++r) {
            uint32_t slot = (state->dyadic_head[l] + HM_PER_LEVEL -
                             state->dyadic_count[l] + r) % HM_PER_LEVEL;
            float score = 0.0f;
            for (uint32_t d = 0u; d < HM_MW; ++d)
                score += query[d] * state->dyadic_key[l][slot][d];
            score *= HM_SCALE;
            tape->score[n] = score;
            tape->ref[n].kind = 1u;
            tape->ref[n].level = l;
            tape->ref[n].slot = slot;
            if (score > max_score) max_score = score;
            ++n;
        }
    }
    memset(tape->read, 0, HM_MW * sizeof(float));
    for (uint32_t r = 0u; r < n; ++r) {
        float p = expf(tape->score[r] - max_score);
        tape->probability[r] = p;
        total += p;
    }
    if (n && (!(total > 0.0f) || !isfinite(total))) return UINT32_MAX;
    for (uint32_t r = 0u; r < n; ++r) {
        const hm_read_ref_t *ref = &tape->ref[r];
        float p = tape->probability[r] / total;
        const float *v = ref->kind
            ? state->dyadic_value[ref->level][ref->slot]
            : state->recent_value[ref->slot];
        tape->probability[r] = p;
        for (uint32_t d = 0u; d < HM_MW; ++d)
            tape->read[d] += p * v[d];
    }
    tape->read_count = n;
    (void)params;
    return n;
}

static int hm_forward_step(
    const ama10_core_hier_memory_params_t *params,
    ama10_core_hier_memory_state_t *state, const float *cell,
    float *fused, const float *page_feature, int page_closed) {
    hm_cell_tape_t tape;
    hm_project(&params->query[0][0], cell, tape.query, HM_MW, HM_CW);
    hm_project(&params->key[0][0], cell, tape.key, HM_MW, HM_CW);
    hm_project(&params->value[0][0], cell, tape.value, HM_MW, HM_CW);
    if (hm_collect_reads(state, params, tape.query, &tape) == UINT32_MAX)
        return -1;
    for (uint32_t d = 0u; d < HM_CW; ++d) {
        float y = cell[d];
        const float *row = params->output[d];
        for (uint32_t j = 0u; j < HM_MW; ++j)
            y += row[j] * tape.read[j];
        fused[d] = y;
    }
    hm_ring_write_recent(state, tape.key, tape.value);
    ++state->next_cell_ordinal;
    if (page_closed) {
        if (!page_feature || hm_merge_page(state, params, page_feature) != 0)
            return -2;
    }
    return 0;
}

static int hm_forward_impl(
    const ama10_core_hier_memory_params_t *params,
    ama10_core_hier_memory_state_t *state, uint64_t cell_offset,
    const float *cells, uint32_t cell_count,
    const ama10_core_hier_page_span_t *page_spans,
    const float *page_features, uint32_t page_count, float *out_fused_cells) {
    uint32_t page_cursor = 0u;
    if (page_cursor < page_count &&
        page_spans[page_cursor].first_cell_ordinal +
            page_spans[page_cursor].cell_count == cell_offset) {
        if (hm_merge_page(state, params,
                page_features + (size_t)page_cursor * HM_CW) != 0) return -1;
        ++page_cursor;
    }
    for (uint32_t t = 0u; t < cell_count; ++t) {
        uint64_t cell_ordinal = cell_offset + t;
        int closes_page = 0;
        if (page_cursor < page_count) {
            const ama10_core_hier_page_span_t *p = &page_spans[page_cursor];
            closes_page = p->first_cell_ordinal + p->cell_count ==
                          cell_ordinal + 1u;
        }
        if (hm_forward_step(params, state,
                cells + (size_t)t * HM_CW,
                out_fused_cells + (size_t)t * HM_CW,
                closes_page ? page_features + (size_t)page_cursor * HM_CW : NULL,
                closes_page) != 0) return -2;
        if (closes_page) ++page_cursor;
    }
    return page_cursor == page_count ? 0 : -3;
}

void ama10_core_hier_memory_state_reset(
    ama10_core_hier_memory_state_t *state,
    uint64_t cell_ordinal, uint64_t supercell_ordinal) {
    if (!state) return;
    memset(state, 0, sizeof(*state));
    state->schema_version = AMA10_CORE_HM_STATE_SCHEMA;
    state->payload_bytes = (uint32_t)sizeof(*state);
    state->next_cell_ordinal = cell_ordinal;
    state->next_supercell_ordinal = supercell_ordinal;
}

int ama10_core_hier_memory_state_validate(
    const ama10_core_hier_memory_state_t *state) {
    if (!state || state->schema_version != AMA10_CORE_HM_STATE_SCHEMA ||
        state->payload_bytes != sizeof(*state) ||
        state->recent_head >= HM_RECENT || state->recent_count > HM_RECENT ||
        !hm_floats_finite(&state->recent_key[0][0], HM_RECENT * HM_MW) ||
        !hm_floats_finite(&state->recent_value[0][0], HM_RECENT * HM_MW) ||
        !hm_floats_finite(&state->dyadic_key[0][0][0],
                          HM_LEVELS * HM_PER_LEVEL * HM_MW) ||
        !hm_floats_finite(&state->dyadic_value[0][0][0],
                          HM_LEVELS * HM_PER_LEVEL * HM_MW) ||
        !hm_floats_finite(&state->open_block[0][0], HM_LEVELS * HM_CW))
        return -1;
    for (uint32_t l = 0u; l < HM_LEVELS; ++l) {
        uint64_t expected = l ? UINT64_C(1) << (l - 1u) : 0u;
        if (state->dyadic_head[l] >= HM_PER_LEVEL ||
            state->dyadic_count[l] > HM_PER_LEVEL ||
            (state->block_page_count[l] != 0u &&
             (l == 0u || state->block_page_count[l] != expected))) return -2;
    }
    return 0;
}

void ama10_core_hier_memory_aux_reset(
    ama10_core_hier_memory_aux_t *aux) {
    if (!aux) return;
    memset(aux, 0, sizeof(*aux));
    aux->schema_version = AMA10_CORE_HM_AUX_SCHEMA;
    aux->payload_bytes = (uint32_t)sizeof(*aux);
}

int ama10_core_hier_memory_aux_validate(
    const ama10_core_hier_memory_aux_t *aux) {
    if (!aux) return -1;
    if (hm_bytes_are_zero(aux, sizeof(*aux))) return 0;
    if (aux->schema_version != AMA10_CORE_HM_AUX_SCHEMA ||
        aux->payload_bytes != sizeof(*aux) ||
        !hm_floats_finite(&aux->d_recent_key[0][0], HM_RECENT * HM_MW) ||
        !hm_floats_finite(&aux->d_recent_value[0][0], HM_RECENT * HM_MW) ||
        !hm_floats_finite(&aux->d_dyadic_key[0][0][0],
                          HM_LEVELS * HM_PER_LEVEL * HM_MW) ||
        !hm_floats_finite(&aux->d_dyadic_value[0][0][0],
                          HM_LEVELS * HM_PER_LEVEL * HM_MW) ||
        !hm_floats_finite(&aux->d_open_block[0][0], HM_LEVELS * HM_CW))
        return -2;
    return 0;
}

void ama10_core_hier_memory_params_default(
    ama10_core_hier_memory_params_t *params, uint64_t seed) {
    if (!params) return;
    if (!seed) seed = UINT64_C(0x6a09e667f3bcc909);
    for (uint32_t o = 0u; o < HM_MW; ++o)
        for (uint32_t i = 0u; i < HM_CW; ++i) {
            params->query[o][i] = hm_rng_uniform(&seed, 0.03125f);
            params->key[o][i] = hm_rng_uniform(&seed, 0.03125f);
            params->value[o][i] = hm_rng_uniform(&seed, 0.03125f);
        }
    for (uint32_t o = 0u; o < HM_CW; ++o) {
        for (uint32_t i = 0u; i < HM_MW; ++i)
            params->output[o][i] = hm_rng_uniform(&seed, 0.03125f);
        params->merge_decay_logit[o] = 0.0f;
    }
}

int ama10_core_hier_memory_forward_cpu(
    const ama10_core_hier_memory_params_t *params,
    ama10_core_hier_memory_state_t *state, uint64_t cell_offset,
    const float *cells, uint32_t cell_count,
    const ama10_core_hier_page_span_t *page_spans,
    const float *page_features, uint32_t page_count,
    float *out_fused_cells) {
    ama10_core_hier_memory_state_t staged;
    size_t output_values;
    if (!hm_host_args_valid(params, state, cell_offset, cells, cell_count,
            page_spans, page_features, page_count, out_fused_cells) ||
        hm_mul_size(cell_count, HM_CW, &output_values) != 0) return -1;
    staged = *state;
    if (hm_forward_impl(params, &staged, cell_offset, cells, cell_count,
            page_spans, page_features, page_count, out_fused_cells) != 0 ||
        ama10_core_hier_memory_state_validate(&staged) != 0 ||
        !hm_floats_finite(out_fused_cells, output_values)) return -2;
    *state = staged;
    return 0;
}

static void hm_cell_tape_from_state(
    const ama10_core_hier_memory_params_t *params,
    const ama10_core_hier_memory_state_t *state, const float *cell,
    hm_cell_tape_t *tape) {
    hm_project(&params->query[0][0], cell, tape->query, HM_MW, HM_CW);
    hm_project(&params->key[0][0], cell, tape->key, HM_MW, HM_CW);
    hm_project(&params->value[0][0], cell, tape->value, HM_MW, HM_CW);
    (void)hm_collect_reads(state, params, tape->query, tape);
}

static void hm_project_vjp(const float *weights, const float *input,
                           const float *d_output, float *d_input,
                           float *d_weights, uint32_t output_width,
                           uint32_t input_width) {
    for (uint32_t o = 0u; o < output_width; ++o) {
        const float g = d_output[o];
        const size_t row = (size_t)o * input_width;
        for (uint32_t i = 0u; i < input_width; ++i) {
            d_weights[row + i] += g * input[i];
            d_input[i] += weights[row + i] * g;
        }
    }
}

static float *hm_aux_key(ama10_core_hier_memory_aux_t *aux,
                         const hm_read_ref_t *ref) {
    return ref->kind ? aux->d_dyadic_key[ref->level][ref->slot]
                     : aux->d_recent_key[ref->slot];
}

static float *hm_aux_value(ama10_core_hier_memory_aux_t *aux,
                           const hm_read_ref_t *ref) {
    return ref->kind ? aux->d_dyadic_value[ref->level][ref->slot]
                     : aux->d_recent_value[ref->slot];
}

static const float *hm_state_key(
    const ama10_core_hier_memory_state_t *state,
    const hm_read_ref_t *ref) {
    return ref->kind ? state->dyadic_key[ref->level][ref->slot]
                     : state->recent_key[ref->slot];
}

static const float *hm_state_value(
    const ama10_core_hier_memory_state_t *state,
    const hm_read_ref_t *ref) {
    return ref->kind ? state->dyadic_value[ref->level][ref->slot]
                     : state->recent_value[ref->slot];
}

static void hm_vjp_dyadic_insert(
    const ama10_core_hier_memory_params_t *params,
    const ama10_core_hier_memory_state_t *state_before,
    ama10_core_hier_memory_aux_t *aux,
    ama10_core_hier_memory_gradient_t *gradient,
    uint32_t level, const float *summary, float *d_summary) {
    uint32_t slot = state_before->dyadic_head[level];
    float *dk = aux->d_dyadic_key[level][slot];
    float *dv = aux->d_dyadic_value[level][slot];
    memset(d_summary, 0, HM_CW * sizeof(float));
    hm_project_vjp(&params->key[0][0], summary, dk, d_summary,
                   &gradient->key[0][0], HM_MW, HM_CW);
    hm_project_vjp(&params->value[0][0], summary, dv, d_summary,
                   &gradient->value[0][0], HM_MW, HM_CW);
    memset(dk, 0, HM_MW * sizeof(float));
    memset(dv, 0, HM_MW * sizeof(float));
}

static int hm_page_vjp(
    const ama10_core_hier_memory_params_t *params,
    const ama10_core_hier_memory_state_t *state_before_page,
    const float *page_feature, ama10_core_hier_memory_aux_t *aux,
    ama10_core_hier_memory_gradient_t *gradient,
    float *d_page_feature) {
    float input[HM_CW], merge_input[HM_LEVELS][HM_CW];
    float merge_output[HM_LEVELS][HM_CW];
    float carry[HM_CW], d_summary[HM_CW];
    uint32_t merged_levels = 0u;
    memcpy(input, page_feature, sizeof(input));
    memcpy(merge_input[0], input, sizeof(input));
    for (uint32_t level = 1u; level < HM_LEVELS; ++level) {
        if (!state_before_page->block_page_count[level]) break;
        if (state_before_page->block_page_count[level] !=
                (UINT64_C(1) << (level - 1u))) return -1;
        memcpy(merge_input[level], input, sizeof(input));
        for (uint32_t d = 0u; d < HM_CW; ++d) {
            float decay = hm_sigmoid(params->merge_decay_logit[d]);
            float old = state_before_page->open_block[level][d];
            float merged = decay * old + (1.0f - decay) * input[d];
            merge_output[level][d] = merged;
            input[d] = merged;
        }
        ++merged_levels;
    }

    memset(d_page_feature, 0, HM_CW * sizeof(float));
    memset(carry, 0, sizeof(carry));
    if (merged_levels + 1u < HM_LEVELS) {
        uint32_t stored_level = merged_levels + 1u;
        for (uint32_t d = 0u; d < HM_CW; ++d) {
            carry[d] = aux->d_open_block[stored_level][d];
            aux->d_open_block[stored_level][d] = 0.0f;
        }
    }
    for (uint32_t rev = merged_levels; rev > 0u; --rev) {
        uint32_t level = rev;
        uint32_t slot = state_before_page->dyadic_head[level];
        float *dk = aux->d_dyadic_key[level][slot];
        float *dv = aux->d_dyadic_value[level][slot];
        float *old_open_grad = aux->d_open_block[level];
        memcpy(d_summary, carry, sizeof(d_summary));
        hm_project_vjp(&params->key[0][0], merge_output[level], dk,
                       d_summary, &gradient->key[0][0], HM_MW, HM_CW);
        hm_project_vjp(&params->value[0][0], merge_output[level], dv,
                       d_summary, &gradient->value[0][0], HM_MW, HM_CW);
        memset(dk, 0, HM_MW * sizeof(float));
        memset(dv, 0, HM_MW * sizeof(float));
        for (uint32_t d = 0u; d < HM_CW; ++d) {
            float decay = hm_sigmoid(params->merge_decay_logit[d]);
            float incoming = d_summary[d];
            float prior = state_before_page->open_block[level][d];
            float current = merge_input[level][d];
            gradient->merge_decay_logit[d] +=
                incoming * (prior - current) * decay * (1.0f - decay);
            old_open_grad[d] = decay * incoming;
            d_summary[d] = (1.0f - decay) * incoming;
        }
        memcpy(carry, d_summary, sizeof(carry));
    }
    if (merged_levels == 0u) {
        for (uint32_t d = 0u; d < HM_CW; ++d) {
            carry[d] = aux->d_open_block[1][d];
            aux->d_open_block[1][d] = 0.0f;
        }
    }
    for (uint32_t d = 0u; d < HM_CW; ++d)
        d_page_feature[d] += carry[d];
    hm_vjp_dyadic_insert(params, state_before_page, aux, gradient, 0u,
                         page_feature, d_summary);
    for (uint32_t d = 0u; d < HM_CW; ++d)
        d_page_feature[d] += d_summary[d];
    return hm_floats_finite(d_page_feature, HM_CW) ? 0 : -2;
}

int ama10_core_hier_memory_backward_cpu(
    const ama10_core_hier_memory_params_t *params,
    const ama10_core_hier_memory_state_t *initial_state,
    uint64_t cell_offset, const float *cells, uint32_t cell_count,
    const ama10_core_hier_page_span_t *page_spans,
    const float *page_features, uint32_t page_count,
    const float *d_fused_cells,
    const ama10_core_hier_memory_aux_t *future_aux,
    float *d_cells, float *d_page_features,
    ama10_core_hier_memory_aux_t *initial_aux,
    ama10_core_hier_memory_gradient_t *parameter_gradient) {
    ama10_core_hier_memory_state_t *replay = NULL;
    ama10_core_hier_memory_aux_t *work_aux = NULL;
    ama10_core_hier_memory_gradient_t *work_gradient = NULL;
    float *replay_outputs = NULL;
    size_t cell_values, page_values, dbytes;
    int rc = -1;
    if (!hm_params_valid(params) ||
        ama10_core_hier_memory_state_validate(initial_state) != 0 ||
        !cells || !cell_count || !d_fused_cells || !d_cells ||
        (page_count && (!page_spans || !page_features || !d_page_features)) ||
        !hm_page_spans_valid(initial_state, cell_offset, cell_count,
                             page_spans, page_count) ||
        !d_fused_cells || !initial_aux || !parameter_gradient ||
        (future_aux && ama10_core_hier_memory_aux_validate(future_aux) != 0) ||
        hm_mul_size(cell_count, HM_CW, &cell_values) != 0 ||
        hm_mul_size(page_count, HM_CW, &page_values) != 0 ||
        !hm_floats_finite(cells, cell_values) ||
        !hm_floats_finite(page_features, page_values) ||
        !hm_floats_finite(d_fused_cells, cell_values)) return -1;
    replay = (ama10_core_hier_memory_state_t *)malloc(sizeof(*replay));
    work_aux = (ama10_core_hier_memory_aux_t *)malloc(sizeof(*work_aux));
    work_gradient = (ama10_core_hier_memory_gradient_t *)calloc(
        1u, sizeof(*work_gradient));
    if (!replay || !work_aux || !work_gradient) {
        rc = -2;
        goto cleanup;
    }
    if (future_aux && !hm_bytes_are_zero(future_aux, sizeof(*future_aux)))
        *work_aux = *future_aux;
    else
        ama10_core_hier_memory_aux_reset(work_aux);
    memset(d_cells, 0, cell_values * sizeof(float));
    if (page_values && d_page_features)
        memset(d_page_features, 0, page_values * sizeof(float));
    else if (page_count) {
        rc = -1;
        goto cleanup;
    }
    if (hm_mul_size(cell_values, sizeof(float), &dbytes) != 0) {
        rc = -2;
        goto cleanup;
    }
    replay_outputs = (float *)malloc(dbytes);
    if (!replay_outputs) {
        rc = -2;
        goto cleanup;
    }

    for (uint32_t reverse = cell_count; reverse > 0u; --reverse) {
        uint32_t t = reverse - 1u;
        uint64_t ordinal = cell_offset + t;
        uint32_t prefix_pages = 0u;
        int closes_page = 0;
        const float *cell = cells + (size_t)t * HM_CW;
        const float *page_feature = NULL;
        hm_cell_tape_t tape;
        float d_query[HM_MW] = { 0.0f };
        float d_read[HM_MW] = { 0.0f };
        float d_current_key[HM_MW];
        float d_current_value[HM_MW];

        for (uint32_t p = 0u; p < page_count; ++p) {
            uint64_t end = page_spans[p].first_cell_ordinal +
                           page_spans[p].cell_count;
            if (end <= ordinal) ++prefix_pages;
            if (end == ordinal + 1u) {
                closes_page = 1;
                page_feature = page_features + (size_t)p * HM_CW;
            }
        }
        *replay = *initial_state;
        if (hm_forward_impl(params, replay, cell_offset, cells, t,
                page_spans, page_features, prefix_pages, replay_outputs) != 0) {
            rc = -3;
            goto cleanup;
        }
        hm_cell_tape_from_state(params, replay, cell, &tape);

        if (closes_page && hm_page_vjp(params, replay, page_feature,
                work_aux, work_gradient,
                d_page_features + (size_t)(prefix_pages) * HM_CW) != 0) {
            rc = -4;
            goto cleanup;
        }

        {
            uint32_t slot = replay->recent_head;
            memcpy(d_current_key, work_aux->d_recent_key[slot],
                   HM_MW * sizeof(float));
            memcpy(d_current_value, work_aux->d_recent_value[slot],
                   HM_MW * sizeof(float));
            memset(work_aux->d_recent_key[slot], 0, HM_MW * sizeof(float));
            memset(work_aux->d_recent_value[slot], 0, HM_MW * sizeof(float));
        }

        for (uint32_t j = 0u; j < HM_MW; ++j) {
            for (uint32_t d = 0u; d < HM_CW; ++d) {
                float g = d_fused_cells[(size_t)t * HM_CW + d];
                d_read[j] += params->output[d][j] * g;
                ((float *)&work_gradient->output[0][0])[
                    (size_t)d * HM_MW + j] += g * tape.read[j];
            }
        }

        {
            float expected_score_grad[HM_MAX_READS];
            float mean_score_grad = 0.0f;
            for (uint32_t r = 0u; r < tape.read_count; ++r) {
                const hm_read_ref_t *ref = &tape.ref[r];
                const float *key = hm_state_key(replay, ref);
                const float *value = hm_state_value(replay, ref);
                float gv = 0.0f;
                for (uint32_t j = 0u; j < HM_MW; ++j)
                    gv += d_read[j] * value[j];
                expected_score_grad[r] = tape.probability[r] * gv;
                mean_score_grad += expected_score_grad[r];
                for (uint32_t j = 0u; j < HM_MW; ++j)
                    hm_aux_value(work_aux, ref)[j] +=
                        tape.probability[r] * d_read[j];
                (void)key;
            }
            for (uint32_t r = 0u; r < tape.read_count; ++r) {
                const hm_read_ref_t *ref = &tape.ref[r];
                const float *key = hm_state_key(replay, ref);
                float ds = expected_score_grad[r] -
                    tape.probability[r] * mean_score_grad;
                float *dkey = hm_aux_key(work_aux, ref);
                for (uint32_t j = 0u; j < HM_MW; ++j) {
                    d_query[j] += ds * key[j] * HM_SCALE;
                    dkey[j] += ds * tape.query[j] * HM_SCALE;
                }
            }
        }

        hm_project_vjp(&params->query[0][0], cell, d_query,
            d_cells + (size_t)t * HM_CW,
            &work_gradient->query[0][0], HM_MW, HM_CW);
        hm_project_vjp(&params->key[0][0], cell, d_current_key,
            d_cells + (size_t)t * HM_CW,
            &work_gradient->key[0][0], HM_MW, HM_CW);
        hm_project_vjp(&params->value[0][0], cell, d_current_value,
            d_cells + (size_t)t * HM_CW,
            &work_gradient->value[0][0], HM_MW, HM_CW);
        for (uint32_t d = 0u; d < HM_CW; ++d)
            d_cells[(size_t)t * HM_CW + d] +=
                d_fused_cells[(size_t)t * HM_CW + d];
    }
    if (page_count && page_spans[0].first_cell_ordinal +
            page_spans[0].cell_count == cell_offset) {
        if (hm_page_vjp(params, initial_state, page_features, work_aux,
                work_gradient, d_page_features) != 0) {
            rc = -4;
            goto cleanup;
        }
    }
    work_aux->schema_version = AMA10_CORE_HM_AUX_SCHEMA;
    work_aux->payload_bytes = (uint32_t)sizeof(*work_aux);
    if (ama10_core_hier_memory_aux_validate(work_aux) != 0 ||
        !hm_floats_finite(d_cells, cell_values) ||
        !hm_floats_finite(d_page_features, page_values) ||
        !hm_floats_finite(&work_gradient->query[0][0], HM_MW * HM_CW) ||
        !hm_floats_finite(&work_gradient->key[0][0], HM_MW * HM_CW) ||
        !hm_floats_finite(&work_gradient->value[0][0], HM_MW * HM_CW) ||
        !hm_floats_finite(&work_gradient->output[0][0], HM_CW * HM_MW) ||
        !hm_floats_finite(work_gradient->merge_decay_logit, HM_CW)) {
        rc = -5;
        goto cleanup;
    }
    *initial_aux = *work_aux;
    *parameter_gradient = *work_gradient;
    rc = 0;
cleanup:
    free(replay_outputs);
    free(replay);
    free(work_aux);
    free(work_gradient);
    return rc;
}


static const char hm_opencl_source[] =
"#define C 1024u\n#define M 128u\n#define WG 128u\n#define R 64u\n"
"#define L 12u\n#define S 16u\n#define MAXR 256u\n"
"#define SCALE (1.0f/11.313708498984761f)\n"
"typedef struct{ulong first_cell_ordinal;ulong cell_count;ulong page_ordinal;} HMPage;\n"
"inline float hm_sig(float x){return x>=0.0f?1.0f/(1.0f+exp(-x)):exp(x)/(1.0f+exp(x));}\n"
"inline void hm_proj(__global const float*w,__local const float*x,"
"__local float*y,uint O,uint I,uint lane){for(uint o=lane;o<O;o+=WG){"
"float z=0.0f;for(uint i=0;i<I;i++)z+=w[(ulong)o*I+i]*x[i];y[o]=z;}"
"barrier(CLK_LOCAL_MEM_FENCE);}\n"
"inline void hm_lookup(uint s,uint rn,__global uint*dh,__global uint*dn,"
"__global uint*rh,__private uint*kind,__private uint*lev,__private uint*slot){"
"if(s<rn){kind[0]=0;lev[0]=0;slot[0]=(*rh+R-rn+s)%R;return;}"
"uint x=s-rn;for(uint l=0;l<L;l++){if(x<dn[l]){kind[0]=1;lev[0]=l;"
"slot[0]=(dh[l]+S-dn[l]+x)%S;return;}x-=dn[l];}}\n"
"inline uint hm_read_group(__global uchar*st,__global const ulong*o,"
"__local float*q,__local float*read,__local float*score,__local float*prob,"
"__local uint*kind,__local uint*lev,__local uint*slot,"
"__local float*scratch,__local uint*nshared,uint lane){"
"__global uint*rh=(__global uint*)(st+o[2]);__global uint*rnptr=(__global uint*)(st+o[3]);"
"__global uint*dh=(__global uint*)(st+o[4]);__global uint*dn=(__global uint*)(st+o[5]);"
"__global float*rk=(__global float*)(st+o[7]);__global float*dk=(__global float*)(st+o[9]);"
"__global uint*unused=(__global uint*)(st+o[2]);(void)unused;"
"if(lane==0){uint n=*rnptr;for(uint l=0;l<L;l++)n+=dn[l];*nshared=n;}"
"barrier(CLK_LOCAL_MEM_FENCE|CLK_GLOBAL_MEM_FENCE);uint n=*nshared;"
"for(uint s=lane;s<n;s+=WG){uint kk=0,ll=0,ss=0;"
"hm_lookup(s,*rnptr,dh,dn,rh,&kk,&ll,&ss);kind[s]=kk;lev[s]=ll;slot[s]=ss;"
"float z=0.0f;if(!kk){ulong b=(ulong)ss*M;for(uint d=0;d<M;d++)z+=q[d]*rk[b+d];}"
"else{ulong b=((ulong)ll*S+ss)*M;for(uint d=0;d<M;d++)z+=q[d]*dk[b+d];}score[s]=z*SCALE;}"
"barrier(CLK_LOCAL_MEM_FENCE);float mx=-3.402823466e+38f;"
"for(uint s=lane;s<n;s+=WG)if(score[s]>mx)mx=score[s];scratch[lane]=mx;"
"barrier(CLK_LOCAL_MEM_FENCE);for(uint step=WG/2u;step;step>>=1u){"
"if(lane<step&&scratch[lane+step]>scratch[lane])scratch[lane]=scratch[lane+step];"
"barrier(CLK_LOCAL_MEM_FENCE);}float maxv=scratch[0];float sm=0.0f;"
"for(uint s=lane;s<n;s+=WG){prob[s]=exp(score[s]-maxv);sm+=prob[s];}"
"scratch[lane]=sm;barrier(CLK_LOCAL_MEM_FENCE);for(uint step=WG/2u;step;step>>=1u){"
"if(lane<step)scratch[lane]+=scratch[lane+step];barrier(CLK_LOCAL_MEM_FENCE);}"
"float total=scratch[0];for(uint s=lane;s<n;s+=WG)prob[s]/=total;"
"barrier(CLK_LOCAL_MEM_FENCE);__global float*rv=(__global float*)(st+o[8]);"
"__global float*dv=(__global float*)(st+o[10]);for(uint d=lane;d<M;d+=WG){"
"float z=0.0f;for(uint s=0;s<n;s++){ulong b=kind[s]?(((ulong)lev[s]*S+slot[s])*M):((ulong)slot[s]*M);"
"z+=prob[s]*(kind[s]?dv[b+d]:rv[b+d]);}read[d]=z;}"
"for(uint d=lane;d<M;d+=WG)if(n==0)read[d]=0.0f;"
"barrier(CLK_LOCAL_MEM_FENCE);return n;}\n"
"inline void hm_dyadic_write_group(__global uchar*st,__global const ulong*o,"
"uint level,__local const float*x,__global const float*wk,"
"__global const float*wv,uint lane){__global uint*head=(__global uint*)(st+o[4]);"
"__global uint*count=(__global uint*)(st+o[5]);__global float*keys=(__global float*)(st+o[9]);"
"__global float*vals=(__global float*)(st+o[10]);uint s=head[level];ulong b=((ulong)level*S+s)*M;"
"for(uint d=lane;d<M;d+=WG){float k=0.0f,v=0.0f;for(uint i=0;i<C;i++){"
"k+=wk[(ulong)d*C+i]*x[i];v+=wv[(ulong)d*C+i]*x[i];}keys[b+d]=k;vals[b+d]=v;}"
"barrier(CLK_LOCAL_MEM_FENCE|CLK_GLOBAL_MEM_FENCE);if(lane==0){head[level]=(s+1u)%S;"
"if(count[level]<S)count[level]++;}barrier(CLK_LOCAL_MEM_FENCE|CLK_GLOBAL_MEM_FENCE);}\n"
"inline void hm_page_merge_group(__global uchar*st,__global const ulong*o,"
"__global const float*feature,__global const float*wk,__global const float*wv,"
"__global const float*decay,__local float*x,__local float*y,uint lane){"
"__global ulong*bc=(__global ulong*)(st+o[6]);__global float*open=(__global float*)(st+o[11]);"
"for(uint d=lane;d<C;d+=WG)x[d]=feature[d];barrier(CLK_LOCAL_MEM_FENCE);"
"hm_dyadic_write_group(st,o,0,x,wk,wv,lane);for(uint l=1;l<L;l++){"
"ulong expected=((ulong)1)<<(l-1u);ulong base=(ulong)l*C;ulong pending=bc[l];"
"if(!pending){for(uint d=lane;d<C;d+=WG)open[base+d]=x[d];"
"barrier(CLK_LOCAL_MEM_FENCE|CLK_GLOBAL_MEM_FENCE);if(lane==0)bc[l]=expected;"
"barrier(CLK_LOCAL_MEM_FENCE|CLK_GLOBAL_MEM_FENCE);break;}"
"for(uint d=lane;d<C;d+=WG){float a=hm_sig(decay[d]);"
"y[d]=a*open[base+d]+(1.0f-a)*x[d];open[base+d]=0.0f;}"
"barrier(CLK_LOCAL_MEM_FENCE|CLK_GLOBAL_MEM_FENCE);if(lane==0)bc[l]=0;"
"barrier(CLK_LOCAL_MEM_FENCE|CLK_GLOBAL_MEM_FENCE);"
"hm_dyadic_write_group(st,o,l,y,wk,wv,lane);"
"for(uint d=lane;d<C;d+=WG)x[d]=y[d];barrier(CLK_LOCAL_MEM_FENCE);}}\n"
"inline void hm_step_group(__global const float*cells,__global const float*pages,"
"__global uchar*st,__global float*out,__global const float*wq,"
"__global const float*wk,__global const float*wv,__global const float*wo,"
"__global const float*decay,__global const ulong*o,ulong t,uint pageIndex,"
"__local float*x,__local float*y,__local float*q,__local float*k,"
"__local float*v,__local float*read,__local float*score,__local float*prob,"
"__local uint*kind,__local uint*lev,__local uint*slot,"
"__local float*scratch,__local uint*nshared,uint lane){"
"for(uint d=lane;d<C;d+=WG)x[d]=cells[t*C+d];barrier(CLK_LOCAL_MEM_FENCE);"
"hm_proj(wq,x,q,M,C,lane);hm_proj(wk,x,k,M,C,lane);hm_proj(wv,x,v,M,C,lane);"
"uint n=hm_read_group(st,o,q,read,score,prob,kind,lev,slot,scratch,nshared,lane);"
"for(uint d=lane;d<C;d+=WG){float z=x[d];for(uint j=0;j<M;j++)z+=wo[(ulong)d*M+j]*read[j];out[t*C+d]=z;}"
"barrier(CLK_LOCAL_MEM_FENCE|CLK_GLOBAL_MEM_FENCE);__global uint*rh=(__global uint*)(st+o[2]);"
"__global uint*rn=(__global uint*)(st+o[3]);__global float*rk=(__global float*)(st+o[7]);"
"__global float*rv=(__global float*)(st+o[8]);uint s=*rh;for(uint d=lane;d<M;d+=WG){"
"rk[(ulong)s*M+d]=k[d];rv[(ulong)s*M+d]=v[d];}"
"barrier(CLK_LOCAL_MEM_FENCE|CLK_GLOBAL_MEM_FENCE);if(lane==0){*rh=(s+1u)%R;if(*rn<R)(*rn)++;"
"__global ulong*next=(__global ulong*)(st+o[0]);(*next)++;}"
"barrier(CLK_LOCAL_MEM_FENCE|CLK_GLOBAL_MEM_FENCE);if(pageIndex!=0xffffffffu){"
"hm_page_merge_group(st,o,pages+(ulong)pageIndex*C,wk,wv,decay,x,y,lane);"
"if(lane==0){__global ulong*sp=(__global ulong*)(st+o[1]);(*sp)++;}"
"barrier(CLK_LOCAL_MEM_FENCE|CLK_GLOBAL_MEM_FENCE);}(void)n;}\n"
"__kernel void hm_forward(__global const float*cells,__global const float*pages,"
"__global const HMPage*spans,__global float*out,__global uchar*st,"
"__global const float*wq,__global const float*wk,__global const float*wv,"
"__global const float*wo,ulong offsetsByteOffset,uint n,uint pageCount,"
"ulong cellOffset){uint lane=(uint)get_local_id(0);"
"if(get_group_id(0)!=0)return;__local float x[C],y[C],q[M],k[M],v[M],read[M];"
"__local float score[MAXR],prob[MAXR],scratch[WG];__local uint kind[MAXR],lev[MAXR],slot[MAXR],nshared[1];"
"__global const ulong*o=(__global const ulong*)((__global const uchar*)spans+offsetsByteOffset);"
"__global const float*decay=wo+(ulong)C*M;"
"uint p=0;if(p<pageCount&&spans[p].first_cell_ordinal+spans[p].cell_count==cellOffset){"
"hm_page_merge_group(st,o,pages+(ulong)p*C,wk,wv,decay,x,y,lane);"
"if(lane==0){__global ulong*sp=(__global ulong*)(st+o[1]);(*sp)++;}"
"barrier(CLK_LOCAL_MEM_FENCE|CLK_GLOBAL_MEM_FENCE);p++;}"
"for(uint t=0;t<n;t++){uint pi=0xffffffffu;if(p<pageCount&&"
"spans[p].first_cell_ordinal+spans[p].cell_count==cellOffset+t+1u)pi=p++;"
"hm_step_group(cells,pages,st,out,wq,wk,wv,wo,decay,o,t,pi,x,y,q,k,v,read,"
"score,prob,kind,lev,slot,scratch,nshared,lane);} }\n"
"inline void hm_linear_vjp(__global const float*w,__local const float*x,"
"__local const float*dy,__global float*dx,__global float*gw,uint O,uint I,"
"ulong rowBase,uint lane){for(uint z=lane;z<O*I;z+=WG)"
"gw[rowBase+z]+=dy[z/I]*x[z%I];for(uint i=lane;i<I;i+=WG){float v=0.0f;"
"for(uint o=0;o<O;o++)v+=w[(ulong)o*I+i]*dy[o];dx[i]+=v;}"
"barrier(CLK_GLOBAL_MEM_FENCE);}\n"
"inline void hm_page_vjp_group(__global const uchar*st,__global const ulong*o,"
"__global uchar*aux,__global float*grad,__global const float*feature,"
"__global float*dfeature,__global const float*wk,__global const float*wv,"
"__global const float*decay,uint lane){__global const ulong*bc="
"(__global const ulong*)(st+o[6]);__global const uint*head="
"(__global const uint*)(st+o[4]);ulong off=8u;__global float*dk="
"(__global float*)(aux+off+2u*R*M*sizeof(float));__global float*dv="
"(dk+L*S*M);__global float*dopen=dv+L*S*M;__global float*gk=grad+M*C;"
"__global float*gv=grad+2u*M*C;__global float*gd=grad+4u*M*C;"
"uint merged=0;for(uint l=1;l<L;l++){if(!bc[l])break;merged++;}"
"for(uint d=lane;d<C;d+=WG){float mi[L],mo[L];float cur=feature[d];"
"for(uint l=1;l<=merged;l++){mi[l]=cur;float a=hm_sig(decay[d]);"
"mo[l]=a*((__global const float*)(st+o[11]))[(ulong)l*C+d]+"
"(1.0f-a)*cur;cur=mo[l];}float carry=0.0f;"
"if(merged+1u<L){carry=dopen[(ulong)(merged+1u)*C+d];"
"dopen[(ulong)(merged+1u)*C+d]=0.0f;}"
"for(uint rev=merged;rev>0u;rev--){uint l=rev;uint s=head[l];"
"ulong b=((ulong)l*S+s)*M;float incoming=carry;"
"for(uint q=0;q<M;q++)incoming+=wk[(ulong)q*C+d]*dk[b+q]+"
"wv[(ulong)q*C+d]*dv[b+q];float a=hm_sig(decay[d]);"
"gd[d]+=incoming*((( __global const float*)(st+o[11]))[(ulong)l*C+d]-"
"mi[l])*a*(1.0f-a);dopen[(ulong)l*C+d]=a*incoming;"
"carry=(1.0f-a)*incoming;}if(!merged){carry=dopen[C+d];dopen[C+d]=0.0f;}"
"ulong b0=(ulong)head[0]*M;float ds=carry;for(uint q=0;q<M;q++)"
"ds+=wk[(ulong)q*C+d]*dk[b0+q]+wv[(ulong)q*C+d]*dv[b0+q];"
"dfeature[d]=ds;}barrier(CLK_GLOBAL_MEM_FENCE);"
"for(uint l=merged;l>0u;l--){ulong b=((ulong)l*S+head[l])*M;"
"for(uint z=lane;z<M*C;z+=WG){uint q=z/C,i=z%C;float summary=feature[i];"
"for(uint a=1;a<=l;a++){float f=hm_sig(decay[i]);summary=f*"
"((__global const float*)(st+o[11]))[(ulong)a*C+i]+(1.0f-f)*summary;}"
"gk[z]+=dk[b+q]*summary;gv[z]+=dv[b+q]*summary;}"
"barrier(CLK_GLOBAL_MEM_FENCE);for(uint q=lane;q<M;q+=WG){dk[b+q]=0.0f;dv[b+q]=0.0f;}"
"barrier(CLK_GLOBAL_MEM_FENCE);}ulong b0=(ulong)head[0]*M;"
"for(uint z=lane;z<M*C;z+=WG){uint q=z/C,i=z%C;gk[z]+=dk[b0+q]*feature[i];"
"gv[z]+=dv[b0+q]*feature[i];}barrier(CLK_GLOBAL_MEM_FENCE);"
"for(uint q=lane;q<M;q+=WG){dk[b0+q]=0.0f;dv[b0+q]=0.0f;}}\n"
"inline uint hm_page_cursor_for(__global const HMPage*spans,uint count,"
"ulong ordinal){uint lo=0u,hi=count;while(lo<hi){uint mid=lo+(hi-lo)/2u;"
"ulong end=spans[mid].first_cell_ordinal+spans[mid].cell_count;"
"if(end<=ordinal)lo=mid+1u;else hi=mid;}return lo;}\n"
"__kernel void hm_backward(__global const float*cells,__global const float*pages,"
"__global const HMPage*spans,__global const float*dout,__global const uchar*initial,"
"__global uchar*replay,__global float*dcells,__global float*dpages,"
"__global uchar*aux,__global float*grad,__global float*replayOut,"
"__global const float*wq,__global const float*wk,__global const float*wv,"
"__global const float*wo,ulong offsetsByteOffset,uint n,uint pageCount,"
"ulong cellOffset,uint stateBytes,__global uchar*checkpoints){uint lane=(uint)get_local_id(0);"
"if(get_group_id(0)!=0)return;__local float x[C],y[C],q[M],k[M],v[M],read[M];"
"__local float dr[M],dq[M],dck[M],dcv[M],score[MAXR],prob[MAXR],scratch[WG];"
"__local uint kind[MAXR],lev[MAXR],slot[MAXR],nshared[1];"
"__global const ulong*o=(__global const ulong*)((__global const uchar*)spans+offsetsByteOffset);"
"__global const float*decay=wo+(ulong)C*M;__global float*gq=grad;"
"__global float*gk=grad+M*C;__global float*gv=grad+2u*M*C;"
"__global float*go=grad+3u*M*C;"
"for(uint z=lane;z<4u*M*C+C;z+=WG)grad[z]=0.0f;"
"for(uint z=lane;z<n*C;z+=WG)dcells[z]=0.0f;"
"for(uint z=lane;z<pageCount*C;z+=WG)dpages[z]=0.0f;"
"barrier(CLK_GLOBAL_MEM_FENCE);for(uint z=lane;z<stateBytes;z+=WG)replay[z]=initial[z];"
"barrier(CLK_GLOBAL_MEM_FENCE);uint p=0;if(p<pageCount&&"
"spans[p].first_cell_ordinal+spans[p].cell_count==cellOffset){"
"hm_page_merge_group(replay,o,pages+(ulong)p*C,wk,wv,decay,x,y,lane);"
"if(lane==0)(*(__global ulong*)(replay+o[1]))++;"
"barrier(CLK_LOCAL_MEM_FENCE|CLK_GLOBAL_MEM_FENCE);p++;}"
"for(uint z=lane;z<stateBytes;z+=WG)checkpoints[z]=replay[z];"
"barrier(CLK_GLOBAL_MEM_FENCE);for(uint j=0;j<n;j++){uint pi=0xffffffffu;if(p<pageCount&&"
"spans[p].first_cell_ordinal+spans[p].cell_count==cellOffset+j+1u)pi=p++;"
"hm_step_group(cells,pages,replay,replayOut,wq,wk,wv,wo,decay,o,j,pi,x,y,"
"q,k,v,read,score,prob,kind,lev,slot,scratch,nshared,lane);"
"if((j+1u)%16u==0u){ulong b=(ulong)((j+1u)/16u)*stateBytes;"
"for(uint z=lane;z<stateBytes;z+=WG)checkpoints[b+z]=replay[z];"
"barrier(CLK_GLOBAL_MEM_FENCE);}}"
"for(uint rev=n;rev>0u;rev--){uint t=rev-1u;uint start=(t/16u)*16u;"
"ulong cb=(ulong)(t/16u)*stateBytes;for(uint z=lane;z<stateBytes;z+=WG)"
"replay[z]=checkpoints[cb+z];barrier(CLK_GLOBAL_MEM_FENCE);"
"uint p=hm_page_cursor_for(spans,pageCount,cellOffset+start);"
"for(uint j=start;j<t;j++){uint pi=0xffffffffu;if(p<pageCount&&"
"spans[p].first_cell_ordinal+spans[p].cell_count==cellOffset+j+1u)pi=p++;"
"hm_step_group(cells,pages,replay,replayOut,wq,wk,wv,wo,decay,o,j,pi,x,y,"
"q,k,v,read,score,prob,kind,lev,slot,scratch,nshared,lane);}"
"for(uint d=lane;d<C;d+=WG)x[d]=cells[(ulong)t*C+d];"
"barrier(CLK_LOCAL_MEM_FENCE);hm_proj(wq,x,q,M,C,lane);"
"hm_proj(wk,x,k,M,C,lane);hm_proj(wv,x,v,M,C,lane);"
"hm_read_group(replay,o,q,read,score,prob,kind,lev,slot,scratch,nshared,lane);"
"uint closePage=0xffffffffu;for(uint z=0;z<pageCount;z++)if("
"spans[z].first_cell_ordinal+spans[z].cell_count==cellOffset+t+1u)closePage=z;"
"if(closePage!=0xffffffffu){hm_page_vjp_group(replay,o,aux,grad,"
"pages+(ulong)closePage*C,dpages+(ulong)closePage*C,wk,wv,decay,lane);"
"barrier(CLK_GLOBAL_MEM_FENCE);}__global uint*rh=(__global uint*)(replay+o[2]);"
"__global float*ark=(__global float*)(aux+8u);__global float*arv=ark+R*M;"
"uint recentSlot=*rh;for(uint z=lane;z<M;z+=WG){dck[z]=ark[(ulong)recentSlot*M+z];"
"dcv[z]=arv[(ulong)recentSlot*M+z];ark[(ulong)recentSlot*M+z]=0.0f;"
"arv[(ulong)recentSlot*M+z]=0.0f;}barrier(CLK_GLOBAL_MEM_FENCE);"
"for(uint z=lane;z<M;z+=WG){float a=0.0f;for(uint d=0;d<C;d++)"
"a+=wo[(ulong)d*M+z]*dout[(ulong)t*C+d];dr[z]=a;}"
"for(uint z=lane;z<C*M;z+=WG)go[z]+=dout[(ulong)t*C+z/M]*read[z%M];"
"barrier(CLK_GLOBAL_MEM_FENCE);uint nr=*(__global uint*)(replay+o[3]);"
"uint nd=nr;__global uint*dn=(__global uint*)(replay+o[5]);"
"for(uint l=0;l<L;l++)nd+=dn[l];for(uint z=lane;z<nd;z+=WG){float gvx=0.0f;"
"uint kk=kind[z],ll=lev[z],ss=slot[z];ulong b=kk?(((ulong)ll*S+ss)*M):"
"((ulong)ss*M);__global const float*vv=kk?"
"(__global const float*)(replay+o[10]):(__global const float*)(replay+o[8]);"
"for(uint j=0;j<M;j++)gvx+=dr[j]*vv[b+j];score[z]=prob[z]*gvx;}"
"barrier(CLK_LOCAL_MEM_FENCE);scratch[lane]=0.0f;"
"barrier(CLK_LOCAL_MEM_FENCE);for(uint z=lane;z<nd;z+=WG)scratch[lane]+=score[z];"
"barrier(CLK_LOCAL_MEM_FENCE);for(uint step=WG/2u;step;step>>=1u){"
"if(lane<step)scratch[lane]+=scratch[lane+step];barrier(CLK_LOCAL_MEM_FENCE);}"
"float mean=scratch[0];for(uint j=lane;j<M;j+=WG){float a=0.0f;"
"for(uint z=0;z<nd;z++){uint kk=kind[z],ll=lev[z],ss=slot[z];"
"ulong b=kk?(((ulong)ll*S+ss)*M):((ulong)ss*M);"
"__global const float*key=kk?(__global const float*)(replay+o[9]):"
"(__global const float*)(replay+o[7]);float ds=score[z]-prob[z]*mean;"
"a+=ds*key[b+j]*SCALE;__global float*ak=kk?"
"(__global float*)(aux+8u+2u*R*M*sizeof(float)):ark;"
"__global float*av=kk?ak+L*S*M:arv;ak[b+j]+=ds*q[j]*SCALE;"
"av[b+j]+=prob[z]*dr[j];}dq[j]=a;}"
"barrier(CLK_GLOBAL_MEM_FENCE);for(uint d=lane;d<C;d+=WG)"
"dcells[(ulong)t*C+d]=dout[(ulong)t*C+d];barrier(CLK_GLOBAL_MEM_FENCE);"
"hm_linear_vjp(wq,x,dq,dcells+(ulong)t*C,gq,M,C,0u,lane);"
"hm_linear_vjp(wk,x,dck,dcells+(ulong)t*C,gk,M,C,0u,lane);"
"hm_linear_vjp(wv,x,dcv,dcells+(ulong)t*C,gv,M,C,0u,lane);"
"}if(pageCount&&spans[0].first_cell_ordinal+spans[0].cell_count==cellOffset){"
"hm_page_vjp_group(initial,o,aux,grad,pages,dpages,wk,wv,decay,lane);"
"barrier(CLK_GLOBAL_MEM_FENCE);}if(lane==0){*(__global uint*)aux=1u;"
"*(__global uint*)(aux+4u)=(uint)(8u+(2u*R*M+2u*L*S*M+L*C)*sizeof(float));}}\n";

static int hm_set_mem(ama10_cl_kernel_t kernel, uint32_t index,
                      ama10_cl_mem_t value) {
    return ama10_ocl_set_arg(kernel, index, sizeof(value), &value);
}

static int hm_set_u32(ama10_cl_kernel_t kernel, uint32_t index,
                      uint32_t value) {
    return ama10_ocl_set_arg(kernel, index, sizeof(value), &value);
}

static int hm_set_u64(ama10_cl_kernel_t kernel, uint32_t index,
                      uint64_t value) {
    return ama10_ocl_set_arg(kernel, index, sizeof(value), &value);
}

static int hm_buffer_has(ama10_ocl_ctx_t *ctx, ama10_cl_mem_t buffer,
                         size_t required) {
    size_t actual = 0u;
    int status = 0;
    return ctx && buffer &&
        ama10_ocl_mem_size(ctx, buffer, &actual, &status) == 0 &&
        status == 0 && actual >= required;
}

static void hm_state_offsets(uint64_t offsets[12]) {
    offsets[0] = (uint64_t)offsetof(ama10_core_hier_memory_state_t,
                                    next_cell_ordinal);
    offsets[1] = (uint64_t)offsetof(ama10_core_hier_memory_state_t,
                                    next_supercell_ordinal);
    offsets[2] = (uint64_t)offsetof(ama10_core_hier_memory_state_t,
                                    recent_head);
    offsets[3] = (uint64_t)offsetof(ama10_core_hier_memory_state_t,
                                    recent_count);
    offsets[4] = (uint64_t)offsetof(ama10_core_hier_memory_state_t,
                                    dyadic_head);
    offsets[5] = (uint64_t)offsetof(ama10_core_hier_memory_state_t,
                                    dyadic_count);
    offsets[6] = (uint64_t)offsetof(ama10_core_hier_memory_state_t,
                                    block_page_count);
    offsets[7] = (uint64_t)offsetof(ama10_core_hier_memory_state_t,
                                    recent_key);
    offsets[8] = (uint64_t)offsetof(ama10_core_hier_memory_state_t,
                                    recent_value);
    offsets[9] = (uint64_t)offsetof(ama10_core_hier_memory_state_t,
                                    dyadic_key);
    offsets[10] = (uint64_t)offsetof(ama10_core_hier_memory_state_t,
                                     dyadic_value);
    offsets[11] = (uint64_t)offsetof(ama10_core_hier_memory_state_t,
                                     open_block);
}

#define HM_OFFSET_WORDS 64u
#define HM_OFFSET_BYTES (HM_OFFSET_WORDS * sizeof(uint64_t))
#define HM_PAGE_META_OFFSET(max_cells) \
    (((size_t)(max_cells) + 1u) * sizeof(ama10_core_hier_page_span_t))
#define HM_OUTPUT_MATRIX_BYTES ((size_t)HM_CW * HM_MW * sizeof(float))
#define HM_OUTPUT_WEIGHTS_BYTES (HM_OUTPUT_MATRIX_BYTES + HM_CW * sizeof(float))

void ama10_core_hier_memory_destroy(ama10_core_hier_memory_t *memory) {
    ama10_ocl_ctx_t *ctx;
    if (!memory) return;
    ctx = memory->ctx;
    if (ctx && ctx->initialized) {
        if (memory->query_weights)
            ama10_ocl_free(ctx, &memory->query_weights,
                (size_t)HM_MW * HM_CW * sizeof(float));
        if (memory->key_weights)
            ama10_ocl_free(ctx, &memory->key_weights,
                (size_t)HM_MW * HM_CW * sizeof(float));
        if (memory->value_weights)
            ama10_ocl_free(ctx, &memory->value_weights,
                (size_t)HM_MW * HM_CW * sizeof(float));
        if (memory->output_weights)
            ama10_ocl_free(ctx, &memory->output_weights,
                HM_OUTPUT_WEIGHTS_BYTES);
        if (memory->cells)
            ama10_ocl_free(ctx, &memory->cells, memory->cell_bytes);
        if (memory->pages)
            ama10_ocl_free(ctx, &memory->pages, memory->page_bytes);
        if (memory->fused_cells)
            ama10_ocl_free(ctx, &memory->fused_cells, memory->cell_bytes);
        if (memory->d_cells)
            ama10_ocl_free(ctx, &memory->d_cells, memory->d_cells_bytes);
        if (memory->d_page_features)
            ama10_ocl_free(ctx, &memory->d_page_features,
                           memory->d_page_features_bytes);
        if (memory->state)
            ama10_ocl_free(ctx, &memory->state,
                sizeof(ama10_core_hier_memory_state_t));
    }
    if (memory->forward) ama10_ocl_release_kernel(memory->forward);
    if (memory->backward) ama10_ocl_release_kernel(memory->backward);
    if (memory->program) ama10_ocl_release_program(memory->program);
    memset(memory, 0, sizeof(*memory));
}

int ama10_core_hier_memory_init(ama10_core_hier_memory_t *memory,
                                ama10_ocl_ctx_t *ctx, uint32_t max_cells) {
    size_t cell_bytes, page_span_bytes, projection_bytes;
    size_t d_page_features_bytes;
    if (!memory || !ctx || !ctx->initialized || !max_cells ||
        hm_mul_size(max_cells, HM_CW * sizeof(float), &cell_bytes) != 0 ||
        hm_mul_size((size_t)max_cells + 1u,
                    sizeof(ama10_core_hier_page_span_t),
                    &page_span_bytes) != 0 ||
        page_span_bytes > SIZE_MAX - HM_OFFSET_BYTES ||
        hm_mul_size((size_t)max_cells + 1u, HM_CW * sizeof(float),
                    &d_page_features_bytes) != 0 ||
        hm_mul_size(HM_MW * HM_CW, sizeof(float), &projection_bytes) != 0 ||
        cell_bytes > ctx->info.max_mem_alloc_bytes ||
        page_span_bytes + HM_OFFSET_BYTES > ctx->info.max_mem_alloc_bytes ||
        d_page_features_bytes > ctx->info.max_mem_alloc_bytes ||
        projection_bytes > ctx->info.max_mem_alloc_bytes ||
        HM_OUTPUT_WEIGHTS_BYTES > ctx->info.max_mem_alloc_bytes ||
        ctx->info.max_wg_size < 128u ||
        sizeof(ama10_core_hier_memory_state_t) >
            ctx->info.max_mem_alloc_bytes) return -1;
    memset(memory, 0, sizeof(*memory));
    memory->ctx = ctx;
    memory->max_cells = max_cells;
    memory->cell_bytes = cell_bytes;
    memory->page_bytes = page_span_bytes + HM_OFFSET_BYTES;
    memory->d_cells_bytes = cell_bytes;
    memory->d_page_features_bytes = d_page_features_bytes;
    memory->program = NULL;
    if (ama10_ocl_build_program_quiet(ctx, hm_opencl_source, NULL,
                                      &memory->program) != 0 ||
        ama10_ocl_create_kernel(memory->program, "hm_forward",
                                &memory->forward) != 0 ||
        ama10_ocl_create_kernel(memory->program, "hm_backward",
                                &memory->backward) != 0) goto fail;
    memory->query_weights = ama10_ocl_alloc(ctx, projection_bytes);
    memory->key_weights = ama10_ocl_alloc(ctx, projection_bytes);
    memory->value_weights = ama10_ocl_alloc(ctx, projection_bytes);
    memory->output_weights = ama10_ocl_alloc(ctx, HM_OUTPUT_WEIGHTS_BYTES);
    memory->cells = ama10_ocl_alloc(ctx, cell_bytes);
    memory->pages = ama10_ocl_alloc(ctx, memory->page_bytes);
    memory->fused_cells = ama10_ocl_alloc(ctx, cell_bytes);
    memory->d_cells = ama10_ocl_alloc(ctx, memory->d_cells_bytes);
    memory->d_page_features = ama10_ocl_alloc(ctx,
        memory->d_page_features_bytes);
    memory->state = ama10_ocl_alloc(ctx,
        sizeof(ama10_core_hier_memory_state_t));
    if (!memory->query_weights || !memory->key_weights ||
        !memory->value_weights || !memory->output_weights ||
        !memory->cells || !memory->pages || !memory->fused_cells ||
        !memory->d_cells || !memory->d_page_features ||
        !memory->state) goto fail;
    memory->initialized = 1u;
    return 0;
fail:
    ama10_core_hier_memory_destroy(memory);
    return -2;
}

int ama10_core_hier_memory_bind_params(
    ama10_core_hier_memory_t *memory,
    const ama10_core_hier_memory_params_t *params) {
    size_t matrix_bytes = (size_t)HM_MW * HM_CW * sizeof(float);
    if (!memory || !memory->initialized || !hm_params_valid(params) ||
        ama10_ocl_h2d(memory->ctx, memory->query_weights, 0u,
            &params->query[0][0], matrix_bytes) != 0 ||
        ama10_ocl_h2d(memory->ctx, memory->key_weights, 0u,
            &params->key[0][0], matrix_bytes) != 0 ||
        ama10_ocl_h2d(memory->ctx, memory->value_weights, 0u,
            &params->value[0][0], matrix_bytes) != 0 ||
        ama10_ocl_h2d(memory->ctx, memory->output_weights, 0u,
            &params->output[0][0], HM_OUTPUT_MATRIX_BYTES) != 0 ||
        ama10_ocl_h2d(memory->ctx, memory->output_weights,
            HM_OUTPUT_MATRIX_BYTES, params->merge_decay_logit,
            HM_CW * sizeof(float)) != 0) return -1;
    memory->params_bound = 1;
    return 0;
}

void ama10_core_hier_memory_unbind_params(
    ama10_core_hier_memory_t *memory) {
    if (memory) memory->params_bound = 0;
}

int ama10_core_hier_memory_bind_state(
    ama10_core_hier_memory_t *memory,
    const ama10_core_hier_memory_state_t *state) {
    if (!memory || !memory->initialized ||
        ama10_core_hier_memory_state_validate(state) != 0 ||
        ama10_ocl_h2d(memory->ctx, memory->state, 0u, state,
                      sizeof(*state)) != 0) return -1;
    memory->state_bound = 1;
    return 0;
}

int ama10_core_hier_memory_export_state(
    ama10_core_hier_memory_t *memory,
    ama10_core_hier_memory_state_t *state) {
    if (!memory || !memory->initialized || !memory->state_bound || !state ||
        ama10_ocl_d2h(memory->ctx, state, memory->state, 0u,
                      sizeof(*state)) != 0 ||
        ama10_core_hier_memory_state_validate(state) != 0) return -1;
    return 0;
}

int ama10_core_hier_memory_forward_opencl_device(
    ama10_core_hier_memory_t *memory,
    const ama10_core_hier_memory_params_t *params,
    ama10_core_hier_memory_state_t *state, uint64_t cell_offset,
    ama10_cl_mem_t cells_device, uint32_t cell_count,
    const ama10_core_hier_page_span_t *page_spans,
    ama10_cl_mem_t page_features_device, uint32_t page_count,
    ama10_cl_mem_t *out_fused_cells_device) {
    ama10_cl_mem_t page_values_device;
    uint64_t offsets[12];
    size_t cells_bytes, pages_bytes, offsets_byte_offset;
    int rc = -1;
    if (out_fused_cells_device) *out_fused_cells_device = NULL;
    if (!memory || !memory->initialized || !state || !cells_device ||
        !out_fused_cells_device || !cell_count ||
        cell_count > memory->max_cells ||
        (uint64_t)page_count > (uint64_t)cell_count + 1u ||
        (page_count && (!page_spans || !page_features_device)) ||
        !hm_params_valid(params) ||
        ama10_core_hier_memory_state_validate(state) != 0 ||
        !hm_page_spans_valid(state, cell_offset, cell_count, page_spans,
                              page_count) ||
        hm_mul_size(cell_count, HM_CW * sizeof(float), &cells_bytes) != 0 ||
        hm_mul_size(page_count, HM_CW * sizeof(float), &pages_bytes) != 0 ||
        !hm_buffer_has(memory->ctx, cells_device, cells_bytes) ||
        (page_count && !hm_buffer_has(memory->ctx, page_features_device,
                                      pages_bytes))) return -1;
    if (ama10_core_hier_memory_bind_params(memory, params) != 0 ||
        ama10_core_hier_memory_bind_state(memory, state) != 0 ||
        ama10_ocl_copy_d2d(memory->ctx, memory->cells, 0u, cells_device, 0u,
                           cells_bytes) != 0 ||
        (page_count && ama10_ocl_h2d(memory->ctx, memory->pages, 0u,
            page_spans, (size_t)page_count * sizeof(*page_spans)) != 0))
        return -2;
    page_values_device = page_count ? page_features_device : memory->cells;
    hm_state_offsets(offsets);
    offsets_byte_offset = HM_PAGE_META_OFFSET(memory->max_cells);
    if (ama10_ocl_h2d(memory->ctx, memory->pages, offsets_byte_offset,
            offsets, sizeof(offsets)) != 0) return -3;
#define HM_ARG_MEM(i, x) do { if (hm_set_mem(memory->forward, (i), (x)) != 0) goto cleanup; } while (0)
#define HM_ARG_U32(i, x) do { if (hm_set_u32(memory->forward, (i), (x)) != 0) goto cleanup; } while (0)
#define HM_ARG_U64(i, x) do { if (hm_set_u64(memory->forward, (i), (x)) != 0) goto cleanup; } while (0)
    HM_ARG_MEM(0u, memory->cells);
    HM_ARG_MEM(1u, page_values_device);
    HM_ARG_MEM(2u, memory->pages);
    HM_ARG_MEM(3u, memory->fused_cells);
    HM_ARG_MEM(4u, memory->state);
    HM_ARG_MEM(5u, memory->query_weights);
    HM_ARG_MEM(6u, memory->key_weights);
    HM_ARG_MEM(7u, memory->value_weights);
    HM_ARG_MEM(8u, memory->output_weights);
    HM_ARG_U64(9u, offsets_byte_offset);
    HM_ARG_U32(10u, cell_count);
    HM_ARG_U32(11u, page_count);
    HM_ARG_U64(12u, cell_offset);
    if (ama10_ocl_launch_1d(memory->ctx, memory->forward, 128u, 128u) != 0 ||
        ama10_ocl_finish(memory->ctx) != 0 ||
        ama10_ocl_d2h(memory->ctx, state, memory->state, 0u,
                      sizeof(*state)) != 0 ||
        ama10_core_hier_memory_state_validate(state) != 0) goto cleanup;
#undef HM_ARG_MEM
#undef HM_ARG_U32
#undef HM_ARG_U64
    memory->state_bound = 1;
    *out_fused_cells_device = memory->fused_cells;
    rc = 0;
cleanup:
    return rc;
}

int ama10_core_hier_memory_backward_opencl_device(
    ama10_core_hier_memory_t *memory,
    const ama10_core_hier_memory_params_t *params,
    const ama10_core_hier_memory_state_t *initial_state,
    uint64_t cell_offset, ama10_cl_mem_t cells_device,
    uint32_t cell_count,
    const ama10_core_hier_page_span_t *page_spans,
    ama10_cl_mem_t page_features_device, uint32_t page_count,
    ama10_cl_mem_t d_fused_cells_device,
    const ama10_core_hier_memory_aux_t *future_aux,
    ama10_cl_mem_t *d_cells_device,
    ama10_cl_mem_t *d_page_features_device,
    ama10_core_hier_memory_aux_t *initial_aux,
    ama10_core_hier_memory_gradient_t *parameter_gradient) {
    ama10_cl_mem_t replay_state = NULL, aux_device = NULL;
    ama10_cl_mem_t gradient_device = NULL, replay_output = NULL;
    ama10_cl_mem_t checkpoints = NULL;
    ama10_cl_mem_t page_values_device;
    ama10_core_hier_memory_aux_t staged_aux;
    uint64_t offsets[12];
    size_t cells_bytes, pages_bytes, offsets_byte_offset;
    size_t aux_bytes = sizeof(staged_aux);
    size_t gradient_bytes = sizeof(*parameter_gradient);
    size_t replay_output_bytes, checkpoint_bytes, checkpoint_count;
    int rc = -1;
    if (d_cells_device) *d_cells_device = NULL;
    if (d_page_features_device) *d_page_features_device = NULL;
    if (!memory || !memory->initialized || !initial_state || !cells_device ||
        !d_fused_cells_device || !d_cells_device ||
        !d_page_features_device || !initial_aux || !parameter_gradient ||
        !cell_count || cell_count > memory->max_cells ||
        (uint64_t)page_count > (uint64_t)cell_count + 1u ||
        (page_count && (!page_spans || !page_features_device)) ||
        !hm_params_valid(params) ||
        ama10_core_hier_memory_state_validate(initial_state) != 0 ||
        (future_aux && ama10_core_hier_memory_aux_validate(future_aux) != 0) ||
        !hm_page_spans_valid(initial_state, cell_offset, cell_count,
                             page_spans, page_count) ||
        hm_mul_size(cell_count, HM_CW * sizeof(float), &cells_bytes) != 0 ||
        hm_mul_size(page_count, HM_CW * sizeof(float), &pages_bytes) != 0 ||
        hm_buffer_has(memory->ctx, cells_device, cells_bytes) == 0 ||
        hm_buffer_has(memory->ctx, d_fused_cells_device, cells_bytes) == 0 ||
        (page_count && hm_buffer_has(memory->ctx, page_features_device,
                                      pages_bytes) == 0) ||
        hm_mul_size(cell_count, HM_CW * sizeof(float),
                    &replay_output_bytes) != 0) return -1;
    checkpoint_count = (size_t)(cell_count / 16u) + 1u;
    if (hm_mul_size(checkpoint_count,
            sizeof(ama10_core_hier_memory_state_t), &checkpoint_bytes) != 0 ||
        checkpoint_bytes > memory->ctx->info.max_mem_alloc_bytes) return -1;

    if (future_aux &&
        !hm_bytes_are_zero(future_aux, sizeof(*future_aux)))
        staged_aux = *future_aux;
    else
        ama10_core_hier_memory_aux_reset(&staged_aux);
    if (ama10_core_hier_memory_aux_validate(&staged_aux) != 0) return -1;

    if (ama10_core_hier_memory_bind_params(memory, params) != 0 ||
        ama10_core_hier_memory_bind_state(memory, initial_state) != 0 ||
        (page_count && ama10_ocl_h2d(memory->ctx, memory->pages, 0u,
            page_spans, (size_t)page_count * sizeof(*page_spans)) != 0))
        return -2;
    page_values_device = page_count ? page_features_device : memory->cells;
    hm_state_offsets(offsets);
    offsets_byte_offset = HM_PAGE_META_OFFSET(memory->max_cells);
    if (ama10_ocl_h2d(memory->ctx, memory->pages, offsets_byte_offset,
            offsets, sizeof(offsets)) != 0) return -2;

    replay_state = ama10_ocl_alloc(memory->ctx,
        sizeof(ama10_core_hier_memory_state_t));
    aux_device = ama10_ocl_alloc(memory->ctx, aux_bytes);
    gradient_device = ama10_ocl_alloc(memory->ctx, gradient_bytes);
    replay_output = ama10_ocl_alloc(memory->ctx, replay_output_bytes);
    checkpoints = ama10_ocl_alloc(memory->ctx, checkpoint_bytes);
    if (!replay_state || !aux_device || !gradient_device || !replay_output ||
        !checkpoints ||
        ama10_ocl_h2d(memory->ctx, aux_device, 0u, &staged_aux,
                      aux_bytes) != 0) {
        rc = -2;
        goto cleanup;
    }
#define HM_BARG_MEM(i, x) do { if (hm_set_mem(memory->backward, (i), (x)) != 0) goto cleanup; } while (0)
#define HM_BARG_U32(i, x) do { if (hm_set_u32(memory->backward, (i), (x)) != 0) goto cleanup; } while (0)
#define HM_BARG_U64(i, x) do { if (hm_set_u64(memory->backward, (i), (x)) != 0) goto cleanup; } while (0)
    HM_BARG_MEM(0u, cells_device);
    HM_BARG_MEM(1u, page_values_device);
    HM_BARG_MEM(2u, memory->pages);
    HM_BARG_MEM(3u, d_fused_cells_device);
    HM_BARG_MEM(4u, memory->state);
    HM_BARG_MEM(5u, replay_state);
    HM_BARG_MEM(6u, memory->d_cells);
    HM_BARG_MEM(7u, memory->d_page_features);
    HM_BARG_MEM(8u, aux_device);
    HM_BARG_MEM(9u, gradient_device);
    HM_BARG_MEM(10u, replay_output);
    HM_BARG_MEM(11u, memory->query_weights);
    HM_BARG_MEM(12u, memory->key_weights);
    HM_BARG_MEM(13u, memory->value_weights);
    HM_BARG_MEM(14u, memory->output_weights);
    HM_BARG_U64(15u, offsets_byte_offset);
    HM_BARG_U32(16u, cell_count);
    HM_BARG_U32(17u, page_count);
    HM_BARG_U64(18u, cell_offset);
    HM_BARG_U32(19u,
        (uint32_t)sizeof(ama10_core_hier_memory_state_t));
    HM_BARG_MEM(20u, checkpoints);
    if (ama10_ocl_launch_1d(memory->ctx, memory->backward, 128u, 128u) != 0 ||
        ama10_ocl_finish(memory->ctx) != 0 ||
        ama10_ocl_d2h(memory->ctx, &staged_aux, aux_device, 0u,
                      aux_bytes) != 0 ||
        ama10_ocl_d2h(memory->ctx, parameter_gradient, gradient_device, 0u,
                      gradient_bytes) != 0) {
        rc = -3;
        goto cleanup;
    }
#undef HM_BARG_MEM
#undef HM_BARG_U32
#undef HM_BARG_U64
    if (ama10_core_hier_memory_aux_validate(&staged_aux) != 0 ||
        !hm_floats_finite(&parameter_gradient->query[0][0], HM_MW * HM_CW) ||
        !hm_floats_finite(&parameter_gradient->key[0][0], HM_MW * HM_CW) ||
        !hm_floats_finite(&parameter_gradient->value[0][0], HM_MW * HM_CW) ||
        !hm_floats_finite(&parameter_gradient->output[0][0], HM_CW * HM_MW) ||
        !hm_floats_finite(parameter_gradient->merge_decay_logit, HM_CW)) {
        rc = -4;
        goto cleanup;
    }
    *initial_aux = staged_aux;
    *d_cells_device = memory->d_cells;
    *d_page_features_device = page_count ? memory->d_page_features : NULL;
    rc = 0;
cleanup:
#undef HM_BARG_MEM
#undef HM_BARG_U32
#undef HM_BARG_U64
    if (replay_state)
        ama10_ocl_free(memory->ctx, &replay_state,
            sizeof(ama10_core_hier_memory_state_t));
    if (aux_device)
        ama10_ocl_free(memory->ctx, &aux_device, aux_bytes);
    if (gradient_device)
        ama10_ocl_free(memory->ctx, &gradient_device, gradient_bytes);
    if (replay_output)
        ama10_ocl_free(memory->ctx, &replay_output, replay_output_bytes);
    if (checkpoints)
        ama10_ocl_free(memory->ctx, &checkpoints, checkpoint_bytes);
    return rc;
}

#define HM_SELFTEST_SCHEMA 1u
#define HM_SELFTEST_CELLS 3u
#define HM_SELFTEST_PAGES (HM_SELFTEST_CELLS + 1u)
#define HM_SELFTEST_FD_STEP 1.0e-2f
#define HM_SELFTEST_FD_TOLERANCE 0.12f

static float hm_selftest_signal(uint64_t index, uint32_t phase) {
    double x = (double)(index + (uint64_t)phase * UINT64_C(104729));
    return 0.18f * sinf((float)(x * 0.0127)) +
           0.11f * cosf((float)(x * 0.0061));
}

static void hm_selftest_fill_state(
    ama10_core_hier_memory_state_t *state) {
    ama10_core_hier_memory_state_reset(state, 100u, 20u);
    state->recent_head = 7u;
    state->recent_count = 5u;
    for (uint32_t r = 0u; r < HM_RECENT; ++r)
        for (uint32_t d = 0u; d < HM_MW; ++d) {
            state->recent_key[r][d] = hm_selftest_signal(
                (uint64_t)r * HM_MW + d, 1u);
            state->recent_value[r][d] = hm_selftest_signal(
                (uint64_t)r * HM_MW + d, 2u);
        }
    state->dyadic_head[0] = 3u;
    state->dyadic_count[0] = 3u;
    state->dyadic_head[1] = 2u;
    state->dyadic_count[1] = 2u;
    state->dyadic_head[2] = 1u;
    state->dyadic_count[2] = 1u;
    state->block_page_count[1] = 1u;
    for (uint32_t l = 0u; l < HM_LEVELS; ++l)
        for (uint32_t r = 0u; r < HM_PER_LEVEL; ++r)
            for (uint32_t d = 0u; d < HM_MW; ++d) {
                uint64_t index = ((uint64_t)l * HM_PER_LEVEL + r) * HM_MW + d;
                state->dyadic_key[l][r][d] = hm_selftest_signal(index, 3u);
                state->dyadic_value[l][r][d] = hm_selftest_signal(index, 4u);
            }
    for (uint32_t l = 0u; l < HM_LEVELS; ++l)
        for (uint32_t d = 0u; d < HM_CW; ++d)
            state->open_block[l][d] = hm_selftest_signal(
                (uint64_t)l * HM_CW + d, 5u);
}

static int hm_selftest_compare_floats(const float *expected,
    const float *actual, size_t count, float tolerance, float *out_max_abs) {
    float max_abs = 0.0f;
    if (!expected || !actual || !out_max_abs) return -1;
    for (size_t i = 0u; i < count; ++i) {
        float error;
        float limit;
        if (!isfinite(expected[i]) || !isfinite(actual[i])) return -2;
        error = fabsf(expected[i] - actual[i]);
        limit = tolerance * (1.0f + fabsf(expected[i]));
        if (error > max_abs) max_abs = error;
        if (error > limit) {
            *out_max_abs = max_abs;
            return -3;
        }
    }
    *out_max_abs = max_abs;
    return 0;
}

static int hm_selftest_state_compare(
    const ama10_core_hier_memory_state_t *expected,
    const ama10_core_hier_memory_state_t *actual, float tolerance,
    float *out_max_abs) {
    if (!expected || !actual || !out_max_abs ||
        memcmp(expected, actual,
            offsetof(ama10_core_hier_memory_state_t, recent_key)) != 0)
        return -1;
    return hm_selftest_compare_floats(&expected->recent_key[0][0],
        &actual->recent_key[0][0], AMA10_CORE_HM_FLOATS, tolerance,
        out_max_abs);
}

static int hm_selftest_aux_compare(
    const ama10_core_hier_memory_aux_t *expected,
    const ama10_core_hier_memory_aux_t *actual, float tolerance,
    float *out_max_abs) {
    if (!expected || !actual || !out_max_abs ||
        expected->schema_version != actual->schema_version ||
        expected->payload_bytes != actual->payload_bytes) return -1;
    return hm_selftest_compare_floats(&expected->d_recent_key[0][0],
        &actual->d_recent_key[0][0], AMA10_CORE_HM_FLOATS, tolerance,
        out_max_abs);
}

static int hm_selftest_scalar_objective(
    const ama10_core_hier_memory_params_t *params,
    const ama10_core_hier_memory_state_t *initial_state,
    uint64_t cell_offset, const float *cells, uint32_t cell_count,
    const ama10_core_hier_page_span_t *page_spans,
    const float *page_features, uint32_t page_count,
    const float *d_fused, ama10_core_hier_memory_state_t *scratch_state,
    float *scratch_fused, double *out_objective) {
    size_t values;
    double objective = 0.0;
    if (!params || !initial_state || !scratch_state || !scratch_fused ||
        !out_objective ||
        hm_mul_size(cell_count, HM_CW, &values) != 0) return -1;
    *scratch_state = *initial_state;
    if (ama10_core_hier_memory_forward_cpu(params, scratch_state,
            cell_offset, cells, cell_count, page_spans, page_features,
            page_count, scratch_fused) != 0) return -2;
    for (size_t i = 0u; i < values; ++i)
        objective += (double)scratch_fused[i] * (double)d_fused[i];
    *out_objective = objective;
    return isfinite(objective) ? 0 : -3;
}

static size_t hm_selftest_argmax_abs(const float *values, size_t count) {
    size_t best = 0u;
    float magnitude = -1.0f;
    for (size_t i = 0u; i < count; ++i) {
        float current = fabsf(values[i]);
        if (current > magnitude) {
            magnitude = current;
            best = i;
        }
    }
    return best;
}

static float hm_selftest_relative_error(float expected, float actual) {
    float denominator = fmaxf(fabsf(expected), fabsf(actual));
    if (denominator < 1.0e-5f) denominator = 1.0e-5f;
    return fabsf(expected - actual) / denominator;
}

static int hm_selftest_fd(
    ama10_core_hier_memory_params_t *params, float *parameter,
    float analytic, const ama10_core_hier_memory_state_t *initial_state,
    const float *cells, const ama10_core_hier_page_span_t *page_spans,
    const float *page_features, const float *d_fused,
    ama10_core_hier_memory_state_t *scratch_state, float *scratch_fused,
    uint64_t cell_offset, uint32_t cell_count, uint32_t page_count,
    float *out_numeric, float *out_relative_error) {
    double plus, minus;
    float saved, numerical, denominator, relative;
    int rc;
    if (!params || !parameter || !isfinite(analytic) ||
        !out_numeric || !out_relative_error) return -1;
    saved = *parameter;
    *parameter = saved + HM_SELFTEST_FD_STEP;
    rc = hm_selftest_scalar_objective(params, initial_state, cell_offset,
        cells, cell_count, page_spans, page_features, page_count, d_fused,
        scratch_state, scratch_fused, &plus);
    if (rc != 0) { *parameter = saved; return -2; }
    *parameter = saved - HM_SELFTEST_FD_STEP;
    rc = hm_selftest_scalar_objective(params, initial_state, cell_offset,
        cells, cell_count, page_spans, page_features, page_count, d_fused,
        scratch_state, scratch_fused, &minus);
    *parameter = saved;
    if (rc != 0) return -3;
    numerical = (float)((plus - minus) /
                        (2.0 * (double)HM_SELFTEST_FD_STEP));
    denominator = fmaxf(fabsf(analytic), fabsf(numerical));
    if (denominator < 1.0e-5f) denominator = 1.0e-5f;
    relative = fabsf(analytic - numerical) / denominator;
    *out_numeric = numerical;
    *out_relative_error = relative;
    return isfinite(numerical) && isfinite(relative) ? 0 : -4;
}

int ama10_core_hier_memory_selftest_opencl_vs_cpu(
    ama10_ocl_ctx_t *ctx, uint64_t seed, float relative_tolerance,
    ama10_core_hier_memory_selftest_report_t *out_report) {
    const uint32_t cell_count = HM_SELFTEST_CELLS;
    const uint32_t page_count = HM_SELFTEST_PAGES;
    const uint64_t cell_offset = 100u;
    const size_t cell_values = (size_t)HM_SELFTEST_CELLS * HM_CW;
    const size_t page_values = (size_t)HM_SELFTEST_PAGES * HM_CW;
    const size_t gradient_values =
        sizeof(ama10_core_hier_memory_gradient_t) / sizeof(float);
    ama10_core_hier_memory_t memory;
    ama10_core_hier_memory_params_t *params = NULL;
    ama10_core_hier_memory_state_t *initial_state = NULL;
    ama10_core_hier_memory_state_t *cpu_state = NULL;
    ama10_core_hier_memory_state_t *gpu_state = NULL;
    ama10_core_hier_memory_state_t *scratch_state = NULL;
    ama10_core_hier_memory_aux_t *future_aux = NULL;
    ama10_core_hier_memory_aux_t *cpu_aux = NULL;
    ama10_core_hier_memory_aux_t *gpu_aux = NULL;
    ama10_core_hier_memory_gradient_t *cpu_gradient = NULL;
    ama10_core_hier_memory_gradient_t *gpu_gradient = NULL;
    ama10_core_hier_page_span_t spans[HM_SELFTEST_PAGES];
    float *cells = NULL, *pages = NULL, *d_fused = NULL;
    float *cpu_fused = NULL, *gpu_fused = NULL;
    float *cpu_d_cells = NULL, *gpu_d_cells = NULL;
    float *cpu_d_pages = NULL, *gpu_d_pages = NULL;
    ama10_cl_mem_t cells_device = NULL, pages_device = NULL;
    ama10_cl_mem_t d_fused_device = NULL, gpu_output_device = NULL;
    ama10_cl_mem_t borrowed_d_cells = NULL, borrowed_d_pages = NULL;
    size_t cell_bytes, page_bytes;
    float tolerance = relative_tolerance > 0.0f ? relative_tolerance : 3.0e-3f;
    size_t query_index, output_index, merge_index;
    int rc = -1;
    memset(&memory, 0, sizeof(memory));
    if (out_report) memset(out_report, 0, sizeof(*out_report));
    if (!ctx || !ctx->initialized || !out_report || !isfinite(tolerance) ||
        tolerance <= 0.0f || tolerance > 0.1f ||
        hm_mul_size(cell_values, sizeof(float), &cell_bytes) != 0 ||
        hm_mul_size(page_values, sizeof(float), &page_bytes) != 0) return -1;
    out_report->schema_version = HM_SELFTEST_SCHEMA;
    out_report->payload_bytes = (uint32_t)sizeof(*out_report);
    out_report->fixture_cell_count = cell_count;
    out_report->fixture_page_count = page_count;
    out_report->pending_page_count = 1u;

    params = (ama10_core_hier_memory_params_t *)malloc(sizeof(*params));
    initial_state = (ama10_core_hier_memory_state_t *)malloc(sizeof(*initial_state));
    cpu_state = (ama10_core_hier_memory_state_t *)malloc(sizeof(*cpu_state));
    gpu_state = (ama10_core_hier_memory_state_t *)malloc(sizeof(*gpu_state));
    scratch_state = (ama10_core_hier_memory_state_t *)malloc(sizeof(*scratch_state));
    future_aux = (ama10_core_hier_memory_aux_t *)malloc(sizeof(*future_aux));
    cpu_aux = (ama10_core_hier_memory_aux_t *)malloc(sizeof(*cpu_aux));
    gpu_aux = (ama10_core_hier_memory_aux_t *)malloc(sizeof(*gpu_aux));
    cpu_gradient = (ama10_core_hier_memory_gradient_t *)malloc(sizeof(*cpu_gradient));
    gpu_gradient = (ama10_core_hier_memory_gradient_t *)malloc(sizeof(*gpu_gradient));
    cells = (float *)malloc(cell_bytes);
    pages = (float *)malloc(page_bytes);
    d_fused = (float *)malloc(cell_bytes);
    cpu_fused = (float *)malloc(cell_bytes);
    gpu_fused = (float *)malloc(cell_bytes);
    cpu_d_cells = (float *)malloc(cell_bytes);
    gpu_d_cells = (float *)malloc(cell_bytes);
    cpu_d_pages = (float *)malloc(page_bytes);
    gpu_d_pages = (float *)malloc(page_bytes);
    if (!params || !initial_state || !cpu_state || !gpu_state ||
        !scratch_state || !future_aux || !cpu_aux || !gpu_aux ||
        !cpu_gradient || !gpu_gradient || !cells || !pages || !d_fused ||
        !cpu_fused || !gpu_fused || !cpu_d_cells || !gpu_d_cells ||
        !cpu_d_pages || !gpu_d_pages) { rc = -2; goto cleanup; }

    if (!seed) seed = UINT64_C(0x243f6a8885a308d3);
    ama10_core_hier_memory_params_default(params, seed);
    hm_selftest_fill_state(initial_state);
    if (ama10_core_hier_memory_state_validate(initial_state) != 0) {
        rc = -3;
        goto cleanup;
    }
    ama10_core_hier_memory_aux_reset(future_aux);
    spans[0].first_cell_ordinal = 98u;
    spans[0].cell_count = 2u;
    spans[0].page_ordinal = 20u;
    for (uint32_t p = 1u; p < page_count; ++p) {
        spans[p].first_cell_ordinal = cell_offset + (uint64_t)(p - 1u);
        spans[p].cell_count = 1u;
        spans[p].page_ordinal = 20u + p;
    }
    for (size_t i = 0u; i < cell_values; ++i) {
        cells[i] = hm_selftest_signal((uint64_t)i, 6u);
        d_fused[i] = hm_selftest_signal((uint64_t)i, 7u);
    }
    for (size_t i = 0u; i < page_values; ++i)
        pages[i] = hm_selftest_signal((uint64_t)i, 8u);

    /* The CPU forward starts from the pre-segment checkpoint. */
    *cpu_state = *initial_state;
    if (ama10_core_hier_memory_forward_cpu(params, cpu_state, cell_offset,
            cells, cell_count, spans, pages, page_count, cpu_fused) != 0) {
        rc = -4;
        goto cleanup;
    }
    *gpu_state = *initial_state;
    if (ama10_core_hier_memory_init(&memory, ctx, cell_count) != 0) {
        rc = -5;
        goto cleanup;
    }
    cells_device = ama10_ocl_alloc(ctx, cell_bytes);
    pages_device = ama10_ocl_alloc(ctx, page_bytes);
    d_fused_device = ama10_ocl_alloc(ctx, cell_bytes);
    if (!cells_device || !pages_device || !d_fused_device ||
        ama10_ocl_h2d(ctx, cells_device, 0u, cells, cell_bytes) != 0 ||
        ama10_ocl_h2d(ctx, pages_device, 0u, pages, page_bytes) != 0 ||
        ama10_ocl_h2d(ctx, d_fused_device, 0u, d_fused, cell_bytes) != 0 ||
        ama10_core_hier_memory_forward_opencl_device(&memory, params,
            gpu_state, cell_offset, cells_device, cell_count, spans,
            pages_device, page_count, &gpu_output_device) != 0 ||
        ama10_ocl_d2h(ctx, gpu_fused, gpu_output_device, 0u, cell_bytes) != 0) {
        rc = -6;
        goto cleanup;
    }
    if (hm_selftest_compare_floats(cpu_fused, gpu_fused, cell_values,
            tolerance, &out_report->forward_max_abs_error) != 0 ||
        hm_selftest_state_compare(cpu_state, gpu_state, tolerance,
            &out_report->state_max_abs_error) != 0) {
        rc = -7;
        goto cleanup;
    }

    if (ama10_core_hier_memory_backward_cpu(params, initial_state,
            cell_offset, cells, cell_count, spans, pages, page_count,
            d_fused, future_aux, cpu_d_cells, cpu_d_pages, cpu_aux,
            cpu_gradient) != 0 ||
        ama10_core_hier_memory_backward_opencl_device(&memory, params,
            initial_state, cell_offset, cells_device, cell_count, spans,
            pages_device, page_count, d_fused_device, future_aux,
            &borrowed_d_cells, &borrowed_d_pages, gpu_aux,
            gpu_gradient) != 0 || !borrowed_d_cells || !borrowed_d_pages ||
        ama10_ocl_d2h(ctx, gpu_d_cells, borrowed_d_cells, 0u, cell_bytes) != 0 ||
        ama10_ocl_d2h(ctx, gpu_d_pages, borrowed_d_pages, 0u, page_bytes) != 0) {
        rc = -8;
        goto cleanup;
    }
    if (hm_selftest_compare_floats(cpu_d_cells, gpu_d_cells, cell_values,
            tolerance, &out_report->d_cells_max_abs_error) != 0 ||
        hm_selftest_compare_floats(cpu_d_pages, gpu_d_pages, page_values,
            tolerance, &out_report->d_pages_max_abs_error) != 0 ||
        hm_selftest_aux_compare(cpu_aux, gpu_aux, tolerance,
            &out_report->aux_max_abs_error) != 0 ||
        hm_selftest_compare_floats((const float *)cpu_gradient,
            (const float *)gpu_gradient, gradient_values, tolerance,
            &out_report->parameter_gradient_max_abs_error) != 0) {
        rc = -9;
        goto cleanup;
    }

    query_index = hm_selftest_argmax_abs(&cpu_gradient->query[0][0],
                                         HM_MW * HM_CW);
    output_index = hm_selftest_argmax_abs(&cpu_gradient->output[0][0],
                                          HM_CW * HM_MW);
    merge_index = hm_selftest_argmax_abs(cpu_gradient->merge_decay_logit,
                                         HM_CW);
    out_report->query_fd_flat_index = (uint64_t)query_index;
    out_report->output_fd_flat_index = (uint64_t)output_index;
    out_report->merge_fd_index = (uint64_t)merge_index;
    out_report->query_fd_analytic =
        (&cpu_gradient->query[0][0])[query_index];
    out_report->query_fd_opencl_analytic =
        (&gpu_gradient->query[0][0])[query_index];
    out_report->output_fd_analytic =
        (&cpu_gradient->output[0][0])[output_index];
    out_report->output_fd_opencl_analytic =
        (&gpu_gradient->output[0][0])[output_index];
    out_report->merge_fd_analytic = cpu_gradient->merge_decay_logit[merge_index];
    out_report->merge_fd_opencl_analytic =
        gpu_gradient->merge_decay_logit[merge_index];
    if (hm_selftest_fd(params, &params->query[0][0] + query_index,
            (&cpu_gradient->query[0][0])[query_index], initial_state, cells,
            spans, pages, d_fused, scratch_state, cpu_fused, cell_offset,
            cell_count, page_count, &out_report->query_fd_numeric,
            &out_report->query_fd_relative_error) != 0 ||
        hm_selftest_fd(params, &params->output[0][0] + output_index,
            (&cpu_gradient->output[0][0])[output_index], initial_state,
            cells, spans, pages, d_fused, scratch_state, cpu_fused,
            cell_offset, cell_count, page_count,
            &out_report->output_fd_numeric,
            &out_report->output_fd_relative_error) != 0 ||
        hm_selftest_fd(params, &params->merge_decay_logit[merge_index],
            cpu_gradient->merge_decay_logit[merge_index], initial_state,
            cells, spans, pages, d_fused, scratch_state, cpu_fused,
            cell_offset, cell_count, page_count,
            &out_report->merge_fd_numeric,
            &out_report->merge_fd_relative_error) != 0) {
        rc = -10;
        goto cleanup;
    }
    out_report->query_fd_opencl_relative_error = hm_selftest_relative_error(
        out_report->query_fd_opencl_analytic, out_report->query_fd_numeric);
    out_report->output_fd_opencl_relative_error = hm_selftest_relative_error(
        out_report->output_fd_opencl_analytic, out_report->output_fd_numeric);
    out_report->merge_fd_opencl_relative_error = hm_selftest_relative_error(
        out_report->merge_fd_opencl_analytic, out_report->merge_fd_numeric);
    if (fabsf(out_report->query_fd_analytic) < 1.0e-6f ||
        fabsf(out_report->output_fd_analytic) < 1.0e-6f ||
        fabsf(out_report->merge_fd_analytic) < 1.0e-6f ||
        fabsf(out_report->query_fd_opencl_analytic) < 1.0e-6f ||
        fabsf(out_report->output_fd_opencl_analytic) < 1.0e-6f ||
        fabsf(out_report->merge_fd_opencl_analytic) < 1.0e-6f ||
        out_report->query_fd_relative_error > HM_SELFTEST_FD_TOLERANCE ||
        out_report->query_fd_opencl_relative_error >
            HM_SELFTEST_FD_TOLERANCE ||
        out_report->output_fd_relative_error > HM_SELFTEST_FD_TOLERANCE ||
        out_report->output_fd_opencl_relative_error >
            HM_SELFTEST_FD_TOLERANCE ||
        out_report->merge_fd_relative_error > HM_SELFTEST_FD_TOLERANCE ||
        out_report->merge_fd_opencl_relative_error >
            HM_SELFTEST_FD_TOLERANCE) {
        rc = -11;
        goto cleanup;
    }
    out_report->passed = 1u;
    rc = 0;

cleanup:
    ama10_core_hier_memory_destroy(&memory);
    if (ctx && ctx->initialized) {
        if (cells_device) ama10_ocl_free(ctx, &cells_device, cell_bytes);
        if (pages_device) ama10_ocl_free(ctx, &pages_device, page_bytes);
        if (d_fused_device) ama10_ocl_free(ctx, &d_fused_device, cell_bytes);
    }
    free(params);
    free(initial_state);
    free(cpu_state);
    free(gpu_state);
    free(scratch_state);
    free(future_aux);
    free(cpu_aux);
    free(gpu_aux);
    free(cpu_gradient);
    free(gpu_gradient);
    free(cells);
    free(pages);
    free(d_fused);
    free(cpu_fused);
    free(gpu_fused);
    free(cpu_d_cells);
    free(gpu_d_cells);
    free(cpu_d_pages);
    free(gpu_d_pages);
    return rc;
}
