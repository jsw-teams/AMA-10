#include "ama10_jepa_v224_train.h"

#include "ama10_jepa_objective.h"
#include "ama10_jepa_qcps.h"
#include "ama10_jepa_query.h"

#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum {
    V224_D = AMA10_MM_V224_TARGET_WIDTH,
    V224_N = AMA10_QCPS_NODES,
    V224_E = AMA10_QCPS_EDGES,
    V224_Q = AMA10_QCPS_QUERY,
    V224_ROWS = AMA10_MM_V224_TARGET_ROWS,
    V224_MAX_CAPTION = AMA10_JEPA_V224_CAPTION_BYTES
};

typedef enum {
    V224_PAIR_USE_TRAIN = 1,
    V224_PAIR_USE_READONLY_HELDOUT = 2
} v224_pair_use_t;

struct ama10_jepa_v224_train {
    ama10_unified_t *model;
    ama10_jepa_v224_checkpoint_state_t *candidate;
    ama10_multimodal_v224_teacher_t *teacher;
    ama10_jepa_qcps_t *qcps;
    ama10_jepa_objective_t *objective;
    int layer_count;
    int max_context;
    int initialized;
    int candidate_revision_valid;
    int epoch_reset_pending;
    uint8_t candidate_revision[AMA10_JEPA_V224_CKPT_HASH_BYTES];

    ama10_jepa_qcps_params_t params;
    ama10_jepa_qcps_params_t staged_params;
    ama10_jepa_qcps_device_inputs_t inputs;
    ama10_jepa_qcps_grads_t grads;
    ama10_cl_mem_t prediction;
    ama10_cl_mem_t d_prediction;
    ama10_cl_mem_t d_prediction_total;
    ama10_cl_mem_t d_teacher_target;
    ama10_cl_mem_t d_target;
    ama10_cl_mem_t d_online;

    float *embeds;
    float *hidden;
    float *d_hidden;
    float *d_embeds;
    float *fast_state;
    float *slow_state;
    float *previous_activity;
    float *terminal_fast;
    float *terminal_slow;
    float *terminal_previous;
    float *targets;
    float *context_rows;
    float *fast_rows;
    float *slow_rows;
    float *previous_rows;
    float *query_rows;
    float *d_context_rows;
    float *d_fast_rows;
    float *d_slow_rows;
    float *d_previous_rows;
    float *d_query_rows;
    float *norm_scratch;
    size_t norm_scratch_count;
};

static size_t v224_tensor_count(ama10_jepa_v224_tensor_id_t id) {
    return ama10_jepa_v224_checkpoint_tensor_count(id);
}

static ama10_cl_mem_t v224_alloc(ama10_ocl_ctx_t *ctx, size_t count) {
    if (!ctx || count == 0 || count > SIZE_MAX / sizeof(float)) return NULL;
    return ama10_ocl_alloc(ctx, count * sizeof(float));
}

static void v224_free_mem(ama10_jepa_v224_train_t *t, ama10_cl_mem_t *mem,
                          size_t count) {
    if (t && t->model && mem && *mem)
        ama10_ocl_free(&t->model->ocl, mem, count * sizeof(float));
}

static float *v224_state_weight(ama10_jepa_v224_checkpoint_state_t *state,
                                ama10_jepa_v224_tensor_id_t id) {
    if (!state || (unsigned)id >= AMA10_JEPA_V224_CKPT_TENSOR_COUNT) return NULL;
    return state->tensors[id].weight;
}

static int v224_validate_state(ama10_jepa_v224_checkpoint_state_t *state) {
    if (!state) return -1;
    for (size_t i = 0; i < AMA10_JEPA_V224_CKPT_TENSOR_COUNT; ++i) {
        ama10_jepa_v224_tensor_state_t *tensor = &state->tensors[i];
        size_t expected = v224_tensor_count((ama10_jepa_v224_tensor_id_t)i);
        if (expected == 0 || tensor->count != expected || !tensor->weight ||
            !tensor->adam_m || !tensor->adam_v) return -2;
    }
    return 0;
}

static int v224_check_finite(const float *x, size_t n) {
    if (!x) return -1;
    for (size_t i = 0; i < n; ++i) if (!isfinite(x[i])) return -2;
    return 0;
}

static double v224_norm(const float *x, size_t n) {
    double sum = 0.0;
    if (!x) return NAN;
    for (size_t i = 0; i < n; ++i) {
        double v = (double)x[i];
        sum += v * v;
    }
    return sqrt(sum);
}

static int v224_host_stats(const float *x, size_t n, double *l2, double *rms,
                           double *mean, double *stddev) {
    double sum = 0.0, sum_sq = 0.0, variance = 0.0, avg;
    if (!x || n == 0 || !l2 || !rms || !mean || !stddev) return -1;
    for (size_t i = 0; i < n; ++i) {
        double value = (double)x[i];
        if (!isfinite(value)) return -2;
        sum += value;
        sum_sq += value * value;
    }
    avg = sum / (double)n;
    for (size_t i = 0; i < n; ++i) {
        double delta = (double)x[i] - avg;
        variance += delta * delta;
    }
    *l2 = sqrt(sum_sq);
    *rms = sqrt(sum_sq / (double)n);
    *mean = avg;
    *stddev = sqrt(variance / (double)n);
    return isfinite(*l2) && isfinite(*rms) && isfinite(*mean) && isfinite(*stddev) ? 0 : -3;
}

static int v224_norm_device(ama10_jepa_v224_train_t *t, ama10_cl_mem_t mem,
                            size_t count, double *sum_sq) {
    if (!t || !mem || !sum_sq || count > t->norm_scratch_count) return -1;
    if (ama10_ocl_d2h(&t->model->ocl, t->norm_scratch, mem, 0,
                      count * sizeof(float)) != 0 ||
        v224_check_finite(t->norm_scratch, count) != 0) return -2;
    for (size_t i = 0; i < count; ++i) {
        double value = (double)t->norm_scratch[i];
        *sum_sq += value * value;
    }
    return 0;
}

static int v224_upload_parameters_to(ama10_jepa_v224_train_t *t,
                                     const ama10_jepa_v224_checkpoint_state_t *state,
                                     ama10_jepa_qcps_params_t *params) {
    ama10_ocl_ctx_t *ctx = &t->model->ocl;
    const ama10_jepa_v224_tensor_id_t ids[AMA10_JEPA_V224_CKPT_TENSOR_COUNT] = {
        AMA10_JEPA_V224_T_W_SEED, AMA10_JEPA_V224_T_W_QUERY_SEED,
        AMA10_JEPA_V224_T_W_READ,
        AMA10_JEPA_V224_T_EDGE_R, AMA10_JEPA_V224_T_EDGE_B,
        AMA10_JEPA_V224_T_EDGE_AF, AMA10_JEPA_V224_T_EDGE_AS,
        AMA10_JEPA_V224_T_EDGE_U, AMA10_JEPA_V224_T_EDGE_V,
        AMA10_JEPA_V224_T_EDGE_W, AMA10_JEPA_V224_T_NODE_ALPHA,
        AMA10_JEPA_V224_T_NODE_BIAS, AMA10_JEPA_V224_T_NODE_TAU
    };
    ama10_cl_mem_t *dst[AMA10_JEPA_V224_CKPT_TENSOR_COUNT] = {
        &params->w_seed, &params->w_query_seed, &params->w_read, &params->edge_r,
        &params->edge_b, &params->edge_af, &params->edge_as,
        &params->edge_u, &params->edge_v, &params->edge_w,
        &params->node_alpha, &params->node_bias, &params->node_tau
    };
    for (size_t i = 0; i < AMA10_JEPA_V224_CKPT_TENSOR_COUNT; ++i) {
        const ama10_jepa_v224_tensor_state_t *tensor = &state->tensors[ids[i]];
        if (ama10_ocl_h2d(ctx, *dst[i], 0, tensor->weight,
                          tensor->count * sizeof(float)) != 0) return -1;
    }
    return 0;
}

static int v224_upload_parameters(ama10_jepa_v224_train_t *t) {
    return v224_upload_parameters_to(t, t->candidate, &t->params);
}

static int v224_alloc_device(ama10_jepa_v224_train_t *t) {
    ama10_ocl_ctx_t *ctx = &t->model->ocl;
    size_t row_state = (size_t)V224_ROWS * (size_t)V224_N;
    size_t row_edges = (size_t)V224_ROWS * (size_t)V224_E;
    size_t row_query = (size_t)V224_ROWS * (size_t)V224_Q;
#define ALLOC(field, count) do { \
    t->field = v224_alloc(ctx, (count)); \
    if (!t->field) return -1; \
} while (0)
    ALLOC(params.w_seed, v224_tensor_count(AMA10_JEPA_V224_T_W_SEED));
    ALLOC(params.w_query_seed, v224_tensor_count(AMA10_JEPA_V224_T_W_QUERY_SEED));
    ALLOC(params.w_read, v224_tensor_count(AMA10_JEPA_V224_T_W_READ));
    ALLOC(params.edge_r, V224_E); ALLOC(params.edge_b, V224_E);
    ALLOC(params.edge_af, V224_E); ALLOC(params.edge_as, V224_E);
    ALLOC(params.edge_u, (size_t)V224_E * V224_Q);
    ALLOC(params.edge_v, (size_t)V224_E * V224_Q);
    ALLOC(params.edge_w, (size_t)V224_E * V224_Q);
    ALLOC(params.node_alpha, V224_N); ALLOC(params.node_bias, V224_N);
    ALLOC(params.node_tau, V224_N);
    ALLOC(staged_params.w_seed, v224_tensor_count(AMA10_JEPA_V224_T_W_SEED));
    ALLOC(staged_params.w_query_seed, v224_tensor_count(AMA10_JEPA_V224_T_W_QUERY_SEED));
    ALLOC(staged_params.w_read, v224_tensor_count(AMA10_JEPA_V224_T_W_READ));
    ALLOC(staged_params.edge_r, V224_E); ALLOC(staged_params.edge_b, V224_E);
    ALLOC(staged_params.edge_af, V224_E); ALLOC(staged_params.edge_as, V224_E);
    ALLOC(staged_params.edge_u, (size_t)V224_E * V224_Q);
    ALLOC(staged_params.edge_v, (size_t)V224_E * V224_Q);
    ALLOC(staged_params.edge_w, (size_t)V224_E * V224_Q);
    ALLOC(staged_params.node_alpha, V224_N); ALLOC(staged_params.node_bias, V224_N);
    ALLOC(staged_params.node_tau, V224_N);

    ALLOC(inputs.context, (size_t)V224_ROWS * V224_D);
    ALLOC(inputs.fast_state, row_edges); ALLOC(inputs.slow_state, row_edges);
    ALLOC(inputs.previous_activity, row_state); ALLOC(inputs.query, row_query);

    ALLOC(grads.w_seed, v224_tensor_count(AMA10_JEPA_V224_T_W_SEED));
    ALLOC(grads.w_query_seed, v224_tensor_count(AMA10_JEPA_V224_T_W_QUERY_SEED));
    ALLOC(grads.w_read, v224_tensor_count(AMA10_JEPA_V224_T_W_READ));
    ALLOC(grads.edge_r, V224_E); ALLOC(grads.edge_b, V224_E);
    ALLOC(grads.edge_af, V224_E); ALLOC(grads.edge_as, V224_E);
    ALLOC(grads.edge_u, (size_t)V224_E * V224_Q);
    ALLOC(grads.edge_v, (size_t)V224_E * V224_Q);
    ALLOC(grads.edge_w, (size_t)V224_E * V224_Q);
    ALLOC(grads.node_alpha, V224_N); ALLOC(grads.node_bias, V224_N);
    ALLOC(grads.node_tau, V224_N);
    ALLOC(grads.context, (size_t)V224_ROWS * V224_D);
    ALLOC(grads.fast_state, row_edges); ALLOC(grads.slow_state, row_edges);
    ALLOC(grads.previous_activity, row_state); ALLOC(grads.query, row_query);
    ALLOC(prediction, (size_t)V224_ROWS * V224_D);
    ALLOC(d_prediction, (size_t)V224_ROWS * V224_D);
    ALLOC(d_prediction_total, (size_t)V224_ROWS * V224_D);
    ALLOC(d_teacher_target, (size_t)V224_ROWS * V224_D);
    ALLOC(d_target, (size_t)V224_ROWS * V224_D);
    ALLOC(d_online, (size_t)V224_ROWS * V224_D);
#undef ALLOC
    return 0;
}

static void v224_free_device(ama10_jepa_v224_train_t *t) {
    if (!t || !t->model) return;
#define FREE(field, count) v224_free_mem(t, &t->field, (count))
    FREE(params.w_seed, v224_tensor_count(AMA10_JEPA_V224_T_W_SEED));
    FREE(params.w_query_seed, v224_tensor_count(AMA10_JEPA_V224_T_W_QUERY_SEED));
    FREE(params.w_read, v224_tensor_count(AMA10_JEPA_V224_T_W_READ));
    FREE(params.edge_r, V224_E); FREE(params.edge_b, V224_E);
    FREE(params.edge_af, V224_E); FREE(params.edge_as, V224_E);
    FREE(params.edge_u, (size_t)V224_E * V224_Q);
    FREE(params.edge_v, (size_t)V224_E * V224_Q);
    FREE(params.edge_w, (size_t)V224_E * V224_Q);
    FREE(params.node_alpha, V224_N); FREE(params.node_bias, V224_N);
    FREE(params.node_tau, V224_N);
    FREE(staged_params.w_seed, v224_tensor_count(AMA10_JEPA_V224_T_W_SEED));
    FREE(staged_params.w_query_seed, v224_tensor_count(AMA10_JEPA_V224_T_W_QUERY_SEED));
    FREE(staged_params.w_read, v224_tensor_count(AMA10_JEPA_V224_T_W_READ));
    FREE(staged_params.edge_r, V224_E); FREE(staged_params.edge_b, V224_E);
    FREE(staged_params.edge_af, V224_E); FREE(staged_params.edge_as, V224_E);
    FREE(staged_params.edge_u, (size_t)V224_E * V224_Q);
    FREE(staged_params.edge_v, (size_t)V224_E * V224_Q);
    FREE(staged_params.edge_w, (size_t)V224_E * V224_Q);
    FREE(staged_params.node_alpha, V224_N); FREE(staged_params.node_bias, V224_N);
    FREE(staged_params.node_tau, V224_N);
    FREE(inputs.context, (size_t)V224_ROWS * V224_D);
    FREE(inputs.fast_state, (size_t)V224_ROWS * V224_E);
    FREE(inputs.slow_state, (size_t)V224_ROWS * V224_E);
    FREE(inputs.previous_activity, (size_t)V224_ROWS * V224_N);
    FREE(inputs.query, (size_t)V224_ROWS * V224_Q);
    FREE(grads.w_seed, v224_tensor_count(AMA10_JEPA_V224_T_W_SEED));
    FREE(grads.w_query_seed, v224_tensor_count(AMA10_JEPA_V224_T_W_QUERY_SEED));
    FREE(grads.w_read, v224_tensor_count(AMA10_JEPA_V224_T_W_READ));
    FREE(grads.edge_r, V224_E); FREE(grads.edge_b, V224_E);
    FREE(grads.edge_af, V224_E); FREE(grads.edge_as, V224_E);
    FREE(grads.edge_u, (size_t)V224_E * V224_Q);
    FREE(grads.edge_v, (size_t)V224_E * V224_Q);
    FREE(grads.edge_w, (size_t)V224_E * V224_Q);
    FREE(grads.node_alpha, V224_N); FREE(grads.node_bias, V224_N);
    FREE(grads.node_tau, V224_N);
    FREE(grads.context, (size_t)V224_ROWS * V224_D);
    FREE(grads.fast_state, (size_t)V224_ROWS * V224_E);
    FREE(grads.slow_state, (size_t)V224_ROWS * V224_E);
    FREE(grads.previous_activity, (size_t)V224_ROWS * V224_N);
    FREE(grads.query, (size_t)V224_ROWS * V224_Q);
    FREE(prediction, (size_t)V224_ROWS * V224_D);
    FREE(d_prediction, (size_t)V224_ROWS * V224_D);
    FREE(d_prediction_total, (size_t)V224_ROWS * V224_D);
    FREE(d_teacher_target, (size_t)V224_ROWS * V224_D);
    FREE(d_target, (size_t)V224_ROWS * V224_D);
    FREE(d_online, (size_t)V224_ROWS * V224_D);
#undef FREE
}

static void v224_free_host(ama10_jepa_v224_train_t *t) {
    if (!t) return;
    free(t->embeds); free(t->hidden); free(t->d_hidden); free(t->d_embeds);
    free(t->fast_state); free(t->slow_state); free(t->previous_activity);
    free(t->terminal_fast); free(t->terminal_slow); free(t->terminal_previous);
    free(t->targets); free(t->context_rows); free(t->fast_rows); free(t->slow_rows);
    free(t->previous_rows); free(t->query_rows); free(t->d_context_rows);
    free(t->d_fast_rows); free(t->d_slow_rows); free(t->d_previous_rows);
    free(t->d_query_rows); free(t->norm_scratch);
    t->embeds = t->hidden = t->d_hidden = t->d_embeds = NULL;
    t->fast_state = t->slow_state = t->previous_activity = NULL;
    t->terminal_fast = t->terminal_slow = t->terminal_previous = NULL;
    t->targets = t->context_rows = t->fast_rows = t->slow_rows = NULL;
    t->previous_rows = t->query_rows = t->d_context_rows = NULL;
    t->d_fast_rows = t->d_slow_rows = t->d_previous_rows = NULL;
    t->d_query_rows = t->norm_scratch = NULL;
}

int ama10_jepa_v224_train_init(ama10_jepa_v224_train_t **out,
                               ama10_unified_t *model,
                               ama10_jepa_v224_checkpoint_state_t *candidate_state,
                               ama10_multimodal_v224_teacher_t *teacher) {
    if (!out || !model || !candidate_state || !teacher || !model->weights_valid ||
        !model->ocl.initialized || model->cfg.hidden_size != V224_D ||
        model->cfg.num_layers <= 0 || model->cfg.num_layers != model->jepa_core.layer_count ||
        model->cfg.max_core_len <= 0) return -1;
    *out = NULL;
    if (v224_validate_state(candidate_state) != 0) return -2;
    ama10_jepa_v224_train_t *t =
        (ama10_jepa_v224_train_t *)calloc(1, sizeof(*t));
    if (!t) return -3;
    t->model = model;
    t->candidate = candidate_state;
    t->teacher = teacher;
    t->layer_count = model->cfg.num_layers;
    t->max_context = model->cfg.max_core_len < V224_MAX_CAPTION ?
                     model->cfg.max_core_len : V224_MAX_CAPTION;
    size_t max_hidden = (size_t)t->max_context * V224_D;
    size_t layer_edges = (size_t)t->layer_count * V224_E;
    size_t layer_nodes = (size_t)t->layer_count * V224_N;
    t->embeds = (float *)malloc(max_hidden * sizeof(float));
    t->hidden = (float *)malloc(max_hidden * sizeof(float));
    t->d_hidden = (float *)malloc(max_hidden * sizeof(float));
    t->d_embeds = (float *)malloc(max_hidden * sizeof(float));
    t->fast_state = (float *)malloc(layer_edges * sizeof(float));
    t->slow_state = (float *)malloc(layer_edges * sizeof(float));
    t->previous_activity = (float *)malloc(layer_nodes * sizeof(float));
    t->terminal_fast = (float *)calloc(layer_edges, sizeof(float));
    t->terminal_slow = (float *)calloc(layer_edges, sizeof(float));
    t->terminal_previous = (float *)calloc(layer_nodes, sizeof(float));
    t->targets = (float *)malloc((size_t)V224_ROWS * V224_D * sizeof(float));
    t->context_rows = (float *)malloc((size_t)V224_ROWS * V224_D * sizeof(float));
    t->fast_rows = (float *)malloc((size_t)V224_ROWS * V224_E * sizeof(float));
    t->slow_rows = (float *)malloc((size_t)V224_ROWS * V224_E * sizeof(float));
    t->previous_rows = (float *)malloc((size_t)V224_ROWS * V224_N * sizeof(float));
    t->query_rows = (float *)malloc((size_t)V224_ROWS * V224_Q * sizeof(float));
    t->d_context_rows = (float *)malloc((size_t)V224_ROWS * V224_D * sizeof(float));
    t->d_fast_rows = (float *)malloc((size_t)V224_ROWS * V224_E * sizeof(float));
    t->d_slow_rows = (float *)malloc((size_t)V224_ROWS * V224_E * sizeof(float));
    t->d_previous_rows = (float *)malloc((size_t)V224_ROWS * V224_N * sizeof(float));
    t->d_query_rows = (float *)malloc((size_t)V224_ROWS * V224_Q * sizeof(float));
    t->norm_scratch_count = 0;
    for (size_t i = 0; i < AMA10_JEPA_V224_CKPT_TENSOR_COUNT; ++i) {
        size_t count = v224_tensor_count((ama10_jepa_v224_tensor_id_t)i);
        if (count > t->norm_scratch_count) t->norm_scratch_count = count;
    }
    t->norm_scratch = (float *)malloc(t->norm_scratch_count * sizeof(float));
    if (!t->embeds || !t->hidden || !t->d_hidden || !t->d_embeds ||
        !t->fast_state || !t->slow_state || !t->previous_activity ||
        !t->terminal_fast || !t->terminal_slow || !t->terminal_previous ||
        !t->targets || !t->context_rows || !t->fast_rows || !t->slow_rows ||
        !t->previous_rows || !t->query_rows || !t->d_context_rows ||
        !t->d_fast_rows || !t->d_slow_rows || !t->d_previous_rows ||
        !t->d_query_rows || !t->norm_scratch) {
        v224_free_host(t); free(t); return -4;
    }
    if (v224_alloc_device(t) != 0 ||
        ama10_jepa_qcps_init(&t->qcps, &model->ocl, V224_ROWS, 1) != 0 ||
        ama10_jepa_objective_init(&t->objective, &model->ocl, V224_ROWS, V224_D) != 0) {
        ama10_jepa_v224_train_destroy(&t); return -5;
    }
    t->initialized = 1;
    *out = t;
    return 0;
}

void ama10_jepa_v224_train_destroy(ama10_jepa_v224_train_t **trainer_ptr) {
    if (!trainer_ptr || !*trainer_ptr) return;
    ama10_jepa_v224_train_t *t = *trainer_ptr;
    if (t->objective) ama10_jepa_objective_destroy(&t->objective);
    if (t->qcps) ama10_jepa_qcps_destroy(&t->qcps);
    v224_free_device(t);
    v224_free_host(t);
    memset(t, 0, sizeof(*t));
    free(t);
    *trainer_ptr = NULL;
}

int ama10_jepa_v224_train_init_predictor_from_core_gate_mode(
    ama10_jepa_v224_train_t *t,
    ama10_jepa_v224_gate_init_mode_t gate_mode) {
    if (!t || !t->initialized || !t->model || !t->candidate ||
        t->candidate->optimizer_step != 0 || v224_validate_state(t->candidate) != 0 ||
        (gate_mode != AMA10_JEPA_V224_GATE_INIT_DIRECT_RAW_HYPOTHESIS &&
         gate_mode != AMA10_JEPA_V224_GATE_INIT_SIGMOID_VALUE)) return -1;
    const int last = t->layer_count - 1;
    const size_t cell_wx_count = (size_t)AMA10_JEPA_CELL_NODES * V224_D;
    const size_t read_count = (size_t)V224_D * V224_N;
    float *wx = (float *)malloc(cell_wx_count * sizeof(float));
    float *wo = (float *)malloc(read_count * sizeof(float));
    float *fast = (float *)malloc((size_t)V224_E * sizeof(float));
    float *slow = (float *)malloc((size_t)V224_E * sizeof(float));
    if (!wx || !wo || !fast || !slow) { free(wx); free(wo); free(fast); free(slow); return -2; }
    size_t state_edge_off = (size_t)last * V224_E * sizeof(float);
    if (ama10_ocl_d2h(&t->model->ocl, wx, t->model->layers[last].jepa_wx_master, 0,
                      cell_wx_count * sizeof(float)) != 0 ||
        ama10_ocl_d2h(&t->model->ocl, wo, t->model->layers[last].jepa_wo_master, 0,
                      read_count * sizeof(float)) != 0 ||
        ama10_ocl_d2h(&t->model->ocl, fast, t->model->jepa_core.gate_fast_raw,
                      state_edge_off, (size_t)V224_E * sizeof(float)) != 0 ||
        ama10_ocl_d2h(&t->model->ocl, slow, t->model->jepa_core.gate_slow_raw,
                      state_edge_off, (size_t)V224_E * sizeof(float)) != 0 ||
        v224_check_finite(wx, cell_wx_count) != 0 || v224_check_finite(wo, read_count) != 0 ||
        v224_check_finite(fast, V224_E) != 0 || v224_check_finite(slow, V224_E) != 0) {
        free(wx); free(wo); free(fast); free(slow); return -3;
    }
    float *w_seed = v224_state_weight(t->candidate, AMA10_JEPA_V224_T_W_SEED);
    float *w_query_seed = v224_state_weight(t->candidate, AMA10_JEPA_V224_T_W_QUERY_SEED);
    float *w_read = v224_state_weight(t->candidate, AMA10_JEPA_V224_T_W_READ);
    float *edge_r = v224_state_weight(t->candidate, AMA10_JEPA_V224_T_EDGE_R);
    float *edge_b = v224_state_weight(t->candidate, AMA10_JEPA_V224_T_EDGE_B);
    float *edge_af = v224_state_weight(t->candidate, AMA10_JEPA_V224_T_EDGE_AF);
    float *edge_as = v224_state_weight(t->candidate, AMA10_JEPA_V224_T_EDGE_AS);
    float *edge_u = v224_state_weight(t->candidate, AMA10_JEPA_V224_T_EDGE_U);
    float *edge_v = v224_state_weight(t->candidate, AMA10_JEPA_V224_T_EDGE_V);
    float *edge_w = v224_state_weight(t->candidate, AMA10_JEPA_V224_T_EDGE_W);
    float *node_alpha = v224_state_weight(t->candidate, AMA10_JEPA_V224_T_NODE_ALPHA);
    float *node_bias = v224_state_weight(t->candidate, AMA10_JEPA_V224_T_NODE_BIAS);
    float *node_tau = v224_state_weight(t->candidate, AMA10_JEPA_V224_T_NODE_TAU);
    for (int i = 0; i < AMA10_JEPA_CELL_NODES; ++i)
        memcpy(w_seed + (size_t)i * V224_D, wx + (size_t)i * V224_D,
               (size_t)V224_D * sizeof(float));
    for (int hub = 0; hub < AMA10_SYN_MICRO_HUBS; ++hub) {
        float *dst = w_seed + (size_t)(AMA10_JEPA_CELL_NODES + hub) * V224_D;
        for (int d = 0; d < V224_D; ++d) {
            double sum = 0.0;
            for (int cell = 0; cell < AMA10_SYN_NEURONS_PER_MICRO; ++cell)
                sum += wx[((size_t)hub * AMA10_SYN_NEURONS_PER_MICRO + (size_t)cell) * V224_D + (size_t)d];
            dst[d] = (float)(sum / (double)AMA10_SYN_NEURONS_PER_MICRO);
        }
    }
    for (int circuit = 0; circuit < AMA10_SYN_CIRCUITS; ++circuit) {
        float *dst = w_seed + (size_t)(AMA10_JEPA_CELL_NODES + AMA10_SYN_MICRO_HUBS + circuit) * V224_D;
        for (int d = 0; d < V224_D; ++d) {
            double sum = 0.0;
            for (int hub = 0; hub < AMA10_SYN_MICRO_PER_CIRCUIT; ++hub) {
                size_t hub_index = (size_t)circuit * AMA10_SYN_MICRO_PER_CIRCUIT + (size_t)hub;
                sum += w_seed[(size_t)(AMA10_JEPA_CELL_NODES + (int)hub_index) * V224_D + (size_t)d];
            }
            dst[d] = (float)(sum / (double)AMA10_SYN_MICRO_PER_CIRCUIT);
        }
    }
    if (ama10_jepa_qcps_query_seed_init(w_query_seed) != 0) {
        free(wx); free(wo); free(fast); free(slow); return -4;
    }
    memcpy(w_read, wo, read_count * sizeof(float));
    /* Initialization hypothesis only: core forward applies sigmoid(raw) to
       separate fast/slow multipliers, while QCPS edge_af/as are coefficients
       inside one state-conditioned logit. Direct raw and sigmoid-mapped values
       therefore are not functionally equivalent; expose both as experiments. */
    for (int e = 0; e < V224_E; ++e) {
        edge_r[e] = 1.0f;
        edge_b[e] = 0.0f;
        if (gate_mode == AMA10_JEPA_V224_GATE_INIT_DIRECT_RAW_HYPOTHESIS) {
            edge_af[e] = fast[e];
            edge_as[e] = slow[e];
        } else {
            edge_af[e] = fast[e] >= 0.0f ? 1.0f / (1.0f + expf(-fast[e])) :
                         expf(fast[e]) / (1.0f + expf(fast[e]));
            edge_as[e] = slow[e] >= 0.0f ? 1.0f / (1.0f + expf(-slow[e])) :
                         expf(slow[e]) / (1.0f + expf(slow[e]));
        }
    }
    memset(edge_u, 0, (size_t)V224_E * V224_Q * sizeof(float));
    memset(edge_v, 0, (size_t)V224_E * V224_Q * sizeof(float));
    memset(edge_w, 0, (size_t)V224_E * V224_Q * sizeof(float));
    for (int n = 0; n < V224_N; ++n) {
        node_alpha[n] = 1.0f;
        node_bias[n] = 0.0f;
        node_tau[n] = 2.19722458f; /* sigmoid(tau)=0.9, deterministic trace retention */
    }
    for (size_t i = 0; i < AMA10_JEPA_V224_CKPT_TENSOR_COUNT; ++i) {
        memset(t->candidate->tensors[i].adam_m, 0,
               t->candidate->tensors[i].count * sizeof(float));
        memset(t->candidate->tensors[i].adam_v, 0,
               t->candidate->tensors[i].count * sizeof(float));
    }
    t->candidate->optimizer_step = 0;
    free(wx); free(wo); free(fast); free(slow);
    return 0;
}

int ama10_jepa_v224_train_init_predictor_from_core(ama10_jepa_v224_train_t *t) {
    return ama10_jepa_v224_train_init_predictor_from_core_gate_mode(
        t, AMA10_JEPA_V224_GATE_INIT_DIRECT_RAW_HYPOTHESIS);
}

static int v224_cursor_matches_sources(const ama10_jepa_v224_checkpoint_state_t *state,
                                       const ama10_jepa_v224_cursor_t *cursor) {
    return state && cursor && state->sources_bound &&
           state->train_record_count == cursor->eligible_train_count &&
           state->pair_filter_version == cursor->caption_filter_version &&
           memcmp(state->v224_pack_sha256, cursor->pack_sha256, 32) == 0;
}

int ama10_jepa_v224_train_bind_sampler_cursor(ama10_jepa_v224_train_t *t,
                                              ama10_jepa_v224_sampler_t *sampler) {
    ama10_jepa_v224_cursor_t cursor;
    if (!t || !t->initialized || !t->candidate || !sampler ||
        t->candidate->optimizer_step != 0 ||
        t->candidate->query_schema_version != AMA10_JEPA_QUERY_SCHEMA_VERSION ||
        t->candidate->objective_schema_version != AMA10_JEPA_V224_OBJECTIVE_SCHEMA_VERSION ||
        t->candidate->pair_filter_version != AMA10_JEPA_V224_CAPTION_FILTER_VERSION ||
        ama10_jepa_v224_get_cursor(sampler, &cursor) != 0 || cursor.position != 0 ||
        !v224_cursor_matches_sources(t->candidate, &cursor)) return -1;
    t->candidate->sampler_seed = cursor.seed;
    t->candidate->sampler_epoch = cursor.epoch;
    t->candidate->next_train_record = cursor.position;
    t->candidate->sampler_rng_state = 0;
    t->candidate_revision_valid = 0;
    t->epoch_reset_pending = 0;
    return 0;
}

int ama10_jepa_v224_train_reset_epoch(ama10_jepa_v224_train_t *t,
                                      ama10_jepa_v224_sampler_t *sampler,
                                      uint64_t epoch) {
    ama10_jepa_v224_cursor_t cursor_before, cursor_after;
    if (!t || !t->initialized || !t->candidate || !sampler ||
        ama10_jepa_v224_get_cursor(sampler, &cursor_before) != 0 ||
        !v224_cursor_matches_sources(t->candidate, &cursor_before) ||
        cursor_before.seed != t->candidate->sampler_seed ||
        cursor_before.epoch != t->candidate->sampler_epoch ||
        cursor_before.position != t->candidate->next_train_record) return -1;
    if (ama10_jepa_v224_reset_epoch(sampler, epoch) != 0 ||
        ama10_jepa_v224_get_cursor(sampler, &cursor_after) != 0 ||
        cursor_after.position != 0 || cursor_after.epoch != epoch ||
        cursor_after.seed != t->candidate->sampler_seed ||
        !v224_cursor_matches_sources(t->candidate, &cursor_after)) {
        (void)ama10_jepa_v224_set_cursor(sampler, &cursor_before);
        return -2;
    }
    t->candidate->sampler_epoch = cursor_after.epoch;
    t->candidate->next_train_record = 0;
    t->candidate->sampler_rng_state = 0;
    t->epoch_reset_pending = 1;
    return 0;
}

static int v224_add_prediction_grad(ama10_jepa_v224_train_t *t) {
    ama10_cl_kernel_t k = t->model->kern.k_add_f32;
    int n = V224_ROWS * V224_D;
    if (!k || ama10_ocl_set_arg(k, 0, sizeof(t->d_prediction), &t->d_prediction) != 0 ||
        ama10_ocl_set_arg(k, 1, sizeof(t->d_online), &t->d_online) != 0 ||
        ama10_ocl_set_arg(k, 2, sizeof(t->d_prediction_total), &t->d_prediction_total) != 0 ||
        ama10_ocl_set_arg(k, 3, sizeof(n), &n) != 0) return -1;
    return ama10_ocl_launch_1d(&t->model->ocl, k, (size_t)n, 256);
}

static int v224_adam_config_valid(const ama10_jepa_v224_adam_config_t *cfg) {
    if (!cfg || !isfinite(cfg->learning_rate) || cfg->learning_rate <= 0.0f ||
        !isfinite(cfg->beta1) || cfg->beta1 <= 0.0f || cfg->beta1 >= 1.0f ||
        !isfinite(cfg->beta2) || cfg->beta2 <= 0.0f || cfg->beta2 >= 1.0f ||
        !isfinite(cfg->epsilon) || cfg->epsilon <= 0.0f ||
        !isfinite(cfg->weight_decay) || cfg->weight_decay < 0.0f ||
        (double)cfg->learning_rate * (double)cfg->weight_decay >= 1.0 ||
        !isfinite(cfg->gradient_scale) || cfg->gradient_scale <= 0.0f ||
        !isfinite(cfg->max_grad_norm) || cfg->max_grad_norm < 0.0f) return -1;
    return 0;
}

static int v224_adam_apply_tensor(float *weight, float *adam_m, float *adam_v,
                                  const float *gradient, size_t count,
                                  const ama10_jepa_v224_adam_config_t *cfg,
                                  uint64_t step, float clip_scale) {
    double b1_correction, b2_correction, decay;
    if (!weight || !adam_m || !adam_v || !gradient || count == 0 || step == 0 ||
        v224_adam_config_valid(cfg) != 0 || !isfinite(clip_scale) ||
        clip_scale <= 0.0f) return -1;
    b1_correction = 1.0 - pow((double)cfg->beta1, (double)step);
    b2_correction = 1.0 - pow((double)cfg->beta2, (double)step);
    decay = 1.0 - (double)cfg->learning_rate * (double)cfg->weight_decay;
    if (!isfinite(b1_correction) || !isfinite(b2_correction) ||
        b1_correction <= 0.0 || b2_correction <= 0.0 || !isfinite(decay)) return -2;
    for (size_t i = 0; i < count; ++i)
        if (!isfinite(weight[i]) || !isfinite(adam_m[i]) ||
            !isfinite(adam_v[i]) || adam_v[i] < 0.0f || !isfinite(gradient[i])) return -3;
    /* Validate all resulting values before writing any member of this tensor. */
    for (size_t i = 0; i < count; ++i) {
        double g = (double)gradient[i] * (double)cfg->gradient_scale * (double)clip_scale;
        double m = (double)cfg->beta1 * adam_m[i] + (1.0 - cfg->beta1) * g;
        double v = (double)cfg->beta2 * adam_v[i] + (1.0 - cfg->beta2) * g * g;
        double mh = m / b1_correction, vh = v / b2_correction;
        double w = decay * weight[i] - (double)cfg->learning_rate * mh /
                   (sqrt(vh) + (double)cfg->epsilon);
        if (!isfinite(m) || !isfinite(v) || !isfinite(w) || v < 0.0 ||
            fabs(m) > FLT_MAX || v > FLT_MAX || fabs(w) > FLT_MAX) return -4;
    }
    for (size_t i = 0; i < count; ++i) {
        double g = (double)gradient[i] * (double)cfg->gradient_scale * (double)clip_scale;
        double m = (double)cfg->beta1 * adam_m[i] + (1.0 - cfg->beta1) * g;
        double v = (double)cfg->beta2 * adam_v[i] + (1.0 - cfg->beta2) * g * g;
        double mh = m / b1_correction, vh = v / b2_correction;
        double w = decay * weight[i] - (double)cfg->learning_rate * mh /
                   (sqrt(vh) + (double)cfg->epsilon);
        adam_m[i] = (float)m;
        adam_v[i] = (float)v;
        weight[i] = (float)w;
    }
    return 0;
}

int ama10_jepa_v224_train_adam_self_test(void) {
    ama10_jepa_v224_adam_config_t cfg = {
        0.1f, 0.9f, 0.999f, 1.0e-8f, 0.0f, 1.0f, 0.0f
    };
    float weight[2] = {1.0f, -2.0f};
    float adam_m[2] = {0.0f, 0.0f};
    float adam_v[2] = {0.0f, 0.0f};
    const float gradient[2] = {2.0f, -3.0f};
    const float bad_gradient[2] = {1.0f, NAN};
    float saved_weight[2], saved_m[2], saved_v[2];
    if (v224_adam_config_valid(&cfg) != 0 ||
        v224_adam_apply_tensor(weight, adam_m, adam_v, gradient, 2, &cfg, 1, 1.0f) != 0 ||
        fabsf(weight[0] - 0.9f) > 2.0e-6f || fabsf(weight[1] + 1.9f) > 2.0e-6f ||
        fabsf(adam_m[0] - 0.2f) > 1.0e-6f || fabsf(adam_m[1] + 0.3f) > 1.0e-6f ||
        fabsf(adam_v[0] - 0.004f) > 1.0e-6f || fabsf(adam_v[1] - 0.009f) > 1.0e-6f) return -1;
    memcpy(saved_weight, weight, sizeof(weight));
    memcpy(saved_m, adam_m, sizeof(adam_m));
    memcpy(saved_v, adam_v, sizeof(adam_v));
    if (v224_adam_apply_tensor(weight, adam_m, adam_v, bad_gradient, 2, &cfg, 2, 1.0f) == 0 ||
        memcmp(saved_weight, weight, sizeof(weight)) != 0 ||
        memcmp(saved_m, adam_m, sizeof(adam_m)) != 0 ||
        memcmp(saved_v, adam_v, sizeof(adam_v)) != 0) return -2;
    cfg.learning_rate = NAN;
    if (v224_adam_config_valid(&cfg) == 0) return -3;
    return 0;
}

typedef struct {
    ama10_jepa_v224_checkpoint_state_t state;
    float *owned[AMA10_JEPA_V224_CKPT_TENSOR_COUNT * 3];
} v224_candidate_shadow_t;

static void v224_shadow_free(v224_candidate_shadow_t *shadow) {
    if (!shadow) return;
    for (size_t i = 0; i < AMA10_JEPA_V224_CKPT_TENSOR_COUNT * 3u; ++i)
        free(shadow->owned[i]);
    memset(shadow, 0, sizeof(*shadow));
}

static int v224_shadow_clone(v224_candidate_shadow_t *shadow,
                             const ama10_jepa_v224_checkpoint_state_t *source) {
    if (!shadow || !source) return -1;
    memset(shadow, 0, sizeof(*shadow));
    shadow->state = *source;
    for (size_t i = 0; i < AMA10_JEPA_V224_CKPT_TENSOR_COUNT; ++i) {
        ama10_jepa_v224_tensor_state_t *dst = &shadow->state.tensors[i];
        const ama10_jepa_v224_tensor_state_t *src = &source->tensors[i];
        size_t bytes;
        if (src->count == 0 || src->count > SIZE_MAX / sizeof(float)) goto fail;
        bytes = src->count * sizeof(float);
        for (size_t j = 0; j < 3; ++j) {
            shadow->owned[i * 3u + j] = (float *)malloc(bytes);
            if (!shadow->owned[i * 3u + j]) goto fail;
        }
        memcpy(shadow->owned[i * 3u + 0u], src->weight, bytes);
        memcpy(shadow->owned[i * 3u + 1u], src->adam_m, bytes);
        memcpy(shadow->owned[i * 3u + 2u], src->adam_v, bytes);
        dst->weight = shadow->owned[i * 3u + 0u];
        dst->adam_m = shadow->owned[i * 3u + 1u];
        dst->adam_v = shadow->owned[i * 3u + 2u];
    }
    return 0;
fail:
    v224_shadow_free(shadow);
    return -2;
}

static int v224_state_finite(const ama10_jepa_v224_checkpoint_state_t *state) {
    if (!state) return -1;
    for (size_t i = 0; i < AMA10_JEPA_V224_CKPT_TENSOR_COUNT; ++i) {
        const ama10_jepa_v224_tensor_state_t *tensor = &state->tensors[i];
        if (v224_check_finite(tensor->weight, tensor->count) != 0 ||
            v224_check_finite(tensor->adam_m, tensor->count) != 0 ||
            v224_check_finite(tensor->adam_v, tensor->count) != 0) return -2;
        for (size_t j = 0; j < tensor->count; ++j)
            if (tensor->adam_v[j] < 0.0f) return -3;
    }
    return 0;
}

static int v224_commit_args_valid(const ama10_jepa_v224_train_t *t,
                                  const ama10_jepa_v224_adam_config_t *adam,
                                  const ama10_jepa_v224_commit_paths_t *paths) {
    if (!t || !t->candidate || !paths ||
        !paths->candidate_jvc_path || !paths->source_core_core_path ||
        !paths->source_vision_mmb2_path || !paths->v224_pack_path ||
        !paths->pair_filter_descriptor_path ||
        !paths->candidate_jvc_path[0] || !paths->source_core_core_path[0] ||
        !paths->source_vision_mmb2_path[0] || !paths->v224_pack_path[0] ||
        !paths->pair_filter_descriptor_path[0] ||
        ama10_jepa_v224_checkpoint_paths_valid(paths->candidate_jvc_path,
            paths->source_core_core_path, paths->source_vision_mmb2_path,
            paths->v224_pack_path, paths->pair_filter_descriptor_path) != 0 ||
        v224_adam_config_valid(adam) != 0) return -1;
    const ama10_jepa_v224_checkpoint_state_t *state = t->candidate;
    if (!state->sources_bound ||
        state->query_schema_version != AMA10_JEPA_QUERY_SCHEMA_VERSION ||
        state->objective_schema_version != AMA10_JEPA_V224_OBJECTIVE_SCHEMA_VERSION ||
        state->pair_filter_version != AMA10_JEPA_V224_CAPTION_FILTER_VERSION ||
        state->train_record_count == 0 || v224_validate_state(t->candidate) != 0 ||
        v224_state_finite(state) != 0 || state->optimizer_step == UINT64_MAX) return -2;
    return 0;
}

static int v224_collect_qcps_gradients(ama10_jepa_v224_train_t *t,
                                       float **out_gradients,
                                       double *out_norm) {
    ama10_cl_mem_t grad_mem[AMA10_JEPA_V224_CKPT_TENSOR_COUNT];
    double sum_sq = 0.0;
    if (!t || !out_gradients || !out_norm) return -1;
    grad_mem[0] = t->grads.w_seed; grad_mem[1] = t->grads.w_query_seed;
    grad_mem[2] = t->grads.w_read; grad_mem[3] = t->grads.edge_r;
    grad_mem[4] = t->grads.edge_b; grad_mem[5] = t->grads.edge_af;
    grad_mem[6] = t->grads.edge_as; grad_mem[7] = t->grads.edge_u;
    grad_mem[8] = t->grads.edge_v; grad_mem[9] = t->grads.edge_w;
    grad_mem[10] = t->grads.node_alpha; grad_mem[11] = t->grads.node_bias;
    grad_mem[12] = t->grads.node_tau;
    *out_norm = 0.0;
    for (size_t i = 0; i < AMA10_JEPA_V224_CKPT_TENSOR_COUNT; ++i) {
        size_t count = v224_tensor_count((ama10_jepa_v224_tensor_id_t)i);
        if (!out_gradients[i] || ama10_ocl_d2h(&t->model->ocl, out_gradients[i],
                grad_mem[i], 0, count * sizeof(float)) != 0 ||
            v224_check_finite(out_gradients[i], count) != 0) return -2;
        for (size_t j = 0; j < count; ++j) {
            double value = (double)out_gradients[i][j];
            sum_sq += value * value;
        }
    }
    if (!isfinite(sum_sq) || sum_sq < 0.0) return -3;
    *out_norm = sqrt(sum_sq);
    return isfinite(*out_norm) ? 0 : -4;
}

static int v224_copy_shadow_into_active(ama10_jepa_v224_checkpoint_state_t *active,
                                        const ama10_jepa_v224_checkpoint_state_t *shadow) {
    if (!active || !shadow) return -1;
    for (size_t i = 0; i < AMA10_JEPA_V224_CKPT_TENSOR_COUNT; ++i) {
        if (active->tensors[i].count != shadow->tensors[i].count ||
            !active->tensors[i].weight || !active->tensors[i].adam_m ||
            !active->tensors[i].adam_v || !shadow->tensors[i].weight ||
            !shadow->tensors[i].adam_m || !shadow->tensors[i].adam_v) return -1;
    }
    for (size_t i = 0; i < AMA10_JEPA_V224_CKPT_TENSOR_COUNT; ++i) {
        size_t bytes = active->tensors[i].count * sizeof(float);
        memcpy(active->tensors[i].weight, shadow->tensors[i].weight, bytes);
        memcpy(active->tensors[i].adam_m, shadow->tensors[i].adam_m, bytes);
        memcpy(active->tensors[i].adam_v, shadow->tensors[i].adam_v, bytes);
    }
    active->optimizer_step = shadow->optimizer_step;
    active->sampler_epoch = shadow->sampler_epoch;
    active->next_train_record = shadow->next_train_record;
    active->train_record_count = shadow->train_record_count;
    active->sampler_seed = shadow->sampler_seed;
    active->sampler_rng_state = shadow->sampler_rng_state;
    return 0;
}

static int v224_stage_joint_candidate(
    v224_candidate_shadow_t *shadow,
    const ama10_jepa_v224_checkpoint_state_t *active,
    float *const *gradients,
    const ama10_jepa_v224_adam_config_t *adam,
    float clip_scale,
    const ama10_jepa_v224_cursor_t *cursor_before,
    const ama10_jepa_v224_cursor_t *cursor_after,
    uint64_t expected_step) {
    if (!shadow || !active || !gradients || v224_adam_config_valid(adam) != 0 ||
        !isfinite(clip_scale) || clip_scale <= 0.0f || clip_scale > 1.0f ||
        !cursor_before || !cursor_after || expected_step == 0 ||
        active->optimizer_step == UINT64_MAX ||
        expected_step != active->optimizer_step + 1u ||
        cursor_before->schema_version != AMA10_JEPA_V224_SCHEMA_VERSION ||
        cursor_after->schema_version != cursor_before->schema_version ||
        cursor_before->position >= cursor_before->eligible_train_count ||
        cursor_after->position != cursor_before->position + 1u ||
        cursor_before->epoch != cursor_after->epoch ||
        cursor_before->seed != cursor_after->seed ||
        cursor_before->eligible_train_count != cursor_after->eligible_train_count ||
        cursor_before->caption_filter_version != cursor_after->caption_filter_version ||
        cursor_before->excluded_train_count != cursor_after->excluded_train_count ||
        memcmp(cursor_before->pack_sha256, cursor_after->pack_sha256, 32) != 0 ||
        memcmp(cursor_before->excluded_train_ids_sha256,
               cursor_after->excluded_train_ids_sha256, 32) != 0 ||
        active->sampler_seed != cursor_before->seed ||
        active->sampler_epoch != cursor_before->epoch ||
        active->next_train_record != cursor_before->position ||
        active->train_record_count != cursor_before->eligible_train_count ||
        active->pair_filter_version != cursor_before->caption_filter_version ||
        memcmp(active->v224_pack_sha256, cursor_before->pack_sha256, 32) != 0) return -1;

    if (v224_shadow_clone(shadow, active) != 0) return -2;
    for (size_t i = 0; i < AMA10_JEPA_V224_CKPT_TENSOR_COUNT; ++i) {
        ama10_jepa_v224_tensor_state_t *tensor = &shadow->state.tensors[i];
        if (!gradients[i] || v224_adam_apply_tensor(tensor->weight,
                tensor->adam_m, tensor->adam_v, gradients[i], tensor->count,
                adam, expected_step, clip_scale) != 0) {
            v224_shadow_free(shadow);
            return -3;
        }
    }
    shadow->state.optimizer_step = expected_step;
    shadow->state.sampler_epoch = cursor_after->epoch;
    shadow->state.next_train_record = cursor_after->position;
    shadow->state.train_record_count = cursor_after->eligible_train_count;
    shadow->state.sampler_seed = cursor_after->seed;
    shadow->state.sampler_rng_state = 0;
    if (v224_state_finite(&shadow->state) != 0) {
        v224_shadow_free(shadow);
        return -4;
    }
    return 0;
}

static int v224_write_guard_fixture(const char *path, const uint8_t *bytes, size_t count) {
    FILE *fp;
    int rc = 0;
    if (!path || !bytes || count == 0 || !(fp = fopen(path, "wbx"))) return -1;
    if (fwrite(bytes, 1, count, fp) != count || fflush(fp) != 0 || ferror(fp)) rc = -2;
    if (fclose(fp) != 0) rc = -2;
    return rc;
}

static int v224_guard_fixture_matches(const char *path, const uint8_t *expected, size_t count) {
    uint8_t actual[96];
    FILE *fp;
    int ok;
    if (!path || !expected || count == 0 || count > sizeof(actual) || !(fp = fopen(path, "rb")))
        return 0;
    ok = fread(actual, 1, count, fp) == count && fgetc(fp) == EOF && !ferror(fp) &&
         memcmp(actual, expected, count) == 0;
    if (fclose(fp) != 0) ok = 0;
    return ok;
}

static int v224_generation_path_self_test(void) {
    static const char *const core = "runs/acceptance_20261216/path_guard_source.ama";
    static const char *const vision = "runs/acceptance_20261216/path_guard_teacher.mmb2";
    static const char *const pack = "runs/acceptance_20261216/path_guard_pairs.bin";
    static const char *const filter = "runs/acceptance_20261216/path_guard_filter.json";
    static const uint8_t source_alias_bytes[] = "synthetic pending source-alias journal";
    static const uint8_t protected_bytes[] = "synthetic pending protected-name journal";
    static const uint8_t lock_bytes[] = "AGL1 AMA10-TRAIN-GENERATION-LOCK\n";
    struct timespec now;
    char candidate[512], source_alias[512], protected_candidate[512], protected_artifact[512];
    char lock_path[512];
    FILE *first_lock = NULL, *second_lock = NULL;
    int wrote_alias = 0, wrote_protected = 0, rc = -1;
    const char *fail_stage = "setup";
    if (timespec_get(&now, TIME_UTC) != TIME_UTC) return -1;
    int n = snprintf(candidate, sizeof(candidate),
        "runs/acceptance_20261216/path_guard_%lld_%09ld.amj1",
        (long long)now.tv_sec, now.tv_nsec);
    if (n < 0 || (size_t)n >= sizeof(candidate)) return -1;
    n = snprintf(source_alias, sizeof(source_alias), "%s.txn", candidate);
    if (n < 0 || (size_t)n >= sizeof(source_alias)) return -1;
    n = snprintf(protected_candidate, sizeof(protected_candidate),
        "runs/acceptance_20261216/protected_baseline.ama.guard_%lld_%09ld.amj1",
        (long long)now.tv_sec, now.tv_nsec);
    if (n < 0 || (size_t)n >= sizeof(protected_candidate)) return -1;
    n = snprintf(protected_artifact, sizeof(protected_artifact), "%s.txn", protected_candidate);
    if (n < 0 || (size_t)n >= sizeof(protected_artifact)) return -1;
    n = snprintf(lock_path, sizeof(lock_path), "%s.lock", candidate);
    if (n < 0 || (size_t)n >= sizeof(lock_path)) return -1;

    if (ama10_jepa_v224_checkpoint_paths_valid("runs/acceptance_20261216/path_import.jvc",
            core, vision, pack, filter) != 0) { fail_stage = "jvc-import-accepted-path"; goto done; }
    if (ama10_jepa_v224_checkpoint_generation_paths_valid(candidate, core, vision, pack, filter) != 0) {
        fail_stage = "amj1-candidate-rejected"; goto done;
    }
    if (ama10_jepa_v224_checkpoint_generation_paths_valid(
            "runs/acceptance_20261216/candidate.ama.candidate.amj1",
            core, vision, pack, filter) != 0) { fail_stage = "prod-candidate-blocked"; goto done; }
    if (ama10_jepa_v224_checkpoint_paths_valid(candidate, core, vision, pack, filter) == 0) {
        fail_stage = "amj1-accepted-as-jvc"; goto done;
    }
    if (ama10_jepa_v224_checkpoint_generation_paths_valid("runs/acceptance_20261216/path_wrong.jvc",
            core, vision, pack, filter) == 0) { fail_stage = "wrong-extension-accepted"; goto done; }
    if (ama10_jepa_v224_checkpoint_generation_paths_valid(
            "runs/acceptance_20261216/../path_traversal.amj1", core, vision, pack, filter) == 0) {
        fail_stage = "parent-component-accepted"; goto done;
    }

    if (v224_write_guard_fixture(source_alias, source_alias_bytes, sizeof(source_alias_bytes) - 1u) != 0)
        { fail_stage = "source-alias-fixture-write"; goto done; }
    wrote_alias = 1;
    if (ama10_jepa_v224_checkpoint_generation_paths_valid(candidate, core, vision, pack,
            source_alias) == 0 ||
        !v224_guard_fixture_matches(source_alias, source_alias_bytes,
                                    sizeof(source_alias_bytes) - 1u)) {
        fail_stage = "source-alias-rejection-or-preservation"; goto done;
    }

    if (v224_write_guard_fixture(protected_artifact, protected_bytes, sizeof(protected_bytes) - 1u) != 0)
        { fail_stage = "protected-fixture-write"; goto done; }
    wrote_protected = 1;
    if (ama10_jepa_v224_checkpoint_generation_paths_valid(protected_candidate, core,
            vision, pack, filter) == 0 ||
        !v224_guard_fixture_matches(protected_artifact, protected_bytes,
                                    sizeof(protected_bytes) - 1u)) {
        fail_stage = "protected-baseline-rejection-or-preservation"; goto done;
    }

    first_lock = fopen(lock_path, "wx");
    if (!first_lock) { fail_stage = "exclusive-lock-first-open"; goto done; }
    if (fwrite(lock_bytes, 1, sizeof(lock_bytes) - 1u, first_lock) != sizeof(lock_bytes) - 1u ||
        fflush(first_lock) != 0 || ferror(first_lock)) { fail_stage = "exclusive-lock-write"; goto done; }
    second_lock = fopen(lock_path, "wx");
    if (second_lock) { fail_stage = "exclusive-lock-second-open-succeeded"; goto done; }
    if (fclose(first_lock) != 0) { first_lock = NULL; fail_stage = "exclusive-lock-close"; goto done; }
    first_lock = NULL;
    if (remove(lock_path) != 0) { fail_stage = "exclusive-lock-remove"; goto done; }
    rc = 0;
done:
    if (rc != 0) fprintf(stderr, "[JEPA-JOINT-STAGE-SELF-TEST] internal fail stage=path-%s\n", fail_stage);
    if (second_lock) (void)fclose(second_lock);
    if (first_lock) (void)fclose(first_lock);
    (void)remove(lock_path);
    if (wrote_alias) (void)remove(source_alias);
    if (wrote_protected) (void)remove(protected_artifact);
    return rc;
}

int ama10_jepa_v224_joint_stage_self_test(void) {
    ama10_jepa_v224_checkpoint_state_t active;
    v224_candidate_shadow_t staged;
    ama10_jepa_v224_cursor_t before, after, bad_after;
    ama10_jepa_v224_adam_config_t adam = {
        0.01f, 0.9f, 0.999f, 1.0e-8f, 0.0f, 1.0f, 0.0f
    };
    float *gradients[AMA10_JEPA_V224_CKPT_TENSOR_COUNT] = {0};
    uint8_t original[AMA10_JEPA_V224_CKPT_TENSOR_COUNT][3 * sizeof(float)];
    int initialized = 0, rc = -1;
    const char *fail_stage = "setup";
    memset(&active, 0, sizeof(active));
    memset(&staged, 0, sizeof(staged));
    memset(&before, 0, sizeof(before));
    memset(&after, 0, sizeof(after));
    memset(original, 0, sizeof(original));
    int path_test_rc = v224_generation_path_self_test();
    if (path_test_rc != 0) {
        fprintf(stderr, "[JEPA-JOINT-STAGE-SELF-TEST] internal fail stage=generation-path rc=%d\n", path_test_rc);
        return -1;
    }
    if (ama10_jepa_v224_checkpoint_state_init(&active) != 0) {
        fprintf(stderr, "[JEPA-JOINT-STAGE-SELF-TEST] internal fail stage=state-init\n");
        return -1;
    }
    initialized = 1;
    active.query_schema_version = AMA10_JEPA_QUERY_SCHEMA_VERSION;
    active.objective_schema_version = AMA10_JEPA_V224_OBJECTIVE_SCHEMA_VERSION;
    active.pair_filter_version = AMA10_JEPA_V224_CAPTION_FILTER_VERSION;
    active.optimizer_step = 0;
    active.sampler_epoch = 3;
    active.next_train_record = 2;
    active.train_record_count = 5;
    active.sampler_seed = 0x5a17ULL;
    active.sources_bound = 1;
    for (size_t j = 0; j < 32; ++j) {
        active.v224_pack_sha256[j] = (uint8_t)(j + 1u);
        before.pack_sha256[j] = (uint8_t)(j + 1u);
        after.pack_sha256[j] = (uint8_t)(j + 1u);
        before.excluded_train_ids_sha256[j] = (uint8_t)(0xa0u + j);
        after.excluded_train_ids_sha256[j] = (uint8_t)(0xa0u + j);
    }
    before.schema_version = after.schema_version = AMA10_JEPA_V224_SCHEMA_VERSION;
    before.seed = after.seed = active.sampler_seed;
    before.epoch = after.epoch = active.sampler_epoch;
    before.position = active.next_train_record;
    after.position = before.position + 1u;
    before.caption_filter_version = after.caption_filter_version = active.pair_filter_version;
    before.eligible_train_count = after.eligible_train_count = (uint32_t)active.train_record_count;
    before.excluded_train_count = after.excluded_train_count = 7;

    for (size_t i = 0; i < AMA10_JEPA_V224_CKPT_TENSOR_COUNT; ++i) {
        size_t count = active.tensors[i].count;
        gradients[i] = (float *)calloc(count, sizeof(float));
        if (!gradients[i]) { fail_stage = "gradient-allocation"; goto done; }
        active.tensors[i].weight[0] = 1.0f;
        gradients[i][0] = 0.1f;
        memcpy(original[i], active.tensors[i].weight, sizeof(float));
        memcpy(original[i] + sizeof(float), active.tensors[i].adam_m, sizeof(float));
        memcpy(original[i] + 2 * sizeof(float), active.tensors[i].adam_v, sizeof(float));
    }
    bad_after = after;
    bad_after.position++;
    if (v224_stage_joint_candidate(&staged, &active, gradients, &adam, 1.0f,
            &before, &bad_after, 1) == 0) { fail_stage = "invalid-cursor-accepted"; goto done; }
    for (size_t i = 0; i < AMA10_JEPA_V224_CKPT_TENSOR_COUNT; ++i) {
        if (memcmp(original[i], active.tensors[i].weight, sizeof(float)) != 0 ||
            memcmp(original[i] + sizeof(float), active.tensors[i].adam_m, sizeof(float)) != 0 ||
            memcmp(original[i] + 2 * sizeof(float), active.tensors[i].adam_v, sizeof(float)) != 0)
            { fail_stage = "invalid-cursor-mutated-active"; goto done; }
    }
    gradients[AMA10_JEPA_V224_CKPT_TENSOR_COUNT - 1u][0] = NAN;
    if (v224_stage_joint_candidate(&staged, &active, gradients, &adam, 1.0f,
            &before, &after, 1) == 0 || staged.state.tensors[0].weight != NULL) {
        fail_stage = "nan-gradient-accepted-or-partially-staged"; goto done;
    }
    gradients[AMA10_JEPA_V224_CKPT_TENSOR_COUNT - 1u][0] = 0.1f;
    if (v224_stage_joint_candidate(&staged, &active, gradients, &adam, 1.0f,
            &before, &after, 1) != 0 || staged.state.optimizer_step != 1 ||
        staged.state.next_train_record != after.position ||
        staged.state.sampler_epoch != after.epoch || staged.state.sampler_seed != after.seed ||
        active.optimizer_step != 0 || active.next_train_record != before.position ||
        staged.state.tensors[0].weight[0] >= active.tensors[0].weight[0]) {
        fail_stage = "valid-candidate-stage"; goto done;
    }
    if (v224_copy_shadow_into_active(&active, &staged.state) != 0 ||
        active.optimizer_step != staged.state.optimizer_step ||
        active.next_train_record != staged.state.next_train_record ||
        active.tensors[0].weight[0] != staged.state.tensors[0].weight[0]) {
        fail_stage = "candidate-copy-into-active"; goto done;
    }
    rc = 0;
done:
    if (rc != 0) fprintf(stderr, "[JEPA-JOINT-STAGE-SELF-TEST] internal fail stage=%s\n", fail_stage);
    v224_shadow_free(&staged);
    for (size_t i = 0; i < AMA10_JEPA_V224_CKPT_TENSOR_COUNT; ++i) free(gradients[i]);
    if (initialized) ama10_jepa_v224_checkpoint_state_free(&active);
    return rc;
}

static int v224_validate_pair_common(const ama10_jepa_v224_pair_t *pair,
                                     ama10_jepa_v224_split_t expected_split,
                                     size_t caption_limit) {
    if (!pair || pair->schema_version != AMA10_JEPA_V224_SCHEMA_VERSION ||
        pair->split != expected_split || !pair->rgb ||
        pair->rgb_bytes != (size_t)AMA10_JEPA_V224_HEIGHT * AMA10_JEPA_V224_WIDTH * 3u ||
        !pair->caption_utf8 || pair->caption_bytes == 0 || pair->caption_bytes > INT_MAX ||
        pair->caption_bytes > caption_limit ||
        pair->context_ref_count != pair->caption_bytes || !pair->context_refs ||
        pair->target_ref_count != AMA10_JEPA_V224_TARGET_REFS || !pair->target_refs) return -1;
    if (ama10_jepa_target_pair_validate(&pair->query,
            pair->context_refs, pair->context_ref_count,
            pair->target_refs, pair->target_ref_count) != AMA10_JEPA_QUERY_OK) return -2;
    for (size_t i = 0; i < pair->context_ref_count; ++i)
        if (pair->context_refs[i].modality != AMA10_JEPA_QUERY_TEXT ||
            pair->context_refs[i].coordinate[0] != (uint32_t)i) return -3;
    for (size_t i = 0; i < pair->target_ref_count; ++i) {
        size_t row = i / AMA10_JEPA_V224_TARGET_GRID;
        size_t col = i % AMA10_JEPA_V224_TARGET_GRID;
        if (pair->target_refs[i].modality != AMA10_JEPA_QUERY_IMAGE ||
            pair->target_refs[i].coordinate[0] != row ||
            pair->target_refs[i].coordinate[1] != col) return -4;
    }
    return 0;
}

static int v224_validate_train_pair(const ama10_jepa_v224_pair_t *pair) {
    return v224_validate_pair_common(pair, AMA10_JEPA_V224_SPLIT_TRAIN,
                                     AMA10_JEPA_V224_CAPTION_BYTES);
}

static int v224_validate_readonly_pair(const ama10_jepa_v224_pair_t *pair) {
    return v224_validate_pair_common(pair, AMA10_JEPA_V224_SPLIT_HELDOUT,
                                     AMA10_JEPA_V224_READONLY_MAX_CAPTION_BYTES);
}

/* Pure CPU boundary/split test for the validators used by the train and
   read-only forward paths. It intentionally requires no trainer or OpenCL. */
int ama10_jepa_v224_validator_self_test(void) {
    static const size_t lengths[] = {128u, 129u, 242u, 513u};
    static uint8_t rgb[(size_t)AMA10_JEPA_V224_HEIGHT * AMA10_JEPA_V224_WIDTH * 3u];
    static uint8_t caption[513u];
    ama10_jepa_token_ref_t context_refs[513];
    ama10_jepa_token_ref_t target_refs[AMA10_JEPA_V224_TARGET_REFS];
    ama10_jepa_v224_pair_t pair;
    ama10_jepa_target_query_t query;

    memset(&query, 0, sizeof(query));
    query.schema_version = AMA10_JEPA_QUERY_SCHEMA_VERSION;
    query.source_modality_mask = AMA10_JEPA_QUERY_MODALITY_BIT(AMA10_JEPA_QUERY_TEXT);
    query.target_modality = AMA10_JEPA_QUERY_IMAGE;
    query.target_rank = 2u;
    query.target_extent[0] = AMA10_JEPA_V224_TARGET_GRID;
    query.target_extent[1] = AMA10_JEPA_V224_TARGET_GRID;
    query.target_size[0] = AMA10_JEPA_V224_TARGET_GRID;
    query.target_size[1] = AMA10_JEPA_V224_TARGET_GRID;
    for (size_t i = 0; i < sizeof(context_refs) / sizeof(context_refs[0]); ++i) {
        memset(&context_refs[i], 0, sizeof(context_refs[i]));
        context_refs[i].modality = AMA10_JEPA_QUERY_TEXT;
        context_refs[i].coordinate[0] = (uint32_t)i;
    }
    for (size_t i = 0; i < AMA10_JEPA_V224_TARGET_REFS; ++i) {
        memset(&target_refs[i], 0, sizeof(target_refs[i]));
        target_refs[i].modality = AMA10_JEPA_QUERY_IMAGE;
        target_refs[i].coordinate[0] = (uint32_t)(i / AMA10_JEPA_V224_TARGET_GRID);
        target_refs[i].coordinate[1] = (uint32_t)(i % AMA10_JEPA_V224_TARGET_GRID);
    }

    for (size_t k = 0; k < sizeof(lengths) / sizeof(lengths[0]); ++k) {
        const size_t n = lengths[k];
        memset(&pair, 0, sizeof(pair));
        query.source_extent[AMA10_JEPA_QUERY_TEXT][0] = (uint32_t)n;
        pair.schema_version = AMA10_JEPA_V224_SCHEMA_VERSION;
        pair.split = AMA10_JEPA_V224_SPLIT_TRAIN;
        pair.rgb = rgb;
        pair.rgb_bytes = (size_t)AMA10_JEPA_V224_HEIGHT * AMA10_JEPA_V224_WIDTH * 3u;
        pair.caption_utf8 = caption;
        pair.caption_bytes = n;
        pair.context_refs = context_refs;
        pair.context_ref_count = n;
        pair.target_refs = target_refs;
        pair.target_ref_count = AMA10_JEPA_V224_TARGET_REFS;
        pair.query = query;
        if (ama10_jepa_target_query_encode(&pair.query, pair.query_features) != AMA10_JEPA_QUERY_OK)
            return -1;
        if ((v224_validate_train_pair(&pair) == 0) != (n == AMA10_JEPA_V224_CAPTION_BYTES) ||
            v224_validate_readonly_pair(&pair) == 0) return -2;

        pair.split = AMA10_JEPA_V224_SPLIT_HELDOUT;
        if ((v224_validate_readonly_pair(&pair) == 0) !=
                (n <= AMA10_JEPA_V224_READONLY_MAX_CAPTION_BYTES) ||
            v224_validate_train_pair(&pair) == 0) return -3;
    }
    return 0;
}

static int v224_build_queries(const ama10_jepa_v224_pair_t *pair, float *rows) {
    if (!pair || !rows) return -1;
    for (size_t i = 0; i < pair->target_ref_count; ++i) {
        ama10_jepa_target_query_t query = pair->query;
        query.target_origin[0] = pair->target_refs[i].coordinate[0];
        query.target_origin[1] = pair->target_refs[i].coordinate[1];
        query.target_origin[2] = 0;
        query.target_size[0] = 1;
        query.target_size[1] = 1;
        query.target_size[2] = 0;
        if (ama10_jepa_target_query_validate(&query) != AMA10_JEPA_QUERY_OK ||
            ama10_jepa_target_query_encode(&query, rows + i * V224_Q) != AMA10_JEPA_QUERY_OK) return -2;
    }
    return 0;
}

static int v224_utf8_span_valid(const uint8_t *text, size_t length) {
    size_t i = 0;
    if (!text || length == 0) return -1;
    while (i < length) {
        uint8_t c = text[i];
        if (c == 0) return -2;
        if (c <= 0x7fu) { ++i; continue; }
        if (c >= 0xc2u && c <= 0xdfu) {
            if (i + 1u >= length || text[i + 1u] < 0x80u || text[i + 1u] > 0xbfu) return -3;
            i += 2u;
            continue;
        }
        if (c >= 0xe0u && c <= 0xefu) {
            if (i + 2u >= length || text[i + 1u] < 0x80u || text[i + 1u] > 0xbfu ||
                text[i + 2u] < 0x80u || text[i + 2u] > 0xbfu ||
                (c == 0xe0u && text[i + 1u] < 0xa0u) ||
                (c == 0xedu && text[i + 1u] >= 0xa0u)) return -4;
            i += 3u;
            continue;
        }
        if (c >= 0xf0u && c <= 0xf4u) {
            if (i + 3u >= length || text[i + 1u] < 0x80u || text[i + 1u] > 0xbfu ||
                text[i + 2u] < 0x80u || text[i + 2u] > 0xbfu ||
                text[i + 3u] < 0x80u || text[i + 3u] > 0xbfu ||
                (c == 0xf0u && text[i + 1u] < 0x90u) ||
                (c == 0xf4u && text[i + 1u] >= 0x90u)) return -5;
            i += 4u;
            continue;
        }
        return -6;
    }
    return 0;
}

static int v224_reserve_context_workspace(ama10_jepa_v224_train_t *t,
                                         size_t required_tokens) {
    size_t new_capacity, old_capacity, elements, bytes;
    float *embeds = NULL, *hidden = NULL, *d_hidden = NULL, *d_embeds = NULL;
    if (!t || !t->model || required_tokens == 0 ||
        required_tokens > (size_t)t->model->cfg.max_core_len ||
        required_tokens > AMA10_JEPA_V224_READONLY_MAX_CAPTION_BYTES ||
        required_tokens > (size_t)INT_MAX) return -1;
    if (required_tokens <= (size_t)t->max_context) return 0;
    old_capacity = (size_t)t->max_context;
    new_capacity = old_capacity <= SIZE_MAX / 2u ? old_capacity * 2u : old_capacity;
    if (new_capacity < required_tokens) new_capacity = required_tokens;
    if (new_capacity > (size_t)t->model->cfg.max_core_len)
        new_capacity = (size_t)t->model->cfg.max_core_len;
    if (new_capacity > AMA10_JEPA_V224_READONLY_MAX_CAPTION_BYTES)
        new_capacity = AMA10_JEPA_V224_READONLY_MAX_CAPTION_BYTES;
    if (new_capacity < required_tokens || new_capacity > SIZE_MAX / (size_t)V224_D ||
        new_capacity * (size_t)V224_D > SIZE_MAX / sizeof(float)) return -2;
    elements = new_capacity * (size_t)V224_D;
    bytes = elements * sizeof(float);
    embeds = (float *)malloc(bytes);
    hidden = (float *)malloc(bytes);
    d_hidden = (float *)malloc(bytes);
    d_embeds = (float *)malloc(bytes);
    if (!embeds || !hidden || !d_hidden || !d_embeds) {
        free(embeds); free(hidden); free(d_hidden); free(d_embeds);
        return -3;
    }
    free(t->embeds); free(t->hidden); free(t->d_hidden); free(t->d_embeds);
    t->embeds = embeds;
    t->hidden = hidden;
    t->d_hidden = d_hidden;
    t->d_embeds = d_embeds;
    t->max_context = (int)new_capacity;
    return 0;
}

static int v224_make_readonly_pair(ama10_jepa_v224_train_t *t,
                                   const uint8_t *rgb, size_t rgb_bytes,
                                   const uint8_t *caption_utf8, size_t caption_bytes,
                                   ama10_jepa_token_ref_t *context_refs,
                                   ama10_jepa_token_ref_t target_refs[AMA10_JEPA_V224_TARGET_REFS],
                                   ama10_jepa_v224_pair_t *pair) {
    ama10_jepa_target_query_t query;
    const size_t expected_rgb = (size_t)AMA10_JEPA_V224_HEIGHT *
        (size_t)AMA10_JEPA_V224_WIDTH * 3u;
    if (!t || !t->initialized || !t->model || !t->candidate || !rgb ||
        rgb_bytes != expected_rgb || !caption_utf8 || caption_bytes == 0 ||
        caption_bytes > (size_t)t->model->cfg.max_core_len ||
        caption_bytes > (size_t)t->model->cfg.max_byte_len ||
        caption_bytes > AMA10_JEPA_V224_READONLY_MAX_CAPTION_BYTES ||
        caption_bytes > (size_t)INT_MAX || !context_refs || !target_refs || !pair ||
        v224_utf8_span_valid(caption_utf8, caption_bytes) != 0) return -1;

    memset(&query, 0, sizeof(query));
    query.schema_version = AMA10_JEPA_QUERY_SCHEMA_VERSION;
    query.source_modality_mask = AMA10_JEPA_QUERY_MODALITY_BIT(AMA10_JEPA_QUERY_TEXT);
    query.target_modality = AMA10_JEPA_QUERY_IMAGE;
    query.target_rank = 2;
    query.source_extent[AMA10_JEPA_QUERY_TEXT][0] = (uint32_t)caption_bytes;
    query.target_extent[0] = AMA10_JEPA_V224_TARGET_GRID;
    query.target_extent[1] = AMA10_JEPA_V224_TARGET_GRID;
    query.target_size[0] = AMA10_JEPA_V224_TARGET_GRID;
    query.target_size[1] = AMA10_JEPA_V224_TARGET_GRID;
    for (size_t i = 0; i < caption_bytes; ++i) {
        memset(&context_refs[i], 0, sizeof(context_refs[i]));
        context_refs[i].modality = AMA10_JEPA_QUERY_TEXT;
        context_refs[i].coordinate[0] = (uint32_t)i;
    }
    for (size_t i = 0; i < AMA10_JEPA_V224_TARGET_REFS; ++i) {
        memset(&target_refs[i], 0, sizeof(target_refs[i]));
        target_refs[i].modality = AMA10_JEPA_QUERY_IMAGE;
        target_refs[i].coordinate[0] = (uint32_t)(i / AMA10_JEPA_V224_TARGET_GRID);
        target_refs[i].coordinate[1] = (uint32_t)(i % AMA10_JEPA_V224_TARGET_GRID);
    }
    memset(pair, 0, sizeof(*pair));
    pair->schema_version = AMA10_JEPA_V224_SCHEMA_VERSION;
    pair->split = AMA10_JEPA_V224_SPLIT_HELDOUT;
    pair->rgb = rgb;
    pair->rgb_bytes = rgb_bytes;
    pair->caption_utf8 = caption_utf8;
    pair->caption_bytes = caption_bytes;
    pair->context_refs = context_refs;
    pair->context_ref_count = caption_bytes;
    pair->target_refs = target_refs;
    pair->target_ref_count = AMA10_JEPA_V224_TARGET_REFS;
    pair->query = query;
    if (ama10_jepa_target_query_encode(&pair->query, pair->query_features) != AMA10_JEPA_QUERY_OK)
        return -2;
    return v224_validate_readonly_pair(pair);
}

static int v224_make_readonly_pair_alloc(ama10_jepa_v224_train_t *t,
                                         const uint8_t *rgb, size_t rgb_bytes,
                                         const uint8_t *caption_utf8, size_t caption_bytes,
                                         ama10_jepa_v224_pair_t *pair,
                                         ama10_jepa_token_ref_t **out_context_refs,
                                         ama10_jepa_token_ref_t target_refs[AMA10_JEPA_V224_TARGET_REFS]) {
    ama10_jepa_token_ref_t *context_refs;
    size_t context_ref_bytes;
    int rc;
    if (!out_context_refs) return -1;
    *out_context_refs = NULL;
    if (!t || !t->model || !pair || !rgb || !caption_utf8 ||
        rgb_bytes != (size_t)AMA10_JEPA_V224_HEIGHT *
            (size_t)AMA10_JEPA_V224_WIDTH * 3u ||
        caption_bytes == 0 || caption_bytes > (size_t)t->model->cfg.max_core_len ||
        caption_bytes > (size_t)t->model->cfg.max_byte_len ||
        caption_bytes > AMA10_JEPA_V224_READONLY_MAX_CAPTION_BYTES ||
        caption_bytes > (size_t)INT_MAX ||
        caption_bytes > SIZE_MAX / sizeof(*context_refs) ||
        v224_utf8_span_valid(caption_utf8, caption_bytes) != 0) return -2;
    context_ref_bytes = caption_bytes * sizeof(*context_refs);
    context_refs = (ama10_jepa_token_ref_t *)malloc(context_ref_bytes);
    if (!context_refs) return -3;
    rc = v224_make_readonly_pair(t, rgb, rgb_bytes, caption_utf8, caption_bytes,
            context_refs, target_refs, pair);
    if (rc != 0) { free(context_refs); return -4; }
    *out_context_refs = context_refs;
    return 0;
}

static int v224_forward_pair_impl(ama10_jepa_v224_train_t *t,
                                  const ama10_jepa_v224_pair_t *pair,
                                  v224_pair_use_t pair_use,
                                  int reset_state_after,
                                  float *out_prediction,
                                  float *out_teacher_target) {
    const size_t edge_bytes = (size_t)V224_ROWS * V224_E * sizeof(float);
    const size_t node_bytes = (size_t)V224_ROWS * V224_N * sizeof(float);
    const size_t context_bytes = (size_t)V224_ROWS * V224_D * sizeof(float);
    const size_t query_bytes = (size_t)V224_ROWS * V224_Q * sizeof(float);
    const size_t prediction_count = (size_t)V224_ROWS * V224_D;
    const size_t prediction_bytes = prediction_count * sizeof(float);
    int rc = -1, reset_rc = 0;
    if (!t || !t->initialized || !t->model || !pair ||
        ((pair_use == V224_PAIR_USE_TRAIN && v224_validate_train_pair(pair) != 0) ||
         (pair_use == V224_PAIR_USE_READONLY_HELDOUT && v224_validate_readonly_pair(pair) != 0) ||
         (pair_use != V224_PAIR_USE_TRAIN && pair_use != V224_PAIR_USE_READONLY_HELDOUT)) ||
        pair->caption_bytes > (size_t)t->max_context ||
        pair->caption_bytes > (size_t)t->model->cfg.max_byte_len ||
        (out_prediction && t->norm_scratch_count < prediction_count)) return -1;
    if (v224_build_queries(pair, t->query_rows) != 0) return -2;
    /* Explicitly isolate this sample from any prior QCPS/context invocation. */
    memset(t->fast_state, 0, (size_t)t->layer_count * V224_E * sizeof(float));
    memset(t->slow_state, 0, (size_t)t->layer_count * V224_E * sizeof(float));
    memset(t->previous_activity, 0, (size_t)t->layer_count * V224_N * sizeof(float));
    if (ama10_jepa_core_reset(&t->model->jepa_core, &t->model->ocl, 1) != 0) {
        rc = -4;
        goto cleanup;
    }
    if (ama10_unified_embed_text_bytes(t->model, pair->caption_utf8,
            (int)pair->caption_bytes, t->embeds) != 0 ||
        ama10_multimodal_v224_teacher_encode(t->teacher, pair->rgb,
            pair->rgb_bytes, t->targets) != 0) { rc = -3; goto cleanup; }
    if (ama10_unified_jepa_context_forward(t->model, t->embeds, 1,
            (int)pair->caption_bytes, t->hidden, t->fast_state,
            t->slow_state, t->previous_activity) != 0) { rc = -5; goto cleanup; }

    const size_t final_token = (pair->caption_bytes - 1u) * V224_D;
    const size_t layer_edge = (size_t)(t->layer_count - 1) * V224_E;
    const size_t layer_node = (size_t)(t->layer_count - 1) * V224_N;
    for (int row = 0; row < V224_ROWS; ++row) {
        memcpy(t->context_rows + (size_t)row * V224_D,
               t->hidden + final_token, (size_t)V224_D * sizeof(float));
        memcpy(t->fast_rows + (size_t)row * V224_E,
               t->fast_state + layer_edge, (size_t)V224_E * sizeof(float));
        memcpy(t->slow_rows + (size_t)row * V224_E,
               t->slow_state + layer_edge, (size_t)V224_E * sizeof(float));
        memcpy(t->previous_rows + (size_t)row * V224_N,
               t->previous_activity + layer_node, (size_t)V224_N * sizeof(float));
    }
    if (v224_check_finite(t->hidden, pair->caption_bytes * V224_D) != 0 ||
        v224_check_finite(t->targets, prediction_count) != 0 ||
        v224_check_finite(t->query_rows, (size_t)V224_ROWS * V224_Q) != 0 ||
        v224_upload_parameters(t) != 0) { rc = -6; goto cleanup; }
    ama10_jepa_qcps_device_inputs_t *in = &t->inputs;
    if (ama10_ocl_h2d(&t->model->ocl, in->context, 0, t->context_rows, context_bytes) != 0 ||
        ama10_ocl_h2d(&t->model->ocl, in->fast_state, 0, t->fast_rows, edge_bytes) != 0 ||
        ama10_ocl_h2d(&t->model->ocl, in->slow_state, 0, t->slow_rows, edge_bytes) != 0 ||
        ama10_ocl_h2d(&t->model->ocl, in->previous_activity, 0, t->previous_rows, node_bytes) != 0 ||
        ama10_ocl_h2d(&t->model->ocl, in->query, 0, t->query_rows, query_bytes) != 0 ||
        ama10_ocl_h2d(&t->model->ocl, t->d_teacher_target, 0,
                      t->targets, prediction_bytes) != 0) { rc = -7; goto cleanup; }
    if (ama10_jepa_qcps_forward(t->qcps, V224_ROWS, 1, &t->params,
                                in, t->prediction) != 0) { rc = -8; goto cleanup; }
    if (out_prediction &&
        (ama10_ocl_d2h(&t->model->ocl, t->norm_scratch, t->prediction, 0,
                       prediction_bytes) != 0 ||
         v224_check_finite(t->norm_scratch, prediction_count) != 0)) {
        rc = -9;
        goto cleanup;
    }
    if ((reset_state_after || out_prediction) &&
        ama10_ocl_finish(&t->model->ocl) != 0) { rc = -10; goto cleanup; }
    rc = 0;

cleanup:
    if (reset_state_after) {
        reset_rc = ama10_jepa_core_reset(&t->model->jepa_core, &t->model->ocl, 1);
        if (reset_rc != 0 || ama10_ocl_finish(&t->model->ocl) != 0) return -11;
    }
    if (rc == 0) {
        if (out_prediction) memmove(out_prediction, t->norm_scratch, prediction_bytes);
        if (out_teacher_target) memmove(out_teacher_target, t->targets, prediction_bytes);
    }
    return rc;
}

static int v224_ranges_overlap(const void *a, size_t a_bytes,
                               const void *b, size_t b_bytes) {
    uintptr_t aa, bb;
    if (!a || !b || a_bytes == 0 || b_bytes == 0) return 0;
    aa = (uintptr_t)a;
    bb = (uintptr_t)b;
    if (a_bytes > UINTPTR_MAX - aa || b_bytes > UINTPTR_MAX - bb) return 1;
    return aa < bb + b_bytes && bb < aa + a_bytes;
}

int ama10_jepa_v224_forward_readonly(
    ama10_jepa_v224_train_t *t,
    const uint8_t *rgb, size_t rgb_bytes,
    const uint8_t *caption_utf8, size_t caption_bytes,
    float *out_prediction, size_t prediction_floats,
    float *out_teacher_target, size_t teacher_target_floats) {
    ama10_jepa_token_ref_t target_refs[AMA10_JEPA_V224_TARGET_REFS];
    ama10_jepa_token_ref_t *context_refs = NULL;
    ama10_jepa_v224_pair_t pair;
    const size_t expected_floats = (size_t)V224_ROWS * V224_D;
    const size_t expected_bytes = expected_floats * sizeof(float);
    int rc;
    if (!t || !t->initialized || !t->model || !t->candidate || !t->teacher ||
        !out_prediction || !out_teacher_target ||
        prediction_floats != expected_floats || teacher_target_floats != expected_floats ||
        v224_ranges_overlap(out_prediction, expected_bytes,
                            out_teacher_target, expected_bytes) ||
        v224_ranges_overlap(out_prediction, expected_bytes, rgb, rgb_bytes) ||
        v224_ranges_overlap(out_teacher_target, expected_bytes, rgb, rgb_bytes) ||
        v224_ranges_overlap(out_prediction, expected_bytes, caption_utf8, caption_bytes) ||
        v224_ranges_overlap(out_teacher_target, expected_bytes, caption_utf8, caption_bytes) ||
        t->model->training_poisoned || !t->model->weights_valid ||
        v224_validate_state(t->candidate) != 0) return -1;
    if (v224_make_readonly_pair_alloc(t, rgb, rgb_bytes, caption_utf8, caption_bytes,
            &pair, &context_refs, target_refs) != 0) return -2;
    rc = v224_reserve_context_workspace(t, caption_bytes);
    if (rc == 0)
        rc = v224_forward_pair_impl(t, &pair, V224_PAIR_USE_READONLY_HELDOUT, 1,
                                    out_prediction, out_teacher_target);
    free(context_refs);
    return rc;
}

int ama10_jepa_v224_get_readonly_limits(
    const ama10_jepa_v224_train_t *t,
    ama10_jepa_v224_readonly_limits_t *out_limits) {
    size_t max_context;
    if (!t || !t->initialized || !t->model || !out_limits ||
        t->model->cfg.max_core_len <= 0 || t->model->cfg.max_byte_len <= 0) return -1;
    max_context = (size_t)t->model->cfg.max_core_len;
    if (max_context > (size_t)t->model->cfg.max_byte_len)
        max_context = (size_t)t->model->cfg.max_byte_len;
    if (max_context > AMA10_JEPA_V224_READONLY_MAX_CAPTION_BYTES)
        max_context = AMA10_JEPA_V224_READONLY_MAX_CAPTION_BYTES;
    out_limits->max_caption_bytes = max_context;
    out_limits->query_count = V224_ROWS;
    out_limits->latent_width = V224_D;
    return 0;
}

int ama10_jepa_v224_query_sensitivity_probe(
    ama10_jepa_v224_train_t *t,
    const uint8_t *rgb, size_t rgb_bytes,
    const uint8_t *caption_utf8, size_t caption_bytes,
    ama10_jepa_v224_query_sensitivity_t *out_probe) {
    ama10_jepa_token_ref_t target_refs[AMA10_JEPA_V224_TARGET_REFS];
    ama10_jepa_token_ref_t *context_refs = NULL;
    ama10_jepa_v224_pair_t pair;
    ama10_jepa_v224_query_sensitivity_t result;
    const size_t count = (size_t)V224_ROWS * V224_D;
    double sum_sq = 0.0, centered_sq = 0.0, max_abs = 0.0;
    double means[V224_D];
    if (!t || !t->initialized || !t->model || !t->candidate || !t->teacher || !out_probe ||
        t->norm_scratch_count < count || t->model->training_poisoned ||
        !t->model->weights_valid ||
        v224_ranges_overlap(out_probe, sizeof(*out_probe), rgb, rgb_bytes) ||
        v224_ranges_overlap(out_probe, sizeof(*out_probe), caption_utf8, caption_bytes) ||
        v224_validate_state(t->candidate) != 0) return -1;
    if (v224_make_readonly_pair_alloc(t, rgb, rgb_bytes, caption_utf8, caption_bytes,
            &pair, &context_refs, target_refs) != 0) return -2;
    if (v224_reserve_context_workspace(t, caption_bytes) != 0) {
        free(context_refs);
        return -3;
    }
    if (v224_forward_pair_impl(t, &pair, V224_PAIR_USE_READONLY_HELDOUT, 1,
                               t->norm_scratch, NULL) != 0) {
        free(context_refs);
        return -4;
    }
    free(context_refs);
    for (int d = 0; d < V224_D; ++d) {
        double sum = 0.0;
        for (int row = 0; row < V224_ROWS; ++row)
            sum += t->norm_scratch[(size_t)row * V224_D + (size_t)d];
        means[d] = sum / (double)V224_ROWS;
    }
    for (size_t i = 0; i < count; ++i) {
        double value = t->norm_scratch[i];
        double centered = value - means[i % V224_D];
        if (!isfinite(value)) return -5;
        sum_sq += value * value;
        centered_sq += centered * centered;
        if (fabs(centered) > max_abs) max_abs = fabs(centered);
    }
    result.prediction_rms = sqrt(sum_sq / (double)count);
    result.query_position_rms = sqrt(centered_sq / (double)count);
    result.query_position_rms_ratio = result.prediction_rms > 0.0 ?
        result.query_position_rms / result.prediction_rms : 0.0;
    result.max_abs_from_position_mean = max_abs;
    if (!isfinite(result.prediction_rms) || !isfinite(result.query_position_rms) ||
        !isfinite(result.query_position_rms_ratio) || !isfinite(result.max_abs_from_position_mean)) return -6;
    *out_probe = result;
    return 0;
}

static int v224_train_step_impl(ama10_jepa_v224_train_t *t,
                                ama10_jepa_v224_sampler_t *sampler,
                                ama10_jepa_v224_train_metrics_t *out_metrics,
                                int update_core_grads) {
    ama10_jepa_v224_pair_t pair;
    ama10_jepa_objective_result_t objective_result;
    ama10_jepa_qcps_grads_t *g;
    const size_t edge_bytes = (size_t)V224_ROWS * V224_E * sizeof(float);
    const size_t node_bytes = (size_t)V224_ROWS * V224_N * sizeof(float);
    const size_t context_bytes = (size_t)V224_ROWS * V224_D * sizeof(float);
    const size_t query_bytes = (size_t)V224_ROWS * V224_Q * sizeof(float);
    size_t hidden_bytes;
    int rc;
    if (!t || !t->initialized || !sampler || !out_metrics) return -1;
    memset(out_metrics, 0, sizeof(*out_metrics));
    memset(&pair, 0, sizeof(pair));
    rc = ama10_jepa_v224_next(sampler, &pair);
    if (rc != 0) return -2;
    if (v224_validate_train_pair(&pair) != 0 || pair.caption_bytes > (size_t)t->max_context ||
        pair.caption_bytes > AMA10_JEPA_V224_CAPTION_BYTES ||
        pair.caption_bytes > (size_t)t->model->cfg.max_byte_len) return -3;
    if (v224_forward_pair_impl(t, &pair, V224_PAIR_USE_TRAIN, 0, NULL, NULL) != 0) return -4;
    hidden_bytes = pair.caption_bytes * (size_t)V224_D * sizeof(float);
    const size_t final_token = (pair.caption_bytes - 1u) * V224_D;
    const size_t layer_edge = (size_t)(t->layer_count - 1) * V224_E;
    const size_t layer_node = (size_t)(t->layer_count - 1) * V224_N;
    if (ama10_jepa_objective_forward(t->objective, V224_ROWS,
            AMA10_JEPA_TARGET_GRADIENT_DETACHED, t->prediction, t->prediction,
            t->d_teacher_target, t->d_prediction,
            &objective_result) != 0) return -10;
    if (ama10_jepa_objective_backward(t->objective, t->d_target, t->d_online) != 0 ||
        v224_add_prediction_grad(t) != 0 ||
        ama10_jepa_qcps_backward(t->qcps, t->d_prediction_total, &t->grads) != 0) return -11;

    g = &t->grads;
    if (ama10_ocl_d2h(&t->model->ocl, t->d_context_rows, g->context, 0, context_bytes) != 0 ||
        ama10_ocl_d2h(&t->model->ocl, t->d_fast_rows, g->fast_state, 0, edge_bytes) != 0 ||
        ama10_ocl_d2h(&t->model->ocl, t->d_slow_rows, g->slow_state, 0, edge_bytes) != 0 ||
        ama10_ocl_d2h(&t->model->ocl, t->d_previous_rows, g->previous_activity, 0, node_bytes) != 0 ||
        ama10_ocl_d2h(&t->model->ocl, t->d_query_rows, g->query, 0, query_bytes) != 0) return -12;
    memset(t->d_hidden, 0, hidden_bytes);
    memset(t->terminal_fast, 0, (size_t)t->layer_count * V224_E * sizeof(float));
    memset(t->terminal_slow, 0, (size_t)t->layer_count * V224_E * sizeof(float));
    memset(t->terminal_previous, 0, (size_t)t->layer_count * V224_N * sizeof(float));
    for (int row = 0; row < V224_ROWS; ++row) {
        const float *dc = t->d_context_rows + (size_t)row * V224_D;
        const float *df = t->d_fast_rows + (size_t)row * V224_E;
        const float *ds = t->d_slow_rows + (size_t)row * V224_E;
        const float *dp = t->d_previous_rows + (size_t)row * V224_N;
        for (int d = 0; d < V224_D; ++d) t->d_hidden[final_token + (size_t)d] += dc[d];
        for (int e = 0; e < V224_E; ++e) {
            t->terminal_fast[layer_edge + (size_t)e] += df[e];
            t->terminal_slow[layer_edge + (size_t)e] += ds[e];
        }
        for (int n = 0; n < V224_N; ++n)
            t->terminal_previous[layer_node + (size_t)n] += dp[n];
    }
    if (ama10_unified_jepa_context_backward(t->model, t->d_hidden,
            t->terminal_fast, t->terminal_slow, t->terminal_previous,
            1, (int)pair.caption_bytes, t->d_embeds, update_core_grads) != 0 ||
        (update_core_grads && ama10_unified_jepa_embed_backward_bytes(
            t->model, pair.caption_utf8, (int)pair.caption_bytes) != 0) ||
        ama10_ocl_finish(&t->model->ocl) != 0) return -13;

    double param_norm_sq = 0.0, query_seed_gradient_sq = 0.0;
    double edge_u_gradient_sq = 0.0, edge_v_gradient_sq = 0.0, edge_w_gradient_sq = 0.0;
    ama10_cl_mem_t grad_mem[AMA10_JEPA_V224_CKPT_TENSOR_COUNT] = {
        g->w_seed, g->w_query_seed, g->w_read, g->edge_r, g->edge_b, g->edge_af,
        g->edge_as, g->edge_u, g->edge_v, g->edge_w, g->node_alpha, g->node_bias,
        g->node_tau
    };
    for (size_t i = 0; i < AMA10_JEPA_V224_CKPT_TENSOR_COUNT; ++i) {
        double tensor_norm_sq = 0.0;
        if (v224_norm_device(t, grad_mem[i],
                v224_tensor_count((ama10_jepa_v224_tensor_id_t)i), &tensor_norm_sq) != 0)
            return -14;
        param_norm_sq += tensor_norm_sq;
        if (i == AMA10_JEPA_V224_T_W_QUERY_SEED) query_seed_gradient_sq = tensor_norm_sq;
        if (i == AMA10_JEPA_V224_T_EDGE_U) edge_u_gradient_sq = tensor_norm_sq;
        else if (i == AMA10_JEPA_V224_T_EDGE_V) edge_v_gradient_sq = tensor_norm_sq;
        else if (i == AMA10_JEPA_V224_T_EDGE_W) edge_w_gradient_sq = tensor_norm_sq;
    }
    double prediction_grad_norm_sq = 0.0;
    if (v224_norm_device(t, t->d_prediction_total, (size_t)V224_ROWS * V224_D,
                         &prediction_grad_norm_sq) != 0) return -15;

    const size_t diagnostic_count = (size_t)V224_ROWS * V224_D;
    if (v224_host_stats(t->targets, diagnostic_count,
            &out_metrics->teacher_target_l2, &out_metrics->teacher_target_rms,
            &out_metrics->teacher_target_mean, &out_metrics->teacher_target_std) != 0 ||
        v224_host_stats(t->context_rows, diagnostic_count,
            &out_metrics->context_l2, &out_metrics->context_rms,
            &out_metrics->context_mean, &out_metrics->context_std) != 0 ||
        ama10_ocl_d2h(&t->model->ocl, t->norm_scratch, t->prediction, 0,
            diagnostic_count * sizeof(float)) != 0 ||
        v224_host_stats(t->norm_scratch, diagnostic_count,
            &out_metrics->prediction_l2, &out_metrics->prediction_rms,
            &out_metrics->prediction_mean, &out_metrics->prediction_std) != 0) return -17;

    out_metrics->record_id = pair.record_id;
    out_metrics->context_bytes = pair.caption_bytes;
    out_metrics->prediction_loss = objective_result.prediction_loss;
    out_metrics->variance_loss = objective_result.variance_loss;
    out_metrics->covariance_loss = objective_result.covariance_loss;
    out_metrics->anti_collapse_loss = objective_result.anti_collapse_loss;
    out_metrics->anti_collapse_skipped = objective_result.anti_collapse_skipped;
    out_metrics->qcps_parameter_gradient_l2 = sqrt(param_norm_sq);
    out_metrics->qcps_prediction_gradient_l2 = sqrt(prediction_grad_norm_sq);
    out_metrics->qcps_context_gradient_l2 = v224_norm(t->d_context_rows,
                                    (size_t)V224_ROWS * V224_D);
    out_metrics->qcps_query_gradient_l2 = v224_norm(t->d_query_rows,
                                    (size_t)V224_ROWS * V224_Q);
    double terminal_norm_sq = 0.0;
    for (int e = 0; e < V224_E; ++e) {
        double f = t->terminal_fast[layer_edge + (size_t)e];
        double s = t->terminal_slow[layer_edge + (size_t)e];
        terminal_norm_sq += f * f + s * s;
    }
    for (int n = 0; n < V224_N; ++n) {
        double v = t->terminal_previous[layer_node + (size_t)n];
        terminal_norm_sq += v * v;
    }
    out_metrics->qcps_terminal_state_gradient_l2 = sqrt(terminal_norm_sq);
    out_metrics->core_input_embedding_gradient_l2 = v224_norm(t->d_embeds,
                                        pair.caption_bytes * V224_D);
    out_metrics->qcps_edge_u_gradient_l2 = sqrt(edge_u_gradient_sq);
    out_metrics->qcps_edge_v_gradient_l2 = sqrt(edge_v_gradient_sq);
    out_metrics->qcps_edge_w_gradient_l2 = sqrt(edge_w_gradient_sq);
    out_metrics->qcps_query_seed_gradient_l2 = sqrt(query_seed_gradient_sq);
    if (!isfinite(out_metrics->qcps_parameter_gradient_l2) ||
        !isfinite(out_metrics->qcps_prediction_gradient_l2) ||
        !isfinite(out_metrics->qcps_context_gradient_l2) ||
        !isfinite(out_metrics->qcps_query_gradient_l2) ||
        !isfinite(out_metrics->qcps_terminal_state_gradient_l2) ||
        !isfinite(out_metrics->core_input_embedding_gradient_l2) ||
        !isfinite(out_metrics->qcps_edge_u_gradient_l2) ||
        !isfinite(out_metrics->qcps_edge_v_gradient_l2) ||
        !isfinite(out_metrics->qcps_edge_w_gradient_l2) ||
        !isfinite(out_metrics->qcps_query_seed_gradient_l2)) return -16;
    return 0;
}

int ama10_jepa_v224_train_step(ama10_jepa_v224_train_t *t,
                               ama10_jepa_v224_sampler_t *sampler,
                               ama10_jepa_v224_train_metrics_t *out_metrics) {
    return v224_train_step_impl(t, sampler, out_metrics, 0);
}

static int v224_restore_call_cursor(ama10_jepa_v224_sampler_t *sampler,
                                    const ama10_jepa_v224_cursor_t *cursor) {
    return ama10_jepa_v224_set_cursor(sampler, cursor);
}

static int v224_payload_matches(const ama10_jepa_v224_checkpoint_state_t *a,
                                const ama10_jepa_v224_checkpoint_state_t *b) {
    if (!a || !b || a->optimizer_step != b->optimizer_step ||
        a->train_record_count != b->train_record_count ||
        a->sampler_seed != b->sampler_seed ||
        a->query_schema_version != b->query_schema_version ||
        a->objective_schema_version != b->objective_schema_version ||
        a->pair_filter_version != b->pair_filter_version) return 0;
    for (size_t i = 0; i < AMA10_JEPA_V224_CKPT_TENSOR_COUNT; ++i) {
        const ama10_jepa_v224_tensor_state_t *x = &a->tensors[i];
        const ama10_jepa_v224_tensor_state_t *y = &b->tensors[i];
        size_t bytes;
        if (x->count != y->count || !x->weight || !x->adam_m || !x->adam_v ||
            !y->weight || !y->adam_m || !y->adam_v ||
            x->count > SIZE_MAX / sizeof(float)) return 0;
        bytes = x->count * sizeof(float);
        if (memcmp(x->weight, y->weight, bytes) != 0 ||
            memcmp(x->adam_m, y->adam_m, bytes) != 0 ||
            memcmp(x->adam_v, y->adam_v, bytes) != 0) return 0;
    }
    return 1;
}

static int v224_revision_cursor_matches(const ama10_jepa_v224_train_t *t,
                                        const ama10_jepa_v224_checkpoint_state_t *disk) {
    const ama10_jepa_v224_checkpoint_state_t *active = t->candidate;
    if (disk->sampler_seed != active->sampler_seed ||
        disk->train_record_count != active->train_record_count) return 0;
    if (!t->epoch_reset_pending)
        return disk->sampler_epoch == active->sampler_epoch &&
               disk->next_train_record == active->next_train_record;
    return disk->sampler_epoch != UINT64_MAX &&
           active->sampler_epoch == disk->sampler_epoch + 1u &&
           active->next_train_record == 0 &&
           disk->next_train_record == disk->train_record_count;
}

static int v224_check_candidate_revision(ama10_jepa_v224_train_t *t,
                                         const ama10_jepa_v224_commit_paths_t *paths,
                                         uint8_t expected_sha[32]) {
    if (t->candidate_revision_valid) {
        uint8_t actual[32];
        int rc = ama10_jepa_v224_checkpoint_revision(paths->candidate_jvc_path,
            paths->source_core_core_path, paths->source_vision_mmb2_path,
            paths->v224_pack_path, paths->pair_filter_descriptor_path, actual);
        if (rc != 0) return rc;
        if (memcmp(actual, t->candidate_revision, 32) != 0) {
            t->candidate_revision_valid = 0;
            return AMA10_JEPA_V224_CKPT_ERR_STALE;
        }
        memcpy(expected_sha, actual, 32);
        return 0;
    }

    ama10_jepa_v224_checkpoint_state_t disk;
    uint8_t actual[32];
    int rc;
    memset(&disk, 0, sizeof(disk));
    if (ama10_jepa_v224_checkpoint_state_init(&disk) != 0) return -1;
    rc = ama10_jepa_v224_checkpoint_bind_sources(&disk,
        paths->source_core_core_path, paths->source_vision_mmb2_path,
        paths->v224_pack_path, paths->pair_filter_descriptor_path,
        t->candidate->query_schema_version, t->candidate->objective_schema_version,
        t->candidate->pair_filter_version, t->candidate->train_record_count);
    if (rc == 0)
        rc = ama10_jepa_v224_checkpoint_load_with_revision(paths->candidate_jvc_path,
            &disk, paths->source_core_core_path, paths->source_vision_mmb2_path,
            paths->v224_pack_path, paths->pair_filter_descriptor_path, actual);
    if (rc == 0 && (!v224_payload_matches(t->candidate, &disk) ||
                    !v224_revision_cursor_matches(t, &disk)))
        rc = AMA10_JEPA_V224_CKPT_ERR_STALE;
    if (rc == 0) {
        memcpy(t->candidate_revision, actual, sizeof(t->candidate_revision));
        memcpy(expected_sha, actual, 32);
        t->candidate_revision_valid = 1;
    }
    ama10_jepa_v224_checkpoint_state_free(&disk);
    return rc;
}

int ama10_jepa_v224_train_step_commit(
    ama10_jepa_v224_train_t *t,
    ama10_jepa_v224_sampler_t *sampler,
    const ama10_jepa_v224_adam_config_t *adam,
    const ama10_jepa_v224_commit_paths_t *paths,
    ama10_jepa_v224_train_metrics_t *out_metrics) {
    v224_candidate_shadow_t shadow;
    ama10_jepa_v224_cursor_t cursor_before, cursor_after;
    float *gradients[AMA10_JEPA_V224_CKPT_TENSOR_COUNT] = {0};
    double gradient_norm = 0.0, scaled_norm, clip_scale = 1.0;
    uint64_t next_step;
    uint8_t expected_revision[32], committed_revision[32];
    int rc = -1;
    memset(&shadow, 0, sizeof(shadow));
    if (!t || !t->initialized || !sampler || !out_metrics ||
        v224_commit_args_valid(t, adam, paths) != 0) return -1;
    rc = v224_check_candidate_revision(t, paths, expected_revision);
    if (rc != 0) return rc == AMA10_JEPA_V224_CKPT_ERR_STALE ? -20 : -21;
    if (ama10_jepa_v224_get_cursor(sampler, &cursor_before) != 0 ||
        cursor_before.eligible_train_count != t->candidate->train_record_count ||
        cursor_before.caption_filter_version != t->candidate->pair_filter_version ||
        memcmp(cursor_before.pack_sha256, t->candidate->v224_pack_sha256, 32) != 0 ||
        cursor_before.seed != t->candidate->sampler_seed ||
        cursor_before.epoch != t->candidate->sampler_epoch ||
        cursor_before.position != t->candidate->next_train_record) return -2;
    if (ama10_jepa_v224_train_step(t, sampler, out_metrics) != 0) {
        if (v224_restore_call_cursor(sampler, &cursor_before) != 0) return -3;
        return -4;
    }
    if (ama10_jepa_v224_get_cursor(sampler, &cursor_after) != 0 ||
        cursor_after.seed != cursor_before.seed || cursor_after.epoch != cursor_before.epoch ||
        cursor_after.position != cursor_before.position + 1u ||
        cursor_after.eligible_train_count != t->candidate->train_record_count ||
        memcmp(cursor_after.pack_sha256, t->candidate->v224_pack_sha256, 32) != 0) {
        (void)v224_restore_call_cursor(sampler, &cursor_before);
        return -5;
    }
    for (size_t i = 0; i < AMA10_JEPA_V224_CKPT_TENSOR_COUNT; ++i) {
        size_t count = v224_tensor_count((ama10_jepa_v224_tensor_id_t)i);
        gradients[i] = (float *)malloc(count * sizeof(float));
        if (!gradients[i]) { rc = -6; goto rollback_cursor; }
    }
    if (v224_collect_qcps_gradients(t, gradients, &gradient_norm) != 0) {
        rc = -7; goto rollback_cursor;
    }
    scaled_norm = gradient_norm * (double)adam->gradient_scale;
    if (!isfinite(scaled_norm)) { rc = -8; goto rollback_cursor; }
    if (adam->max_grad_norm > 0.0f && scaled_norm > (double)adam->max_grad_norm)
        clip_scale = (double)adam->max_grad_norm / scaled_norm;
    if (!isfinite(clip_scale) || clip_scale <= 0.0) { rc = -9; goto rollback_cursor; }
    if (v224_shadow_clone(&shadow, t->candidate) != 0) { rc = -10; goto rollback_cursor; }
    next_step = t->candidate->optimizer_step + 1u;
    for (size_t i = 0; i < AMA10_JEPA_V224_CKPT_TENSOR_COUNT; ++i) {
        ama10_jepa_v224_tensor_state_t *tensor = &shadow.state.tensors[i];
        if (v224_adam_apply_tensor(tensor->weight, tensor->adam_m, tensor->adam_v,
                gradients[i], tensor->count, adam, next_step, (float)clip_scale) != 0) {
            rc = -11; goto rollback_cursor;
        }
    }
    shadow.state.optimizer_step = next_step;
    shadow.state.sampler_epoch = cursor_after.epoch;
    shadow.state.next_train_record = cursor_after.position;
    shadow.state.train_record_count = cursor_after.eligible_train_count;
    shadow.state.sampler_seed = cursor_after.seed;
    /* The sampler permutation is fully determined by seed+epoch+position. */
    shadow.state.sampler_rng_state = 0;
    if (v224_state_finite(&shadow.state) != 0) { rc = -12; goto rollback_cursor; }

    /* The durable candidate is the commit gate. No active host or device
       parameter is changed before this atomic save succeeds. */
    rc = ama10_jepa_v224_checkpoint_save_atomic_if_unchanged(
        paths->candidate_jvc_path, &shadow.state,
        paths->source_core_core_path, paths->source_vision_mmb2_path,
        paths->v224_pack_path, paths->pair_filter_descriptor_path,
        expected_revision, committed_revision);
    if (rc != 0) {
        int cursor_rc = v224_restore_call_cursor(sampler, &cursor_before);
        uint8_t actual_revision[32];
        int revision_rc = ama10_jepa_v224_checkpoint_revision(paths->candidate_jvc_path,
            paths->source_core_core_path, paths->source_vision_mmb2_path,
            paths->v224_pack_path, paths->pair_filter_descriptor_path, actual_revision);
        if (revision_rc != 0 || memcmp(actual_revision, expected_revision, 32) != 0)
            t->candidate_revision_valid = 0;
        if (cursor_rc != 0) rc = -19;
        else if (rc == AMA10_JEPA_V224_CKPT_ERR_STALE) rc = -20;
        else rc = -13;
        goto cleanup;
    }
    memcpy(t->candidate_revision, committed_revision, sizeof(t->candidate_revision));
    t->candidate_revision_valid = 1;
    /* Upload into the inactive set; activation is a non-failing handle swap. */
    if (v224_upload_parameters_to(t, &shadow.state, &t->staged_params) != 0 ||
        ama10_ocl_finish(&t->model->ocl) != 0) {
        int cursor_rc = v224_restore_call_cursor(sampler, &cursor_before);
        t->candidate_revision_valid = 0;
        rc = cursor_rc == 0 ? -15 : -19;
        goto cleanup;
    }
    if (v224_copy_shadow_into_active(t->candidate, &shadow.state) != 0) {
        int cursor_rc = v224_restore_call_cursor(sampler, &cursor_before);
        t->candidate_revision_valid = 0;
        rc = cursor_rc == 0 ? -17 : -19;
        goto cleanup;
    }
    {
        ama10_jepa_qcps_params_t old_active = t->params;
        t->params = t->staged_params;
        t->staged_params = old_active;
    }
    t->epoch_reset_pending = 0;
    out_metrics->qcps_gradient_global_norm = scaled_norm;
    out_metrics->optimizer_step = next_step;
    out_metrics->optimizer_updated = 1;
    rc = 0;
    goto cleanup;

rollback_cursor:
    if (v224_restore_call_cursor(sampler, &cursor_before) != 0) rc = -19;
cleanup:
    for (size_t i = 0; i < AMA10_JEPA_V224_CKPT_TENSOR_COUNT; ++i) free(gradients[i]);
    v224_shadow_free(&shadow);
    return rc;
}

static int v224_train_step_joint_commit_impl(
    ama10_jepa_v224_train_t *t,
    ama10_jepa_v224_sampler_t *sampler,
    const ama10_jepa_v224_adam_config_t *qcps_adam,
    const ama10_jepa_v224_commit_paths_t *source_paths,
    const ama10_jepa_v224_text_batch_t *text_batch,
    const char *generation_path,
    float core_learning_rate,
    int32_t run_step, int32_t run_steps,
    ama10_jepa_v224_train_metrics_t *out_metrics) {
    v224_candidate_shadow_t shadow;
    ama10_jepa_v224_cursor_t cursor_before, cursor_after;
    float *gradients[AMA10_JEPA_V224_CKPT_TENSOR_COUNT] = {0};
    double gradient_norm = 0.0, scaled_norm, clip_scale = 1.0;
    float text_loss = 0.0f;
    uint64_t next_step;
    int rc = -1, sampled = 0;
    memset(&shadow, 0, sizeof(shadow));
    if (!t || !t->initialized || !sampler || !out_metrics || !generation_path ||
        !isfinite(core_learning_rate) || core_learning_rate <= 0.0f ||
        run_step <= 0 || run_steps < run_step || !source_paths ||
        !source_paths->source_core_core_path || !source_paths->source_vision_mmb2_path ||
        !source_paths->v224_pack_path || !source_paths->pair_filter_descriptor_path ||
        !source_paths->source_core_core_path[0] || !source_paths->source_vision_mmb2_path[0] ||
        !source_paths->v224_pack_path[0] || !source_paths->pair_filter_descriptor_path[0] ||
        ama10_unified_path_is_protected_baseline(generation_path) ||
        v224_adam_config_valid(qcps_adam) != 0 || !t->model->jepa_v224_state ||
        t->candidate != t->model->jepa_v224_state || t->model->training_poisoned) return -1;
    if (ama10_jepa_v224_checkpoint_generation_paths_valid(generation_path,
            source_paths->source_core_core_path, source_paths->source_vision_mmb2_path,
            source_paths->v224_pack_path, source_paths->pair_filter_descriptor_path) != 0 ||
        !t->candidate->sources_bound ||
        t->candidate->query_schema_version != AMA10_JEPA_QUERY_SCHEMA_VERSION ||
        t->candidate->objective_schema_version != AMA10_JEPA_V224_OBJECTIVE_SCHEMA_VERSION ||
        t->candidate->pair_filter_version != AMA10_JEPA_V224_CAPTION_FILTER_VERSION ||
        t->candidate->train_record_count == 0 || v224_validate_state(t->candidate) != 0 ||
        v224_state_finite(t->candidate) != 0 ||
        ama10_jepa_v224_get_cursor(sampler, &cursor_before) != 0 ||
        cursor_before.eligible_train_count != t->candidate->train_record_count ||
        cursor_before.caption_filter_version != t->candidate->pair_filter_version ||
        memcmp(cursor_before.pack_sha256, t->candidate->v224_pack_sha256, 32) != 0 ||
        cursor_before.seed != t->candidate->sampler_seed ||
        cursor_before.epoch != t->candidate->sampler_epoch ||
        cursor_before.position != t->candidate->next_train_record) return -2;

    if (text_batch) {
        uint64_t cursor_total;
        uint32_t expected_epoch, expected_row;
        uint8_t zero_hash[32] = {0};
        if (!text_batch->input_ids || !text_batch->predictor_mask ||
            text_batch->row_count == 0u || text_batch->input_width < 3u ||
            text_batch->input_width - 1u > (uint32_t)t->model->cfg.max_byte_len ||
            text_batch->micro_count == 0u ||
            text_batch->micro_count > text_batch->row_count ||
            text_batch->epoch_before > (uint32_t)INT32_MAX ||
            text_batch->epoch_after > (uint32_t)INT32_MAX ||
            text_batch->row_before >= text_batch->row_count ||
            !isfinite(text_batch->loss_scale) || text_batch->loss_scale <= 0.0f ||
            memcmp(text_batch->dataset_sha256, zero_hash, 32) == 0 ||
            memcmp(text_batch->plan_sha256, zero_hash, 32) == 0 ||
            !t->model->train_resume.valid ||
            t->model->train_resume.mode != AMA10_TRAIN_MODE_JEPA_V224_TYPED_SFT ||
            t->model->train_resume.cur_shard != (int32_t)text_batch->epoch_before ||
            t->model->train_resume.byte_offset != (uint64_t)text_batch->row_before ||
            t->model->train_resume.seq != (int32_t)(text_batch->input_width - 1u) ||
            t->model->train_resume.grad_accum != (int32_t)text_batch->micro_count ||
            t->model->train_resume.sft_mask != 1 ||
            memcmp(t->model->train_resume.shard_data_sha256,
                   text_batch->dataset_sha256, 32) != 0 ||
            memcmp(t->model->train_resume.training_plan_sha256,
                   text_batch->plan_sha256, 32) != 0) return -3;
        cursor_total = (uint64_t)text_batch->row_before + text_batch->micro_count;
        expected_epoch = text_batch->epoch_before +
                         (uint32_t)(cursor_total / text_batch->row_count);
        expected_row = (uint32_t)(cursor_total % text_batch->row_count);
        if (expected_epoch > (uint32_t)INT32_MAX ||
            text_batch->epoch_after != expected_epoch ||
            text_batch->row_after != expected_row) return -3;
        for (uint32_t b = 0; b < text_batch->micro_count; ++b) {
            const uint16_t *ids = text_batch->input_ids +
                (size_t)b * (size_t)text_batch->input_width;
            const uint8_t *mask = text_batch->predictor_mask +
                (size_t)b * (size_t)text_batch->input_width;
            for (uint32_t i = 0; i < text_batch->input_width; ++i) {
                if (ids[i] >= (uint16_t)t->model->cfg.byte_vocab_size || mask[i] > 1u ||
                    (i + 1u == text_batch->input_width && mask[i] != 0u) ||
                    (mask[i] != 0u && (i + 1u >= text_batch->input_width ||
                                       ids[i + 1u] > 256u))) return -3;
            }
        }
    }

    if (!t->model->train_resources_active &&
        ama10_unified_acquire_train_resources(t->model) != 0) return -3;
    ama10_unified_zero_grads(t->model);
    if (t->model->training_poisoned) return -3;
    sampled = 1;
    if (text_batch) {
        int text_len = (int)(text_batch->input_width - 1u);
        float micro_scale = text_batch->loss_scale / (float)text_batch->micro_count;
        for (uint32_t b = 0; b < text_batch->micro_count; ++b) {
            const uint16_t *ids = text_batch->input_ids +
                (size_t)b * (size_t)text_batch->input_width;
            const uint8_t *mask = text_batch->predictor_mask +
                (size_t)b * (size_t)text_batch->input_width;
            float ce = ama10_unified_accum_step_masked_scaled(t->model, ids, mask,
                1, text_len, micro_scale);
            if (!isfinite(ce)) { rc = -4; goto poison; }
            text_loss += ce;
        }
    }
    if (v224_train_step_impl(t, sampler, out_metrics, 1) != 0) { rc = -5; goto poison; }
    if (ama10_jepa_v224_get_cursor(sampler, &cursor_after) != 0 ||
        cursor_after.seed != cursor_before.seed || cursor_after.epoch != cursor_before.epoch ||
        cursor_after.position != cursor_before.position + 1u ||
        cursor_after.eligible_train_count != t->candidate->train_record_count ||
        memcmp(cursor_after.pack_sha256, t->candidate->v224_pack_sha256, 32) != 0) {
        rc = -6; goto poison;
    }
    for (size_t i = 0; i < AMA10_JEPA_V224_CKPT_TENSOR_COUNT; ++i) {
        size_t count = v224_tensor_count((ama10_jepa_v224_tensor_id_t)i);
        gradients[i] = (float *)malloc(count * sizeof(float));
        if (!gradients[i]) { rc = -7; goto poison; }
    }
    if (v224_collect_qcps_gradients(t, gradients, &gradient_norm) != 0) { rc = -8; goto poison; }
    scaled_norm = gradient_norm * (double)qcps_adam->gradient_scale;
    if (!isfinite(scaled_norm)) { rc = -9; goto poison; }
    if (qcps_adam->max_grad_norm > 0.0f && scaled_norm > (double)qcps_adam->max_grad_norm)
        clip_scale = (double)qcps_adam->max_grad_norm / scaled_norm;
    if (!isfinite(clip_scale) || clip_scale <= 0.0) { rc = -10; goto poison; }
    next_step = t->candidate->optimizer_step + 1u;
    if (next_step == 0 || run_step != (int32_t)next_step) { rc = -11; goto poison; }
    if (v224_stage_joint_candidate(&shadow, t->candidate, gradients, qcps_adam,
            (float)clip_scale, &cursor_before, &cursor_after, next_step) != 0) {
        rc = -12; goto poison;
    }
    if (
        v224_upload_parameters_to(t, &shadow.state, &t->staged_params) != 0 ||
        ama10_ocl_finish(&t->model->ocl) != 0) { rc = -13; goto poison; }

    int core_step_before = t->model->opt_step;
    ama10_unified_opt_step_groups(t->model, core_learning_rate, 1.0f,
        AMA10_OPT_UPDATE_BYTE_EMBED | AMA10_OPT_UPDATE_CORE |
        (text_batch ? AMA10_OPT_UPDATE_LANGUAGE_HEAD : 0u));
    if (!t->model->checkpoint_boundary || t->model->training_poisoned ||
        t->model->opt_step != core_step_before + 1) {
        rc = -14; goto poison;
    }
    if (v224_copy_shadow_into_active(t->candidate, &shadow.state) != 0) {
        rc = -15; goto poison;
    }
    {
        ama10_jepa_qcps_params_t old_active = t->params;
        t->params = t->staged_params;
        t->staged_params = old_active;
    }
    t->model->train_resume.valid = 1;
    t->model->train_resume.mode = text_batch ? AMA10_TRAIN_MODE_JEPA_V224_TYPED_SFT :
                                               AMA10_TRAIN_MODE_JEPA_V224;
    t->model->train_resume.run_step = run_step;
    t->model->train_resume.run_steps = run_steps;
    t->model->train_resume.eval_every = 0;
    t->model->train_resume.save_every = 1;
    t->model->train_resume.wsd_decay = 0;
    t->model->train_resume.peak_lr = core_learning_rate;
    t->model->train_resume.batch = 1;
    t->model->train_resume.seq = text_batch ?
        (int)(text_batch->input_width - 1u) : (int)t->max_context;
    t->model->train_resume.grad_accum = text_batch ? (int)text_batch->micro_count : 1;
    t->model->train_resume.sft_mask = text_batch ? 1 : 0;
    t->model->train_resume.cur_shard = text_batch ? (int32_t)text_batch->epoch_after : 0;
    t->model->train_resume.stagnation_evals = 0;
    t->model->train_resume.byte_offset = text_batch ?
        (uint64_t)text_batch->row_after : t->candidate->next_train_record;
    memcpy(t->model->train_resume.shard_data_sha256,
           text_batch ? text_batch->dataset_sha256 : t->candidate->v224_pack_sha256, 32);
    memcpy(t->model->train_resume.training_plan_sha256,
           text_batch ? text_batch->plan_sha256 : t->candidate->pair_filter_sha256, 32);
    rc = ama10_unified_commit_training_checkpoint(t->model, generation_path);
    if (rc != 0) { rc = -16; goto poison; }
    out_metrics->qcps_gradient_global_norm = scaled_norm;
    out_metrics->text_loss = text_loss;
    if (text_batch) {
        out_metrics->text_epoch_after = text_batch->epoch_after;
        out_metrics->text_row_after = text_batch->row_after;
    }
    out_metrics->optimizer_step = next_step;
    out_metrics->optimizer_updated = 1;
    rc = 0;
    goto cleanup;

poison:
    if (sampled) (void)ama10_jepa_v224_set_cursor(sampler, &cursor_before);
    t->model->training_poisoned = 1;
cleanup:
    for (size_t i = 0; i < AMA10_JEPA_V224_CKPT_TENSOR_COUNT; ++i) free(gradients[i]);
    v224_shadow_free(&shadow);
    return rc;
}

int ama10_jepa_v224_train_step_joint_commit(
    ama10_jepa_v224_train_t *t,
    ama10_jepa_v224_sampler_t *sampler,
    const ama10_jepa_v224_adam_config_t *qcps_adam,
    const ama10_jepa_v224_commit_paths_t *source_paths,
    const char *generation_path,
    float core_learning_rate,
    int32_t run_step, int32_t run_steps,
    ama10_jepa_v224_train_metrics_t *out_metrics) {
    return v224_train_step_joint_commit_impl(t, sampler, qcps_adam, source_paths,
        NULL, generation_path, core_learning_rate, run_step, run_steps, out_metrics);
}

int ama10_jepa_v224_train_step_joint_typed_sft_commit(
    ama10_jepa_v224_train_t *t,
    ama10_jepa_v224_sampler_t *sampler,
    const ama10_jepa_v224_adam_config_t *qcps_adam,
    const ama10_jepa_v224_commit_paths_t *source_paths,
    const ama10_jepa_v224_text_batch_t *text_batch,
    const char *generation_path,
    float core_learning_rate,
    int32_t run_step, int32_t run_steps,
    ama10_jepa_v224_train_metrics_t *out_metrics) {
    if (!text_batch) return -1;
    return v224_train_step_joint_commit_impl(t, sampler, qcps_adam, source_paths,
        text_batch, generation_path, core_learning_rate, run_step, run_steps, out_metrics);
}

int ama10_jepa_v224_train_resume(ama10_jepa_v224_train_t *t,
                                 ama10_jepa_v224_sampler_t *sampler) {
    ama10_jepa_v224_cursor_t cursor_before, cursor_restore;
    const ama10_jepa_v224_checkpoint_state_t *state;
    if (!t || !t->initialized || !sampler || !t->candidate) return -1;
    state = t->candidate;
    if (!state->sources_bound ||
        state->query_schema_version != AMA10_JEPA_QUERY_SCHEMA_VERSION ||
        state->objective_schema_version != AMA10_JEPA_V224_OBJECTIVE_SCHEMA_VERSION ||
        state->pair_filter_version != AMA10_JEPA_V224_CAPTION_FILTER_VERSION ||
        v224_validate_state(t->candidate) != 0 || v224_state_finite(state) != 0 ||
        ama10_jepa_v224_get_cursor(sampler, &cursor_before) != 0 ||
        cursor_before.seed != state->sampler_seed ||
        cursor_before.eligible_train_count != state->train_record_count ||
        cursor_before.caption_filter_version != state->pair_filter_version ||
        state->next_train_record > state->train_record_count ||
        memcmp(cursor_before.pack_sha256, state->v224_pack_sha256, 32) != 0) return -2;
    cursor_restore = cursor_before;
    cursor_restore.epoch = state->sampler_epoch;
    cursor_restore.position = state->next_train_record;
    if (ama10_jepa_v224_set_cursor(sampler, &cursor_restore) != 0) {
        (void)v224_restore_call_cursor(sampler, &cursor_before);
        return -3;
    }
    if (v224_upload_parameters_to(t, state, &t->staged_params) != 0 ||
        ama10_ocl_finish(&t->model->ocl) != 0) {
        (void)v224_restore_call_cursor(sampler, &cursor_before);
        return -4;
    }
    {
        ama10_jepa_qcps_params_t old_active = t->params;
        t->params = t->staged_params;
        t->staged_params = old_active;
    }
    t->candidate_revision_valid = 0;
    t->epoch_reset_pending = 0;
    return 0;
}
