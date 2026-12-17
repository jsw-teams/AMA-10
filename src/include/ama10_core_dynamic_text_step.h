#ifndef AMA10_CORE_DYNAMIC_TEXT_STEP_H
#define AMA10_CORE_DYNAMIC_TEXT_STEP_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    const char *train_path;
    const char *seed_checkpoint;
    const char *candidate_out; /* Must not exist; never overwrites the seed. */
    int platform_idx;
    int device_idx;
    uint32_t max_events;       /* 2..512 input symbols from the train stream. */
    uint32_t chunk_size;       /* Recompute-based shared-core BPTT chunk. */
    float learning_rate;
    float rate_lambda;          /* Predictive rate-distortion loss weight. */
    float target_span;          /* <=0 selects 4.5 base events per cell. */
    float weight_decay;
    float target_ema_beta;
    uint64_t stream_seed;
    uint64_t stream_epoch;
} ama10_core_dynamic_text_step_config_t;

typedef struct {
    float text_loss;
    float rate_loss;
    float total_loss;
    uint64_t active_bytes;
    uint32_t event_count;
    uint32_t cell_count;
    double mean_span_events;
    float target_span;
    float learned_boundary_rate;
    float soft_boundary_rate;
    uint32_t learned_boundary_count;
    uint32_t forced_boundary_count;
    uint32_t eligible_router_events;
    double router_gradient_norm;
    uint64_t optimizer_step;
    uint32_t active_targets;
} ama10_core_dynamic_text_step_result_t;

/* Executes exactly one assistant-masked next-symbol training step over one
 * real train-stream segment, then writes a new schema-7 candidate atomically.
 * The seed checkpoint and existing files are never modified. */
int ama10_core_dynamic_text_train_step(
    const ama10_core_dynamic_text_step_config_t *config,
    ama10_core_dynamic_text_step_result_t *result);

#ifdef __cplusplus
}
#endif

#endif /* AMA10_CORE_DYNAMIC_TEXT_STEP_H */
