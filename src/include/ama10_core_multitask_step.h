#ifndef AMA10_CORE_MULTITASK_STEP_H
#define AMA10_CORE_MULTITASK_STEP_H

#include "ama10_core_multitask_trainer.h"
#include "ama10_core_sample_encoder.h"

#ifdef __cplusplus
extern "C" {
#endif

#define AMA10_CORE_STEP_MAX_TASKS 15u
#define AMA10_CORE_STEP_PLAN_CAP 256u

typedef struct {
    const char *checkpoint_path;
    const char *target_checkpoint_path; /* optional initial EMA checkpoint */
    const char *candidate_path;
    const char *resume_state_path; /* optional immutable AMTS state generation */
    const char *task_plan;
    int32_t platform_index;
    int32_t device_index;
    uint32_t sequence_capacity;
    uint32_t bptt_chunk_size;
    uint32_t optimizer_steps;
    uint64_t seed;
    float learning_rate;
    float weight_decay;
    float target_beta;
    float task_weight;
} ama10_core_multitask_step_config_t;

typedef struct {
    uint32_t task_count;
    uint32_t completed_tasks;
    uint32_t completed_updates;
    uint32_t failed_task_index;
    int32_t failure_code;
    uint8_t failure_stage[32];
    uint64_t optimizer_step_before;
    uint64_t optimizer_step_after;
    uint64_t record_ids[AMA10_CORE_STEP_MAX_TASKS];
    uint32_t event_counts[AMA10_CORE_STEP_MAX_TASKS];
    float task_losses[AMA10_CORE_STEP_MAX_TASKS];
    float jepa_losses[AMA10_CORE_STEP_MAX_TASKS];
    uint8_t task_names[AMA10_CORE_STEP_MAX_TASKS][24];
} ama10_core_multitask_step_report_t;

/* Runs train-only joint optimizer updates over the configured
 * task plan. Each plan item consumes one real training record and performs
 * sample encoding, segment projection, all compatible objectives/VJPs,
 * shared sequence BPTT, and input/head gradient accumulation before an
 * AdamW+EMA commit. Each update writes immutable online/target weights and a
 * resumable AMTS optimizer/sampler state. Existing output paths are refused. */
int ama10_core_multitask_step_run(
    const ama10_core_multitask_step_config_t *config,
    ama10_core_multitask_step_report_t *out_report);

/* Validates a task-plan string before any OpenCL or file initialization.
 * `typed-text` uses the real mixed typed-SFT source (which carries no separate
 * code/math class label); `raw-text` uses shuffled train-byte shards. Other
 * entries map to the actual image/audio/TTS/video training sources. */
int ama10_core_multitask_step_validate_plan(const char *task_plan,
                                           uint32_t *out_task_count);

#ifdef __cplusplus
}
#endif

#endif /* AMA10_CORE_MULTITASK_STEP_H */
