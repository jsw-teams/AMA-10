#ifndef AMA10_CORE_MULTITASK_TRAINER_H
#define AMA10_CORE_MULTITASK_TRAINER_H

#include "ama10_core_sequence_bptt.h"
#include "ama10_core_jepa_head.h"

#ifdef __cplusplus
extern "C" {
#endif

#define AMA10_CORE_MULTITASK_REPORT_SLOTS 16u
#define AMA10_CORE_MT_JEPA_METRIC_SLOT \
    (AMA10_CORE_MULTITASK_REPORT_SLOTS - 1u)

typedef enum {
    AMA10_CORE_MT_READY = 0,
    AMA10_CORE_MT_ACCUMULATING = 1,
    AMA10_CORE_MT_FORWARD_PENDING = 2,
    AMA10_CORE_MT_TARGET_PENDING = 3,
    AMA10_CORE_MT_FAILED_UNCERTAIN = 4
} ama10_core_multitask_state_t;

typedef struct {
    double loss_numerator;
    double normalization_units;
    uint64_t microbatches;
} ama10_core_task_metric_t;

typedef struct {
    uint64_t optimizer_step_before;
    uint64_t optimizer_step_after;
    uint32_t expected_microbatches;
    uint32_t completed_microbatches;
    uint32_t task_slots_used;
    ama10_core_task_metric_t task[AMA10_CORE_MULTITASK_REPORT_SLOTS];
    double weighted_loss_numerator;
    double metric_weight;
} ama10_core_multitask_report_t;

typedef struct {
    ama10_ocl_ctx_t *ctx;
    ama10_ocl_kernels_t *gemm;
    ama10_core_joint_optimizer_t *optimizer; /* borrowed */
    ama10_core_device_weights_t *weights; /* borrowed from optimizer */
    ama10_core_sequence_bptt_t sequence;
    ama10_core_model_t target_model; /* distinct, no-grad slow-target workspace */
    ama10_core_jepa_head_t jepa_head;
    ama10_cl_program_t jepa_program;
    ama10_cl_kernel_t jepa_gather;
    ama10_cl_kernel_t jepa_scatter_add;
    ama10_cl_kernel_t jepa_validate_target;
    ama10_cl_mem_t outputs;
    ama10_cl_mem_t d_inputs;
    ama10_cl_mem_t d_queries;
    ama10_cl_mem_t target_hidden;
    ama10_cl_mem_t target_event_input;
    ama10_cl_mem_t target_event_query;
    ama10_cl_mem_t target_event_output;
    ama10_cl_mem_t jepa_context_rows;
    ama10_cl_mem_t jepa_target_rows;
    ama10_cl_mem_t jepa_d_context_rows;
    ama10_cl_mem_t jepa_context_indices;
    ama10_cl_mem_t jepa_target_indices;
    ama10_cl_mem_t jepa_context_group_ids;
    ama10_cl_mem_t jepa_unique_context_indices;
    size_t sequence_capacity;
    size_t output_capacity_bytes;
    size_t query_capacity_bytes;
    size_t jepa_rows_bytes;
    size_t jepa_index_bytes;
    uint64_t pending_optimizer_step;
    uint64_t forward_generation;
    uint64_t target_cache_generation;
    uint32_t pending_sequence_length;
    uint32_t pending_task_slot;
    uint32_t target_cache_length;
    float pending_target_beta;
    uint32_t expected_microbatches;
    uint32_t completed_microbatches;
    uint32_t task_slots_used;
    ama10_cl_mem_t pending_inputs;
    ama10_cl_mem_t pending_queries;
    ama10_cl_mem_t pending_d_outputs;
    ama10_cl_mem_t target_cache_inputs;
    ama10_cl_mem_t target_cache_queries;
    ama10_core_device_weights_t *target_cache_weights;
    uint8_t weights_table_sha256[32];
    ama10_core_task_metric_t task_metrics[AMA10_CORE_MULTITASK_REPORT_SLOTS];
    double weighted_loss_numerator;
    double metric_weight;
    int poisoned;
    int target_model_ready;
    int jepa_head_ready;
    int jepa_program_ready;
    int target_cache_valid;
    int pending_jepa_used;
    ama10_core_multitask_state_t state;
    int initialized;
} ama10_core_multitask_trainer_t;

/* Each task objective computes mean-normalized dL/dhidden on the device. The
 * caller applies its task weight consistently to dL/dhidden and direct head
 * gradients before accumulation. The trainer runs shared-core BPTT and leaves
 * modality/token input VJPs to the caller. No per-microbatch optimizer apply
 * is performed. */
int ama10_core_multitask_trainer_init(
    ama10_core_multitask_trainer_t *trainer,
    ama10_ocl_ctx_t *ctx,
    ama10_ocl_kernels_t *gemm,
    ama10_core_joint_optimizer_t *optimizer,
    uint32_t sequence_capacity,
    uint32_t chunk_size);

/* Uncommitted windows can be aborted because online weights have not changed.
 * A post-apply target-EMA pending state must be retried instead; destroy then
 * leaves the object intact until retry_target succeeds. */
void ama10_core_multitask_trainer_destroy(
    ama10_core_multitask_trainer_t *trainer);

int ama10_core_multitask_trainer_begin(
    ama10_core_multitask_trainer_t *trainer,
    uint32_t expected_microbatches);

/* Returns the shared-core FP32 hidden states [sequence_length,1024]. The
 * result is borrowed and remains valid until the next forward/abort/destroy.
 * Caller computes a task loss and then submits its normalized d_outputs. */
int ama10_core_multitask_trainer_forward(
    ama10_core_multitask_trainer_t *trainer,
    uint32_t task_slot,
    uint32_t sequence_length,
    ama10_cl_mem_t inputs,
    ama10_cl_mem_t queries,
    ama10_cl_mem_t *out_hidden);

/* Adds an EMA-target JEPA objective to the current forward transaction. The
 * independent target workspace replays the pending inputs and queries without
 * recording online BPTT state; contexts are gathered from the online hidden
 * sequence, targets from that slow-target sequence. Context indices may repeat; scatter-add is
 * defined to sum all row VJPs into pending_d_outputs. One JEPA call is allowed
 * per forward. Its weighted predictor dW and scattered d_context join the
 * same optimizer/window; call before trainer_backward. */
int ama10_core_multitask_trainer_jepa(
    ama10_core_multitask_trainer_t *trainer,
    ama10_cl_mem_t d_outputs,
    const uint32_t *context_indices,
    const uint32_t *target_indices,
    uint32_t rows,
    float variance_floor,
    float prediction_variance_weight,
    float contrastive_weight,
    float temperature,
    float objective_weight,
    float *out_loss);

/* Same objective with an event sequence already projected by the EMA task
 * adapters. `target_inputs` is [T,1024] and remains immutable through the call;
 * online contexts still come from the pending BPTT forward. */
int ama10_core_multitask_trainer_jepa_with_target_inputs(
    ama10_core_multitask_trainer_t *trainer,
    ama10_cl_mem_t d_outputs,
    ama10_cl_mem_t target_inputs,
    const uint32_t *context_indices,
    const uint32_t *target_indices,
    uint32_t rows,
    float variance_floor,
    float prediction_variance_weight,
    float contrastive_weight,
    float temperature,
    float objective_weight,
    float *out_loss);

/* d_outputs is the task objective's mean-normalized and already task-weighted
 * gradient [T,1024]. objective_weight records the same task weight in metrics;
 * this function does not scale d_outputs a second time.
 * normalization_units is the denominator used to form the mean loss (for
 * example valid assistant tokens or valid modality scalars). Returned input
 * VJPs are borrowed until the next forward/abort/destroy and can be fed to
 * event/token input adapter backward passes before commit. */
int ama10_core_multitask_trainer_backward(
    ama10_core_multitask_trainer_t *trainer,
    ama10_cl_mem_t d_outputs,
    double mean_loss,
    uint64_t normalization_units,
    double objective_weight,
    ama10_cl_mem_t *out_d_inputs,
    ama10_cl_mem_t *out_d_queries);

/* Borrowed optimizer access for task heads and input adapters participating in
 * this same update window. It is valid only while the window is open. */
ama10_core_joint_optimizer_t *ama10_core_multitask_trainer_optimizer(
    ama10_core_multitask_trainer_t *trainer);

/* Commit requires exactly the announced number of successful microbatches.
 * It performs one AdamW apply followed by one target EMA. Returns +1 if the
 * online update succeeded but target EMA remains pending; call retry_target
 * to finish it. Apply-time device failures mark the state uncertain and require
 * reloading an atomic checkpoint before further use. */
int ama10_core_multitask_trainer_commit(
    ama10_core_multitask_trainer_t *trainer,
    float learning_rate,
    float weight_decay,
    float target_beta,
    ama10_core_multitask_report_t *out_report);

int ama10_core_multitask_trainer_retry_target(
    ama10_core_multitask_trainer_t *trainer);

/* Clears accumulated gradients and returns to READY without changing online
 * weights. Not valid once the optimizer has applied an update. */
int ama10_core_multitask_trainer_abort(
    ama10_core_multitask_trainer_t *trainer);

/* A checkpoint containing weights alone is not a resumable training
 * checkpoint. This gate only reports whether no gradient/update transaction is
 * in flight; a production resume checkpoint must additionally serialize all
 * optimizer/EMA/cursor state. */
int ama10_core_multitask_trainer_checkpoint_boundary_safe(
    const ama10_core_multitask_trainer_t *trainer);

/* Executes a two-task, one-update transaction on the supplied trainer. The
 * trainer must reference disposable test weights/optimizer state; this mutates
 * those weights. The test itself adds only small one-event buffers, while the
 * caller must already have allocated the full optimizer and BPTT workspace. */
int ama10_core_multitask_trainer_window_self_test(
    ama10_core_multitask_trainer_t *trainer,
    ama10_core_multitask_report_t *out_report);

/* Runs target encoding, weighted JEPA VJP, duplicate-index scatter-add, and
 * shared-core backward on one disposable two-event window; aborts before any
 * optimizer apply. It mutates optimizer gradients transiently and clears them. */
int ama10_core_multitask_trainer_jepa_scatter_self_test(
    ama10_core_multitask_trainer_t *trainer,
    float *out_loss,
    double *out_max_scatter_error);

#ifdef __cplusplus
}
#endif

#endif /* AMA10_CORE_MULTITASK_TRAINER_H */
