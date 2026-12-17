#ifndef AMA10_JEPA_V224_TRAIN_H
#define AMA10_JEPA_V224_TRAIN_H

#include "ama10_jepa_v224_checkpoint.h"
#include "ama10_jepa_v224_pairs.h"
#include "ama10_multimodal.h"

#include <stdint.h>

#define AMA10_JEPA_V224_READONLY_MAX_CAPTION_BYTES 512u

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ama10_jepa_v224_train ama10_jepa_v224_train_t;

typedef enum {
    /* Candidate initialization hypothesis: copy the core raw values directly
       into QCPS logit coefficients. These quantities have different semantics. */
    AMA10_JEPA_V224_GATE_INIT_DIRECT_RAW_HYPOTHESIS = 0,
    /* Alternative experiment: map each core raw value through sigmoid first. */
    AMA10_JEPA_V224_GATE_INIT_SIGMOID_VALUE = 1
} ama10_jepa_v224_gate_init_mode_t;

typedef struct {
    float learning_rate;
    float beta1;
    float beta2;
    float epsilon;
    float weight_decay;
    float gradient_scale;
    float max_grad_norm; /* 0 disables global clipping */
} ama10_jepa_v224_adam_config_t;

typedef struct {
    const char *candidate_jvc_path;
    const char *source_core_core_path;
    const char *source_vision_mmb2_path;
    const char *v224_pack_path;
    const char *pair_filter_descriptor_path;
} ama10_jepa_v224_commit_paths_t;

typedef struct {
    /* Already deterministically ordered [micro_count, input_width] rows. */
    const uint16_t *input_ids;
    const uint8_t *predictor_mask;
    uint32_t row_count;
    uint32_t input_width; /* L+1 IDs; CE consumes L=input_width-1. */
    uint32_t micro_count;
    uint32_t epoch_before, row_before;
    uint32_t epoch_after, row_after;
    uint8_t dataset_sha256[32];
    uint8_t plan_sha256[32];
    float loss_scale;
} ama10_jepa_v224_text_batch_t;

typedef struct {
    uint64_t record_id;
    size_t context_bytes;
    float prediction_loss;
    float variance_loss;
    float covariance_loss;
    float anti_collapse_loss;
    int anti_collapse_skipped;
    double qcps_parameter_gradient_l2;
    double qcps_prediction_gradient_l2;
    double qcps_context_gradient_l2;
    double qcps_query_gradient_l2;
    double qcps_terminal_state_gradient_l2;
    double core_input_embedding_gradient_l2;
    /* Read-only population diagnostics over all 49x768 target/context/prediction
       values. They do not normalize tensors or alter the training objective. */
    double teacher_target_l2, teacher_target_rms, teacher_target_mean, teacher_target_std;
    double context_l2, context_rms, context_mean, context_std;
    double prediction_l2, prediction_rms, prediction_mean, prediction_std;
    /* Per-family QCPS query-gate parameter gradient norms before Adam. */
    double qcps_edge_u_gradient_l2, qcps_edge_v_gradient_l2, qcps_edge_w_gradient_l2;
    double qcps_query_seed_gradient_l2;
    double qcps_gradient_global_norm;
    float text_loss;
    uint32_t text_epoch_after, text_row_after;
    uint64_t optimizer_step;
    int optimizer_updated;
} ama10_jepa_v224_train_metrics_t;

typedef struct {
    double prediction_rms;
    double query_position_rms;
    double query_position_rms_ratio;
    double max_abs_from_position_mean;
} ama10_jepa_v224_query_sensitivity_t;

typedef struct {
    size_t max_caption_bytes;
    size_t query_count;
    size_t latent_width;
} ama10_jepa_v224_readonly_limits_t;

/* Creates one-step FP32 workspaces. The model, candidate state, teacher and
   sampler remain caller-owned. The teacher must be loaded from MMB2 and opened
   on the same live unified model/OpenCL context. */
int ama10_jepa_v224_train_init(ama10_jepa_v224_train_t **out,
                               ama10_unified_t *model,
                               ama10_jepa_v224_checkpoint_state_t *candidate_state,
                               ama10_multimodal_v224_teacher_t *teacher);
void ama10_jepa_v224_train_destroy(ama10_jepa_v224_train_t **trainer);

/* Explicit deterministic initialization from the loaded final-layer core.
   Call only for a new candidate; this never changes the source model. The
   default direct raw gate map is only an initialization hypothesis. Use the
   gate_mode variant to compare it with the sigmoid(raw) coefficient map; the
   core and QCPS gate quantities have different equations. */
int ama10_jepa_v224_train_init_predictor_from_core(ama10_jepa_v224_train_t *trainer);
int ama10_jepa_v224_train_init_predictor_from_core_gate_mode(
    ama10_jepa_v224_train_t *trainer,
    ama10_jepa_v224_gate_init_mode_t gate_mode);

/* Binds a new candidate to the sampler's verified initial cursor. A fresh
   candidate must start at position zero. For later epochs, use train_reset_epoch
   so the in-memory checkpoint cursor stays aligned with the sampler. */
int ama10_jepa_v224_train_bind_sampler_cursor(ama10_jepa_v224_train_t *trainer,
                                              ama10_jepa_v224_sampler_t *sampler);
int ama10_jepa_v224_train_reset_epoch(ama10_jepa_v224_train_t *trainer,
                                      ama10_jepa_v224_sampler_t *sampler,
                                      uint64_t epoch);

/* Consumes one train-only pair, runs MMB2 teacher -> byte embeddings -> unified
   context -> Q64 QCPS -> 49-patch objective -> all backward paths, then returns
   component losses and gradient norms. It performs no optimizer update. */
int ama10_jepa_v224_train_step(ama10_jepa_v224_train_t *trainer,
                               ama10_jepa_v224_sampler_t *sampler,
                               ama10_jepa_v224_train_metrics_t *out_metrics);

/* Read-only V224 prediction for an arbitrary 224x224 RGB image and one UTF-8
   caption byte span. This uses the same frozen-MMB2 target, byte/text-core
   context, 49 legal Q64 patch queries, and QCPS forward as training. Output
   capacities must each equal 49*768 floats. Outputs must not overlap each
   other, either input, or any trainer/model/candidate-owned storage. Query
   ama10_jepa_v224_get_readonly_limits for the effective full caption limit;
   over-limit input fails without truncation. Candidate weights,
   optimizer, checkpoint, and sampler cursor are not changed; context scratch
   grows as needed up to the effective limit, and transient synaptic state is
   reset per call. The trainer/model context is single-flight and must not be
   used concurrently. */
int ama10_jepa_v224_forward_readonly(
    ama10_jepa_v224_train_t *trainer,
    const uint8_t *rgb, size_t rgb_bytes,
    const uint8_t *caption_utf8, size_t caption_bytes,
    float *out_prediction, size_t prediction_floats,
    float *out_teacher_target, size_t teacher_target_floats);

/* Returns the effective read-only limits from the model configuration and
   this API's 512-byte caption ceiling. */
int ama10_jepa_v224_get_readonly_limits(
    const ama10_jepa_v224_train_t *trainer,
    ama10_jepa_v224_readonly_limits_t *out_limits);

/* Pure CPU validation boundary test. Verifies train-vs-heldout split handling
   and caption lengths 128, 129, 242, and 513 without initializing OpenCL. */
int ama10_jepa_v224_validator_self_test(void);

/* Runs the same read-only path and measures response across the 49 legal
   position queries while holding image, caption context, and initial state
   fixed. query_position_rms is the RMS of predictions centered by their
   per-feature mean over positions; ratio divides by prediction_rms. The output
   must not alias trainer/model/candidate-owned storage or either input. */
int ama10_jepa_v224_query_sensitivity_probe(
    ama10_jepa_v224_train_t *trainer,
    const uint8_t *rgb, size_t rgb_bytes,
    const uint8_t *caption_utf8, size_t caption_bytes,
    ama10_jepa_v224_query_sensitivity_t *out_probe);

/* Transactional candidate-only optimizer commit. Requires caller-bound JVC1
   sources and a .jvc candidate path. It computes the graph, stages Adam state,
   revision-checks the exact JVC1 it started from, atomically saves the staged
   candidate, then activates the staged predictor tensors. A concurrent writer
   is rejected before the graph or by the final compare-and-swap; it cannot
   replace a newer candidate. A failed pre-commit save restores the sampler
   cursor and leaves caller candidate arrays, active predictor buffers, and
   Adam state unchanged. If durable save succeeds but device activation fails,
   the JVC may already contain the new step; reload the candidate before reuse.
   It updates QCPS only; unified core and frozen MMB2 teacher weights are untouched.
   At epoch exhaustion, caller must use train_reset_epoch before the next commit;
   resume always restores the cursor recorded in the loaded JVC1. */
int ama10_jepa_v224_train_step_commit(
    ama10_jepa_v224_train_t *trainer,
    ama10_jepa_v224_sampler_t *sampler,
    const ama10_jepa_v224_adam_config_t *adam,
    const ama10_jepa_v224_commit_paths_t *paths,
    ama10_jepa_v224_train_metrics_t *out_metrics);

/* One durable JEPA/core update. generation_path is an AMJ1 destination.
   QCPS candidate weights/moments, core optimizer state, and pair cursor commit
   through the same AMJ1/OPT9/ATX1 generation.
   On any failure after sampling starts, the model is poisoned and must reload
   the last committed generation before it can be used again. */
int ama10_jepa_v224_train_step_joint_commit(
    ama10_jepa_v224_train_t *trainer,
    ama10_jepa_v224_sampler_t *sampler,
    const ama10_jepa_v224_adam_config_t *qcps_adam,
    const ama10_jepa_v224_commit_paths_t *source_paths,
    const char *generation_path,
    float core_learning_rate,
    int32_t run_step, int32_t run_steps,
    ama10_jepa_v224_train_metrics_t *out_metrics);

/* One durable JEPA + typed Assistant-only SFT update. Text CE and the JEPA
   objective accumulate into the same shared-core/byte-embedding gradients;
   byte embedding, language head, core, QCPS tensors, both optimizer states,
   the text row cursor, and the pair cursor are committed as one generation. */
int ama10_jepa_v224_train_step_joint_typed_sft_commit(
    ama10_jepa_v224_train_t *trainer,
    ama10_jepa_v224_sampler_t *sampler,
    const ama10_jepa_v224_adam_config_t *qcps_adam,
    const ama10_jepa_v224_commit_paths_t *source_paths,
    const ama10_jepa_v224_text_batch_t *text_batch,
    const char *generation_path,
    float core_learning_rate,
    int32_t run_step, int32_t run_steps,
    ama10_jepa_v224_train_metrics_t *out_metrics);

/* Rebinds the exact deterministic eligible-train cursor from a loaded JVC1 and
   uploads its candidate tensors into the trainer workspace. Caller performs
   checkpoint_load with current source paths before calling this function. */
int ama10_jepa_v224_train_resume(ama10_jepa_v224_train_t *trainer,
                                 ama10_jepa_v224_sampler_t *sampler);

/* Pure host check for Adam equations, non-finite rejection and no partial
   tensor mutation on rejected gradients/configuration. */
int ama10_jepa_v224_train_adam_self_test(void);

/* CPU-only staging/rollback check for the QCPS + pair-cursor candidate half
   of the joint generation transaction. It verifies no active mutation before
   activation and no cursor/optimizer-step split in a staged candidate. */
int ama10_jepa_v224_joint_stage_self_test(void);

#ifdef __cplusplus
}
#endif

#endif
