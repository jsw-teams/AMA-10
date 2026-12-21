#ifndef AMA10_ALIGN_H
#define AMA10_ALIGN_H

#include "ama10_omni.h"
#include "ama10_optim.h"

#ifdef __cplusplus
extern "C" {
#endif

/*
 * AMA-10 Frontier Alignment Engine (Pure C11):
 *   1. Multi-Teacher Sparse Top-K Logits Distillation
 *      Combines Hard CE + Forward/Reverse KL Divergence at temperature tau.
 *   2. Verifiable-Reward Reinforcement Learning (GRPO / RLVR)
 *      Group-relative advantage estimation with deterministic programmatic verifiers
 *      for arithmetic, structured JSON/KV, and multilingual UTF-8 validity.
 */

typedef struct {
    int    T;
    int    K;             /* Top-K teacher entries per position */
    int   *teacher_ids;   /* [T * K] token ids (-1 if position has no teacher) */
    float *teacher_probs; /* [T * K] normalized teacher probabilities          */
    float  temperature;   /* Distillation temperature tau (e.g., 1.5 - 2.0)    */
    float  alpha_kd;      /* Blend weight: (1 - alpha)*CE + alpha*KD           */
    float  reverse_ratio; /* 0.0 = pure Forward KL, 1.0 = pure Reverse KL, 0.5 = JS-like blend */
} AMA10DistillSpec;

/* Computes combined CE + Forward/Reverse KL distillation loss and exact dlogits */
float ama10_distill_logits_forward_backward(float *dlogits, const float *student_logits,
                                            const int *hard_targets,
                                            const AMA10DistillSpec *spec, int V,
                                            float *out_ce_loss, float *out_kl_loss);

/* Full AMA-10 distillation step (forward + backward into model params) */
AMA10LossReport ama10_model_distill_forward_backward(AMA10Model *m,
                                                     const AMA10BatchItem *item,
                                                     const AMA10DistillSpec *kd,
                                                     int recurrent_steps,
                                                     int run_backward,
                                                     uint64_t flow_seed,
                                                     float *out_kl_loss);

/* Verifiable RLVR (GRPO) task definition */
typedef enum {
    AMA10_RL_TASK_ARITH   = 0, /* Exact arithmetic answer match */
    AMA10_RL_TASK_JSON    = 1, /* Valid {"key":...} JSON structure */
    AMA10_RL_TASK_UTF8_OK = 2  /* Valid well-formed multilingual UTF-8 + non-degenerate */
} AMA10RLTaskType;

typedef struct {
    const char     *prompt;
    const char     *expected_substr; /* e.g., "42" or "{\"ok\":true}" */
    AMA10RLTaskType task_type;
} AMA10RLPrompt;

typedef struct {
    float mean_reward;
    float max_reward;
    float policy_loss;
    float grad_norm;
} AMA10GRPOReport;

/* Deterministic programmatic verifier returning reward in [0.0, 1.0] */
float ama10_verify_completion(const char *completion, const AMA10RLPrompt *task);

/* Executes one pure-C GRPO update over a group of G rollouts for a verifiable task */
AMA10GRPOReport ama10_grpo_step(AMA10Model *m, AMA10Optimizer *opt,
                               const AMA10RLPrompt *task,
                               int group_size, int max_new_bytes,
                               float temperature, int recurrent_steps,
                               float lr_scale, uint64_t seed);

#ifdef __cplusplus
}
#endif

#endif /* AMA10_ALIGN_H */
