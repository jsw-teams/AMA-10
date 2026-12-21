#ifndef AMA10_OPTIM_H
#define AMA10_OPTIM_H

#include "ama10_tensor.h"

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Hybrid Muon + AdamW Optimizer (2025-2026 Frontier Recipe):
 *   - 2D Hidden Weight Matrices -> Muon (Momentum + 5-step Newton-Schulz Orthogonalization)
 *   - 1D Norms, Biases, Embeddings, Routers -> AdamW
 */

typedef struct {
    float lr_muon;       /* Learning rate for 2D matrices (typically 3-5x AdamW LR) */
    float lr_adamw;      /* Learning rate for 1D / embedding / router params        */
    float muon_momentum; /* Default 0.95                                            */
    int   ns_steps;      /* Newton-Schulz orthogonalization steps (default 5)       */
    float beta1;         /* AdamW beta1 (default 0.9)                               */
    float beta2;         /* AdamW beta2 (default 0.95)                              */
    float eps;           /* AdamW eps (default 1e-8)                                */
    float weight_decay;  /* Decoupled weight decay (default 0.01)                   */
    float grad_clip;     /* Global grad norm clip (default 1.0)                     */
} AMA10OptimConfig;

typedef struct {
    AMA10OptimConfig cfg;
    int              step;
    size_t           n_params;
    float          **m_buf; /* First moment / Muon momentum per param */
    float          **v_buf; /* Second moment (NULL for Muon params)   */
} AMA10Optimizer;

AMA10OptimConfig ama10_optim_default_config(void);
void  ama10_optim_init(AMA10Optimizer *opt, const AMA10ParamList *params, const AMA10OptimConfig *cfg);
void  ama10_optim_free(AMA10Optimizer *opt);

/* Executes one Muon + AdamW update step with optional LR multiplier (for warmup/cosine decay).
   Returns pre-clip global gradient norm. */
float ama10_optim_step(AMA10Optimizer *opt, AMA10ParamList *params, float lr_scale);

/* Exposed for unit testing Newton-Schulz orthogonalization accuracy */
void  ama10_newton_schulz_5(float *X, int rows, int cols, int steps);

#ifdef __cplusplus
}
#endif

#endif /* AMA10_OPTIM_H */
