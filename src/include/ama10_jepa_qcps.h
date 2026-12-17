#ifndef AMA10_JEPA_QCPS_H
#define AMA10_JEPA_QCPS_H

#include "ama10_opencl.h"
#include "ama10_jepa_query.h"

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define AMA10_QCPS_WIDTH 768
#define AMA10_QCPS_NODES 828
#define AMA10_QCPS_EDGES 4836
#define AMA10_QCPS_QUERY AMA10_JEPA_QUERY_FEATURES

typedef struct ama10_jepa_qcps ama10_jepa_qcps_t;

/* All parameter and input buffers are borrowed from the caller. Row-major shapes:
 * context[N,768], fast/slow[N,4836], previous_activity[N,828], query[N,64].
 * W_seed[828,768], W_query_seed[828,64], W_read[768,828], edge scalar arrays[4836], edge query
 * arrays[4836,64], node arrays[828]. Query rows use the versioned 64-float
 * metadata encoding from ama10_jepa_query.h without a dimensionality reduction.
 * No target buffer is accepted by forward(). */
typedef struct {
    ama10_cl_mem_t w_seed;
    ama10_cl_mem_t w_query_seed;
    ama10_cl_mem_t w_read;
    ama10_cl_mem_t edge_r;
    ama10_cl_mem_t edge_b;
    ama10_cl_mem_t edge_af;
    ama10_cl_mem_t edge_as;
    ama10_cl_mem_t edge_u;
    ama10_cl_mem_t edge_v;
    ama10_cl_mem_t edge_w;
    ama10_cl_mem_t node_alpha;
    ama10_cl_mem_t node_bias;
    ama10_cl_mem_t node_tau;
} ama10_jepa_qcps_params_t;

typedef struct {
    ama10_cl_mem_t w_seed;
    ama10_cl_mem_t w_query_seed;
    ama10_cl_mem_t w_read;
    ama10_cl_mem_t edge_r;
    ama10_cl_mem_t edge_b;
    ama10_cl_mem_t edge_af;
    ama10_cl_mem_t edge_as;
    ama10_cl_mem_t edge_u;
    ama10_cl_mem_t edge_v;
    ama10_cl_mem_t edge_w;
    ama10_cl_mem_t node_alpha;
    ama10_cl_mem_t node_bias;
    ama10_cl_mem_t node_tau;
    ama10_cl_mem_t context;
    ama10_cl_mem_t fast_state;
    ama10_cl_mem_t slow_state;
    ama10_cl_mem_t previous_activity;
    ama10_cl_mem_t query;
} ama10_jepa_qcps_grads_t;

typedef struct {
    ama10_cl_mem_t context;
    ama10_cl_mem_t fast_state;
    ama10_cl_mem_t slow_state;
    ama10_cl_mem_t previous_activity;
    ama10_cl_mem_t query;
} ama10_jepa_qcps_device_inputs_t;

typedef struct {
    const float *context;
    const float *fast_state;
    const float *slow_state;
    const float *previous_activity;
    const float *query;
} ama10_jepa_qcps_cpu_inputs_t;

typedef struct {
    const float *w_seed;
    const float *w_query_seed;
    const float *w_read;
    const float *edge_r;
    const float *edge_b;
    const float *edge_af;
    const float *edge_as;
    const float *edge_u;
    const float *edge_v;
    const float *edge_w;
    const float *node_alpha;
    const float *node_bias;
    const float *node_tau;
} ama10_jepa_qcps_cpu_params_t;

typedef struct {
    float *w_seed;
    float *w_query_seed;
    float *w_read;
    float *edge_r;
    float *edge_b;
    float *edge_af;
    float *edge_as;
    float *edge_u;
    float *edge_v;
    float *edge_w;
    float *node_alpha;
    float *node_bias;
    float *node_tau;
    float *context;
    float *fast_state;
    float *slow_state;
    float *previous_activity;
    float *query;
} ama10_jepa_qcps_cpu_grads_t;

int ama10_jepa_qcps_init(ama10_jepa_qcps_t **out, ama10_ocl_ctx_t *ctx,
                         size_t max_rows, int max_horizon);
void ama10_jepa_qcps_destroy(ama10_jepa_qcps_t **qcps);

/* Deterministic Q64->node query-synapse initialization used by new candidates
 * and the device query-sensitivity acceptance test. Uniform values have
 * variance 1/Q (scale sqrt(3/Q)); the fixed seed makes candidate creation
 * reproducible across devices and runs. */
int ama10_jepa_qcps_query_seed_init(float *w_query_seed);

/* Single-flight forward/backward pair. Inputs/parameters and caller-owned output
 * remain valid and unchanged until backward completes. Context traces are read-only.
 * Formula: seed=W_seed*h+W_query_seed*q;
 * u0=seed+node_alpha*a_prev+node_bias;
 * rho=sigmoid(node_tau); m_i=sum_in(r_e*g_e*a_src)/sqrt(in_degree);
 * u[k+1]=rho*u[k]+(1-rho)*(m[k]+seed+node_bias), a=tanh(u);
 * prediction=W_read*a[horizon]. W_query_seed is initialized uniformly in
 * [-sqrt(3/64),sqrt(3/64)] (variance 1/64) from a fixed PRNG seed.
 * horizon is in [1,max_horizon]. */
int ama10_jepa_qcps_forward(ama10_jepa_qcps_t *qcps, size_t rows, int horizon,
                            const ama10_jepa_qcps_params_t *params,
                            const ama10_jepa_qcps_device_inputs_t *device_inputs,
                            ama10_cl_mem_t prediction);
/* d_prediction[N,768] is an arbitrary upstream derivative. Every gradient output
 * buffer is overwritten (no prior zeroing or accumulation needed). Parameter gradients
 * are summed over N rows; scale d_prediction by the caller's loss normalization.
 * Input gradients are row-major and returned to caller buffers.
 * d_context/d_fast_state/d_slow_state/d_previous_activity/d_query are explicit;
 * the caller decides whether/how to propagate them into its encoder recurrence. */
int ama10_jepa_qcps_backward(ama10_jepa_qcps_t *qcps,
                             ama10_cl_mem_t d_prediction,
                             const ama10_jepa_qcps_grads_t *grads);

/* Host FP32 mathematical reference, using the same AMA sparse graph. Caller owns
 * scratch: u/a each [horizon+1,N,828], message [horizon,N,828], gate[N,4836]. */
int ama10_jepa_qcps_cpu_forward(size_t rows, int horizon,
                                const ama10_jepa_qcps_cpu_params_t *params,
                                const ama10_jepa_qcps_cpu_inputs_t *inputs,
                                float *prediction, float *u, float *a,
                                float *message, float *gate);
int ama10_jepa_qcps_cpu_backward(size_t rows, int horizon,
                                 const ama10_jepa_qcps_cpu_params_t *params,
                                 const ama10_jepa_qcps_cpu_inputs_t *inputs,
                                 const float *d_prediction,
                                 const float *u, const float *a,
                                 const float *message, const float *gate,
                                 ama10_jepa_qcps_cpu_grads_t *grads);

/* Forward, gradient-parity, and replay outputs use |a-b|/(1+|b|).
 * FD uses |g_fd-g|/(1+max(|g_fd|,|g|)). */
int ama10_jepa_qcps_self_test(ama10_ocl_ctx_t *ctx, double *out_forward_norm_error,
                              double *out_gradient_norm_error, double *out_fd_norm_error,
                              double *out_replay_norm_error);

#ifdef __cplusplus
}
#endif

#endif
