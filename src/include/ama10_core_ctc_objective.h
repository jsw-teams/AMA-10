#ifndef AMA10_CORE_CTC_OBJECTIVE_H
#define AMA10_CORE_CTC_OBJECTIVE_H

#include <stdint.h>

#include "ama10_opencl.h"

#ifdef __cplusplus
extern "C" {
#endif

#define AMA10_CORE_CTC_VOCAB_SIZE 320u
#define AMA10_CORE_CTC_BYTE_COUNT 256u
#define AMA10_CORE_CTC_BLANK_ID 319u
#define AMA10_CORE_CTC_MAX_TIME 256u
#define AMA10_CORE_CTC_MAX_TARGET 160u

/* Host reference CTC objective for CORE byte-level ASR.
 *
 * `logits` is row-major FP32 [time,320]. `target_ids` contains target byte
 * byte token IDs in [0,256), with 319 reserved for CTC blank. On success, the
 * function writes the negative log likelihood averaged over target bytes and
 * the derivative of that averaged loss with respect to each input logit.
 *
 * Returns 0 on success; -1 for invalid arguments, dimensions, or token IDs;
 * -2 when the requested target cannot fit the time axis (including required
 * separators between adjacent repeated labels); -3 on allocation failure;
 * -4 when any input logit is non-finite; -5 on numeric/output overflow.
 * Outputs are left untouched on failure. `out_loss` and `out_d_logits` must
 * refer to distinct storage. This bounded host implementation uses stable
 * double-precision log-space dynamic programming for T<=256 and L<=160. */
int ama10_core_ctc_objective_compute(
    const float *logits,
    uint32_t time,
    const uint32_t *target_ids,
    uint32_t target_length,
    float *out_loss,
    float *out_d_logits);

/* Runs an exhaustive small-alignment C reference comparison, finite
 * differences, repeated-label/blank-path checks, invalid-length validation,
 * and non-finite-input validation. Returns 0 on success. */
int ama10_core_ctc_objective_self_test(void);

/* OpenCL implementation. Logits and d_logits are FP32 device buffers with
 * shape [batch,time,320]. Targets are host-owned padded byte IDs [batch,Lcap];
 * time_lengths and target_lengths describe each row. Loss and gradient are
 * normalized over all target bytes in the batch. The returned gradient stays
 * on device for the caller's training graph. */
typedef struct {
    ama10_ocl_ctx_t *ctx;
    ama10_cl_program_t program;
    ama10_cl_kernel_t log_softmax;
    ama10_cl_kernel_t forward;
    ama10_cl_kernel_t backward;
    ama10_cl_kernel_t gradient;
    ama10_cl_kernel_t reduce_loss;
    ama10_cl_mem_t target_ids;
    ama10_cl_mem_t time_lengths;
    ama10_cl_mem_t target_lengths;
    ama10_cl_mem_t log_probs;
    ama10_cl_mem_t alpha;
    ama10_cl_mem_t beta;
    ama10_cl_mem_t log_likelihood;
    ama10_cl_mem_t loss;
    ama10_cl_mem_t row_status;
    size_t capacity_batch;
    size_t capacity_time;
    size_t capacity_target;
    size_t local_size;
    int initialized;
} ama10_core_ctc_opencl_t;

int ama10_core_ctc_opencl_init(ama10_core_ctc_opencl_t *objective,
                               ama10_ocl_ctx_t *ctx);
void ama10_core_ctc_opencl_destroy(ama10_core_ctc_opencl_t *objective);

/* Computes batch-averaged per-byte CTC loss and GPU d_logits. `time` and
 * `target_capacity` are padded dimensions; each length must be in range and
 * satisfy the CTC repeated-label feasibility bound. Returns the CPU oracle's
 * input-validation status where applicable, -6 for OpenCL/memory failure,
 * and -7 for non-finite device input or output. */
int ama10_core_ctc_opencl_compute(
    ama10_core_ctc_opencl_t *objective,
    ama10_cl_mem_t logits,
    uint32_t batch,
    uint32_t time,
    uint32_t target_capacity,
    const uint32_t *host_target_ids,
    const uint32_t *host_time_lengths,
    const uint32_t *host_target_lengths,
    ama10_cl_mem_t d_logits,
    float *out_loss);

/* Uses fixed-seed logits, including repeated-byte alignments and the actual
 * T=256,L=160 boundary. Device loss and all gradients are compared with the
 * retained FP64 C reference; maximum absolute errors are returned. */
int ama10_core_ctc_opencl_self_test(ama10_ocl_ctx_t *ctx,
                                   double *out_max_loss_abs_error,
                                   double *out_max_gradient_abs_error);

#ifdef __cplusplus
}
#endif

#endif /* AMA10_CORE_CTC_OBJECTIVE_H */
