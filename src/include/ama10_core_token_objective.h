#ifndef AMA10_CORE_TOKEN_OBJECTIVE_H
#define AMA10_CORE_TOKEN_OBJECTIVE_H

#include "ama10_core.h"
#include "ama10_ocl_kernels.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Tied 320-row byte/special-token embedding and masked next-token CE. */
typedef struct {
    ama10_ocl_ctx_t *ctx;
    ama10_ocl_kernels_t *gemm;
    ama10_cl_program_t program;
    ama10_cl_kernel_t lookup;
    ama10_cl_kernel_t softmax_ce;
    ama10_cl_kernel_t input_embedding_vjp;
    ama10_cl_kernel_t loss_reduce;
    ama10_cl_mem_t input_ids;
    ama10_cl_mem_t target_ids;
    ama10_cl_mem_t assistant_mask;
    ama10_cl_mem_t logits_f32;
    ama10_cl_mem_t d_logits_f32;
    ama10_cl_mem_t loss_terms_f32;
    ama10_cl_mem_t loss_f32;
    ama10_cl_mem_t position_offsets;
    ama10_cl_mem_t position_indices;
    ama10_cl_mem_t input_weights_payload;
    uint32_t *host_input_ids_copy;
    uint8_t input_weights_table_sha256[32];
    size_t capacity_positions;
    size_t input_ids_bytes;
    size_t target_ids_bytes;
    size_t mask_bytes;
    size_t logits_bytes;
    size_t loss_terms_bytes;
    size_t position_indices_bytes;
    size_t vocab_weight_bytes;
    size_t input_positions;
    int inputs_loaded;
    int initialized;
} ama10_core_token_objective_t;

int ama10_core_token_objective_init(ama10_core_token_objective_t *objective,
                                    ama10_ocl_ctx_t *ctx,
                                    ama10_ocl_kernels_t *gemm);
void ama10_core_token_objective_destroy(
    ama10_core_token_objective_t *objective);

/* Upload byte/special-token IDs and gather the manifest-bound BF16 table.
 * Input IDs are host-owned uint32_t values in [0,320); output is device FP32
 * [batch,sequence,1024]. This call also binds the ID list for lookup_vjp(). */
int ama10_core_token_objective_lookup(
    ama10_core_token_objective_t *objective,
    const ama10_core_device_weights_t *weights,
    const uint32_t *host_input_ids,
    uint32_t batch, uint32_t sequence,
    ama10_cl_mem_t output_embeddings);

/* Project shared-core states through the tied token table into vocabulary
 * logits [batch,sequence,320]. The returned device buffer belongs to the
 * objective and remains valid until its next resize or destroy. */
int ama10_core_token_objective_project_logits(
    ama10_core_token_objective_t *objective,
    const ama10_core_device_weights_t *weights,
    ama10_cl_mem_t hidden,
    uint32_t batch, uint32_t sequence,
    ama10_cl_mem_t *out_logits);

/* Compute stable masked next-token cross entropy over hidden [B,T,1024].
 * target IDs and assistant mask are host-owned uint32_t arrays; mask entries
 * must be 0 or 1 and active_tokens must equal their sum. The result loss is
 * divided by active_tokens. Both d_hidden [B,T,1024] and d_embedding
 * [320,1024] are returned already normalized by that same count. The latter
 * is the output-softmax contribution; call lookup_vjp() with the input-side
 * cotangents to add the tied embedding lookup contribution. */
int ama10_core_token_objective_compute(
    ama10_core_token_objective_t *objective,
    const ama10_core_device_weights_t *weights,
    ama10_cl_mem_t hidden,
    const uint32_t *host_target_ids,
    const uint32_t *host_assistant_mask,
    uint32_t batch, uint32_t sequence, uint32_t active_tokens,
    ama10_cl_mem_t d_hidden,
    ama10_cl_mem_t d_embedding,
    float *out_loss);

/* Add tied input-embedding gradients into the already computed output-head
 * gradient. Core gradients are already scaled by the masked CE's 1/active_tokens
 * normalization; no second scaling or assistant-mask filtering is applied.
 * Every input token receives gradient through the contextual core, including
 * user/context bytes in Assistant-Only SFT. */
int ama10_core_token_objective_lookup_vjp(
    ama10_core_token_objective_t *objective,
    ama10_cl_mem_t d_event_input,
    ama10_cl_mem_t d_embedding,
    uint32_t batch, uint32_t sequence);

#ifdef __cplusplus
}
#endif

#endif /* AMA10_CORE_TOKEN_OBJECTIVE_H */
