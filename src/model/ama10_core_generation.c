#include "ama10_core_generation.h"

#include "ama10_core_event_adapter.h"
#include "ama10_core_model.h"
#include "ama10_core_token_objective.h"
#include "ama10_typed_sft.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

static int core_generation_event(
    ama10_ocl_ctx_t *ctx,
    ama10_core_device_weights_t *weights,
    ama10_core_event_adapter_t *adapter,
    ama10_core_token_objective_t *token,
    ama10_core_model_t *model,
    ama10_cl_mem_t embedding,
    ama10_cl_mem_t query,
    ama10_cl_mem_t event_input,
    ama10_cl_mem_t hidden,
    uint32_t position,
    uint32_t token_id) {
    float query_values[AMA10_CORE_QUERY] = {0.0f};
    if (!ctx || !weights || !adapter || !token || !model || !embedding ||
        !query || !event_input || !hidden ||
        position >= AMA10_CORE_MAX_POSITIONS ||
        token_id >= AMA10_CORE_VOCAB ||
        ama10_core_token_objective_lookup(token, weights, &token_id,
            1u, 1u, embedding) != 0 ||
        ama10_ocl_h2d(ctx, query, 0u, query_values,
            sizeof(query_values)) != 0 ||
        ama10_core_event_adapter_forward(adapter, weights,
            AMA10_CORE_EVENT_TOKEN, 1u, embedding, query, &position,
            event_input) != 0 ||
        ama10_core_model_forward_event(model, weights, 1u,
            event_input, query, hidden) != 0) return -1;
    return 0;
}

static int core_generation_emit(FILE *output, uint32_t token_id) {
    if (!output || token_id >= AMA10_CORE_VOCAB) return -1;
    if (token_id < 256u) return fputc((int)token_id, output) == EOF ? -1 : 0;
    if (token_id == AMA10_TOK_EOS || token_id == AMA10_TOK_MSG_END)
        return 1;
    if (fprintf(output, "<|tok:%u|>", (unsigned)token_id) < 0) return -1;
    return 0;
}

int ama10_core_generate_text(
    const char *checkpoint_path,
    const uint8_t *prompt_utf8,
    size_t prompt_bytes,
    uint32_t max_new_tokens,
    int32_t platform_index,
    int32_t device_index,
    FILE *output,
    ama10_core_generation_report_t *out_report) {
    ama10_ocl_ctx_t ctx;
    ama10_ocl_kernels_t gemm;
    ama10_core_device_weights_t weights;
    ama10_core_model_t model;
    ama10_core_event_adapter_t adapter;
    ama10_core_token_objective_t token;
    ama10_cl_mem_t embedding = NULL, query = NULL;
    ama10_cl_mem_t event_input = NULL, hidden = NULL, logits = NULL;
    uint32_t *context_ids = NULL;
    float host_logits[AMA10_CORE_VOCAB];
    const size_t fixed_context = 6u;
    size_t context_count, embedding_bytes = 0u, query_bytes = 0u;
    uint32_t generated = 0u, position = 0u;
    int ctx_ready = 0, gemm_ready = 0, weights_ready = 0;
    int model_ready = 0, adapter_ready = 0, token_ready = 0;
    int rc = -1;

    memset(&ctx, 0, sizeof(ctx));
    memset(&gemm, 0, sizeof(gemm));
    memset(&weights, 0, sizeof(weights));
    memset(&model, 0, sizeof(model));
    memset(&adapter, 0, sizeof(adapter));
    memset(&token, 0, sizeof(token));
    if (out_report) memset(out_report, 0, sizeof(*out_report));
    if (!checkpoint_path || (!prompt_utf8 && prompt_bytes) || !output ||
        !out_report || !max_new_tokens ||
        max_new_tokens > 32768u || prompt_bytes > SIZE_MAX - fixed_context ||
        prompt_bytes + fixed_context >= AMA10_CORE_MAX_POSITIONS ||
        max_new_tokens > AMA10_CORE_MAX_POSITIONS -
            (prompt_bytes + fixed_context) ||
        prompt_bytes > UINT32_MAX) return -1;
    context_count = prompt_bytes + fixed_context;
    context_ids = (uint32_t *)malloc(context_count * sizeof(uint32_t));
    if (!context_ids) goto cleanup;
    context_ids[0] = AMA10_TOK_BOS;
    context_ids[1] = AMA10_TOK_MSG_START;
    context_ids[2] = AMA10_TOK_ROLE_USER;
    for (size_t i = 0u; i < prompt_bytes; ++i) {
        if (prompt_utf8[i] == 0u) goto cleanup;
        context_ids[3u + i] = prompt_utf8[i];
    }
    context_ids[3u + prompt_bytes] = AMA10_TOK_MSG_END;
    context_ids[4u + prompt_bytes] = AMA10_TOK_MSG_START;
    context_ids[5u + prompt_bytes] = AMA10_TOK_ROLE_ASSIST;
    if (ama10_ocl_init(&ctx, platform_index, device_index) != 0)
        goto cleanup;
    ctx_ready = 1;
    if (ama10_ocl_kernels_init(&gemm, &ctx) != 0) goto cleanup;
    gemm_ready = 1;
    if (ama10_core_checkpoint_load_device(&ctx, checkpoint_path,
            &weights) != 0) goto cleanup;
    weights_ready = 1;
    if (ama10_core_model_init(&model, &ctx, &gemm, 1u) != 0)
        goto cleanup;
    model_ready = 1;
    if (ama10_core_event_adapter_init(&adapter, &ctx, &gemm, 1u) != 0)
        goto cleanup;
    adapter_ready = 1;
    if (ama10_core_token_objective_init(&token, &ctx, &gemm) != 0)
        goto cleanup;
    token_ready = 1;
    embedding_bytes = (size_t)AMA10_CORE_WIDTH * sizeof(float);
    query_bytes = (size_t)AMA10_CORE_QUERY * sizeof(float);
    embedding = ama10_ocl_alloc(&ctx, embedding_bytes);
    query = ama10_ocl_alloc(&ctx, query_bytes);
    event_input = ama10_ocl_alloc(&ctx, embedding_bytes);
    hidden = ama10_ocl_alloc(&ctx, embedding_bytes);
    if (!embedding || !query || !event_input || !hidden ||
        ama10_core_model_reset(&model) != 0) goto cleanup;
    for (size_t i = 0u; i < context_count; ++i) {
        if (core_generation_event(&ctx, &weights, &adapter, &token,
                &model, embedding, query, event_input, hidden,
                position, context_ids[i]) != 0) goto cleanup;
        ++position;
    }
    out_report->prompt_events = (uint32_t)context_count;
    for (uint32_t n = 0u; n < max_new_tokens; ++n) {
        uint32_t next = 0u;
        double best = -HUGE_VAL;
        if (ama10_core_token_objective_project_logits(&token, &weights,
                hidden, 1u, 1u, &logits) != 0 ||
            !logits || ama10_ocl_finish(&ctx) != 0 ||
            ama10_ocl_d2h(&ctx, host_logits, logits, 0u,
                sizeof(host_logits)) != 0) goto cleanup;
        for (uint32_t v = 0u; v < AMA10_CORE_VOCAB; ++v) {
            if (!isfinite(host_logits[v])) goto cleanup;
            if ((double)host_logits[v] > best) {
                best = host_logits[v];
                next = v;
            }
        }
        if (next == AMA10_TOK_EOS || next == AMA10_TOK_MSG_END) {
            out_report->ended_by_control_token = 1;
            rc = 0;
            break;
        }
        if (core_generation_emit(output, next) < 0 ||
            fflush(output) != 0) goto cleanup;
        ++generated;
        if (position >= AMA10_CORE_MAX_POSITIONS) goto cleanup;
        if (core_generation_event(&ctx, &weights, &adapter, &token,
                &model, embedding, query, event_input, hidden,
                position, next) != 0) goto cleanup;
        ++position;
        rc = 0;
    }
    out_report->generated_events = generated;
    out_report->final_position = position;
    if (rc == 0) goto cleanup;

cleanup:
    free(context_ids);
    if (ctx_ready && ctx.initialized) {
        if (hidden) (void)ama10_ocl_free(&ctx, &hidden, embedding_bytes);
        if (event_input) (void)ama10_ocl_free(&ctx, &event_input,
                                             embedding_bytes);
        if (query) (void)ama10_ocl_free(&ctx, &query, query_bytes);
        if (embedding) (void)ama10_ocl_free(&ctx, &embedding,
                                           embedding_bytes);
        if (token_ready) ama10_core_token_objective_destroy(&token);
        if (adapter_ready) ama10_core_event_adapter_destroy(&adapter);
        if (model_ready) ama10_core_model_destroy(&model);
        if (weights_ready) ama10_core_device_weights_release(&ctx, &weights);
        if (gemm_ready) ama10_ocl_kernels_destroy(&gemm);
        ama10_ocl_destroy(&ctx);
    }
    return rc;
}
