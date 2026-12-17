/*
 * AMA-10 Unified 1.034B MoE + Complete LA-AHE + BDH + CSM + NeDO + Multimodal Engine CLI
 * - 100% Pure C11 + SINGLE OpenCL Compute Backend (ZERO CUDA, ZERO NVRTC, ZERO cuBLAS, ZERO Python!)
 * - ONE unified production model path (NO --infer-only, NO manual modality switches!)
 */
#include "ama10_multimodal.h"
#include "ama10_core.h"
#include "ama10_core_branch_optimizer.h"
#include "ama10_core_c2ev_eval.h"
#include "ama10_core_candidate.h"
#include "ama10_core_ctc_objective.h"
#include "ama10_core_dynamic_cells.h"
#include "ama10_core_dynamic_decoder.h"
#include "ama10_core_dynamic_generation.h"
#include "ama10_core_dynamic_text_step.h"
#include "ama10_core_dynamic_text_stream.h"
#include "ama10_core_hier_memory.h"
#include "ama10_core_predictive_trace.h"
#include "ama10_core_event_adapter.h"
#include "ama10_core_generation.h"
#include "ama10_core_event_bptt.h"
#include "ama10_core_istft.h"
#include "ama10_core_layer.h"
#include "ama10_core_model.h"
#include "ama10_core_multitask_step.h"
#include "ama10_core_objective.h"
#include "ama10_core_predictor.h"
#include "ama10_core_input_projection_vjp.h"
#include "ama10_core_residual_vjp.h"
#include "ama10_core_synaptic_vjp.h"
#include "ama10_core_vision_eval.h"
#include "ama10_core_vision_pairs.h"
#include "ama10_core_train_stream_data.h"
#include "ama10_core_vision_train.h"
#include "ama10_jepa_core.h"
#include "ama10_jepa_objective.h"
#include "ama10_jepa_qcps.h"
#include "ama10_jepa_query.h"
#include "ama10_jepa_v224_checkpoint.h"
#include "ama10_jepa_v224_eval.h"
#include "ama10_jepa_v224_pairs.h"
#include "ama10_jepa_v224_train.h"
#include "ama10_opencl.h"
#include "ama10_ocl_kernels.h"
#include "ama10_runtime.h"
#include "ama10_sha256.h"
#include "ama10_typed_sft.h"
#include "ama10_tool_runtime.h"
#include "ama10_unified.h"

#include <errno.h>
#include <math.h>
#include <limits.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define AMA10_CORE_V224_STEP_CANDIDATE \
    "runs/p4_warehouse/checkpoints/image_jepa_candidate.ama"
#define AMA10_CORE_V224_TRAIN_CANDIDATE \
    "runs/p4_warehouse/checkpoints/image_jepa_train.ama"
#define AMA10_CORE_INITIAL_SEED \
    "runs/p4_warehouse/checkpoints/initialization.ama"

static volatile sig_atomic_t g_stop_requested = 0;
static void on_stop_signal(int sig) { (void)sig; g_stop_requested = 1; }

static int core_dynamic_generation_emit_stdout(void *context, uint16_t token_id) {
    FILE *output = context ? (FILE *)context : stdout;
    if (token_id < 256u) {
        const uint8_t byte = (uint8_t)token_id;
        return fwrite(&byte, 1u, 1u, output) == 1u ? 0 : -1;
    }
    if (fprintf(output, "<|control:%u|>", (unsigned)token_id) < 0) return -1;
    return 0;
}

static int core_sequence_scan_parity_command(
    ama10_ocl_ctx_t *ctx, ama10_ocl_kernels_t *gemm,
    const char *checkpoint, double *out_max_abs, double *out_rms) {
    ama10_core_device_weights_t weights;
    ama10_cl_mem_t input_device = NULL, query_device = NULL;
    float *input_host = NULL, *query_host = NULL;
    size_t input_bytes = (size_t)AMA10_CORE_CAUSAL_SEQUENCE_MAX *
        AMA10_CORE_WIDTH * sizeof(float);
    size_t query_bytes = (size_t)AMA10_CORE_CAUSAL_SEQUENCE_MAX *
        AMA10_CORE_QUERY * sizeof(float);
    int rc = -1;
    memset(&weights, 0, sizeof(weights));
    if (!ctx || !ctx->initialized || !gemm || !checkpoint ||
        !out_max_abs || !out_rms || input_bytes > ctx->info.max_mem_alloc_bytes ||
        query_bytes > ctx->info.max_mem_alloc_bytes ||
        ama10_core_checkpoint_load_device(ctx, checkpoint, &weights) != 0)
        goto cleanup;
    input_host = (float *)malloc(input_bytes);
    query_host = (float *)malloc(query_bytes);
    input_device = ama10_ocl_alloc(ctx, input_bytes);
    query_device = ama10_ocl_alloc(ctx, query_bytes);
    if (!input_host || !query_host || !input_device || !query_device) goto cleanup;
    for (size_t i = 0u; i < input_bytes / sizeof(float); ++i) {
        uint32_t h = (uint32_t)i * UINT32_C(1664525) + UINT32_C(1013904223);
        int32_t centered = (int32_t)((h >> 16) & UINT32_C(0x7fff)) - 16384;
        input_host[i] = (float)centered * (1.0f / 16384.0f) * 0.08f;
    }
    for (size_t i = 0u; i < query_bytes / sizeof(float); ++i) {
        uint32_t h = (uint32_t)i * UINT32_C(22695477) + UINT32_C(1);
        int32_t centered = (int32_t)((h >> 16) & UINT32_C(0x7fff)) - 16384;
        query_host[i] = (float)centered * (1.0f / 16384.0f) * 0.04f;
    }
    if (ama10_ocl_h2d(ctx, input_device, 0u, input_host, input_bytes) != 0 ||
        ama10_ocl_h2d(ctx, query_device, 0u, query_host, query_bytes) != 0 ||
        ama10_core_model_sequence_parity_self_test(ctx, gemm, &weights,
            input_device, query_device, out_max_abs, out_rms) != 0) goto cleanup;
    rc = 0;
cleanup:
    free(input_host);
    free(query_host);
    if (ctx && ctx->initialized && input_device)
        ama10_ocl_free(ctx, &input_device, input_bytes);
    if (ctx && ctx->initialized && query_device)
        ama10_ocl_free(ctx, &query_device, query_bytes);
    if (ctx && ctx->initialized && weights.bf16_weights)
        ama10_core_device_weights_release(ctx, &weights);
    return rc;
}

#define AMA10_CHAT_MEMORY_SLOTS 16u
#define AMA10_CHAT_MEMORY_KEY_CAP 64u
#define AMA10_CHAT_MEMORY_VALUE_CAP 1024u

typedef struct {
    uint8_t key[AMA10_CHAT_MEMORY_KEY_CAP];
    size_t key_len;
    uint8_t value[AMA10_CHAT_MEMORY_VALUE_CAP];
    size_t value_len;
    int used;
} ama10_chat_memory_entry_t;

typedef struct {
    ama10_chat_memory_entry_t entries[AMA10_CHAT_MEMORY_SLOTS];
} ama10_chat_memory_t;

typedef struct {
    ama10_unified_t *model;
    ama10_dialogue_session_t *session;
    uint16_t observed_roles[16];
    size_t observed_body_lengths[16];
    uint8_t observed_bodies[16][256];
    int observed_body_truncated[16];
    size_t observed_role_count;
} ama10_chat_tool_feed_t;

static const char ama10_chat_tool_contract[] =
    "Available process-local tools: memory_put and memory_get. To call one, make the complete assistant message exactly "
    "{\"ama10_tool\":{\"name\":\"memory_put\",\"arguments\":\"key=value\"}} or "
    "{\"ama10_tool\":{\"name\":\"memory_get\",\"arguments\":\"key\"}}. "
    "Arguments are UTF-8 strings; memory_put stores a value for this session and memory_get retrieves it. "
    "Use an ordinary assistant response when no tool is needed, and continue with an ordinary response after a tool result.";

static int ama10_chat_memory_find(const ama10_chat_memory_t *memory,
                                  const uint8_t *key, size_t key_len) {
    if (!memory || !key || key_len == 0u) return -1;
    for (size_t i = 0; i < AMA10_CHAT_MEMORY_SLOTS; ++i) {
        const ama10_chat_memory_entry_t *entry = &memory->entries[i];
        if (entry->used && entry->key_len == key_len &&
            memcmp(entry->key, key, key_len) == 0) return (int)i;
    }
    return -1;
}

static int ama10_chat_memory_put(void *context, const uint8_t *arguments,
                                 size_t arguments_len, uint8_t *result,
                                 size_t result_capacity, size_t *result_len) {
    static const uint8_t stored[] = "stored";
    ama10_chat_memory_t *memory = (ama10_chat_memory_t *)context;
    size_t split = 0u;
    int slot = -1;
    if (!memory || !arguments || !result || !result_len || arguments_len == 0u)
        return -1;
    while (split < arguments_len && arguments[split] != '=') ++split;
    if (split == 0u || split >= arguments_len || split >= AMA10_CHAT_MEMORY_KEY_CAP ||
        arguments_len - split - 1u > AMA10_CHAT_MEMORY_VALUE_CAP) return -1;
    for (size_t i = 0; i < arguments_len; ++i) if (arguments[i] == 0u) return -1;
    slot = ama10_chat_memory_find(memory, arguments, split);
    if (slot < 0) {
        for (size_t i = 0; i < AMA10_CHAT_MEMORY_SLOTS; ++i)
            if (!memory->entries[i].used) { slot = (int)i; break; }
    }
    if (slot < 0 || sizeof(stored) - 1u > result_capacity) return -1;
    ama10_chat_memory_entry_t *entry = &memory->entries[(size_t)slot];
    memcpy(entry->key, arguments, split);
    entry->key_len = split;
    entry->value_len = arguments_len - split - 1u;
    if (entry->value_len) memcpy(entry->value, arguments + split + 1u, entry->value_len);
    entry->used = 1;
    memcpy(result, stored, sizeof(stored) - 1u);
    *result_len = sizeof(stored) - 1u;
    return 0;
}

static int ama10_chat_memory_get(void *context, const uint8_t *arguments,
                                 size_t arguments_len, uint8_t *result,
                                 size_t result_capacity, size_t *result_len) {
    static const uint8_t missing[] = "not_found";
    ama10_chat_memory_t *memory = (ama10_chat_memory_t *)context;
    int slot;
    if (!memory || !arguments || !result || !result_len || arguments_len == 0u ||
        arguments_len >= AMA10_CHAT_MEMORY_KEY_CAP) return -1;
    for (size_t i = 0; i < arguments_len; ++i) if (arguments[i] == 0u) return -1;
    slot = ama10_chat_memory_find(memory, arguments, arguments_len);
    if (slot < 0) {
        if (sizeof(missing) - 1u > result_capacity) return -1;
        memcpy(result, missing, sizeof(missing) - 1u);
        *result_len = sizeof(missing) - 1u;
        return 0;
    }
    const ama10_chat_memory_entry_t *entry = &memory->entries[(size_t)slot];
    if (entry->value_len > result_capacity) return -1;
    if (entry->value_len) memcpy(result, entry->value, entry->value_len);
    *result_len = entry->value_len;
    return 0;
}

static int ama10_chat_tool_feed_message(void *context, uint16_t role_token_id,
                                        const uint8_t *content, size_t content_len) {
    ama10_chat_tool_feed_t *feed = (ama10_chat_tool_feed_t *)context;
    if (!feed || !feed->model || !feed->session || content_len > (size_t)INT_MAX)
        return -1;
    if (ama10_dialogue_feed_message(feed->model, feed->session, role_token_id,
            content, (int)content_len, 1) < 0) return -1;
    if (feed->observed_role_count < sizeof(feed->observed_roles) / sizeof(feed->observed_roles[0])) {
        size_t slot = feed->observed_role_count++;
        size_t copy_len = content_len < sizeof(feed->observed_bodies[slot])
            ? content_len : sizeof(feed->observed_bodies[slot]);
        feed->observed_roles[slot] = role_token_id;
        feed->observed_body_lengths[slot] = content_len;
        feed->observed_body_truncated[slot] = copy_len != content_len;
        if (copy_len) memcpy(feed->observed_bodies[slot], content, copy_len);
    }
    return 0;
}

static int ama10_chat_feed_system_context(ama10_unified_t *model,
                                          ama10_dialogue_session_t *session,
                                          const char *system_prompt) {
    if (ama10_dialogue_feed_token(model, session, AMA10_PROTO_BOS) != 0) return -1;
    if (system_prompt && system_prompt[0] &&
        ama10_dialogue_feed_message(model, session, AMA10_PROTO_ROLE_SYSTEM,
            (const uint8_t *)system_prompt, (int)strlen(system_prompt), 1) < 0) return -1;
    return ama10_dialogue_feed_message(model, session, AMA10_PROTO_ROLE_SYSTEM,
        (const uint8_t *)ama10_chat_tool_contract,
        (int)strlen(ama10_chat_tool_contract), 1) < 0 ? -1 : 0;
}

static void print_sha256_hex(const uint8_t digest[32]) {
    for (size_t i = 0; i < 32; ++i) printf("%02x", digest[i]);
}

static void hash_bytes_sha256(const void *bytes, size_t count, uint8_t digest[32]) {
    ama10_sha256_bytes(bytes, count, digest);
}

static int jepa_hash_file_sha256(const char *path, uint8_t digest[32], uint64_t *out_bytes) {
    uint8_t buf[65536];
    uint64_t bytes = 0u;
    FILE *fp;
    ama10_sha256_ctx_t ctx;
    if (!path || !digest || !out_bytes) return -1;
    fp = fopen(path, "rb");
    if (!fp) return -2;
    ama10_sha256_init(&ctx);
    for (;;) {
        size_t n = fread(buf, 1u, sizeof(buf), fp);
        if (n) {
            if ((uint64_t)n > UINT64_MAX - bytes) { fclose(fp); return -3; }
            ama10_sha256_update(&ctx, buf, n);
            bytes += (uint64_t)n;
        }
        if (n < sizeof(buf)) {
            if (ferror(fp)) { fclose(fp); return -4; }
            break;
        }
    }
    if (fclose(fp) != 0) return -4;
    ama10_sha256_final(&ctx, digest);
    *out_bytes = bytes;
    return 0;
}

static int jepa_hex_nibble(char c) {
    if (c >= '0' && c <= '9') return (int)(c - '0');
    if (c >= 'a' && c <= 'f') return (int)(c - 'a') + 10;
    if (c >= 'A' && c <= 'F') return (int)(c - 'A') + 10;
    return -1;
}

static int jepa_json_sha256_field(const char *path, const char *key,
                                  uint8_t digest[32]) {
    char json[65537], pattern[128];
    FILE *fp;
    size_t bytes;
    char *p, *end;
    int n;
    if (!path || !key || !digest) return -1;
    n = snprintf(pattern, sizeof(pattern), "\"%s\"", key);
    if (n < 0 || (size_t)n >= sizeof(pattern)) return -2;
    fp = fopen(path, "rb");
    if (!fp) return -3;
    bytes = fread(json, 1u, sizeof(json) - 1u, fp);
    if (ferror(fp) || bytes == sizeof(json) - 1u || fgetc(fp) != EOF) {
        fclose(fp);
        return -4;
    }
    if (fclose(fp) != 0) return -4;
    json[bytes] = '\0';
    p = strstr(json, pattern);
    if (!p || strstr(p + (size_t)n, pattern)) return -5;
    p += (size_t)n;
    while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') ++p;
    if (*p++ != ':') return -5;
    while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') ++p;
    if (*p++ != '"') return -5;
    if (p > json + bytes || (size_t)((json + bytes) - p) < 65u) return -5;
    for (size_t i = 0; i < 32u; ++i) {
        int high = jepa_hex_nibble(p[i * 2u]);
        int low = jepa_hex_nibble(p[i * 2u + 1u]);
        if (high < 0 || low < 0) return -5;
        digest[i] = (uint8_t)((high << 4) | low);
    }
    end = p + 64u;
    if (*end != '"') return -5;
    return 0;
}

static int jepa_json_string_field_equals(const char *path, const char *key,
                                         const char *expected) {
    char json[65537], pattern[128];
    FILE *fp;
    size_t bytes, expected_len;
    char *p, *end;
    int n;
    if (!path || !key || !expected) return -1;
    n = snprintf(pattern, sizeof(pattern), "\"%s\"", key);
    if (n < 0 || (size_t)n >= sizeof(pattern)) return -2;
    fp = fopen(path, "rb");
    if (!fp) return -3;
    bytes = fread(json, 1u, sizeof(json) - 1u, fp);
    if (ferror(fp) || bytes == sizeof(json) - 1u || fgetc(fp) != EOF) {
        fclose(fp);
        return -4;
    }
    if (fclose(fp) != 0) return -4;
    json[bytes] = '\0';
    p = strstr(json, pattern);
    if (!p || strstr(p + (size_t)n, pattern)) return -5;
    p += (size_t)n;
    while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') ++p;
    if (*p++ != ':') return -5;
    while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') ++p;
    if (*p++ != '"' || p > json + bytes) return -5;
    end = strchr(p, '"');
    if (!end) return -5;
    expected_len = strlen(expected);
    if ((size_t)(end - p) != expected_len ||
        memcmp(p, expected, expected_len) != 0) return -6;
    return 0;
}

static int jepa_typed_sft_file_preflight(const char *path, uint32_t *out_rows,
                                         uint32_t *out_width, uint64_t *out_bytes) {
    uint32_t hdr[3];
    uint64_t elems, expected;
    FILE *fp;
    long end;
    if (!path || !out_rows || !out_width || !out_bytes) return -1;
    fp = fopen(path, "rb");
    if (!fp) return -2;
    if (fread(hdr, sizeof(uint32_t), 3u, fp) != 3u || hdr[0] != 0x31314D41u ||
        hdr[1] == 0u || hdr[2] < 3u) { fclose(fp); return -3; }
    elems = (uint64_t)hdr[1] * (uint64_t)hdr[2];
    if (elems > (UINT64_MAX - 12u) / 3u ||
        (uint64_t)hdr[1] > (uint64_t)SIZE_MAX / (size_t)hdr[2] / sizeof(uint16_t)) {
        fclose(fp);
        return -4;
    }
    expected = 12u + elems * 3u;
    if (fseek(fp, 0, SEEK_END) != 0) { fclose(fp); return -5; }
    end = ftell(fp);
    if (end < 0 || (uint64_t)end != expected) { fclose(fp); return -5; }
    if (fclose(fp) != 0) return -5;
    *out_rows = hdr[1];
    *out_width = hdr[2];
    *out_bytes = expected;
    return 0;
}

static void jepa_hash_u32_le(ama10_sha256_ctx_t *ctx, uint32_t value) {
    uint8_t b[4] = {(uint8_t)value, (uint8_t)(value >> 8),
                    (uint8_t)(value >> 16), (uint8_t)(value >> 24)};
    ama10_sha256_update(ctx, b, sizeof(b));
}

static void jepa_hash_f32_le(ama10_sha256_ctx_t *ctx, float value) {
    uint32_t bits = 0u;
    memcpy(&bits, &value, sizeof(bits));
    jepa_hash_u32_le(ctx, bits);
}

static void jepa_typed_sft_plan_sha256(const uint8_t dataset_sha[32],
        const ama10_jepa_v224_checkpoint_state_t *state, uint32_t seq_len,
        uint32_t grad_accum, float loss_scale, uint8_t out[32]) {
    static const char domain[] = "AMA10-JEPA-V224-TYPED-SFT-JOINT-PLAN-V1";
    static const uint32_t sampler_version = 1u; /* affine coprime permutation, epoch rotation */
    static const uint32_t token_schema = 1u;   /* 320 rows, BOS257, EOS256, typed controls 257..319 */
    ama10_sha256_ctx_t ctx;
    ama10_sha256_init(&ctx);
    ama10_sha256_update(&ctx, domain, sizeof(domain) - 1u);
    ama10_sha256_update(&ctx, dataset_sha, 32u);
    ama10_sha256_update(&ctx, state->v224_pack_sha256, 32u);
    ama10_sha256_update(&ctx, state->pair_filter_sha256, 32u);
    jepa_hash_u32_le(&ctx, AMA10_JEPA_QUERY_SCHEMA_VERSION);
    jepa_hash_u32_le(&ctx, AMA10_JEPA_V224_OBJECTIVE_SCHEMA_VERSION);
    jepa_hash_u32_le(&ctx, AMA10_JEPA_V224_CAPTION_FILTER_VERSION);
    jepa_hash_u32_le(&ctx, token_schema);
    jepa_hash_u32_le(&ctx, sampler_version);
    jepa_hash_u32_le(&ctx, seq_len);
    jepa_hash_u32_le(&ctx, grad_accum);
    jepa_hash_f32_le(&ctx, loss_scale);
    ama10_sha256_final(&ctx, out);
}

static int jepa_validate_typed_sft_dataset(const ama10_token_dataset_t *ds,
        uint32_t expected_seq, const uint8_t *sha, const uint8_t *plan) {
    uint8_t zero[32] = {0};
    size_t total;
    if (!ds || !ds->n_samples || !ds->input_ids || !ds->loss_mask ||
        ds->seq_len != expected_seq + 1u || expected_seq < 2u ||
        memcmp(sha, zero, 32u) == 0 || memcmp(plan, zero, 32u) == 0 ||
        (size_t)ds->n_samples > SIZE_MAX / (size_t)ds->seq_len) return -1;
    total = (size_t)ds->n_samples * (size_t)ds->seq_len;
    for (size_t i = 0; i < total; ++i) {
        uint16_t id = ds->input_ids[i];
        uint8_t mask = ds->loss_mask[i];
        size_t col = i % (size_t)ds->seq_len;
        if (id >= AMA10_BYTE_VOCAB_SIZE || mask > 1u ||
            (col + 1u == (size_t)ds->seq_len && mask != 0u)) return -2;
        if (mask) {
            if (col + 1u >= (size_t)ds->seq_len ||
                ds->input_ids[i + 1u] > AMA10_PROTO_EOS) return -3;
        }
    }
    return 0;
}

static uint32_t jepa_typed_sft_row_index(uint32_t epoch, uint32_t cursor,
                                         uint32_t row_count, uint64_t stride) {
    uint64_t offset = ((uint64_t)epoch * 2654435761ULL) % row_count;
    return (uint32_t)(((uint64_t)cursor * stride + offset) % row_count);
}

static uint64_t u64_gcd(uint64_t a, uint64_t b) {
    while (b) { uint64_t t = a % b; a = b; b = t; }
    return a ? a : 1ULL;
}

static uint64_t shard_coprime_stride(uint64_t n_blocks) {
    if (n_blocks <= 2ULL) return 1ULL;
    uint64_t st = (uint64_t)((double)n_blocks * 0.6180339887498949) | 1ULL;
    if (st >= n_blocks) st = n_blocks / 2ULL;
    if (st < 1ULL) st = 1ULL;
    while (u64_gcd(st, n_blocks) != 1ULL) { st++; if (st >= n_blocks) st = 1ULL; }
    return st;
}

static uint8_t *load_file_bytes(const char *path, size_t *out_sz) {
    FILE *fp = fopen(path, "rb");
    if (!fp) return NULL;
    fseek(fp, 0, SEEK_END);
    long sz = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    if (sz <= 0) { fclose(fp); return NULL; }
    uint8_t *buf = (uint8_t *)malloc((size_t)sz);
    if (!buf) { fclose(fp); return NULL; }
    size_t r = fread(buf, 1, (size_t)sz, fp);
    fclose(fp);
    *out_sz = r;
    return buf;
}

static int hash_plan_file(ama10_sha256_ctx_t *ctx, const char *path, int shard_id,
                          uint32_t role, int *present) {
    if (!ctx || !path || !present) return -1;
    FILE *fp = fopen(path, "rb");
    uint8_t header[16];
    uint32_t id = (uint32_t)shard_id;
    uint64_t size = 0;
    header[0]=(uint8_t)role; header[1]=(uint8_t)(role>>8); header[2]=(uint8_t)(role>>16); header[3]=(uint8_t)(role>>24);
    header[4]=(uint8_t)id; header[5]=(uint8_t)(id>>8); header[6]=(uint8_t)(id>>16); header[7]=(uint8_t)(id>>24);
    header[8]=0; header[9]=0; header[10]=0; header[11]=0;
    if (!fp) { header[12]=0; header[13]=0; header[14]=0; header[15]=0; *present=0;
        ama10_sha256_update(ctx, header, sizeof(header));
        ama10_sha256_update(ctx, path, strlen(path));
        return 0; }
    if (fseek(fp, 0, SEEK_END) != 0) { fclose(fp); return -2; }
    long length = ftell(fp);
    if (length < 0 || fseek(fp, 0, SEEK_SET) != 0) { fclose(fp); return -2; }
    size = (uint64_t)length; *present=1;
    header[12]=1; header[13]=0; header[14]=0; header[15]=0;
    ama10_sha256_update(ctx, header, sizeof(header));
    for (unsigned b=0;b<8;++b) { uint8_t v=(uint8_t)(size>>(8u*b)); ama10_sha256_update(ctx,&v,1); }
    ama10_sha256_update(ctx, path, strlen(path));
    uint8_t buf[65536];
    for (;;) {
        size_t n=fread(buf,1,sizeof(buf),fp);
        if (n) ama10_sha256_update(ctx,buf,n);
        if (n<sizeof(buf)) { if (ferror(fp)) { fclose(fp); return -3; } break; }
    }
    if (fclose(fp)!=0) return -3;
    return 0;
}

static int training_plan_sha256(const char *shard_dir, const char *prefix, uint8_t digest[32]) {
    if (!shard_dir || !prefix || !digest) return -1;
    static const char objective_id[] = "AMA10-TEXT-BYTE-CE-SFT-MASK-V1";
    ama10_sha256_ctx_t ctx; ama10_sha256_init(&ctx);
    ama10_sha256_update(&ctx, objective_id, sizeof(objective_id)-1);
    ama10_sha256_update(&ctx, shard_dir, strlen(shard_dir));
    ama10_sha256_update(&ctx, prefix, strlen(prefix));
    int train_found = 0;
    for (int id=1; id<=999; ++id) {
        char path[1024]; int present=0;
        int n=snprintf(path,sizeof(path),"%s/%s%03d_train_bytes.bin",shard_dir,prefix,id);
        if (n<0 || (size_t)n>=sizeof(path) || hash_plan_file(&ctx,path,id,1u,&present)!=0) return -2;
        train_found |= present;
    }
    if (!train_found) return -3;
    const int val_ids[4]={1,2,10,20};
    for (int i=0;i<4;++i) {
        char path[1024]; int present=0;
        int n=snprintf(path,sizeof(path),"%s/%s%03d_val_bytes.bin",shard_dir,prefix,val_ids[i]);
        if (n<0 || (size_t)n>=sizeof(path) || hash_plan_file(&ctx,path,val_ids[i],2u,&present)!=0) return -4;
    }
    ama10_sha256_final(&ctx,digest);
    return 0;
}

/* Clean UTF-8 & EOS-aligned block loader: maps 0x00 -> model EOS 256, prevents mid-UTF8/mid-word starts! */
static void load_aligned_byte_block(const uint8_t *buf, size_t buf_sz, uint64_t perm_blk, uint16_t *dst, int seq, int is_clean_aligned) {
    size_t off = (size_t)perm_blk * (size_t)seq;
    if (off + (size_t)seq > buf_sz) off = (buf_sz > (size_t)seq) ? (buf_sz - (size_t)seq) : 0;
    if (!is_clean_aligned && off > 0 && off + (size_t)seq + 128 < buf_sz) {
        /* Scan forward up to 128 bytes for <EOS> (0x00), paragraph break (\n\n), newline, or clean ASCII word start */
        size_t best = off;
        int found = 0;
        for (size_t k = 0; k < 128; ++k) {
            if (buf[off + k] == 0 && buf[off + k + 1] != 0) { best = off + k + 1; found = 1; break; }
            if (buf[off + k] == '\n' && buf[off + k + 1] == '\n' && buf[off + k + 2] != '\n') { best = off + k + 2; found = 1; break; }
        }
        if (!found) {
            for (size_t k = 0; k < 64; ++k) {
                uint8_t b = buf[off + k];
                if (b == '\n' || b == ' ') {
                    size_t nxt = off + k + 1;
                    while (nxt < off + 96 && (buf[nxt] == ' ' || buf[nxt] == '\n')) nxt++;
                    if ((buf[nxt] & 0xC0) != 0x80) { best = nxt; found = 1; break; }
                }
            }
        }
        if (!found) {
            while (best < off + 8 && (buf[best] & 0xC0) == 0x80) best++;
        }
        if (best + (size_t)seq <= buf_sz) off = best;
    }
    const uint8_t *src = buf + off;
    for (int ti = 0; ti < seq; ++ti)
        dst[ti] = (src[ti] == 0) ? (uint16_t)AMA10_PROTO_EOS : (uint16_t)src[ti];
}

static void sanitize_utf8_preview(uint8_t *s, int n) {
    for (int i = 0; i < n; ++i) {
        if (s[i] < 32 || s[i] == 127) s[i] = ' ';
    }
    /* Trim any incomplete trailing UTF-8 multibyte sequence at the end of preview buffer */
    int end = n;
    while (end > 0 && (s[end - 1] & 0xC0) == 0x80) end--;
    if (end > 0 && (s[end - 1] & 0x80) != 0) {
        uint8_t lead = s[end - 1];
        int need = ((lead & 0xE0) == 0xC0) ? 2 : (((lead & 0xF0) == 0xE0) ? 3 : (((lead & 0xF8) == 0xF0) ? 4 : 1));
        if (end - 1 + need > n) s[end - 1] = '\0';
    }
    s[n] = '\0';
}

static int match_u16_str(const uint16_t *arr, int pos, int len, const char *pat) {
    int plen = (int)strlen(pat);
    if (pos + plen > len) return 0;
    for (int i = 0; i < plen; ++i) if (arr[pos + i] != (uint16_t)(unsigned char)pat[i]) return 0;
    return 1;
}

/* Exact Assistant-Only SFT Loss Masking: masks <|system|>/<|user|> prompts to 0 and <|assistant|>\n...<|end|> to 1; raw replay docs get full mask=1! */
static void build_sft_assistant_mask(const uint16_t *ids, uint8_t *mask, int B, int L) {
    for (int b = 0; b < B; ++b) {
        const uint16_t *row = ids + (size_t)b * (size_t)L;
        uint8_t *mrow = mask + (size_t)b * (size_t)L;
        int has_chat_tag = 0;
        for (int t = 0; t + 8 < L; ++t) {
            if (match_u16_str(row, t, L, "<|user|>") || match_u16_str(row, t, L, "<|assistant|>")) { has_chat_tag = 1; break; }
        }
        if (!has_chat_tag) {
            memset(mrow, 1, (size_t)L);
            continue;
        }
        memset(mrow, 0, (size_t)L);
        int in_asst = 0;
        int n_on = 0;
        for (int t = 0; t < L; ++t) {
            if (row[t] == AMA10_PROTO_EOS) { in_asst = 0; continue; }
            if (match_u16_str(row, t, L, "<|user|>") || match_u16_str(row, t, L, "<|system|>")) {
                in_asst = 0;
            }
            if (match_u16_str(row, t, L, "<|assistant|>\n")) {
                /* Start supervising from the newline right before first assistant byte (predicting first byte at t+14) */
                if (t + 13 < L) { mrow[t + 13] = 1; n_on++; }
                in_asst = 1;
                t += 13;
                continue;
            }
            if (in_asst) {
                if (match_u16_str(row, t, L, "<|end|>")) {
                    /* Supervise all bytes of <|end|> so the model learns exact turn termination! */
                    for (int k = 0; k < 7 && t + k < L; ++k) { mrow[t + k] = 1; n_on++; }
                    in_asst = 0;
                    t += 6;
                    continue;
                }
                mrow[t] = 1; n_on++;
            }
        }
        /* Fallback if block sliced entirely inside an assistant continuation before a tag: unmask up to next <|user|> or <|end|> */
        if (n_on == 0) {
            for (int t = 0; t < L; ++t) {
                if (match_u16_str(row, t, L, "<|user|>") || match_u16_str(row, t, L, "<|system|>")) break;
                if (row[t] == AMA10_PROTO_EOS) break;
                mrow[t] = 1; n_on++;
                if (match_u16_str(row, t, L, "<|end|>")) {
                    for (int k = 1; k < 7 && t + k < L; ++k) mrow[t + k] = 1;
                    break;
                }
            }
            if (n_on == 0 && L > 32) memset(mrow + L - 32, 1, 32);
        }
    }
}

static void print_usage(void) {
    printf(
        "AMA-10 Unified AMA-Synapse Omni (CORE) OpenCL-Only Engine (Pure C11)\n"
        "Commands:\n"
        "  --list-devices          Discover & empirically probe all OpenCL devices (PTX MMA, SHFL, DP4A, FP16, SG, BW)\n"
        "  --bench-gemm            Run CLBlast-style shape-aware GEMM autotuner omega* & Roofline calibration\n"
        "  --bench-step            Fair A/B production step benchmark (Portable FP32 vs Autotuned MMA + KUDA)\n"
        "  --upload-self-test      Verify owner-managed async upload tickets on the selected OpenCL device\n"
        "  --jepa-seq-self-test    Verify JEPA sequence kernel multi-token and chunk/state equivalence\n"
        "  --jepa-query-self-test  Verify JEPA query schema, feature encoding, and context/target pairs (CPU only)\n"
        "  --jepa-v224-pair-self-test Audit V224 train-only JEPA pairs, hashes, and cross-split duplicates (CPU only)\n"
        "  --jepa-objective-self-test  Verify external JEPA loss, target modes, anti-collapse and gradients\n"
        "  --jepa-qcps-self-test   Verify sparse query-conditioned synaptic rollout and gradients\n"
        "  --jepa-checkpoint-self-test Verify JVC1 roundtrip, source binding, and recovery without training (CPU only)\n"
        "  --generation-lock-self-test Verify AMJ1 generation lock, pending-file stability, and recovery (OpenCL device)\n"
        "  --jepa-v224-train-self-test Verify candidate Adam finite checks and no-partial-update behavior (CPU only)\n"
        "  --jepa-joint-stage-self-test Verify QCPS/cursor staging and rollback before generation activation (CPU only)\n"
        "  --jepa-v224-eval-self-test Verify C2EV v3 split hashes and one-shot marker (CPU only)\n"
        "  --jepa-v224-eval-dev    Evaluate generated captions on C2EV development images\n"
        "  --jepa-v224-eval-final  One-shot sealed-final caption evaluation\n"
        "  --jepa-v224-retrieval-dev  Measure paired DEV image-latent retrieval and query sensitivity\n"
        "  --jepa-retrieval-samples N  Deterministic DEV sample count (default 256; 0 = all)\n"
        "                          Default prompt is C2EV footer-bound; an override is SHA-256 checked and recorded\n"
        "  --jepa-v224-dry-step   Run one train-only text-to-image JEPA graph without updating weights\n"
        "  --train-jepa-v224      Jointly train QCPS + core into one AMJ/OPT/ATX candidate generation\n"
        "  --train-jepa-v224-sft  Joint JEPA + typed Assistant-only SFT, one atomic optimizer generation\n");
    printf(
        "  --typed-sft-dataset P AM11M input; --jepa-text-scale F; --jepa-text-ga G\n"
        "  --jepa-typed-sft-ckpt P  Separate resumable candidate path for joint typed-SFT training\n"
        "  --typed-sft-self-test  Verify typed chat record conversion and next-token assistant masks\n"
        "  --tool-loop-self-test  Exercise callback routing and assistant continuation through the CORE dialogue path\n"
        "  --core-schema-self-test  Verify fresh predictive-synaptic tensor topology and CORE layout\n"
        "  --core-dynamic-cells-self-test  Verify dynamic cells plus hierarchical memory OpenCL/CPU parity and VJPs\n"
        "  --core-predictive-trace-self-test  Verify learned fast/slow byte prediction traces and BPTT VJP on OpenCL\n"
        "  --core-dynamic-decoder-self-test  Verify causal byte-level dynamic-cell dechunking, masked CE, and VJP on OpenCL\n"
        "  --core-graph-self-test  Verify the fresh 8-circuit multiscale synaptic graph and CSR maps\n"
        "  --core-dynamics-self-test  Compare the fresh predictive synaptic step on the selected OpenCL device with C reference\n"
        "  --core-ctc-self-test  Compare batched byte-CTC loss/gradients with FP64 C reference on the selected OpenCL device\n"
        "  --core-istft-self-test  Compare OpenCL inverse-STFT PCM and boundary handling with a double-precision C reference\n"
        "  --core-position-basis-self-test  Check Fourier position projection and gradient on the selected OpenCL device\n"
        "  --core-step-update  Run train-only multi-task CORE updates with durable resume state\n"
        "  --core-step-checkpoint PATH  Initial CORE online checkpoint\n"
        "  --core-step-target-checkpoint PATH  Optional initial EMA target checkpoint\n"
        "  --core-step-candidate PATH  New .ama output base (existing generations are preserved)\n"
        "  --core-step-count N  Joint optimizer updates (default 1)\n"
        "  --core-step-resume-state PATH  Resume optimizer/EMA/data cursor from an AMTS state\n"
        "  --core-step-plan PLAN  asr, typed-text, raw-text, image-caption, image-flow, mel-flow, voco, video-physics, or all (default asr)\n"
        "  --core-step-seq N --core-step-chunk N  BPTT capacity (2..4096) and chunk size (default 4096/32)\n"
        "  --core-step-lr F --core-step-weight F --core-step-seed N  One-update optimizer settings\n"
        "  --core-generate  Stream byte-native text from an CORE checkpoint\n"
        "  --core-generate-checkpoint PATH --core-prompt UTF8 --core-max-new N  Generation inputs (max-new default 128; max 32768)\n"
        "  --core-project-self-test PATH  Compare a BF16 checkpoint image-stem projection with C reference\n"
        "  --core-objective-self-test  Compare CORE JEPA loss and gradients with C reference\n"
        "  --core-predictor-self-test Verify head-only CORE predictor update, gradients, and cleanup\n"
        "  --core-residual-vjp-self-test Check residual/FFN VJP against C reference and finite differences\n"
        "  --core-synaptic-vjp-self-test Check sparse node/trace VJP against FP64 reference and finite differences\n");
    printf(
        "  --core-input-projection-vjp-self-test Check W_in and unscaled RMSNorm VJP against FP64 and finite differences\n"
        "  --core-branch-optimizer-self-test Check branch AdamW BF16 update and payload boundaries\n"
        "  --core-candidate-self-test  Verify atomic candidate CORE write and no-overwrite roundtrip\n"
        "  --core-vision-pairs-self-test  Check deterministic train-only CORE image patch sampling (CPU only)\n"
        "  --core-train-stream-self-test PATH [COUNT]  Check train-only typed-text stream reconstruction (CPU only; default 64, 0=all)\n"
        "  --core-dynamic-text-train PATH --core-dynamic-text-seed PATH\n"
        "  --core-dynamic-text-lr F --core-dynamic-text-rate F --core-dynamic-text-span F\n"
        "  --core-dynamic-text-stream-step  Run one full-stream masked SFT+EMA self-target JEPA update with learned dynamic cells and segmented BPTT\n"
        "  --core-dynamic-text-stream-candidate PATH --core-dynamic-text-segment-cells N --core-dynamic-text-max-cells N --core-dynamic-text-bptt-chunk N\n"
        "  --core-dynamic-text-jepa-variance-floor F --core-dynamic-text-jepa-prediction-variance F --core-dynamic-text-jepa-contrastive F --core-dynamic-text-jepa-temperature F\n"
        "  --core-dynamic-generate --core-dynamic-generate-checkpoint PATH --core-dynamic-prompt UTF8 --core-dynamic-max-new N\n"
        "  --core-event-tape-self-test  Compare full visible-event/layer/trace tape against legacy replay\n"
        "  --core-init-checkpoint OUT  Write a fresh deterministic CORE BF16 initialization checkpoint (refuses existing files)\n"
        "  --core-load-checkpoint PATH  Validate and upload an CORE BF16 checkpoint to the selected OpenCL device\n"
        "  --core-layer-self-test  Compare one BF16 CORE layer with its FP32 C reference\n"
        "  --core-layer-checkpoint PATH  Select the checkpoint used by that layer self-test\n"
        "  --core-stack-self-test  Execute all 16 CORE layers and check temporal state persistence\n"
        "  --core-stack-checkpoint PATH  Select the checkpoint used by the stack self-test\n");
    printf("  --core-sequence-scan-self-test PATH  Compare causal OpenCL scan with event stepping at 1/16/128 cells\n");
    printf(
        "  --core-vision-batch-smoke  Encode four actual V224 train pairs through the 16-layer CORE trunk\n"
        "  --core-vision-predictor-step  Train one CORE predictor step on V224 train data and write a new candidate\n"
        "  --core-vision-predictor-train  Train the CORE predictor over reusable train-only batches\n"
        "  --core-vision-branch-train  Train the CORE JEPA core through full V224 event/layer/state BPTT\n"
        "  --core-vision-heldout-eval  Compare seed/candidate predictor heads on the pinned 400-image held-out diagnostic set\n"
        "  --core-c2ev-eval-dev  Evaluate JEPA predictions on deterministic C2EV v3 DEV sample (default 32; 0=all 2000)\n"
        "  --core-predictor-steps N  Number of predictor optimizer steps (default 8, range 1..10000)\n"
        "  --core-branch-batch N  Local residual training batch (default 2, range 2..64)\n"
        "  --core-predictor-variance-weight F  Weight for detached per-feature target variance matching\n"
        "  --core-branch-lr F  AdamW learning rate for W_out/FFN branches (default 1e-5)\n"
        "  --core-branch-weight-decay F  Branch AdamW decoupled weight decay (default 0.01)\n"
        "  --core-training-seed N  Deterministic train-order/patch-query seed for CORE vision training\n"
        "  --core-candidate-out PATH  New CORE candidate path; existing files are refused\n"
        "  --core-eval-candidate PATH  Candidate checkpoint compared by the held-out diagnostic\n"
        "  --core-vision-pack PATH  Select the V224 training pack used by CORE vision training\n"
        "  --core-vision-checkpoint PATH  Select the CORE seed/checkpoint used by vision training\n"
        "  --core-vision-target-checkpoint PATH  Keep a separate fixed target checkpoint during branch training\n"
        "  --core-relational-weight F  In-batch paired retrieval loss weight for CORE vision branch training (default 0)\n"
        "  --core-relational-temperature F  Cosine retrieval temperature (default 0.2)\n"
        "  --core-c2ev-pack PATH  Select the C2EV v3 DEV pack used by CORE evaluation\n"
        "  --core-c2ev-target PATH  Select frozen target checkpoint for CORE C2EV evaluation\n"
        "  --core-c2ev-sample-count N  DEV inference count: 32..2000, or 0 for all 2000\n"
        "  --core-c2ev-sample-seed N  Deterministic DEV sample seed\n");
    printf(
        "  --prepare-typed-sft IN OUT  Convert NUL-delimited chat records to AM11M (use --seq L)\n"
        "  --self-test             Run OpenCL core self-test; use --multimodal-eval for held-out data\n"
        "  --pareto-edge           Evaluate full BF16/INT8/INT4 edge Pareto frontier (zero model shrinking!)\n"
        "  --train-unified         Continuous multi-shard lossless-byte pretraining / L=2048 mid-training / SFT\n"
        "                          To continue a JEPA candidate, use --ckpt <joint-generation> --sft-mask; it starts a fresh SFT cursor\n"
        "  --train-multimodal      End-to-end joint Vision/Speech/Video/Physics training through unified OpenCL core\n"
        "  --chat                  Production persistent multi-turn long-dialogue CLI with process-local memory tools\n"
        "  --generate \"prompt\"     Fast stateful long-context generation (--max-new N --temp T --top-p P --quant 16|8|4)\n"
        "  --see IMG.ppm \"prompt\"  224x224 6L OpenCL ViT + Hybrid BDH-GQA open-ended photo captioning/VQA\n"
        "  --imagine \"prompt\"      General 128x128 6L OpenCL MMDiT Rectified Flow text-to-image (--img-out --cfg --steps)\n"
        "  --listen AUDIO.wav      4L OpenCL 50Hz CTC continuous speech transcription + 10ms PCM-VAD\n"
        "  --speak \"text\"          MAS Phoneme-Prototype Talker + Vocos-iSTFTNet 16kHz studio neural speech (--wav-out)\n"
        "  --multimodal-eval       Evaluate AMA-10 on held-out 224x224 Flickr8k, Speech ASR/TTS, VAD & 64x64 Physics\n"
        "Options:\n"
        "  --platform P --device D   Select OpenCL platform/device (default: auto best)\n"
        "  --ckpt PATH               Workspace-relative CORE checkpoint path (use runs/... with /)\n"
        "  --jepa-source-core PATH   Workspace-relative CORE source bound into an AMJ1 candidate\n"
        "  --shard-dir DIR           Byte shards dir (default: runs/p4_warehouse/shards_v3)\n"
        "  --start-shard N           Override starting shard index (resets byte_off=0)\n"
        "  --sft-mask                Enable exact Assistant-Only Loss Masking for <|user|>/<|assistant|>/<|end|> SFT\n"
        "  --batch B --seq L --ga G  Batch size B, byte length L (e.g. 1024, 2048, or 4096), grad accum steps G\n"
        "  --steps N --lr LR         Training steps and peak learning rate\n"
        "  --max-new N               Max generated UTF-8 bytes per turn (default 2048 for --generate, 8192 for --chat; max 32768)\n"
        "  --temp T --top-p P        Sampling temperature & nucleus top-p (default 0.60 / 0.90)\n"
        "  --quant Q                 Runtime weight precision: 16 (BF16), 8 (INT8), 4 (INT4)\n"
        "  --system \"prompt\"         System prompt for --chat session\n"
        "  --epochs E                Multimodal joint epochs (default: 6)\n"
        "  --unfreeze-core           Jointly update core via Muon NS-5 on final multimodal epoch\n"
        "  --eval-every K            Eval cadence (in-RAM, zero SSD writes!)\n"
        "  --save-every K            Atomic SSD checkpoint cadence (0 = save only on finish/Ctrl+C!)\n"
        "  --vram-cap F              Max VRAM fraction for GPU-resident Muon cache (default 0.85)\n"
        "  --wsd-decay               Apply smooth cosine WSD cooldown over final 30%% of steps\n"
    );
}

static int run_jepa_v224_dry_step(const char *core_path, const char *vision_path,
                                  const char *pack_path, uint64_t seed,
                                  ama10_jepa_v224_gate_init_mode_t gate_mode,
                                  int platform, int device) {
    ama10_unified_cfg_t cfg;
    ama10_unified_t model;
    ama10_jepa_v224_checkpoint_state_t candidate;
    ama10_multimodal_v224_teacher_t *teacher = NULL;
    ama10_jepa_v224_sampler_t *sampler = NULL;
    ama10_jepa_v224_train_t *trainer = NULL;
    ama10_jepa_v224_info_t info;
    ama10_jepa_v224_train_metrics_t metrics;
    int model_ready = 0, state_ready = 0, rc = -1;
    memset(&model, 0, sizeof(model));
    memset(&candidate, 0, sizeof(candidate));
    memset(&info, 0, sizeof(info));
    memset(&metrics, 0, sizeof(metrics));
    ama10_unified_default_cfg(&cfg);
    cfg.batch_size = 1;
    cfg.max_core_len = AMA10_JEPA_V224_CAPTION_BYTES;
    cfg.max_byte_len = AMA10_JEPA_V224_CAPTION_BYTES;
    if (ama10_unified_init(&model, &cfg, platform, device) != 0) {
        fprintf(stderr, "[JEPA-V224-DRY] unified core init failed on P%d:D%d\n", platform, device);
        goto cleanup;
    }
    model_ready = 1;
    int core_load_rc = ama10_unified_load_readonly(&model, core_path);
    if (core_load_rc != 0 || !model.weights_valid) {
        fprintf(stderr, "[JEPA-V224-DRY] failed to read-only load source core %s rc=%d weights_valid=%d\n",
                core_path, core_load_rc, model.weights_valid);
        goto cleanup;
    }
    if (ama10_jepa_v224_open(&sampler, pack_path, seed, &info) != 0) {
        fprintf(stderr, "[JEPA-V224-DRY] failed to open train-only V224 pack %s\n", pack_path);
        goto cleanup;
    }
    if (ama10_multimodal_v224_teacher_open(&teacher, &model, vision_path) != 0) {
        fprintf(stderr, "[JEPA-V224-DRY] failed to load frozen MMB2 teacher %s\n", vision_path);
        goto cleanup;
    }
    if (ama10_jepa_v224_checkpoint_state_init(&candidate) != 0) {
        fprintf(stderr, "[JEPA-V224-DRY] candidate tensor allocation failed\n");
        goto cleanup;
    }
    state_ready = 1;
    if (ama10_jepa_v224_train_init(&trainer, &model, &candidate, teacher) != 0 ||
        ama10_jepa_v224_train_init_predictor_from_core_gate_mode(trainer, gate_mode) != 0) {
        fprintf(stderr, "[JEPA-V224-DRY] trainer/predictor initialization failed\n");
        goto cleanup;
    }
    rc = ama10_jepa_v224_train_step(trainer, sampler, &metrics);
    if (rc != 0) {
        fprintf(stderr, "[JEPA-V224-DRY] graph step failed rc=%d device=P%d:D%d\n",
                rc, platform, device);
        goto cleanup;
    }
    printf("[JEPA-V224-DRY] PASS device=P%d:D%d record=%llu context_bytes=%llu "
           "prediction=%.7g variance=%.7g covariance=%.7g anti_collapse=%.7g skipped=%d "
               "qcps_grad=%.7g pred_grad=%.7g context_grad=%.7g query_grad=%.7g terminal_grad=%.7g core_input_grad=%.7g "
               "teacher[rms=%.7g mean=%.7g std=%.7g] context[rms=%.7g mean=%.7g std=%.7g] "
               "prediction[rms=%.7g mean=%.7g std=%.7g] gate_grad[u=%.7g v=%.7g w=%.7g] gate_init=%d updates=0\n",
           platform, device, (unsigned long long)metrics.record_id,
           (unsigned long long)metrics.context_bytes, metrics.prediction_loss,
           metrics.variance_loss, metrics.covariance_loss, metrics.anti_collapse_loss,
           metrics.anti_collapse_skipped, metrics.qcps_parameter_gradient_l2,
           metrics.qcps_prediction_gradient_l2, metrics.qcps_context_gradient_l2,
           metrics.qcps_query_gradient_l2, metrics.qcps_terminal_state_gradient_l2,
               metrics.core_input_embedding_gradient_l2,
               metrics.teacher_target_rms, metrics.teacher_target_mean, metrics.teacher_target_std,
               metrics.context_rms, metrics.context_mean, metrics.context_std,
               metrics.prediction_rms, metrics.prediction_mean, metrics.prediction_std,
               metrics.qcps_edge_u_gradient_l2, metrics.qcps_edge_v_gradient_l2,
               metrics.qcps_edge_w_gradient_l2, (int)gate_mode);
cleanup:
    if (trainer) ama10_jepa_v224_train_destroy(&trainer);
    if (teacher) ama10_multimodal_v224_teacher_close(&teacher);
    if (sampler) ama10_jepa_v224_close(&sampler);
    if (state_ready) ama10_jepa_v224_checkpoint_state_free(&candidate);
    if (model_ready) ama10_unified_destroy(&model);
    return rc == 0 ? 0 : -1;
}

static void jepa_v224_hex(const uint8_t digest[32], char out_hex[65]) {
    static const char digits[] = "0123456789abcdef";
    for (size_t i = 0; i < 32; ++i) {
        out_hex[i * 2] = digits[digest[i] >> 4];
        out_hex[i * 2 + 1] = digits[digest[i] & 15u];
    }
    out_hex[64] = '\0';
}

static int jepa_v224_descriptor_matches(const char *path, const char *expected,
                                        size_t expected_bytes) {
    FILE *fp = fopen(path, "rb");
    uint8_t actual[1024];
    size_t n;
    int read_error, close_rc;
    if (!fp) return 0;
    n = fread(actual, 1, sizeof(actual), fp);
    read_error = ferror(fp);
    close_rc = fclose(fp);
    if (read_error || close_rc != 0 || n != expected_bytes ||
        memcmp(actual, expected, expected_bytes) != 0) return -1;
    return 1;
}

static int jepa_v224_prepare_filter_descriptor(const char *path,
                                                const ama10_jepa_v224_info_t *info) {
    char pack_hex[65], exclusion_hex[65], expected[768], temp_path[1024];
    int n, match;
    FILE *fp;
    if (!path || !path[0] || !info || info->eligible_train_count == 0) return -1;
    jepa_v224_hex(info->pack_sha256, pack_hex);
    jepa_v224_hex(info->excluded_train_ids_sha256, exclusion_hex);
    n = snprintf(expected, sizeof(expected),
        "{\n"
        "  \"format\": \"AMA10-JEPA-V224-FILTER\",\n"
        "  \"version\": %u,\n"
        "  \"pack_sha256\": \"%s\",\n"
        "  \"raw_train_records\": %u,\n"
        "  \"eligible_train_records\": %u,\n"
        "  \"excluded_train_records\": %u,\n"
        "  \"excluded_train_ids_sha256\": \"%s\",\n"
        "  \"heldout_role\": \"historical_diagnostic_only\"\n"
        "}\n",
        info->caption_filter_version, pack_hex, info->train_count,
        info->eligible_train_count, info->excluded_train_count, exclusion_hex);
    if (n < 0 || (size_t)n >= sizeof(expected)) return -2;
    match = jepa_v224_descriptor_matches(path, expected, (size_t)n);
    if (match == 1) return 0;
    if (match < 0) {
        fprintf(stderr, "[JEPA-V224] filter descriptor differs from the current pack/filter: %s\n", path);
        return -3;
    }
    if (snprintf(temp_path, sizeof(temp_path), "%s.new", path) >= (int)sizeof(temp_path)) return -4;
    fp = fopen(temp_path, "wb");
    if (!fp) return -5;
    if (fwrite(expected, 1, (size_t)n, fp) != (size_t)n || fflush(fp) != 0 || ferror(fp)) {
        fclose(fp); (void)remove(temp_path); return -6;
    }
    if (fclose(fp) != 0) { (void)remove(temp_path); return -7; }
    if (rename(temp_path, path) != 0) {
        (void)remove(temp_path);
        match = jepa_v224_descriptor_matches(path, expected, (size_t)n);
        return match == 1 ? 0 : -8;
    }
    return 0;
}

static int jepa_v224_path_exists(const char *path) {
    FILE *fp = fopen(path, "rb");
    if (!fp) return 0;
    fclose(fp);
    return 1;
}

static int core_branch_mul_size(size_t a, size_t b, size_t *out) {
    if (!out || (b && a > SIZE_MAX / b)) return -1;
    *out = a * b;
    return 0;
}

/* Train-only JEPA vision pass with full reverse propagation across the ordered
   visible events, all CORE layers, and the fast/slow synaptic state. */
static int run_core_vision_branch_train(
    const char *pack_path, const char *seed_checkpoint,
    const char *target_checkpoint, const char *candidate_path,
    int platform, int device, float predictor_learning_rate,
    float branch_learning_rate, float branch_weight_decay,
    float prediction_variance_weight, float relational_weight,
    float relational_temperature, uint32_t training_steps,
    uint32_t batch_size,
    uint64_t sampler_seed) {
    ama10_ocl_ctx_t ctx;
    ama10_ocl_kernels_t gemm;
    ama10_core_device_weights_t online_weights, fixed_target_weights;
    ama10_core_predictor_t predictor;
    ama10_core_branch_optimizer_t optimizer;
    ama10_core_event_bptt_t bptt;
    ama10_core_vision_encoder_t *encoder = NULL;
    ama10_core_manifest_t checked_manifest, target_manifest;
    ama10_jepa_v224_info_t pack_info;
    ama10_core_vision_batch_stats_t stats;
    ama10_cl_mem_t contexts = NULL, targets = NULL, queries = NULL;
    ama10_core_vision_event_tape_t event_tape;
    uint8_t *host_payload = NULL;
    uint64_t *record_ids = NULL;
    uint32_t *event_counts = NULL;
    uint16_t *visible_patch_ids = NULL;
    uint64_t checked_seed = 0u;
    uint64_t target_seed = 0u;
    uint64_t live_before = 0u, epoch_records = 0u, records_seen = 0u;
    size_t context_bytes = 0u, query_bytes = 0u, event_slots = 0u;
    size_t hidden_event_bytes = 0u, activity_event_bytes = 0u;
    size_t fast_event_bytes = 0u, slow_event_bytes = 0u;
    size_t event_query_bytes = 0u;
    size_t payload_bytes = 0u;
    size_t candidate_path_len;
    char temporary_path[4096];
    float loss = 0.0f;
    double weighted_loss = 0.0;
    uint32_t epoch = 0u, completed_steps = 0u;
    int ctx_ready = 0, gemm_ready = 0, online_ready = 0, fixed_target_ready = 0;
    int predictor_ready = 0, optimizer_ready = 0, bptt_ready = 0;
    int encoder_ready = 0, rc = -1;

    memset(&ctx, 0, sizeof(ctx));
    memset(&gemm, 0, sizeof(gemm));
    memset(&online_weights, 0, sizeof(online_weights));
    memset(&fixed_target_weights, 0, sizeof(fixed_target_weights));
    memset(&predictor, 0, sizeof(predictor));
    memset(&optimizer, 0, sizeof(optimizer));
    memset(&bptt, 0, sizeof(bptt));
    memset(&event_tape, 0, sizeof(event_tape));
    memset(&checked_manifest, 0, sizeof(checked_manifest));
    memset(&target_manifest, 0, sizeof(target_manifest));
    memset(&pack_info, 0, sizeof(pack_info));
    memset(&stats, 0, sizeof(stats));
    if (!pack_path || !seed_checkpoint || !target_checkpoint || !candidate_path ||
        (candidate_path_len = strlen(candidate_path)) == 0u ||
        candidate_path_len > sizeof(temporary_path) - sizeof(".tmp") ||
        candidate_path_len < sizeof(".ama") - 1u ||
        memcmp(candidate_path + candidate_path_len - (sizeof(".ama") - 1u),
               ".ama", sizeof(".ama") - 1u) != 0 ||
        !training_steps || batch_size < 2u || batch_size > 64u ||
        !isfinite(predictor_learning_rate) ||
        predictor_learning_rate <= 0.0f || !isfinite(branch_learning_rate) ||
        branch_learning_rate <= 0.0f || !isfinite(branch_weight_decay) ||
        branch_weight_decay < 0.0f || !isfinite(prediction_variance_weight) ||
        prediction_variance_weight < 0.0f || !isfinite(relational_weight) ||
        relational_weight < 0.0f || !isfinite(relational_temperature) ||
        relational_temperature <= 0.0f ||
        snprintf(temporary_path, sizeof(temporary_path), "%s.tmp", candidate_path) < 0 ||
        jepa_v224_path_exists(candidate_path) ||
        jepa_v224_path_exists(temporary_path)) {
        fprintf(stderr, "[CORE-VISION-BRANCH] invalid arguments or candidate path already exists\n");
        return -1;
    }
    if (ama10_core_checkpoint_verify(seed_checkpoint, &checked_seed,
                                     &checked_manifest) != 0 ||
        ama10_core_manifest_validate(&checked_manifest) != 0 ||
        checked_manifest.payload_bytes != AMA10_CORE_WEIGHT_BYTES) {
        fprintf(stderr, "[CORE-VISION-BRANCH] invalid CORE seed checkpoint: %s\n",
                seed_checkpoint);
        return -2;
    }
    if (ama10_core_checkpoint_verify(target_checkpoint, &target_seed,
                                     &target_manifest) != 0 ||
        ama10_core_manifest_validate(&target_manifest) != 0 ||
        target_manifest.payload_bytes != checked_manifest.payload_bytes ||
        memcmp(target_manifest.table_sha256, checked_manifest.table_sha256,
               32u) != 0 ||
        memcmp(target_manifest.topology_sha256,
               checked_manifest.topology_sha256, 32u) != 0) {
        fprintf(stderr, "[CORE-VISION-BRANCH] invalid or incompatible fixed target checkpoint: %s\n",
                target_checkpoint);
        return -2;
    }
    if (ama10_ocl_init(&ctx, platform, device) != 0) {
        fprintf(stderr, "[CORE-VISION-BRANCH] OpenCL initialization failed P%d:D%d\n",
                platform, device);
        return -3;
    }
    ctx_ready = 1;
    live_before = ctx.live_bytes;
    record_ids = (uint64_t *)calloc((size_t)batch_size, sizeof(uint64_t));
    if (!record_ids) { rc = -3; goto cleanup; }
    if (ama10_ocl_kernels_init(&gemm, &ctx) != 0) {
        fprintf(stderr, "[CORE-VISION-BRANCH] GEMM initialization failed\n");
        rc = -4; goto cleanup;
    }
    gemm_ready = 1;
    if (ama10_core_checkpoint_load_device(&ctx, seed_checkpoint,
            &online_weights) != 0) {
        fprintf(stderr, "[CORE-VISION-BRANCH] online checkpoint load failed\n");
        rc = -5; goto cleanup;
    }
    online_ready = 1;
    if (ama10_core_checkpoint_load_device(&ctx, target_checkpoint,
            &fixed_target_weights) != 0) {
        fprintf(stderr, "[CORE-VISION-BRANCH] fixed target checkpoint load failed: %s\n",
                target_checkpoint);
        rc = -5; goto cleanup;
    }
    fixed_target_ready = 1;
    if (online_weights.bf16_weights == fixed_target_weights.bf16_weights ||
        online_weights.seed != checked_seed || fixed_target_weights.seed != target_seed ||
        online_weights.payload_bytes != checked_manifest.payload_bytes ||
        fixed_target_weights.payload_bytes != checked_manifest.payload_bytes ||
        memcmp(online_weights.manifest.table_sha256,
               checked_manifest.table_sha256, 32u) != 0 ||
        memcmp(fixed_target_weights.manifest.table_sha256,
               checked_manifest.table_sha256, 32u) != 0 ||
        memcmp(online_weights.manifest.topology_sha256,
               fixed_target_weights.manifest.topology_sha256, 32u) != 0) {
        fprintf(stderr, "[CORE-VISION-BRANCH] online/fixed-target checkpoint binding mismatch\n");
        rc = -6; goto cleanup;
    }
    payload_bytes = (size_t)online_weights.payload_bytes;
    if (core_branch_mul_size(batch_size, AMA10_CORE_WIDTH * sizeof(float),
                             &context_bytes) != 0 ||
        core_branch_mul_size(batch_size, AMA10_CORE_QUERY * sizeof(float),
                             &query_bytes) != 0 ||
        core_branch_mul_size(batch_size,
            AMA10_CORE_VISION_MAX_VISIBLE_PATCHES, &event_slots) != 0 ||
        core_branch_mul_size(event_slots, AMA10_CORE_LAYERS,
                             &hidden_event_bytes) != 0 ||
        core_branch_mul_size(hidden_event_bytes,
            AMA10_CORE_WIDTH * sizeof(float), &hidden_event_bytes) != 0 ||
        core_branch_mul_size(event_slots, AMA10_CORE_LAYERS,
                             &activity_event_bytes) != 0 ||
        core_branch_mul_size(activity_event_bytes,
            AMA10_CORE_NODES * sizeof(float), &activity_event_bytes) != 0 ||
        core_branch_mul_size(event_slots, AMA10_CORE_LAYERS,
                             &fast_event_bytes) != 0 ||
        core_branch_mul_size(fast_event_bytes,
            AMA10_CORE_EDGES * sizeof(float), &fast_event_bytes) != 0 ||
        core_branch_mul_size(event_slots, AMA10_CORE_LAYERS,
                             &slow_event_bytes) != 0 ||
        core_branch_mul_size(slow_event_bytes,
            AMA10_CORE_EDGES * sizeof(float), &slow_event_bytes) != 0 ||
        core_branch_mul_size(event_slots, AMA10_CORE_QUERY * sizeof(float),
                             &event_query_bytes) != 0) {
        rc = -7; goto cleanup;
    }
    contexts = ama10_ocl_alloc(&ctx, context_bytes);
    targets = ama10_ocl_alloc(&ctx, context_bytes);
    queries = ama10_ocl_alloc(&ctx, query_bytes);
    event_tape.batch_capacity = batch_size;
    event_tape.hidden_inputs = ama10_ocl_alloc(&ctx, hidden_event_bytes);
    event_tape.activities = ama10_ocl_alloc(&ctx, activity_event_bytes);
    event_tape.fast_traces = ama10_ocl_alloc(&ctx, fast_event_bytes);
    event_tape.slow_traces = ama10_ocl_alloc(&ctx, slow_event_bytes);
    event_tape.queries = ama10_ocl_alloc(&ctx, event_query_bytes);
    event_counts = (uint32_t *)calloc(batch_size, sizeof(uint32_t));
    visible_patch_ids = (uint16_t *)calloc(event_slots, sizeof(uint16_t));
    event_tape.event_counts = event_counts;
    event_tape.visible_patch_ids = visible_patch_ids;
    if (!contexts || !targets || !queries || !event_tape.hidden_inputs ||
        !event_tape.activities || !event_tape.fast_traces ||
        !event_tape.slow_traces || !event_tape.queries || !event_counts ||
        !visible_patch_ids ||
        ama10_core_predictor_init(&predictor, &ctx, online_weights.bf16_weights,
            payload_bytes, &online_weights.manifest) != 0) {
        fprintf(stderr, "[CORE-VISION-BRANCH] predictor or training buffer init failed\n");
        rc = -8; goto cleanup;
    }
    predictor_ready = 1;
    if (ama10_core_branch_optimizer_init(&optimizer, &ctx, &online_weights,
                                         batch_size) != 0) {
        fprintf(stderr, "[CORE-VISION-BRANCH] branch AdamW initialization failed\n");
        rc = -9; goto cleanup;
    }
    optimizer_ready = 1;
    if (ama10_core_event_bptt_init(&bptt, &ctx, &gemm) != 0) {
        fprintf(stderr, "[CORE-VISION-BRANCH] full event BPTT initialization failed\n");
        rc = -10; goto cleanup;
    }
    bptt_ready = 1;
    if (ama10_core_vision_encoder_open_dual(&encoder, &ctx, &gemm,
            &online_weights, &fixed_target_weights, pack_path, sampler_seed,
            batch_size) != 0) {
        fprintf(stderr, "[CORE-VISION-BRANCH] dual online/frozen-target encoder init failed\n");
        rc = -12; goto cleanup;
    }
    encoder_ready = 1;
    if (ama10_core_vision_encoder_get_info(encoder, &pack_info) != 0 ||
        pack_info.eligible_train_count < batch_size ||
        ama10_core_vision_encoder_reset_epoch(encoder, 0u) != 0) {
        fprintf(stderr, "[CORE-VISION-BRANCH] train pack info/epoch init failed\n");
        rc = -12; goto cleanup;
    }
    printf("[CORE-VISION-BRANCH] start steps=%u batch=%u predictor_lr=%.8g branch_lr=%.8g weight_decay=%.8g variance_weight=%.8g relational_weight=%.8g relational_temperature=%.8g checkpoint_seed=%llu target_seed=%llu training_seed=%llu pack_sha256=",
           training_steps, batch_size, (double)predictor_learning_rate,
           (double)branch_learning_rate, (double)branch_weight_decay,
           (double)prediction_variance_weight,
           (double)relational_weight, (double)relational_temperature,
           (unsigned long long)checked_seed,
           (unsigned long long)target_seed,
           (unsigned long long)sampler_seed);
    print_sha256_hex(pack_info.pack_sha256);
    printf(" scope=full CORE core; event/layer/state BPTT=1 fixed_random_target=1\n");
    fflush(stdout);

    while (completed_steps < training_steps) {
        uint64_t remaining;
        int encode_rc;
        if (epoch_records >= pack_info.eligible_train_count) {
            if (epoch == UINT32_MAX) { rc = -13; goto cleanup; }
            ++epoch; epoch_records = 0u;
            if (ama10_core_vision_encoder_reset_epoch(encoder, epoch) != 0) {
                rc = -13; goto cleanup;
            }
        }
        remaining = (uint64_t)pack_info.eligible_train_count - epoch_records;
        if (remaining < batch_size) {
            if (epoch == UINT32_MAX) { rc = -13; goto cleanup; }
            ++epoch; epoch_records = 0u;
            if (ama10_core_vision_encoder_reset_epoch(encoder, epoch) != 0) {
                rc = -13; goto cleanup;
            }
            continue;
        }
        encode_rc = ama10_core_vision_encoder_next_batch_event_taped(encoder,
            batch_size, contexts, targets, queries, &event_tape, record_ids,
            &stats);
        if (encode_rc == 1) {
            if (epoch == UINT32_MAX) { rc = -13; goto cleanup; }
            ++epoch; epoch_records = 0u;
            if (ama10_core_vision_encoder_reset_epoch(encoder, epoch) != 0) {
                rc = -13; goto cleanup;
            }
            continue;
        }
        if (encode_rc != 0 || stats.records != batch_size ||
            (relational_weight > 0.0f ?
                ama10_core_predictor_step_relational(&predictor, contexts,
                    targets, batch_size, predictor_learning_rate, 0.0f,
                    prediction_variance_weight, relational_weight,
                    relational_temperature, &loss) :
                ama10_core_predictor_step(&predictor, contexts, targets,
                    batch_size, predictor_learning_rate, 0.0f,
                    prediction_variance_weight, &loss)) != 0 || !isfinite(loss)) {
            fprintf(stderr, "[CORE-VISION-BRANCH] encode/predictor step failed step=%u rc=%d\n",
                    completed_steps + 1u, encode_rc);
            rc = -14; goto cleanup;
        }
        if (!predictor.d_context_f32 ||
            ama10_core_branch_optimizer_zero_grad(&optimizer) != 0) {
            rc = -15; goto cleanup;
        }
        if (ama10_core_event_bptt_run(&bptt, &online_weights, &event_tape,
                batch_size, predictor.d_context_f32, &optimizer) != 0) {
            fprintf(stderr, "[CORE-VISION-BRANCH] full event/layer reverse step failed step=%u\n",
                    completed_steps + 1u);
            rc = -16; goto cleanup;
        }
        if (ama10_core_branch_optimizer_apply(&optimizer, branch_learning_rate,
                                               branch_weight_decay) != 0 ||
            ama10_ocl_finish(&ctx) != 0) {
            fprintf(stderr, "[CORE-VISION-BRANCH] branch AdamW update failed step=%u\n",
                    completed_steps + 1u);
            rc = -17; goto cleanup;
        }
        epoch_records += batch_size;
        records_seen += batch_size;
        weighted_loss += (double)loss * batch_size;
        ++completed_steps;
        printf("[CORE-VISION-BRANCH-STEP] step=%u/%u epoch=%u epoch_records=%llu loss=%.9g mean_loss=%.9g context_rms=%.7g target_rms=%.7g context_active_fraction=%.7g records=%llu,%llu checkpoint_seed=%llu target_seed=%llu training_seed=%llu pack_sha256=",
               completed_steps, training_steps, epoch,
               (unsigned long long)epoch_records, (double)loss,
               weighted_loss / (double)records_seen,
               stats.context_rms, stats.target_rms,
               stats.context_active_fraction,
               (unsigned long long)record_ids[0],
               (unsigned long long)record_ids[1],
               (unsigned long long)checked_seed,
               (unsigned long long)target_seed,
               (unsigned long long)sampler_seed);
        print_sha256_hex(pack_info.pack_sha256);
        printf(" scope=CORE_core visible_events=%u recurrent_BPTT=1 target=fixed_random\n",
               stats.patch_events);
        fflush(stdout);
    }
    host_payload = (uint8_t *)malloc(payload_bytes);
    if (!host_payload || ama10_ocl_finish(&ctx) != 0 ||
        ama10_ocl_d2h(&ctx, host_payload, online_weights.bf16_weights, 0u,
                      payload_bytes) != 0 || ama10_ocl_finish(&ctx) != 0) {
        fprintf(stderr, "[CORE-VISION-BRANCH] updated BF16 payload export failed\n");
        rc = -18; goto cleanup;
    }
    rc = 0;

cleanup:
    if (encoder_ready) ama10_core_vision_encoder_close(&encoder);
    if (bptt_ready) ama10_core_event_bptt_destroy(&bptt);
    if (optimizer_ready) ama10_core_branch_optimizer_destroy(&optimizer);
    if (predictor_ready) ama10_core_predictor_destroy(&predictor);
    if (contexts) ama10_ocl_free(&ctx, &contexts, context_bytes);
    if (targets) ama10_ocl_free(&ctx, &targets, context_bytes);
    if (queries) ama10_ocl_free(&ctx, &queries, query_bytes);
    if (event_tape.hidden_inputs)
        ama10_ocl_free(&ctx, &event_tape.hidden_inputs, hidden_event_bytes);
    if (event_tape.activities)
        ama10_ocl_free(&ctx, &event_tape.activities, activity_event_bytes);
    if (event_tape.fast_traces)
        ama10_ocl_free(&ctx, &event_tape.fast_traces, fast_event_bytes);
    if (event_tape.slow_traces)
        ama10_ocl_free(&ctx, &event_tape.slow_traces, slow_event_bytes);
    if (event_tape.queries)
        ama10_ocl_free(&ctx, &event_tape.queries, event_query_bytes);
    free(record_ids);
    free(event_counts);
    free(visible_patch_ids);
    if (online_ready) ama10_core_device_weights_release(&ctx, &online_weights);
    if (fixed_target_ready)
        ama10_core_device_weights_release(&ctx, &fixed_target_weights);
    if (gemm_ready) ama10_ocl_kernels_destroy(&gemm);
    if (ctx_ready) {
        (void)ama10_ocl_finish(&ctx);
        if (ctx.live_bytes != live_before) {
            fprintf(stderr, "[CORE-VISION-BRANCH] allocation accounting mismatch before=%llu after=%llu\n",
                    (unsigned long long)live_before,
                    (unsigned long long)ctx.live_bytes);
            if (rc == 0) rc = -19;
        }
        ama10_ocl_destroy(&ctx);
    }
    if (rc == 0 && ama10_core_candidate_write_atomic(candidate_path,
            &checked_manifest, checked_seed, host_payload, payload_bytes) != 0) {
        fprintf(stderr, "[CORE-VISION-BRANCH] atomic candidate write refused path=%s\n",
                candidate_path);
        rc = -20;
    }
    if (rc == 0) {
        printf("[CORE-VISION-BRANCH] PASS steps=%u records=%llu epochs_started=%u mean_loss=%.9g predictor_lr=%.8g branch_lr=%.8g weight_decay=%.8g candidate=%s payload_bytes=%llu checkpoint_seed=%llu target_seed=%llu training_seed=%llu pack_sha256=",
               completed_steps, (unsigned long long)records_seen, epoch + 1u,
               weighted_loss / (double)records_seen,
               (double)predictor_learning_rate, (double)branch_learning_rate,
               (double)branch_weight_decay, candidate_path,
               (unsigned long long)payload_bytes,
               (unsigned long long)checked_seed,
               (unsigned long long)target_seed,
               (unsigned long long)sampler_seed);
        print_sha256_hex(pack_info.pack_sha256);
        printf(" scope=CORE core; full event/layer/state BPTT=1 fixed_random_target=1\n");
    }
    free(host_payload);
    return rc;
}

static int run_core_c2ev_eval_dev(const char *pack_path,
                                  const char *online_checkpoint,
                                  const char *target_checkpoint,
                                  uint64_t sample_seed,
                                  uint32_t sample_count,
                                  int platform, int device) {
    ama10_ocl_ctx_t ctx;
    ama10_ocl_kernels_t gemm;
    ama10_core_device_weights_t online_weights, target_weights;
    ama10_core_c2ev_eval_report_t report;
    uint64_t live_before = 0u;
    int ctx_ready = 0, gemm_ready = 0;
    int online_ready = 0, target_ready = 0, rc = -1;

    memset(&ctx, 0, sizeof(ctx));
    memset(&gemm, 0, sizeof(gemm));
    memset(&online_weights, 0, sizeof(online_weights));
    memset(&target_weights, 0, sizeof(target_weights));
    memset(&report, 0, sizeof(report));
    if (!pack_path || !pack_path[0] || !online_checkpoint ||
        !online_checkpoint[0] || !target_checkpoint || !target_checkpoint[0] ||
        (sample_count != 0u &&
         (sample_count < AMA10_CORE_C2EV_MIN_SAMPLE ||
          sample_count > AMA10_CORE_C2EV_DEV_RECORDS))) return -1;
    if (ama10_ocl_init(&ctx, platform, device) != 0) {
        fprintf(stderr, "[CORE-C2EV-DEV] OpenCL initialization failed P%d:D%d\n",
                platform, device);
        return -2;
    }
    ctx_ready = 1;
    live_before = ctx.live_bytes;
    if (ama10_ocl_kernels_init(&gemm, &ctx) != 0) {
        rc = -3; goto cleanup;
    }
    gemm_ready = 1;
    if (ama10_core_checkpoint_load_device(&ctx, online_checkpoint,
            &online_weights) != 0) {
        fprintf(stderr, "[CORE-C2EV-DEV] online checkpoint load failed: %s\n",
                online_checkpoint);
        rc = -4; goto cleanup;
    }
    online_ready = 1;
    if (ama10_core_checkpoint_load_device(&ctx, target_checkpoint,
            &target_weights) != 0) {
        fprintf(stderr, "[CORE-C2EV-DEV] frozen-target checkpoint load failed: %s\n",
                target_checkpoint);
        rc = -5; goto cleanup;
    }
    target_ready = 1;
    rc = ama10_core_c2ev_eval_dev(&ctx, &gemm, pack_path, &online_weights,
        &target_weights, sample_seed, sample_count, &report);
    if (rc == 0) {
        printf("[CORE-C2EV-DEV] PASS device=%s dev_records_validated=%u inference_records=%u sample_seed=%llu mse=%.9g paired_cosine=%.9g top1=%u/%u top5=%u/%u target_rms=%.8g prediction_rms=%.8g target_feature_variance=%.8g prediction_feature_variance=%.8g ordered_ids_sha256=%s dev_payload_sha256=%s\n",
               ctx.info.device_name, report.dev_records_validated,
               report.inference_records,
               (unsigned long long)report.sample_seed,
               report.predictor_mse, report.mean_paired_cosine,
               report.top1_hits, report.inference_records,
               report.top5_hits, report.inference_records,
               report.target_rms, report.prediction_rms,
               report.target_feature_variance_mean,
               report.prediction_feature_variance_mean,
               report.ordered_record_ids_sha256, report.dev_payload_sha256);
        fflush(stdout);
    } else {
        fprintf(stderr, "[CORE-C2EV-DEV] evaluation failed rc=%d\n", rc);
    }

cleanup:
    if (target_ready)
        ama10_core_device_weights_release(&ctx, &target_weights);
    if (online_ready)
        ama10_core_device_weights_release(&ctx, &online_weights);
    if (gemm_ready) ama10_ocl_kernels_destroy(&gemm);
    if (ctx_ready) {
        (void)ama10_ocl_finish(&ctx);
        if (ctx.live_bytes != live_before) {
            fprintf(stderr,
                    "[CORE-C2EV-DEV] allocation accounting mismatch before=%llu after=%llu\n",
                    (unsigned long long)live_before,
                    (unsigned long long)ctx.live_bytes);
            if (rc == 0) rc = -6;
        }
        ama10_ocl_destroy(&ctx);
    }
    return rc;
}

static int run_core_v224_predictor_train(const char *pack_path,
                                        const char *seed_checkpoint,
                                        const char *candidate_path,
                                        int platform, int device,
                                        float learning_rate,
                                        float prediction_variance_weight,
                                        uint32_t training_steps,
                                        uint64_t sampler_seed) {
    enum { BATCH_CAPACITY = 16 };
    ama10_ocl_ctx_t ctx;
    ama10_ocl_kernels_t gemm;
    ama10_core_device_weights_t seed_weights;
    ama10_core_predictor_t predictor;
    ama10_core_vision_encoder_t *encoder = NULL;
    ama10_core_manifest_t checked_manifest;
    ama10_jepa_v224_info_t pack_info;
    ama10_core_vision_batch_stats_t stats;
    ama10_cl_mem_t contexts = NULL, targets = NULL, queries = NULL;
    ama10_cl_mem_t quantized_payload = NULL, post_prediction = NULL;
    ama10_cl_mem_t post_d_prediction = NULL, post_d_context = NULL;
    uint8_t *host_payload = NULL;
    uint64_t checked_seed = 0u, record_ids[BATCH_CAPACITY] = {0u};
    size_t latent_bytes = (size_t)BATCH_CAPACITY * AMA10_CORE_WIDTH * sizeof(float);
    size_t query_bytes = (size_t)BATCH_CAPACITY * AMA10_CORE_QUERY * sizeof(float);
    size_t payload_bytes = 0u, prediction_bytes = latent_bytes;
    uint64_t live_before = 0u;
    uint64_t epoch_records = 0u, records_seen = 0u;
    double pre_loss_sum = 0.0;
    float pre_loss = 0.0f, post_loss = 0.0f;
    uint32_t epoch = 0u, completed_steps = 0u, last_batch = 0u;
    int ctx_ready = 0, gemm_ready = 0, weights_ready = 0;
    int encoder_ready = 0, predictor_ready = 0, rc = -1;
    char temporary_path[4096];
    size_t candidate_path_len;

    memset(&ctx, 0, sizeof(ctx));
    memset(&gemm, 0, sizeof(gemm));
    memset(&seed_weights, 0, sizeof(seed_weights));
    memset(&predictor, 0, sizeof(predictor));
    memset(&pack_info, 0, sizeof(pack_info));
    memset(&stats, 0, sizeof(stats));
    if (!pack_path || !seed_checkpoint || !candidate_path ||
        (candidate_path_len = strlen(candidate_path)) == 0u ||
        candidate_path_len > sizeof(temporary_path) - sizeof(".tmp") ||
        training_steps == 0u ||
        !isfinite(learning_rate) || learning_rate <= 0.0f ||
        !isfinite(prediction_variance_weight) || prediction_variance_weight < 0.0f ||
        snprintf(temporary_path, sizeof(temporary_path), "%s.tmp", candidate_path) < 0 ||
        jepa_v224_path_exists(candidate_path) ||
        jepa_v224_path_exists(temporary_path)) {
        fprintf(stderr, "[CORE-V224-TRAIN] invalid input or candidate/temporary path already exists\n");
        return -1;
    }
    if (ama10_core_checkpoint_verify(seed_checkpoint, &checked_seed,
                                     &checked_manifest) != 0 ||
        ama10_core_manifest_validate(&checked_manifest) != 0 ||
        checked_manifest.payload_bytes != AMA10_CORE_WEIGHT_BYTES) {
        fprintf(stderr, "[CORE-V224-TRAIN] seed checkpoint is not a valid schema-2 CORE file: %s\n",
                seed_checkpoint);
        return -2;
    }
    if (ama10_ocl_init(&ctx, platform, device) != 0) {
        fprintf(stderr, "[CORE-V224-TRAIN] OpenCL initialization failed for P%d:D%d\n",
                platform, device);
        return -3;
    }
    ctx_ready = 1;
    live_before = ctx.live_bytes;
    if (ama10_ocl_kernels_init(&gemm, &ctx) != 0) {
        fprintf(stderr, "[CORE-V224-TRAIN] GEMM initialization failed\n");
        rc = -4; goto cleanup;
    }
    gemm_ready = 1;
    if (ama10_core_checkpoint_load_device(&ctx, seed_checkpoint, &seed_weights) != 0) {
        fprintf(stderr, "[CORE-V224-TRAIN] schema-2 seed upload failed\n");
        rc = -4; goto cleanup;
    }
    weights_ready = 1;
    if (seed_weights.seed != checked_seed ||
        seed_weights.payload_bytes != checked_manifest.payload_bytes ||
        memcmp(seed_weights.manifest.topology_sha256,
               checked_manifest.topology_sha256, 32u) != 0 ||
        memcmp(seed_weights.manifest.table_sha256,
               checked_manifest.table_sha256, 32u) != 0) {
        fprintf(stderr, "[CORE-V224-TRAIN] schema-2 seed upload/manifest binding failed\n");
        rc = -4; goto cleanup;
    }
    payload_bytes = (size_t)seed_weights.payload_bytes;
    contexts = ama10_ocl_alloc(&ctx, latent_bytes);
    targets = ama10_ocl_alloc(&ctx, latent_bytes);
    queries = ama10_ocl_alloc(&ctx, query_bytes);
    if (!contexts || !targets || !queries ||
        ama10_core_vision_encoder_open(&encoder, &ctx, &gemm, &seed_weights,
            pack_path, sampler_seed, BATCH_CAPACITY) != 0) {
        fprintf(stderr, "[CORE-V224-TRAIN] reusable train-only V224 encoder initialization failed\n");
        rc = -5; goto cleanup;
    }
    encoder_ready = 1;
    if (ama10_core_vision_encoder_get_info(encoder, &pack_info) != 0 ||
        pack_info.eligible_train_count < 2u ||
        ama10_core_vision_encoder_reset_epoch(encoder, epoch) != 0) {
        fprintf(stderr, "[CORE-V224-TRAIN] train-only encoder info/epoch reset failed\n");
        rc = -5; goto cleanup;
    }
    if (ama10_core_predictor_init(&predictor, &ctx, seed_weights.bf16_weights,
            payload_bytes, &seed_weights.manifest) != 0) {
        fprintf(stderr, "[CORE-V224-TRAIN] predictor head initialization failed\n");
        rc = -6; goto cleanup;
    }
    predictor_ready = 1;
    while (completed_steps < training_steps) {
        uint64_t remaining;
        uint32_t current_batch;
        int encode_rc;
        if (epoch_records == pack_info.eligible_train_count) {
            if (epoch == UINT32_MAX) { rc = -7; goto cleanup; }
            ++epoch;
            epoch_records = 0u;
            if (ama10_core_vision_encoder_reset_epoch(encoder, epoch) != 0) {
                rc = -7; goto cleanup;
            }
        }
        remaining = (uint64_t)pack_info.eligible_train_count - epoch_records;
        current_batch = remaining < BATCH_CAPACITY ? (uint32_t)remaining : BATCH_CAPACITY;
        if (remaining > BATCH_CAPACITY && remaining - BATCH_CAPACITY == 1u)
            current_batch = BATCH_CAPACITY - 1u;
        if (current_batch < 2u) { rc = -7; goto cleanup; }
        encode_rc = ama10_core_vision_encoder_next_batch(encoder, current_batch,
            contexts, targets, queries, record_ids, &stats);
        if (encode_rc == 1) {
            if (epoch == UINT32_MAX) { rc = -7; goto cleanup; }
            ++epoch;
            epoch_records = 0u;
            if (ama10_core_vision_encoder_reset_epoch(encoder, epoch) != 0) {
                rc = -7; goto cleanup;
            }
            continue;
        }
        if (encode_rc != 0 || stats.records != current_batch) {
            fprintf(stderr, "[CORE-V224-TRAIN] train-only batch encoding failed epoch=%u rc=%d\n",
                    epoch, encode_rc);
            rc = -7; goto cleanup;
        }
        if (ama10_core_predictor_step(&predictor, contexts, targets, current_batch,
                learning_rate, 0.0f, prediction_variance_weight, &pre_loss) != 0 ||
            !isfinite(pre_loss)) {
            fprintf(stderr, "[CORE-V224-TRAIN] predictor update/pre-loss failed step=%u\n",
                    completed_steps + 1u);
            rc = -8; goto cleanup;
        }
        epoch_records += current_batch;
        records_seen += current_batch;
        pre_loss_sum += (double)pre_loss * (double)current_batch;
        last_batch = current_batch;
        ++completed_steps;
        if ((completed_steps % 8u) == 0u || completed_steps == training_steps) {
            printf("[CORE-V224-TRAIN-PROGRESS] step=%u/%u epoch=%u epoch_records=%llu records_seen=%llu batch_pre_loss=%.8g mean_pre_loss=%.8g\n",
                   completed_steps, training_steps, epoch,
                   (unsigned long long)epoch_records,
                   (unsigned long long)records_seen, (double)pre_loss,
                   pre_loss_sum / (double)records_seen);
            fflush(stdout);
        }
    }
    host_payload = (uint8_t *)malloc(payload_bytes);
    if (!host_payload ||
        ama10_ocl_d2h(&ctx, host_payload, seed_weights.bf16_weights, 0u,
                      payload_bytes) != 0 ||
        ama10_ocl_finish(&ctx) != 0) {
        fprintf(stderr, "[CORE-V224-TRAIN] BF16 payload export failed\n");
        rc = -9; goto cleanup;
    }
    quantized_payload = ama10_ocl_alloc(&ctx, payload_bytes);
    post_prediction = ama10_ocl_alloc(&ctx, prediction_bytes);
    post_d_prediction = ama10_ocl_alloc(&ctx, latent_bytes);
    post_d_context = ama10_ocl_alloc(&ctx, latent_bytes);
    if (!quantized_payload || !post_prediction || !post_d_prediction ||
        !post_d_context ||
        ama10_ocl_h2d(&ctx, quantized_payload, 0u, host_payload,
                      payload_bytes) != 0) {
        fprintf(stderr, "[CORE-V224-TRAIN] BF16 post-update validation allocation failed\n");
        rc = -10; goto cleanup;
    }
    ama10_core_predictor_destroy(&predictor);
    predictor_ready = 0;
    if (ama10_core_predictor_init(&predictor, &ctx, quantized_payload,
            payload_bytes, &seed_weights.manifest) != 0) {
        fprintf(stderr, "[CORE-V224-TRAIN] BF16 predictor reload failed\n");
        rc = -11; goto cleanup;
    }
    predictor_ready = 1;
    if (ama10_core_predictor_forward(&predictor, contexts, last_batch,
            post_prediction) != 0 ||
        ama10_core_objective_compute_ex(&predictor.objective, post_prediction,
            targets, contexts, post_d_prediction, post_d_context,
            last_batch, 1u, AMA10_CORE_WIDTH, 0.0f,
            prediction_variance_weight,
            &post_loss) != 0 || !isfinite(post_loss)) {
        fprintf(stderr, "[CORE-V224-TRAIN] quantized BF16 post-loss failed\n");
        rc = -12; goto cleanup;
    }
    if (post_loss > pre_loss + 1.0e-5f) {
        fprintf(stderr, "[CORE-V224-TRAIN] BF16 post-loss rose on final training batch before=%.8g after=%.8g\n",
                (double)pre_loss, (double)post_loss);
        rc = -13; goto cleanup;
    }
    rc = 0;

cleanup:
    if (predictor_ready) ama10_core_predictor_destroy(&predictor);
    if (encoder_ready) ama10_core_vision_encoder_close(&encoder);
    if (post_d_prediction) ama10_ocl_free(&ctx, &post_d_prediction, latent_bytes);
    if (post_d_context) ama10_ocl_free(&ctx, &post_d_context, latent_bytes);
    if (post_prediction) ama10_ocl_free(&ctx, &post_prediction, prediction_bytes);
    if (quantized_payload) ama10_ocl_free(&ctx, &quantized_payload, payload_bytes);
    if (contexts) ama10_ocl_free(&ctx, &contexts, latent_bytes);
    if (targets) ama10_ocl_free(&ctx, &targets, latent_bytes);
    if (queries) ama10_ocl_free(&ctx, &queries, query_bytes);
    if (weights_ready) ama10_core_device_weights_release(&ctx, &seed_weights);
    if (gemm_ready) ama10_ocl_kernels_destroy(&gemm);
    if (ctx_ready) {
        if (ctx.live_bytes != live_before) {
            fprintf(stderr, "[CORE-V224-TRAIN] OpenCL allocation accounting mismatch before=%llu after=%llu\n",
                    (unsigned long long)live_before,
                    (unsigned long long)ctx.live_bytes);
            if (rc == 0) rc = -14;
        }
        ama10_ocl_destroy(&ctx);
    }
    if (rc == 0 && ama10_core_candidate_write_atomic(candidate_path,
            &checked_manifest, checked_seed, host_payload, payload_bytes) != 0) {
        fprintf(stderr, "[CORE-V224-TRAIN] atomic candidate write rejected path=%s\n",
                candidate_path);
        rc = -15;
    }
    if (rc == 0) {
        printf("[CORE-V224-TRAIN] PASS split=train steps=%u records_seen=%llu eligible_train=%u epochs_started=%u "
               "mean_pre_loss=%.8g final_batch_pre_loss=%.8g final_batch_post_bf16=%.8g "
               "lr=%.6g variance_match_weight=%.6g seed=%llu sampler_seed=%llu candidate=%s bytes=%llu pack_sha256=",
               completed_steps, (unsigned long long)records_seen,
               pack_info.eligible_train_count, epoch + 1u,
               pre_loss_sum / (double)records_seen, (double)pre_loss,
               (double)post_loss, (double)learning_rate,
               (double)prediction_variance_weight,
               (unsigned long long)checked_seed,
               (unsigned long long)sampler_seed, candidate_path,
               (unsigned long long)payload_bytes);
        print_sha256_hex(pack_info.pack_sha256);
        printf("\n");
    }
    if (rc == 0) {
        for (uint32_t b = 0; b < last_batch; ++b)
            printf("[CORE-V224-TRAIN-RECORD] row=%u id=%llu split=train\n",
               (unsigned)b, (unsigned long long)record_ids[b]);
    }
    free(host_payload);
    return rc;
}

static int run_core_v224_heldout_eval(const char *pack_path,
        const char *filter_manifest_path, const char *heldout_manifest_path,
        const char *reference_checkpoint, const char *candidate_checkpoint,
        int platform, int device) {
    ama10_ocl_ctx_t ctx;
    ama10_ocl_kernels_t gemm;
    ama10_core_device_weights_t reference_weights, candidate_weights;
    ama10_jepa_v224_heldout_reader_t *reader = NULL;
    ama10_core_vision_eval_report_t reference_report, candidate_report;
    uint8_t expected_pack_sha[32], expected_heldout_sha[32];
    uint64_t live_before = 0u;
    int ctx_ready = 0, gemm_ready = 0;
    int reference_ready = 0, candidate_ready = 0, rc = -1;
    memset(&ctx, 0, sizeof(ctx));
    memset(&gemm, 0, sizeof(gemm));
    memset(&reference_weights, 0, sizeof(reference_weights));
    memset(&candidate_weights, 0, sizeof(candidate_weights));
    memset(&reference_report, 0, sizeof(reference_report));
    memset(&candidate_report, 0, sizeof(candidate_report));
    if (!pack_path || !filter_manifest_path || !heldout_manifest_path ||
        !reference_checkpoint || !candidate_checkpoint ||
        jepa_json_sha256_field(filter_manifest_path, "pack_sha256",
                               expected_pack_sha) != 0 ||
        jepa_json_sha256_field(heldout_manifest_path, "heldout_records_sha256",
                               expected_heldout_sha) != 0 ||
        jepa_json_string_field_equals(filter_manifest_path, "heldout_role",
                                      "historical_diagnostic_only") != 0) {
        fprintf(stderr, "[CORE-HELDOUT] dataset descriptors are invalid or not diagnostic-only\n");
        return -1;
    }
    if (ama10_jepa_v224_heldout_open(&reader, pack_path,
            AMA10_JEPA_V224_EXPECTED_HELDOUT_COUNT, expected_pack_sha,
            expected_heldout_sha) != 0) {
        fprintf(stderr, "[CORE-HELDOUT] pinned pack/count/heldout digest validation failed\n");
        return -2;
    }
    if (ama10_ocl_init(&ctx, platform, device) != 0) {
        fprintf(stderr, "[CORE-HELDOUT] OpenCL initialization failed for P%d:D%d\n",
                platform, device);
        ama10_jepa_v224_heldout_close(&reader);
        return -3;
    }
    ctx_ready = 1;
    live_before = ctx.live_bytes;
    if (ama10_ocl_kernels_init(&gemm, &ctx) != 0) {
        fprintf(stderr, "[CORE-HELDOUT] GEMM initialization failed\n");
        rc = -4; goto cleanup;
    }
    gemm_ready = 1;
    if (ama10_core_checkpoint_load_device(&ctx, reference_checkpoint,
            &reference_weights) != 0) {
        fprintf(stderr, "[CORE-HELDOUT] reference checkpoint load failed: %s\n",
                reference_checkpoint);
        rc = -5; goto cleanup;
    }
    reference_ready = 1;
    if (ama10_core_checkpoint_load_device(&ctx, candidate_checkpoint,
            &candidate_weights) != 0) {
        fprintf(stderr, "[CORE-HELDOUT] candidate checkpoint load failed: %s\n",
                candidate_checkpoint);
        rc = -6; goto cleanup;
    }
    candidate_ready = 1;
    if (ama10_core_vision_eval_compare_predictors(&ctx, &gemm,
            &reference_weights, &candidate_weights, reader,
            UINT64_C(0x2026121603), &reference_report, &candidate_report) != 0) {
        fprintf(stderr, "[CORE-HELDOUT] full 400-image read-only comparison failed\n");
        rc = -7; goto cleanup;
    }
    rc = 0;

cleanup:
    if (candidate_ready) ama10_core_device_weights_release(&ctx, &candidate_weights);
    if (reference_ready) ama10_core_device_weights_release(&ctx, &reference_weights);
    if (gemm_ready) ama10_ocl_kernels_destroy(&gemm);
    if (ctx_ready) {
        if (ctx.live_bytes != live_before) {
            fprintf(stderr, "[CORE-HELDOUT] OpenCL allocation accounting mismatch before=%llu after=%llu\n",
                    (unsigned long long)live_before,
                    (unsigned long long)ctx.live_bytes);
            if (rc == 0) rc = -8;
        }
        ama10_ocl_destroy(&ctx);
    }
    ama10_jepa_v224_heldout_close(&reader);
    if (rc == 0) {
        printf("[CORE-HELDOUT] PASS role=historical_diagnostic_only split=heldout records=%u "
               "sample_seed=%llu pack_sha256=",
               reference_report.records,
               (unsigned long long)reference_report.sample_seed);
        print_sha256_hex(expected_pack_sha);
        printf(" heldout_records_sha256="); print_sha256_hex(expected_heldout_sha);
        printf(" ordered_ids_sha256=");
        print_sha256_hex(reference_report.ordered_record_ids_sha256);
        printf(" topology_sha256="); print_sha256_hex(reference_report.topology_sha256);
        printf("\n[CORE-HELDOUT-REFERENCE] mse=%.8g rmse=%.8g target_rms=%.8g "
               "prediction_rms=%.8g context_var=%.8g target_var=%.8g prediction_var=%.8g "
               "target_feature_var=%.8g prediction_feature_var=%.8g "
               "mean_cosine=%.8g top1=%u/%u(%.6f) top5=%u/%u(%.6f) zero_norm=%u\n",
               reference_report.predictor_mse, reference_report.target_prediction_rms,
               reference_report.target_rms, reference_report.prediction_rms,
               reference_report.context_population_variance,
               reference_report.target_population_variance,
               reference_report.prediction_population_variance,
               reference_report.target_feature_variance_mean,
               reference_report.prediction_feature_variance_mean,
               reference_report.mean_paired_cosine, reference_report.top1_hits,
               reference_report.records, reference_report.top1_accuracy,
               reference_report.top5_hits, reference_report.records,
               reference_report.top5_accuracy, reference_report.zero_norm_predictions);
        printf("[CORE-HELDOUT-CANDIDATE] mse=%.8g rmse=%.8g target_rms=%.8g "
               "prediction_rms=%.8g context_var=%.8g target_var=%.8g prediction_var=%.8g "
               "target_feature_var=%.8g prediction_feature_var=%.8g "
               "mean_cosine=%.8g top1=%u/%u(%.6f) top5=%u/%u(%.6f) zero_norm=%u\n",
               candidate_report.predictor_mse, candidate_report.target_prediction_rms,
               candidate_report.target_rms, candidate_report.prediction_rms,
               candidate_report.context_population_variance,
               candidate_report.target_population_variance,
               candidate_report.prediction_population_variance,
               candidate_report.target_feature_variance_mean,
               candidate_report.prediction_feature_variance_mean,
               candidate_report.mean_paired_cosine, candidate_report.top1_hits,
               candidate_report.records, candidate_report.top1_accuracy,
               candidate_report.top5_hits, candidate_report.records,
               candidate_report.top5_accuracy, candidate_report.zero_norm_predictions);
    }
    return rc;
}

static int run_jepa_v224_train_impl(const char *source_core_path, const char *joint_path,
                               const char *vision_path, const char *pack_path,
                               const char *filter_path, const char *candidate_import_path,
                               uint64_t seed,
                               ama10_jepa_v224_gate_init_mode_t gate_mode,
                               int steps, float learning_rate,
                               const char *typed_sft_path, float text_loss_scale,
                               uint32_t text_grad_accum,
                               int platform, int device) {
    ama10_unified_cfg_t cfg;
    ama10_unified_t model;
    ama10_multimodal_v224_teacher_t *teacher = NULL;
    ama10_jepa_v224_sampler_t *sampler = NULL;
    ama10_jepa_v224_train_t *trainer = NULL;
    ama10_jepa_v224_info_t info;
    ama10_jepa_v224_adam_config_t adam;
    ama10_jepa_v224_commit_paths_t paths;
    ama10_jepa_v224_train_metrics_t metrics;
    ama10_token_dataset_t text_ds;
    int model_ready = 0, fresh, source_lock_acquired = 0, rc = -1;
    int typed_candidate_transition = 0;
    uint64_t run_step = 0, planned_steps = 0;
    uint64_t text_file_bytes = 0;
    uint32_t text_seq_len = 0u;
    uint64_t text_stride = 1u;
    uint8_t text_dataset_sha256[32] = {0}, text_plan_sha256[32] = {0};
    uint16_t *text_step_ids = NULL;
    uint8_t *text_step_mask = NULL;
    uint32_t source_opt8_binding = 0;
    uint8_t source_opt8_sha256[32] = {0};
    char source_opt[600], joint_opt[600];
    memset(&model, 0, sizeof(model));
    memset(&info, 0, sizeof(info));
    memset(&adam, 0, sizeof(adam));
    memset(&paths, 0, sizeof(paths));
    memset(&text_ds, 0, sizeof(text_ds));
    if (!source_core_path || !joint_path || !vision_path || !pack_path || !filter_path ||
        !candidate_import_path || !source_core_path[0] || !joint_path[0] ||
        steps <= 0 || !isfinite(learning_rate) || learning_rate <= 0.0f) return -1;
    if (typed_sft_path) {
        uint32_t file_rows = 0u, file_width = 0u;
        uint64_t expected_file_bytes = 0u;
        uint64_t bytes_before_load = 0u;
        uint8_t sha_before_load[32];
        if (!typed_sft_path[0] || !isfinite(text_loss_scale) || text_loss_scale <= 0.0f ||
            text_grad_accum == 0u ||
            jepa_typed_sft_file_preflight(typed_sft_path, &file_rows, &file_width,
                                          &expected_file_bytes) != 0 ||
            jepa_hash_file_sha256(typed_sft_path, sha_before_load,
                                  &bytes_before_load) != 0 ||
            bytes_before_load != expected_file_bytes ||
            ama10_token_dataset_load(&text_ds, typed_sft_path) != 0) {
            fprintf(stderr, "[JEPA-V224-TYPED-SFT] dataset/load parameters are invalid: %s\n",
                    typed_sft_path ? typed_sft_path : "(null)");
            goto cleanup;
        }
        if (text_ds.n_samples != file_rows || text_ds.seq_len != file_width ||
            text_ds.seq_len < 3u || text_ds.seq_len - 1u > 4096u ||
            jepa_hash_file_sha256(typed_sft_path, text_dataset_sha256,
                                  &text_file_bytes) != 0 ||
            text_file_bytes != expected_file_bytes ||
            memcmp(sha_before_load, text_dataset_sha256, 32) != 0) {
            fprintf(stderr, "[JEPA-V224-TYPED-SFT] AM11M length/header is inconsistent or exceeds L=4096: %s\n",
                    typed_sft_path);
            goto cleanup;
        }
        text_seq_len = text_ds.seq_len - 1u;
        if (!text_ds.n_samples || text_grad_accum > text_ds.n_samples ||
            (size_t)text_grad_accum > SIZE_MAX / (size_t)text_ds.seq_len / sizeof(uint16_t)) {
            fprintf(stderr, "[JEPA-V224-TYPED-SFT] row count/gradient accumulation is invalid\n");
            goto cleanup;
        }
        text_step_ids = (uint16_t *)malloc((size_t)text_grad_accum *
                                           (size_t)text_ds.seq_len * sizeof(uint16_t));
        text_step_mask = (uint8_t *)malloc((size_t)text_grad_accum *
                                           (size_t)text_ds.seq_len);
        if (!text_step_ids || !text_step_mask) goto cleanup;
        text_stride = shard_coprime_stride(text_ds.n_samples);
    } else if (text_grad_accum != 0u || text_loss_scale != 0.0f) {
        return -1;
    }
    if (ama10_jepa_v224_checkpoint_generation_paths_valid(joint_path, source_core_path,
            vision_path, pack_path, filter_path) != 0) {
        fprintf(stderr, "[JEPA-V224-JOINT] unsafe AMJ1 generation destination or source alias: %s\n",
                joint_path);
        goto cleanup;
    }
    signal(SIGINT, on_stop_signal);
    signal(SIGTERM, on_stop_signal);
    ama10_unified_default_cfg(&cfg);
    cfg.batch_size = 1;
    cfg.max_core_len = typed_sft_path ? (int)text_seq_len : (int)AMA10_JEPA_V224_CAPTION_BYTES;
    cfg.max_byte_len = typed_sft_path ? (int)text_seq_len : (int)AMA10_JEPA_V224_CAPTION_BYTES;
    if (ama10_unified_init(&model, &cfg, platform, device) != 0) {
        fprintf(stderr, "[JEPA-V224] unified core init failed on P%d:D%d\n", platform, device);
        goto cleanup;
    }
    model_ready = 1;
    if (ama10_unified_generation_lock_acquire(&model, joint_path) != 0) {
        fprintf(stderr, "[JEPA-V224-JOINT] writer lock is held or stale; refusing recovery/write: %s.lock\n",
                joint_path);
        goto cleanup;
    }
    if (ama10_jepa_v224_open(&sampler, pack_path, seed, &info) != 0 ||
        jepa_v224_prepare_filter_descriptor(filter_path, &info) != 0) {
        fprintf(stderr, "[JEPA-V224] V224 sampler/filter descriptor validation failed\n");
        goto cleanup;
    }
    if (snprintf(source_opt, sizeof(source_opt), "%s.opt", source_core_path) < 0 ||
        strlen(source_core_path) + 5 >= sizeof(source_opt) ||
        snprintf(joint_opt, sizeof(joint_opt), "%s.opt", joint_path) < 0 ||
        strlen(joint_path) + 5 >= sizeof(joint_opt)) goto cleanup;

    if (ama10_unified_checkpoint_recover_generation_owned(&model, joint_path) != 0) {
        fprintf(stderr, "[JEPA-V224-JOINT] candidate has an unrecoverable/incomplete transaction: %s\n", joint_path);
        goto cleanup;
    }
    if (!jepa_v224_path_exists(joint_path) && jepa_v224_path_exists(joint_opt)) {
        fprintf(stderr, "[JEPA-V224-JOINT] orphan optimizer sidecar exists without candidate weights: %s\n", joint_opt);
        goto cleanup;
    }

    fresh = !jepa_v224_path_exists(joint_path);
    if (fresh) {
        if (ama10_unified_source_generation_lock_acquire(&model, source_core_path) != 0) {
            fprintf(stderr, "[JEPA-V224-JOINT] source snapshot lock is held or stale; refusing import: %s.lock\n",
                    source_core_path);
            goto cleanup;
        }
        source_lock_acquired = 1;
        if (strlen(source_opt) >= sizeof(model.opt_offload_path)) goto cleanup;
        memcpy(model.opt_offload_path, source_opt, strlen(source_opt) + 1u);
        int load_rc = ama10_unified_load_readonly(&model, source_core_path);
        if (load_rc != 0 || !model.weights_valid ||
            ama10_unified_acquire_train_resources(&model) != 0 ||
            ama10_unified_checkpoint_generation_verify_readonly(&model, source_core_path) != 0 ||
            ama10_unified_import_source_optimizer(&model, &source_opt8_binding,
                                                   source_opt8_sha256) != 0) {
            fprintf(stderr, "[JEPA-V224-JOINT] source CORE/OPT8 import validation failed; source remains read-only: %s\n",
                    source_core_path);
            goto cleanup;
        }
        model.train_resume.source_opt8_binding = source_opt8_binding;
        memcpy(model.train_resume.source_opt8_sha256, source_opt8_sha256, 32);
        fprintf(stderr, "[JEPA-V224-JOINT] source optimizer binding=%u (0=none,1=OPT9 hash-bound,2=legacy raw shape-only) source_opt8_sha256=%02x%02x%02x%02x...\n",
                source_opt8_binding, source_opt8_sha256[0], source_opt8_sha256[1],
                source_opt8_sha256[2], source_opt8_sha256[3]);
        if (source_opt8_binding == 2u)
            fprintf(stderr, "[JEPA-V224-JOINT] legacy OPT8 import is size/finite-checked only: its bytes carry no checkpoint hash or optimizer step; non-Q8 Adam and stream cursor are fresh.\n");
        if (ama10_unified_enable_jepa_v224_state(&model) != 0) goto cleanup;
        if (jepa_v224_path_exists(candidate_import_path)) {
            if (ama10_jepa_v224_checkpoint_load(candidate_import_path, model.jepa_v224_state,
                    source_core_path, vision_path, pack_path, filter_path) != 0) {
                fprintf(stderr, "[JEPA-V224-JOINT] read-only QCPS import failed source binding: %s\n",
                        candidate_import_path);
                goto cleanup;
            }
        } else {
            if (ama10_jepa_v224_checkpoint_bind_sources(model.jepa_v224_state,
                    source_core_path, vision_path, pack_path, filter_path,
                    AMA10_JEPA_QUERY_SCHEMA_VERSION, AMA10_JEPA_V224_OBJECTIVE_SCHEMA_VERSION,
                    info.caption_filter_version, info.eligible_train_count) != 0) {
                fprintf(stderr, "[JEPA-V224-JOINT] source/data fingerprint binding failed\n");
                goto cleanup;
            }
        }
        if (ama10_unified_source_generation_lock_release(&model) != 0) {
            source_lock_acquired = 0;
            fprintf(stderr, "[JEPA-V224-JOINT] source snapshot lock release failed; inspect the stale lock before retry: %s.lock\n",
                    source_core_path);
            goto cleanup;
        }
        source_lock_acquired = 0;
    } else {
        int saved_mode_allowed;
        if (strlen(joint_opt) >= sizeof(model.opt_offload_path)) goto cleanup;
        memcpy(model.opt_offload_path, joint_opt, strlen(joint_opt) + 1u);
        if (ama10_unified_load(&model, joint_path) != 0 || !model.weights_valid) {
            fprintf(stderr, "[JEPA-V224-JOINT] candidate load failed: %s\n", joint_path);
            goto cleanup;
        }
        saved_mode_allowed = model.train_resume.mode == AMA10_TRAIN_MODE_JEPA_V224 ||
            (typed_sft_path && model.train_resume.mode == AMA10_TRAIN_MODE_JEPA_V224_TYPED_SFT);
        typed_candidate_transition = typed_sft_path &&
            model.train_resume.mode == AMA10_TRAIN_MODE_JEPA_V224;
        if (!saved_mode_allowed ||
            ama10_unified_checkpoint_generation_verify(&model, joint_path) != 0 ||
            ama10_unified_restore_opt_cache(&model) != 0 || !model.jepa_v224_state ||
            model.train_resume.run_step < 0 ||
            fabsf(model.train_resume.peak_lr - learning_rate) > 1.0e-9f ||
            (uint64_t)model.train_resume.run_step != model.jepa_v224_state->optimizer_step) {
            fprintf(stderr, "[JEPA-V224-JOINT] candidate checkpoint is not a valid joint generation: %s\n", joint_path);
            goto cleanup;
        }
        uint64_t saved_step = model.jepa_v224_state->optimizer_step;
        uint64_t saved_position = model.jepa_v224_state->next_train_record;
        uint8_t saved_core_sha[32], saved_vision_sha[32], saved_pack_sha[32], saved_filter_sha[32];
        memcpy(saved_core_sha, model.jepa_v224_state->source_core_sha256, 32);
        memcpy(saved_vision_sha, model.jepa_v224_state->source_vision_sha256, 32);
        memcpy(saved_pack_sha, model.jepa_v224_state->v224_pack_sha256, 32);
        memcpy(saved_filter_sha, model.jepa_v224_state->pair_filter_sha256, 32);
        if (ama10_unified_source_generation_lock_acquire(&model, source_core_path) != 0) {
            fprintf(stderr, "[JEPA-V224-JOINT] source snapshot lock is held or stale; refusing resume binding: %s.lock\n",
                    source_core_path);
            goto cleanup;
        }
        source_lock_acquired = 1;
        if (ama10_jepa_v224_checkpoint_bind_sources(model.jepa_v224_state,
                source_core_path, vision_path, pack_path, filter_path,
                AMA10_JEPA_QUERY_SCHEMA_VERSION, AMA10_JEPA_V224_OBJECTIVE_SCHEMA_VERSION,
                info.caption_filter_version, info.eligible_train_count) != 0 ||
            memcmp(saved_core_sha, model.jepa_v224_state->source_core_sha256, 32) != 0 ||
            memcmp(saved_vision_sha, model.jepa_v224_state->source_vision_sha256, 32) != 0 ||
            memcmp(saved_pack_sha, model.jepa_v224_state->v224_pack_sha256, 32) != 0 ||
            memcmp(saved_filter_sha, model.jepa_v224_state->pair_filter_sha256, 32) != 0 ||
            saved_step != model.jepa_v224_state->optimizer_step ||
            saved_position != model.jepa_v224_state->next_train_record) {
            fprintf(stderr, "[JEPA-V224-JOINT] source/data fingerprint changed since candidate commit\n");
            goto cleanup;
        }
        if (ama10_unified_source_generation_lock_release(&model) != 0) {
            source_lock_acquired = 0;
            fprintf(stderr, "[JEPA-V224-JOINT] source snapshot lock release failed; inspect the stale lock before retry: %s.lock\n",
                    source_core_path);
            goto cleanup;
        }
        source_lock_acquired = 0;
    }
    if (typed_sft_path) {
        jepa_typed_sft_plan_sha256(text_dataset_sha256, model.jepa_v224_state,
            text_seq_len, text_grad_accum, text_loss_scale, text_plan_sha256);
        if (jepa_validate_typed_sft_dataset(&text_ds, text_seq_len,
                text_dataset_sha256, text_plan_sha256) != 0) {
            fprintf(stderr, "[JEPA-V224-TYPED-SFT] typed AM11M IDs/masks failed validation\n");
            goto cleanup;
        }
        if (!fresh && !typed_candidate_transition) {
            if (model.train_resume.mode != AMA10_TRAIN_MODE_JEPA_V224_TYPED_SFT ||
                model.train_resume.sft_mask != 1 ||
                model.train_resume.seq != (int32_t)text_seq_len ||
                model.train_resume.grad_accum != (int32_t)text_grad_accum ||
                model.train_resume.cur_shard < 0 ||
                model.train_resume.byte_offset >= (uint64_t)text_ds.n_samples ||
                memcmp(model.train_resume.shard_data_sha256, text_dataset_sha256, 32) != 0 ||
                memcmp(model.train_resume.training_plan_sha256, text_plan_sha256, 32) != 0) {
                fprintf(stderr, "[JEPA-V224-TYPED-SFT] resumed candidate does not match the exact AM11M data/plan/config\n");
                goto cleanup;
            }
        } else {
            model.train_resume.valid = 1;
            model.train_resume.mode = AMA10_TRAIN_MODE_JEPA_V224_TYPED_SFT;
            model.train_resume.run_step = (int32_t)model.jepa_v224_state->optimizer_step;
            model.train_resume.batch = 1;
            model.train_resume.seq = (int32_t)text_seq_len;
            model.train_resume.grad_accum = (int32_t)text_grad_accum;
            model.train_resume.sft_mask = 1;
            model.train_resume.cur_shard = 0;
            model.train_resume.byte_offset = 0u;
            memcpy(model.train_resume.shard_data_sha256, text_dataset_sha256, 32);
            memcpy(model.train_resume.training_plan_sha256, text_plan_sha256, 32);
        }
    }
    if (!model.weights_valid || !model.jepa_v224_state ||
        ama10_multimodal_v224_teacher_open(&teacher, &model, vision_path) != 0) {
        fprintf(stderr, "[JEPA-V224-JOINT] frozen MMB2 teacher open failed: %s\n", vision_path);
        goto cleanup;
    }
    if (ama10_jepa_v224_train_init(&trainer, &model, model.jepa_v224_state, teacher) != 0) {
        fprintf(stderr, "[JEPA-V224-JOINT] trainer initialization failed\n");
        goto cleanup;
    }
    if (fresh && !jepa_v224_path_exists(candidate_import_path)) {
        if (ama10_jepa_v224_train_init_predictor_from_core_gate_mode(trainer, gate_mode) != 0 ||
            ama10_jepa_v224_train_bind_sampler_cursor(trainer, sampler) != 0) {
            fprintf(stderr, "[JEPA-V224-JOINT] predictor/sampler initialization failed\n");
            goto cleanup;
        }
    } else if (ama10_jepa_v224_train_resume(trainer, sampler) != 0) {
        fprintf(stderr, "[JEPA-V224-JOINT] pair cursor/parameter restore failed\n");
        goto cleanup;
    }
    if (strlen(joint_opt) >= sizeof(model.opt_offload_path)) goto cleanup;
    memcpy(model.opt_offload_path, joint_opt, strlen(joint_opt) + 1u);
    paths.candidate_jvc_path = NULL;
    paths.source_core_core_path = source_core_path;
    paths.source_vision_mmb2_path = vision_path;
    paths.v224_pack_path = pack_path;
    paths.pair_filter_descriptor_path = filter_path;
    adam.learning_rate = learning_rate;
    adam.beta1 = 0.9f;
    adam.beta2 = 0.999f;
    adam.epsilon = 1.0e-8f;
    adam.weight_decay = 0.0f;
    adam.gradient_scale = 1.0f;
    adam.max_grad_norm = 1.0f;
    run_step = model.jepa_v224_state->optimizer_step;
    if (run_step > (uint64_t)INT32_MAX - (uint64_t)steps) {
        fprintf(stderr, "[JEPA-V224-JOINT] QCPS optimizer step exceeds C checkpoint range\n");
        goto cleanup;
    }
    planned_steps = run_step + (uint64_t)steps;
    if (fresh) {
        if (run_step > (uint64_t)INT32_MAX || planned_steps > (uint64_t)INT32_MAX) goto cleanup;
        model.train_resume.valid = 1;
        model.train_resume.mode = typed_sft_path ? AMA10_TRAIN_MODE_JEPA_V224_TYPED_SFT :
                                                  AMA10_TRAIN_MODE_JEPA_V224;
        model.train_resume.run_step = (int32_t)run_step;
        model.train_resume.run_steps = (int32_t)planned_steps;
        model.train_resume.eval_every = 0;
        model.train_resume.save_every = 1;
        model.train_resume.wsd_decay = 0;
        model.train_resume.peak_lr = learning_rate;
        model.train_resume.batch = 1;
        model.train_resume.seq = typed_sft_path ? (int)text_seq_len :
                                                  (int)AMA10_JEPA_V224_CAPTION_BYTES;
        model.train_resume.grad_accum = typed_sft_path ? (int)text_grad_accum : 1;
        model.train_resume.sft_mask = typed_sft_path ? 1 : 0;
        if (!typed_sft_path) model.train_resume.cur_shard = 0;
        model.train_resume.stagnation_evals = 0;
        model.train_resume.byte_offset = typed_sft_path ? 0u :
            model.jepa_v224_state->next_train_record;
        memcpy(model.train_resume.shard_data_sha256, typed_sft_path ?
               text_dataset_sha256 : model.jepa_v224_state->v224_pack_sha256, 32);
        memcpy(model.train_resume.training_plan_sha256, typed_sft_path ?
               text_plan_sha256 : model.jepa_v224_state->pair_filter_sha256, 32);
        if (!model.checkpoint_boundary ||
            ama10_unified_commit_training_checkpoint(&model, joint_path) != 0) {
            fprintf(stderr, "[JEPA-V224-JOINT] initial source-to-candidate generation commit failed: %s\n",
                    joint_path);
            goto cleanup;
        }
        printf("[JEPA-V224-JOINT] initialized recoverable candidate generation step=%llu source_binding=%u path=%s\n",
               (unsigned long long)run_step, source_opt8_binding, joint_path);
    }
    printf("[JEPA-V224-JOINT] %s device=P%d:D%d source(read-only)=%s generation=%s eligible=%u lr=%.3g gate_init=%d teacher=frozen-MMB2\n",
           fresh ? "START" : "RESUME", platform, device, source_core_path, joint_path,
           info.eligible_train_count, learning_rate, (int)gate_mode);
    rc = 0;
    for (int step = 0; step < steps && !g_stop_requested; ++step) {
        ama10_jepa_v224_cursor_t cursor;
        if (ama10_jepa_v224_get_cursor(sampler, &cursor) != 0) { rc = -2; break; }
        if (cursor.position >= cursor.eligible_train_count) {
            if (ama10_jepa_v224_train_reset_epoch(trainer, sampler, cursor.epoch + 1u) != 0) {
                rc = -3; break;
            }
        }
        memset(&metrics, 0, sizeof(metrics));
        int32_t next_step = (int32_t)(model.jepa_v224_state->optimizer_step + 1u);
        int step_rc;
        if (typed_sft_path) {
            ama10_jepa_v224_text_batch_t text_batch;
            uint32_t epoch = (uint32_t)model.train_resume.cur_shard;
            uint32_t row = (uint32_t)model.train_resume.byte_offset;
            uint32_t epoch_before = epoch, row_before = row;
            if (model.train_resume.cur_shard < 0 || row >= text_ds.n_samples) {
                fprintf(stderr, "[JEPA-V224-TYPED-SFT] committed text cursor is out of range\n");
                rc = -5;
                break;
            }
            for (uint32_t micro = 0; micro < text_grad_accum; ++micro) {
                uint32_t src_row = jepa_typed_sft_row_index(epoch, row,
                    text_ds.n_samples, text_stride);
                size_t width = (size_t)text_ds.seq_len;
                memcpy(text_step_ids + (size_t)micro * width,
                       text_ds.input_ids + (size_t)src_row * width,
                       width * sizeof(uint16_t));
                memcpy(text_step_mask + (size_t)micro * width,
                       text_ds.loss_mask + (size_t)src_row * width, width);
                row++;
                if (row == text_ds.n_samples) {
                    row = 0u;
                    if (epoch == (uint32_t)INT32_MAX) {
                        fprintf(stderr, "[JEPA-V224-TYPED-SFT] text epoch cursor overflow\n");
                        rc = -5;
                        break;
                    }
                    epoch++;
                }
            }
            if (rc == -5) break;
            memset(&text_batch, 0, sizeof(text_batch));
            text_batch.input_ids = text_step_ids;
            text_batch.predictor_mask = text_step_mask;
            text_batch.row_count = text_ds.n_samples;
            text_batch.input_width = text_ds.seq_len;
            text_batch.micro_count = text_grad_accum;
            text_batch.epoch_before = epoch_before;
            text_batch.row_before = row_before;
            text_batch.epoch_after = epoch;
            text_batch.row_after = row;
            memcpy(text_batch.dataset_sha256, text_dataset_sha256, 32);
            memcpy(text_batch.plan_sha256, text_plan_sha256, 32);
            text_batch.loss_scale = text_loss_scale;
            step_rc = ama10_jepa_v224_train_step_joint_typed_sft_commit(trainer,
                sampler, &adam, &paths, &text_batch, joint_path, learning_rate,
                next_step, (int32_t)planned_steps, &metrics);
        } else {
            step_rc = ama10_jepa_v224_train_step_joint_commit(trainer, sampler, &adam,
                &paths, joint_path, learning_rate, next_step,
                (int32_t)planned_steps, &metrics);
        }
        if (step_rc != 0) {
            fprintf(stderr, "[JEPA-V224-JOINT] step failure rc=%d; reload last committed generation %s before reuse\n",
                    step_rc, joint_path);
            rc = -4;
            break;
        }
        printf("[JEPA-V224-JOINT] step=%llu optimizer=%llu record=%llu pred=%.7g anti=%.7g "
               "grad=%.7g context_grad=%.7g terminal_grad=%.7g core_opt=%d\n",
               (unsigned long long)model.jepa_v224_state->optimizer_step,
               (unsigned long long)metrics.optimizer_step,
               (unsigned long long)metrics.record_id, metrics.prediction_loss,
               metrics.anti_collapse_loss, metrics.qcps_gradient_global_norm,
               metrics.qcps_context_gradient_l2, metrics.qcps_terminal_state_gradient_l2,
               model.opt_step);
        if (typed_sft_path) {
            printf("[JEPA-V224-TYPED-SFT] step=%llu ce=%.7g lambda=%.5g ga=%u row=%u/%u epoch=%u text_sha256=",
                   (unsigned long long)metrics.optimizer_step, metrics.text_loss,
                   text_loss_scale, text_grad_accum, metrics.text_row_after,
                   text_ds.n_samples, metrics.text_epoch_after);
            print_sha256_hex(text_dataset_sha256);
            printf("\n");
        }
    }
    if (rc == 0 && g_stop_requested)
        printf("[JEPA-V224-JOINT] stopped after committed QCPS step %llu; generation=%s\n",
               (unsigned long long)model.jepa_v224_state->optimizer_step, joint_path);
cleanup:
    if (source_lock_acquired && model_ready) {
        if (ama10_unified_source_generation_lock_release(&model) != 0)
            fprintf(stderr, "[JEPA-V224-JOINT] source snapshot lock cleanup failed; inspect the stale lock: %s.lock\n",
                    source_core_path);
        source_lock_acquired = 0;
    }
    if (trainer) ama10_jepa_v224_train_destroy(&trainer);
    if (teacher) ama10_multimodal_v224_teacher_close(&teacher);
    if (sampler) ama10_jepa_v224_close(&sampler);
    if (model_ready) ama10_unified_destroy(&model);
    free(text_step_ids);
    free(text_step_mask);
    ama10_token_dataset_free(&text_ds);
    return rc;
}

static int run_jepa_v224_train(const char *source_core_path, const char *joint_path,
                               const char *vision_path, const char *pack_path,
                               const char *filter_path, const char *candidate_import_path,
                               uint64_t seed,
                               ama10_jepa_v224_gate_init_mode_t gate_mode,
                               int steps, float learning_rate,
                               int platform, int device) {
    return run_jepa_v224_train_impl(source_core_path, joint_path, vision_path,
        pack_path, filter_path, candidate_import_path, seed, gate_mode, steps,
        learning_rate, NULL, 0.0f, 0u, platform, device);
}

static int run_jepa_v224_typed_sft_train(const char *source_core_path,
                               const char *joint_path, const char *vision_path,
                               const char *pack_path, const char *filter_path,
                               const char *candidate_import_path, uint64_t seed,
                               ama10_jepa_v224_gate_init_mode_t gate_mode,
                               int steps, float learning_rate,
                               const char *typed_sft_path, float text_loss_scale,
                               uint32_t text_grad_accum,
                               int platform, int device) {
    return run_jepa_v224_train_impl(source_core_path, joint_path, vision_path,
        pack_path, filter_path, candidate_import_path, seed, gate_mode, steps,
        learning_rate, typed_sft_path, text_loss_scale, text_grad_accum,
        platform, device);
}

static int run_jepa_v224_c2ev_eval(const char *core_path, const char *vision_path,
                                   const char *c2ev_path, const char *out_dir,
                                   const char *marker_path, const char *prompt,
                                   int max_new_bytes, uint64_t seed,
                                   int sealed_final, int platform, int device) {
    ama10_unified_cfg_t cfg;
    ama10_unified_t model;
    ama10_jepa_v224_eval_options_t options;
    ama10_jepa_v224_eval_report_t report;
    int model_ready = 0, rc = -1;
    memset(&model, 0, sizeof(model));
    memset(&options, 0, sizeof(options));
    memset(&report, 0, sizeof(report));
    ama10_unified_default_cfg(&cfg);
    cfg.batch_size = 1;
    cfg.max_core_len = AMA10_JEPA_V224_CAPTION_BYTES;
    cfg.max_byte_len = AMA10_JEPA_V224_CAPTION_BYTES;
    if (ama10_unified_init(&model, &cfg, platform, device) != 0) {
        fprintf(stderr, "[C2EV-EVAL] unified core init failed on P%d:D%d\n", platform, device);
        goto cleanup;
    }
    model_ready = 1;
    int load_rc = ama10_unified_load_readonly(&model, core_path);
    if (load_rc != 0 || !model.weights_valid) {
        fprintf(stderr, "[C2EV-EVAL] failed to read-only load source core %s rc=%d weights_valid=%d\n",
                core_path, load_rc, model.weights_valid);
        goto cleanup;
    }
    options.c2ev_path = c2ev_path;
    options.mmb2_path = vision_path;
    options.out_dir = out_dir;
    options.one_shot_marker_path = sealed_final ? marker_path : NULL;
    options.split = sealed_final ? AMA10_JEPA_V224_EVAL_SEALED_FINAL : AMA10_JEPA_V224_EVAL_DEV;
    options.prompt_bytes = (const uint8_t *)prompt;
    options.prompt_bytes_len = strlen(prompt);
    options.max_new_bytes = max_new_bytes;
    options.temperature = 0.0f;
    options.seed = seed;
    rc = ama10_jepa_v224_eval_c2ev(&model, &options, &report);
    if (rc == 0) {
        printf("[C2EV-EVAL] PASS split=%s device=P%d:D%d records=%u invalid_utf8=%u bytes=%llu output=%s\n",
               sealed_final ? "sealed_final" : "dev", platform, device,
               report.records_written, report.invalid_utf8_captions,
               (unsigned long long)report.tsv_bytes, report.output_path);
    } else {
        fprintf(stderr, "[C2EV-EVAL] FAIL split=%s rc=%d\n",
                sealed_final ? "sealed_final" : "dev", rc);
    }
cleanup:
    if (model_ready) ama10_unified_destroy(&model);
    return rc == 0 ? 0 : -1;
}

static int path_has_extension_ascii_ci(const char *path, const char *extension) {
    size_t path_bytes, extension_bytes;
    if (!path || !extension) return 0;
    path_bytes = strlen(path);
    extension_bytes = strlen(extension);
    if (path_bytes < extension_bytes) return 0;
    path += path_bytes - extension_bytes;
    for (size_t i = 0; i < extension_bytes; ++i) {
        unsigned char a = (unsigned char)path[i];
        unsigned char b = (unsigned char)extension[i];
        if (a >= 'A' && a <= 'Z') a = (unsigned char)(a - 'A' + 'a');
        if (b >= 'A' && b <= 'Z') b = (unsigned char)(b - 'A' + 'a');
        if (a != b) return 0;
    }
    return 1;
}

static void print_jepa_retrieval_metrics(const char *name,
        const ama10_jepa_v224_retrieval_metrics_t *m) {
    printf("[%s] R1=%.6f CI95=[%.6f,%.6f] R5=%.6f CI95=[%.6f,%.6f] "
           "MRR=%.6f CI95=[%.6f,%.6f]\n", name,
           m->r1, m->r1_ci95_low, m->r1_ci95_high,
           m->r5, m->r5_ci95_low, m->r5_ci95_high,
           m->mrr, m->mrr_ci95_low, m->mrr_ci95_high);
}

static int run_jepa_v224_paired_retrieval_dev(
        const char *checkpoint_path, const char *source_core_path,
        const char *vision_path, const char *pack_path,
        const char *filter_path, const char *c2ev_path,
        uint32_t sample_count, uint64_t seed, int platform, int device) {
    ama10_unified_cfg_t cfg;
    ama10_unified_t model;
    ama10_jepa_v224_checkpoint_state_t external_state, expected_sources;
    ama10_multimodal_v224_teacher_t *teacher = NULL;
    ama10_jepa_v224_train_t *trainer = NULL;
    ama10_jepa_v224_sampler_t *sampler = NULL;
    ama10_jepa_v224_info_t pair_info;
    ama10_jepa_v224_retrieval_options_t options;
    ama10_jepa_v224_paired_retrieval_report_t report;
    int model_ready = 0, external_state_ready = 0, expected_state_ready = 0;
    int source_lock_held = 0, source_is_checkpoint, joint_generation, rc = -1;
    char opt_path[600];
    memset(&model, 0, sizeof(model));
    memset(&external_state, 0, sizeof(external_state));
    memset(&expected_sources, 0, sizeof(expected_sources));
    memset(&pair_info, 0, sizeof(pair_info));
    memset(&options, 0, sizeof(options));
    memset(&report, 0, sizeof(report));
    if (!checkpoint_path || !checkpoint_path[0] || !source_core_path ||
        !source_core_path[0] || !vision_path || !pack_path || !filter_path ||
        !c2ev_path || sample_count > 2000u ||
        (sample_count != 0u && sample_count < 16u)) return -1;
    joint_generation = path_has_extension_ascii_ci(checkpoint_path, ".amj1");
    source_is_checkpoint = strcmp(source_core_path, checkpoint_path) == 0;
    ama10_unified_default_cfg(&cfg);
    cfg.batch_size = 1;
    cfg.max_core_len = AMA10_JEPA_V224_READONLY_MAX_CAPTION_BYTES;
    cfg.max_byte_len = AMA10_JEPA_V224_READONLY_MAX_CAPTION_BYTES;
    if (ama10_unified_init(&model, &cfg, platform, device) != 0) {
        fprintf(stderr, "[JEPA-RETRIEVAL] unified core init failed on P%d:D%d\n",
                platform, device);
        goto cleanup;
    }
    model_ready = 1;
    if (ama10_jepa_v224_open(&sampler, pack_path, seed, &pair_info) != 0 ||
        jepa_v224_prepare_filter_descriptor(filter_path, &pair_info) != 0 ||
        pair_info.eligible_train_count == 0 ||
        ama10_jepa_v224_checkpoint_state_init(&expected_sources) != 0) {
        fprintf(stderr, "[JEPA-RETRIEVAL] source-bound train pack validation failed\n");
        goto cleanup;
    }
    expected_state_ready = 1;
    if (ama10_unified_source_generation_lock_acquire(&model, source_core_path) != 0) {
        fprintf(stderr, "[JEPA-RETRIEVAL] source checkpoint lease is held or stale: %s.lock\n",
                source_core_path);
        goto cleanup;
    }
    source_lock_held = 1;
    if (ama10_jepa_v224_checkpoint_bind_sources(&expected_sources,
            source_core_path, vision_path, pack_path, filter_path,
            AMA10_JEPA_QUERY_SCHEMA_VERSION,
            AMA10_JEPA_V224_OBJECTIVE_SCHEMA_VERSION,
            pair_info.caption_filter_version,
            pair_info.eligible_train_count) != 0) {
        fprintf(stderr, "[JEPA-RETRIEVAL] current source fingerprint computation failed\n");
        goto cleanup;
    }
    if (joint_generation || !source_is_checkpoint) {
        if (ama10_unified_source_generation_lock_release(&model) != 0) {
            source_lock_held = 0;
            fprintf(stderr, "[JEPA-RETRIEVAL] source checkpoint lease release failed\n");
            goto cleanup;
        }
        source_lock_held = 0;
    }
    if (joint_generation) {
        if (ama10_jepa_v224_checkpoint_state_init(&external_state) != 0) {
            fprintf(stderr, "[JEPA-RETRIEVAL] candidate state allocation failed\n");
            goto cleanup;
        }
        external_state_ready = 1;
        model.jepa_v224_state = &external_state;
        model.jepa_v224_state_owned = 0;
        int opt_path_bytes = snprintf(opt_path, sizeof(opt_path), "%s.opt",
                                      checkpoint_path);
        if (opt_path_bytes < 0 || (size_t)opt_path_bytes >= sizeof(opt_path) ||
            (size_t)opt_path_bytes >= sizeof(model.opt_offload_path)) {
            fprintf(stderr, "[JEPA-RETRIEVAL] candidate optimizer path is too long\n");
            goto cleanup;
        }
        memcpy(model.opt_offload_path, opt_path, (size_t)opt_path_bytes + 1u);
    }
    if (!source_lock_held) {
        if (ama10_unified_source_generation_lock_acquire(&model, checkpoint_path) != 0) {
            fprintf(stderr, "[JEPA-RETRIEVAL] checkpoint snapshot lease is held or stale: %s.lock\n",
                    checkpoint_path);
            goto cleanup;
        }
        source_lock_held = 1;
    }
    {
        int load_rc = ama10_unified_load_readonly(&model, checkpoint_path);
        if (load_rc != 0 || !model.weights_valid ||
            ama10_unified_acquire_train_resources(&model) != 0 ||
            ama10_unified_checkpoint_generation_verify_readonly(&model,
                                                                 checkpoint_path) != 0) {
            fprintf(stderr, "[JEPA-RETRIEVAL] read-only checkpoint validation failed path=%s rc=%d\n",
                    checkpoint_path, load_rc);
            goto cleanup;
        }
        if (joint_generation && ama10_unified_restore_opt_cache(&model) != 0) {
            fprintf(stderr, "[JEPA-RETRIEVAL] AMJ1 OPT9/QCPS state restore failed path=%s\n",
                    checkpoint_path);
            goto cleanup;
        }
    }
    if (joint_generation) {
        if (!model.jepa_v224_state || !model.jepa_v224_state->sources_bound ||
            model.jepa_v224_state->query_schema_version != AMA10_JEPA_QUERY_SCHEMA_VERSION ||
            model.jepa_v224_state->objective_schema_version != AMA10_JEPA_V224_OBJECTIVE_SCHEMA_VERSION ||
            model.jepa_v224_state->pair_filter_version != pair_info.caption_filter_version ||
            model.jepa_v224_state->train_record_count != pair_info.eligible_train_count ||
            memcmp(model.jepa_v224_state->source_core_sha256,
                   expected_sources.source_core_sha256, 32) != 0 ||
            memcmp(model.jepa_v224_state->source_vision_sha256,
                   expected_sources.source_vision_sha256, 32) != 0 ||
            memcmp(model.jepa_v224_state->v224_pack_sha256,
                   expected_sources.v224_pack_sha256, 32) != 0 ||
            memcmp(model.jepa_v224_state->pair_filter_sha256,
                   expected_sources.pair_filter_sha256, 32) != 0) {
            fprintf(stderr, "[JEPA-RETRIEVAL] candidate source/data binding differs from requested assets\n");
            goto cleanup;
        }
    } else if (ama10_unified_enable_jepa_v224_state(&model) != 0) {
        fprintf(stderr, "[JEPA-RETRIEVAL] baseline predictor state allocation failed\n");
        goto cleanup;
    }
    if (ama10_unified_source_generation_lock_release(&model) != 0) {
        source_lock_held = 0;
        fprintf(stderr, "[JEPA-RETRIEVAL] checkpoint snapshot lease release failed\n");
        goto cleanup;
    }
    source_lock_held = 0;
    if (ama10_multimodal_v224_teacher_open(&teacher, &model, vision_path) != 0 ||
        ama10_jepa_v224_train_init(&trainer, &model, model.jepa_v224_state,
                                   teacher) != 0) {
        fprintf(stderr, "[JEPA-RETRIEVAL] frozen teacher/trainer initialization failed\n");
        goto cleanup;
    }
    if (!joint_generation &&
        ama10_jepa_v224_train_init_predictor_from_core_gate_mode(
            trainer, AMA10_JEPA_V224_GATE_INIT_DIRECT_RAW_HYPOTHESIS) != 0) {
        fprintf(stderr, "[JEPA-RETRIEVAL] deterministic baseline predictor initialization failed\n");
        goto cleanup;
    }
    options.sample_count = sample_count;
    if (ama10_jepa_v224_eval_paired_retrieval_dev(trainer, c2ev_path,
                                                  &options, &report) != 0) {
        fprintf(stderr, "[JEPA-RETRIEVAL] paired DEV retrieval failed\n");
        goto cleanup;
    }
    printf("[JEPA-RETRIEVAL] PASS candidate=%s device=P%d:D%d samples=%u/%u "
           "context=%u payload_bytes=%llu payload_sha256=%s source_binding=%s "
           "optimizer_step=%llu bootstrap=%u seed=%llu permutation=%u seed=%llu\n",
           checkpoint_path, platform, device, report.sampled_image_count,
           report.dev_record_count, report.effective_context_bytes,
           (unsigned long long)report.dev_payload_bytes,
           report.dev_payload_sha256, joint_generation ? "AMJ1" : "baseline-init",
           (unsigned long long)(model.jepa_v224_state ?
               model.jepa_v224_state->optimizer_step : 0u),
           report.bootstrap_replicates, (unsigned long long)report.bootstrap_seed,
           report.permutation_replicates, (unsigned long long)report.permutation_seed);
    if (!report.query_sensitivity_valid) goto cleanup;
    printf("[JEPA-RETRIEVAL-SOURCE] core=");
    print_sha256_hex(expected_sources.source_core_sha256);
    printf(" vision="); print_sha256_hex(expected_sources.source_vision_sha256);
    printf(" v224="); print_sha256_hex(expected_sources.v224_pack_sha256);
    printf(" filter="); print_sha256_hex(expected_sources.pair_filter_sha256);
    printf(" eligible_train=%u filter_version=%u\n",
           pair_info.eligible_train_count, pair_info.caption_filter_version);
    printf("[JEPA-QUERY-SENSITIVITY] query_position_rms=%.7g prediction_rms=%.7g "
           "ratio=%.7g max_abs_from_position_mean=%.7g\n",
           report.query_sensitivity.query_position_rms,
           report.query_sensitivity.prediction_rms,
           report.query_sensitivity.query_position_rms_ratio,
           report.query_sensitivity.max_abs_from_position_mean);
    print_jepa_retrieval_metrics("JEPA-TEXT-TO-IMAGE", &report.text_to_image);
    print_jepa_retrieval_metrics("JEPA-IMAGE-TO-TEXT-TRANSPOSE", &report.image_to_text);
    printf("[JEPA-PERMUTATION-NULL] T2I-R1=%.6f[%.6f,%.6f] "
           "R5=%.6f[%.6f,%.6f] MRR=%.6f[%.6f,%.6f] "
           "I2T-R1=%.6f[%.6f,%.6f] R5=%.6f[%.6f,%.6f] "
           "MRR=%.6f[%.6f,%.6f]\n",
           report.random_text_to_image.r1_mean,
           report.random_text_to_image.r1_p2_5,
           report.random_text_to_image.r1_p97_5,
           report.random_text_to_image.r5_mean,
           report.random_text_to_image.r5_p2_5,
           report.random_text_to_image.r5_p97_5,
           report.random_text_to_image.mrr_mean,
           report.random_text_to_image.mrr_p2_5,
           report.random_text_to_image.mrr_p97_5,
           report.random_image_to_text.r1_mean,
           report.random_image_to_text.r1_p2_5,
           report.random_image_to_text.r1_p97_5,
           report.random_image_to_text.r5_mean,
           report.random_image_to_text.r5_p2_5,
           report.random_image_to_text.r5_p97_5,
           report.random_image_to_text.mrr_mean,
           report.random_image_to_text.mrr_p2_5,
           report.random_image_to_text.mrr_p97_5);
    printf("[JEPA-LATENT-PRED] norm=%.6g sd=%.6g centered_var=%.6g "
           "mean_coord_var=%.6g effective_rank_pr=%.6g cosine=%.6g sd=%.6g "
           "patch_dispersion=%.6g sd=%.6g\n",
           report.predicted_image_latent.norm_mean,
           report.predicted_image_latent.norm_sd,
           report.predicted_image_latent.total_centered_variance,
           report.predicted_image_latent.mean_coordinate_variance,
           report.predicted_image_latent.effective_rank_pr,
           report.predicted_image_latent.pairwise_cosine_mean,
           report.predicted_image_latent.pairwise_cosine_sd,
           report.predicted_image_latent.patch_dispersion_mean,
           report.predicted_image_latent.patch_dispersion_sd);
    printf("[JEPA-RETRIEVAL-INPUTS] refs_per_image=%u..%u all_caption_bytes=%u..%u "
           "selected_caption_bytes=%u..%u all_over_context=%u selected_over_context=%u\n",
           report.dev_ref_count_min, report.dev_ref_count_max,
           report.all_ref_caption_bytes_min, report.all_ref_caption_bytes_max,
           report.selected_caption_bytes_min, report.selected_caption_bytes_max,
           report.all_ref_captions_over_context,
           report.selected_captions_over_context);
    printf("[JEPA-LATENT-TEACHER] norm=%.6g sd=%.6g centered_var=%.6g "
           "mean_coord_var=%.6g effective_rank_pr=%.6g cosine=%.6g sd=%.6g "
           "patch_dispersion=%.6g sd=%.6g\n",
           report.image_teacher_latent.norm_mean,
           report.image_teacher_latent.norm_sd,
           report.image_teacher_latent.total_centered_variance,
           report.image_teacher_latent.mean_coordinate_variance,
           report.image_teacher_latent.effective_rank_pr,
           report.image_teacher_latent.pairwise_cosine_mean,
           report.image_teacher_latent.pairwise_cosine_sd,
           report.image_teacher_latent.patch_dispersion_mean,
           report.image_teacher_latent.patch_dispersion_sd);
    rc = 0;
cleanup:
    if (source_lock_held && model_ready &&
        ama10_unified_source_generation_lock_release(&model) != 0)
        fprintf(stderr, "[JEPA-RETRIEVAL] snapshot lease cleanup failed; inspect checkpoint .lock\n");
    if (trainer) ama10_jepa_v224_train_destroy(&trainer);
    if (teacher) ama10_multimodal_v224_teacher_close(&teacher);
    if (sampler) ama10_jepa_v224_close(&sampler);
    if (model_ready) ama10_unified_destroy(&model);
    if (external_state_ready)
        ama10_jepa_v224_checkpoint_state_free(&external_state);
    if (expected_state_ready)
        ama10_jepa_v224_checkpoint_state_free(&expected_sources);
    return rc;
}

int main(int argc, char **argv) {
    int mode_list = 0, mode_bgemm = 0, mode_bstep = 0, mode_upload_selftest = 0, mode_jepa_selftest = 0, mode_jepa_query_selftest = 0, mode_jepa_v224_pair_selftest = 0, mode_jepa_objective_selftest = 0, mode_jepa_qcps_selftest = 0, mode_jepa_checkpoint_selftest = 0, mode_generation_lock_selftest = 0, mode_jepa_v224_train_selftest = 0, mode_jepa_joint_stage_selftest = 0, mode_jepa_v224_eval_selftest = 0, mode_jepa_v224_eval_dev = 0, mode_jepa_v224_eval_final = 0, mode_jepa_v224_retrieval_dev = 0, mode_jepa_v224_dry = 0, mode_train_jepa_v224 = 0, mode_selftest = 0, mode_pareto = 0, mode_train = 0, mode_mm = 0, mode_train_mm = 0, mode_chat = 0, mode_chat_tool_loop_selftest = 0;
    int mode_typed_sft_selftest = 0, mode_prepare_typed_sft = 0;
    int mode_core_schema_selftest = 0;
    int mode_core_dynamic_cells_selftest = 0;
    int mode_core_predictive_trace_selftest = 0;
    int mode_core_dynamic_decoder_selftest = 0;
    int mode_core_graph_selftest = 0;
    int mode_core_dynamics_selftest = 0;
    int mode_core_ctc_selftest = 0;
    int mode_core_istft_selftest = 0;
    int mode_core_position_basis_selftest = 0;
    int mode_core_step_update = 0;
    int mode_core_train_stream_selftest = 0;
    const char *core_train_stream_path = NULL;
    uint64_t core_train_stream_records = 64u;
    int mode_core_dynamic_text_step = 0;
    int mode_core_dynamic_text_stream_step = 0;
    int mode_core_dynamic_generate = 0;
    const char *core_dynamic_text_train_path = NULL;
    const char *core_dynamic_text_seed = AMA10_CORE_INITIAL_SEED;
    const char *core_dynamic_text_candidate =
        "runs/p4_warehouse/checkpoints/ama10_core_dynamic_vocab_sft_step000001.ama";
    uint32_t core_dynamic_text_events = 512u;
    uint32_t core_dynamic_text_chunk = 32u;
    float core_dynamic_text_lr = 1.0e-5f;
    float core_dynamic_text_rate = 3.0e-2f;
    float core_dynamic_text_span = 4.5f;
    float core_dynamic_jepa_variance_floor = 2.0e-2f;
    float core_dynamic_jepa_prediction_variance = 1.0f;
    float core_dynamic_jepa_contrastive = 1.0e-1f;
    float core_dynamic_jepa_temperature = 2.0e-1f;
    uint32_t core_dynamic_text_segment_cells = 4096u;
    uint32_t core_dynamic_text_bptt_chunk = 32u;
    uint64_t core_dynamic_text_max_cells = 200000u;
    const char *core_dynamic_text_stream_candidate =
        "runs/p4_warehouse/checkpoints/candidate.ama";
    const char *core_dynamic_generate_checkpoint =
        AMA10_CORE_INITIAL_SEED;
    const char *core_dynamic_prompt =
        "Explain a reliable way to debug a program that produces inconsistent results.";
    uint32_t core_dynamic_max_new = 256u;
    int mode_core_generate = 0;
    const char *core_generate_checkpoint = NULL;
    const char *core_generate_prompt = NULL;
    uint32_t core_generate_max_new = 128u;
    const char *core_step_checkpoint = NULL;
    const char *core_step_target_checkpoint = NULL;
    const char *core_step_candidate = NULL;
    const char *core_step_resume_state = NULL;
    const char *core_step_plan = "asr";
    uint32_t core_step_sequence = 4096u;
    uint32_t core_step_chunk = 32u;
    uint32_t core_step_count = 1u;
    uint64_t core_step_seed = UINT64_C(0x2026121701);
    float core_step_lr = 1.0e-5f;
    float core_step_weight_decay = 1.0e-2f;
    float core_step_target_beta = 0.99f;
    float core_step_task_weight = 1.0f;
    int mode_core_project_selftest = 0;
    int mode_core_objective_selftest = 0;
    int mode_core_predictor_selftest = 0;
    int mode_core_residual_vjp_selftest = 0;
    int mode_core_synaptic_vjp_selftest = 0;
    int mode_core_input_projection_vjp_selftest = 0;
    int mode_core_branch_optimizer_selftest = 0;
    int mode_core_candidate_selftest = 0;
    int mode_core_vision_pairs_selftest = 0;
    int mode_core_event_tape_selftest = 0;
    const char *core_project_path = AMA10_CORE_INITIAL_SEED;
    int mode_core_init_checkpoint = 0;
    const char *core_init_path = NULL;
    uint64_t core_init_seed = UINT64_C(0x20261216);
    int mode_core_load_checkpoint = 0;
    const char *core_load_path = AMA10_CORE_INITIAL_SEED;
    int mode_core_layer_selftest = 0;
    const char *core_layer_path = AMA10_CORE_INITIAL_SEED;
    int mode_core_stack_selftest = 0;
    const char *core_stack_path = AMA10_CORE_INITIAL_SEED;
    const char *core_sequence_scan_path = NULL;
    int mode_core_vision_batch_smoke = 0;
    int mode_core_vision_predictor_step = 0;
    int mode_core_vision_predictor_train = 0;
    int mode_core_vision_branch_train = 0;
    int mode_core_c2ev_eval_dev = 0;
    int mode_core_vision_heldout_eval = 0;
    uint32_t core_predictor_steps = 8u;
    uint32_t core_branch_batch = 2u;
    uint64_t core_training_seed = UINT64_C(0x2026121601);
    float core_predictor_variance_weight =
        AMA10_CORE_PREDICTOR_VARIANCE_MATCH_WEIGHT;
    float core_relational_weight = 0.0f;
    float core_relational_temperature = 0.2f;
    float core_branch_lr = 1.0e-5f;
    float core_branch_weight_decay = 1.0e-2f;
    const char *core_candidate_out = NULL;
    const char *core_eval_candidate = "runs/p4_warehouse/checkpoints/image_jepa_train.ama";
    const char *core_filter_manifest = "runs/multimodal_prod/vision_flickr224.jepa-filter-v1.json";
    const char *core_heldout_manifest = "runs/multimodal_prod/vision_caption_expansion.json";
    const char *core_vision_pack = "runs/multimodal_prod/vision_flickr224.bin";
    const char *core_vision_checkpoint = "runs/p4_warehouse/checkpoints/core_vision_seed.ama";
    const char *core_vision_target_checkpoint = NULL;
    const char *core_c2ev_pack = "runs/multimodal_prod/coco_blind_v3.c2ev";
    const char *core_c2ev_target_checkpoint = NULL;
    uint32_t core_c2ev_sample_count = 32u;
    uint64_t core_c2ev_sample_seed = UINT64_C(0x2026121701);
    int mode_train_jepa_v224_typed_sft = 0;
    const char *typed_sft_input = NULL, *typed_sft_output = NULL;
    const char *typed_sft_dataset = "runs/p4_warehouse/shards_sft/sft_c001_typed_l4096.am11m";
    const char *jepa_typed_sft_joint_ckpt = "runs/p4_warehouse/checkpoints/joint_sft_candidate.amj1";
    float jepa_text_loss_scale = 1.0f;
    int jepa_text_grad_accum = 6;
    const char *gen_prompt = NULL, *mig_src = NULL, *mig_dst = NULL, *sys_prompt = NULL;
    const char *see_img = NULL, *see_prompt = NULL, *listen_wav = NULL, *speak_txt = NULL, *wav_out = "runs/multimodal_eval/ama10_speak.wav";
    const char *imagine_prompt = NULL, *img_out = "runs/multimodal_eval/ama10_imagine.ppm";
    const char *jepa_v224_pack = "runs/multimodal_prod/vision_flickr224.bin";
    const char *jepa_v224_vision = "runs/p4_warehouse/checkpoints/multimodal_checkpoint.mmb2";
    const char *jepa_v224_candidate = "runs/p4_warehouse/checkpoints/image_jepa_candidate.jvc";
    const char *jepa_v224_joint_ckpt = "runs/p4_warehouse/checkpoints/joint_candidate.amj1";
    const char *jepa_source_core = NULL;
    const char *jepa_v224_filter = "runs/multimodal_prod/vision_flickr224.jepa-filter-v1.json";
    const char *jepa_c2ev_pack = "runs/multimodal_prod/coco_blind_v3.c2ev";
    const char *jepa_eval_out = "runs/multimodal_eval";
    const char *jepa_eval_marker = "runs/multimodal_eval/coco_final.used";
    const char *jepa_eval_prompt = AMA10_JEPA_V224_C2EV_CANONICAL_PROMPT;
    float cfg_scale = 4.5f;
    uint64_t gen_seed = 0x2026121599ULL;
    uint64_t jepa_seed = 0x2026121601ULL;
    float jepa_lr = 1.0e-4f;
    ama10_jepa_v224_gate_init_mode_t jepa_gate_mode = AMA10_JEPA_V224_GATE_INIT_DIRECT_RAW_HYPOTHESIS;
    int plat = -1, dev = -1;
    const char *ckpt = "runs/p4_warehouse/checkpoints/candidate.ama";
    const char *shard_dir = "runs/p4_warehouse/shards_v3";
    int batch = 6, seq = 1024, ga = 4, steps = 200, eval_every = 100, save_every = 1000, mm_epochs = 6, unfreeze_core = 0, wsd_decay = 0;
    int jepa_retrieval_samples = 256;
    int sft_mask = 0, start_shard = -1, max_new = 0, quant_bits = 16;
    float lr = 3.0e-4f, vram_cap = 0.85f, temp = 0.60f, top_p = 0.90f;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--list-devices") == 0) mode_list = 1;
        else if (strcmp(argv[i], "--bench-gemm") == 0) mode_bgemm = 1;
        else if (strcmp(argv[i], "--bench-step") == 0) mode_bstep = 1;
        else if (strcmp(argv[i], "--upload-self-test") == 0) mode_upload_selftest = 1;
        else if (strcmp(argv[i], "--jepa-seq-self-test") == 0) mode_jepa_selftest = 1;
        else if (strcmp(argv[i], "--jepa-query-self-test") == 0) mode_jepa_query_selftest = 1;
        else if (strcmp(argv[i], "--jepa-v224-pair-self-test") == 0) mode_jepa_v224_pair_selftest = 1;
        else if (strcmp(argv[i], "--jepa-objective-self-test") == 0) mode_jepa_objective_selftest = 1;
        else if (strcmp(argv[i], "--jepa-qcps-self-test") == 0) mode_jepa_qcps_selftest = 1;
        else if (strcmp(argv[i], "--jepa-checkpoint-self-test") == 0) mode_jepa_checkpoint_selftest = 1;
        else if (strcmp(argv[i], "--generation-lock-self-test") == 0) mode_generation_lock_selftest = 1;
        else if (strcmp(argv[i], "--jepa-v224-train-self-test") == 0) mode_jepa_v224_train_selftest = 1;
        else if (strcmp(argv[i], "--jepa-joint-stage-self-test") == 0) mode_jepa_joint_stage_selftest = 1;
        else if (strcmp(argv[i], "--jepa-v224-eval-self-test") == 0) mode_jepa_v224_eval_selftest = 1;
        else if (strcmp(argv[i], "--jepa-v224-eval-dev") == 0) mode_jepa_v224_eval_dev = 1;
        else if (strcmp(argv[i], "--jepa-v224-eval-final") == 0) mode_jepa_v224_eval_final = 1;
        else if (strcmp(argv[i], "--jepa-v224-retrieval-dev") == 0) mode_jepa_v224_retrieval_dev = 1;
        else if (strcmp(argv[i], "--jepa-v224-dry-step") == 0) mode_jepa_v224_dry = 1;
        else if (strcmp(argv[i], "--train-jepa-v224") == 0) mode_train_jepa_v224 = 1;
        else if (strcmp(argv[i], "--train-jepa-v224-sft") == 0) mode_train_jepa_v224_typed_sft = 1;
        else if (strcmp(argv[i], "--typed-sft-dataset") == 0 && i + 1 < argc) typed_sft_dataset = argv[++i];
        else if (strcmp(argv[i], "--jepa-typed-sft-ckpt") == 0 && i + 1 < argc) jepa_typed_sft_joint_ckpt = argv[++i];
        else if (strcmp(argv[i], "--jepa-text-scale") == 0 && i + 1 < argc) jepa_text_loss_scale = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--jepa-text-ga") == 0 && i + 1 < argc) jepa_text_grad_accum = atoi(argv[++i]);
        else if (strcmp(argv[i], "--typed-sft-self-test") == 0) mode_typed_sft_selftest = 1;
        else if (strcmp(argv[i], "--core-schema-self-test") == 0) mode_core_schema_selftest = 1;
        else if (strcmp(argv[i], "--core-dynamic-cells-self-test") == 0) mode_core_dynamic_cells_selftest = 1;
        else if (strcmp(argv[i], "--core-predictive-trace-self-test") == 0) mode_core_predictive_trace_selftest = 1;
        else if (strcmp(argv[i], "--core-dynamic-decoder-self-test") == 0) mode_core_dynamic_decoder_selftest = 1;
        else if (strcmp(argv[i], "--core-graph-self-test") == 0) mode_core_graph_selftest = 1;
        else if (strcmp(argv[i], "--core-dynamics-self-test") == 0) mode_core_dynamics_selftest = 1;
        else if (strcmp(argv[i], "--core-ctc-self-test") == 0) mode_core_ctc_selftest = 1;
        else if (strcmp(argv[i], "--core-istft-self-test") == 0) mode_core_istft_selftest = 1;
        else if (strcmp(argv[i], "--core-position-basis-self-test") == 0) mode_core_position_basis_selftest = 1;
        else if (strcmp(argv[i], "--core-step-update") == 0) mode_core_step_update = 1;
        else if (strcmp(argv[i], "--core-train-stream-self-test") == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "--core-train-stream-self-test requires a PATH.\n");
                return -2;
            }
            mode_core_train_stream_selftest = 1;
            core_train_stream_path = argv[++i];
            if (i + 1 < argc && (argv[i + 1][0] != '-' ||
                (argv[i + 1][0] == '-' && argv[i + 1][1] >= '0' &&
                 argv[i + 1][1] <= '9'))) {
                char *end = NULL;
                unsigned long long value;
                const char *count_arg = argv[++i];
                errno = 0;
                value = strtoull(count_arg, &end, 10);
                if (errno == ERANGE || end == count_arg || *end != '\0' ||
                    count_arg[0] == '-') {
                    fprintf(stderr, "invalid --core-train-stream-self-test COUNT (use 0 or a positive integer)\n");
                    return -2;
                }
                core_train_stream_records = (uint64_t)value;
            }
        }
        else if (strcmp(argv[i], "--core-dynamic-text-step") == 0) {
            fprintf(stderr, "Use --core-dynamic-text-stream-step for schema-7 training with the complete cell/page/memory/JEPA graph.\n");
            return -2;
        }
        else if (strcmp(argv[i], "--core-dynamic-text-stream-step") == 0)
            mode_core_dynamic_text_stream_step = 1;
        else if (strcmp(argv[i], "--core-dynamic-text-train") == 0 && i + 1 < argc)
            core_dynamic_text_train_path = argv[++i];
        else if (strcmp(argv[i], "--core-dynamic-text-seed") == 0 && i + 1 < argc)
            core_dynamic_text_seed = argv[++i];
        else if (strcmp(argv[i], "--core-dynamic-text-candidate") == 0 && i + 1 < argc)
            core_dynamic_text_candidate = argv[++i];
        else if (strcmp(argv[i], "--core-dynamic-text-events") == 0 && i + 1 < argc) {
            unsigned long value = strtoul(argv[++i], NULL, 10);
            if (value < 2ul || value > 512ul) {
                fprintf(stderr, "invalid --core-dynamic-text-events (use 2..512)\n");
                return -2;
            }
            core_dynamic_text_events = (uint32_t)value;
        }
        else if (strcmp(argv[i], "--core-dynamic-text-chunk") == 0 && i + 1 < argc) {
            unsigned long value = strtoul(argv[++i], NULL, 10);
            if (value == 0ul || value > 512ul) {
                fprintf(stderr, "invalid --core-dynamic-text-chunk (use 1..512)\n");
                return -2;
            }
            core_dynamic_text_chunk = (uint32_t)value;
        }
        else if (strcmp(argv[i], "--core-dynamic-text-lr") == 0 && i + 1 < argc) {
            double value = strtod(argv[++i], NULL);
            if (!isfinite(value) || value <= 0.0 || value > 1.0) {
                fprintf(stderr, "invalid --core-dynamic-text-lr (use (0,1])\n");
                return -2;
            }
            core_dynamic_text_lr = (float)value;
        }
        else if (strcmp(argv[i], "--core-dynamic-text-rate") == 0 && i + 1 < argc) {
            double value = strtod(argv[++i], NULL);
            if (!isfinite(value) || value < 0.0 || value > 100.0) {
                fprintf(stderr, "invalid --core-dynamic-text-rate (use 0..100)\n");
                return -2;
            }
            core_dynamic_text_rate = (float)value;
        }
        else if (strcmp(argv[i], "--core-dynamic-text-span") == 0 && i + 1 < argc) {
            double value = strtod(argv[++i], NULL);
            if (!isfinite(value) || value <= 1.0 || value > 1048576.0) {
                fprintf(stderr, "invalid --core-dynamic-text-span (use (1,1048576])\n");
                return -2;
            }
            core_dynamic_text_span = (float)value;
        }
        else if (strcmp(argv[i], "--core-dynamic-text-jepa-variance-floor") == 0 && i + 1 < argc) {
            double value = strtod(argv[++i], NULL);
            if (!isfinite(value) || value < 0.0 || value > 10.0) {
                fprintf(stderr, "invalid --core-dynamic-text-jepa-variance-floor (use 0..10)\n");
                return -2;
            }
            core_dynamic_jepa_variance_floor = (float)value;
        }
        else if (strcmp(argv[i], "--core-dynamic-text-jepa-prediction-variance") == 0 && i + 1 < argc) {
            double value = strtod(argv[++i], NULL);
            if (!isfinite(value) || value < 0.0 || value > 100.0) {
                fprintf(stderr, "invalid --core-dynamic-text-jepa-prediction-variance (use 0..100)\n");
                return -2;
            }
            core_dynamic_jepa_prediction_variance = (float)value;
        }
        else if (strcmp(argv[i], "--core-dynamic-text-jepa-contrastive") == 0 && i + 1 < argc) {
            double value = strtod(argv[++i], NULL);
            if (!isfinite(value) || value < 0.0 || value > 100.0) {
                fprintf(stderr, "invalid --core-dynamic-text-jepa-contrastive (use 0..100)\n");
                return -2;
            }
            core_dynamic_jepa_contrastive = (float)value;
        }
        else if (strcmp(argv[i], "--core-dynamic-text-jepa-temperature") == 0 && i + 1 < argc) {
            double value = strtod(argv[++i], NULL);
            if (!isfinite(value) || value <= 0.0 || value > 100.0) {
                fprintf(stderr, "invalid --core-dynamic-text-jepa-temperature (use (0,100])\n");
                return -2;
            }
            core_dynamic_jepa_temperature = (float)value;
        }
        else if (strcmp(argv[i], "--core-dynamic-text-stream-candidate") == 0 && i + 1 < argc)
            core_dynamic_text_stream_candidate = argv[++i];
        else if (strcmp(argv[i], "--core-dynamic-text-segment-cells") == 0 && i + 1 < argc) {
            char *end = NULL;
            unsigned long value = strtoul(argv[++i], &end, 10);
            if (!end || end == argv[i] || *end != '\0' || value < 16ul ||
                value > AMA10_CORE_STREAM_BPTT_MAX_SEGMENT_CELLS) {
                fprintf(stderr, "invalid --core-dynamic-text-segment-cells (use 16..4096)\n");
                return -2;
            }
            core_dynamic_text_segment_cells = (uint32_t)value;
        }
        else if (strcmp(argv[i], "--core-dynamic-text-max-cells") == 0 && i + 1 < argc) {
            char *end = NULL;
            unsigned long long value = strtoull(argv[++i], &end, 10);
            if (!end || end == argv[i] || *end != '\0' || value < 2ull ||
                value > AMA10_CORE_DYNAMIC_TEXT_STREAM_POSITION_LIMIT) {
                fprintf(stderr, "invalid --core-dynamic-text-max-cells (use 2..16777216)\n");
                return -2;
            }
            core_dynamic_text_max_cells = (uint64_t)value;
        }
        else if (strcmp(argv[i], "--core-dynamic-text-bptt-chunk") == 0 && i + 1 < argc) {
            char *end = NULL;
            unsigned long value = strtoul(argv[++i], &end, 10);
            if (!end || end == argv[i] || *end != '\0' || value == 0ul ||
                value > AMA10_CORE_STREAM_BPTT_MAX_SEGMENT_CELLS) {
                fprintf(stderr, "invalid --core-dynamic-text-bptt-chunk (use 1..4096)\n");
                return -2;
            }
            core_dynamic_text_bptt_chunk = (uint32_t)value;
        }
        else if (strcmp(argv[i], "--core-dynamic-generate") == 0)
            mode_core_dynamic_generate = 1;
        else if (strcmp(argv[i], "--core-dynamic-generate-checkpoint") == 0 && i + 1 < argc)
            core_dynamic_generate_checkpoint = argv[++i];
        else if (strcmp(argv[i], "--core-dynamic-prompt") == 0 && i + 1 < argc)
            core_dynamic_prompt = argv[++i];
        else if (strcmp(argv[i], "--core-dynamic-max-new") == 0 && i + 1 < argc) {
            char *end = NULL;
            unsigned long value = strtoul(argv[++i], &end, 10);
            if (!end || end == argv[i] || *end != '\0' || value == 0ul ||
                value > AMA10_CORE_DYNAMIC_GENERATION_MAX_NEW) {
                fprintf(stderr, "invalid --core-dynamic-max-new (use 1..32768)\n");
                return -2;
            }
            core_dynamic_max_new = (uint32_t)value;
        }
        else if (strcmp(argv[i], "--core-generate") == 0) mode_core_generate = 1;
        else if (strcmp(argv[i], "--core-generate-checkpoint") == 0 && i + 1 < argc)
            core_generate_checkpoint = argv[++i];
        else if (strcmp(argv[i], "--core-prompt") == 0 && i + 1 < argc)
            core_generate_prompt = argv[++i];
        else if (strcmp(argv[i], "--core-max-new") == 0 && i + 1 < argc) {
            unsigned long value = strtoul(argv[++i], NULL, 10);
            if (value == 0ul || value > 32768ul) {
                fprintf(stderr, "invalid --core-max-new (use 1..32768)\n");
                return -2;
            }
            core_generate_max_new = (uint32_t)value;
        }
        else if (strcmp(argv[i], "--core-step-checkpoint") == 0 && i + 1 < argc)
            core_step_checkpoint = argv[++i];
        else if (strcmp(argv[i], "--core-step-target-checkpoint") == 0 && i + 1 < argc)
            core_step_target_checkpoint = argv[++i];
        else if (strcmp(argv[i], "--core-step-candidate") == 0 && i + 1 < argc)
            core_step_candidate = argv[++i];
        else if (strcmp(argv[i], "--core-step-resume-state") == 0 && i + 1 < argc)
            core_step_resume_state = argv[++i];
        else if (strcmp(argv[i], "--core-step-count") == 0 && i + 1 < argc) {
            unsigned long value = strtoul(argv[++i], NULL, 10);
            if (value == 0ul || value > 10000ul) {
                fprintf(stderr, "invalid --core-step-count (use 1..10000)\n");
                return -2;
            }
            core_step_count = (uint32_t)value;
        }
        else if (strcmp(argv[i], "--core-step-plan") == 0 && i + 1 < argc)
            core_step_plan = argv[++i];
        else if (strcmp(argv[i], "--core-step-seq") == 0 && i + 1 < argc) {
            unsigned long value = strtoul(argv[++i], NULL, 10);
            if (value < 2ul || value > 4096ul) {
                fprintf(stderr, "invalid --core-step-seq (use 2..4096)\n");
                return -2;
            }
            core_step_sequence = (uint32_t)value;
        }
        else if (strcmp(argv[i], "--core-step-chunk") == 0 && i + 1 < argc) {
            unsigned long value = strtoul(argv[++i], NULL, 10);
            if (value == 0ul || value > 4096ul) {
                fprintf(stderr, "invalid --core-step-chunk (use 1..4096)\n");
                return -2;
            }
            core_step_chunk = (uint32_t)value;
        }
        else if (strcmp(argv[i], "--core-step-seed") == 0 && i + 1 < argc)
            core_step_seed = (uint64_t)strtoull(argv[++i], NULL, 0);
        else if (strcmp(argv[i], "--core-step-lr") == 0 && i + 1 < argc) {
            double value = strtod(argv[++i], NULL);
            if (!isfinite(value) || value <= 0.0 || value > 1.0) {
                fprintf(stderr, "invalid --core-step-lr (use finite value in (0,1])\n");
                return -2;
            }
            core_step_lr = (float)value;
        }
        else if (strcmp(argv[i], "--core-step-weight-decay") == 0 && i + 1 < argc) {
            double value = strtod(argv[++i], NULL);
            if (!isfinite(value) || value < 0.0 || value > 100.0) {
                fprintf(stderr, "invalid --core-step-weight-decay (use 0..100)\n");
                return -2;
            }
            core_step_weight_decay = (float)value;
        }
        else if (strcmp(argv[i], "--core-step-target-beta") == 0 && i + 1 < argc) {
            double value = strtod(argv[++i], NULL);
            if (!isfinite(value) || value < 0.0 || value > 1.0) {
                fprintf(stderr, "invalid --core-step-target-beta (use 0..1)\n");
                return -2;
            }
            core_step_target_beta = (float)value;
        }
        else if (strcmp(argv[i], "--core-step-weight") == 0 && i + 1 < argc) {
            double value = strtod(argv[++i], NULL);
            if (!isfinite(value) || value <= 0.0 || value > 1000.0) {
                fprintf(stderr, "invalid --core-step-weight (use finite value in (0,1000])\n");
                return -2;
            }
            core_step_task_weight = (float)value;
        }
        else if (strcmp(argv[i], "--core-project-self-test") == 0 && i + 1 < argc) {
            mode_core_project_selftest = 1; core_project_path = argv[++i];
        }
        else if (strcmp(argv[i], "--core-objective-self-test") == 0) mode_core_objective_selftest = 1;
        else if (strcmp(argv[i], "--core-predictor-self-test") == 0) mode_core_predictor_selftest = 1;
        else if (strcmp(argv[i], "--core-residual-vjp-self-test") == 0) mode_core_residual_vjp_selftest = 1;
        else if (strcmp(argv[i], "--core-synaptic-vjp-self-test") == 0) mode_core_synaptic_vjp_selftest = 1;
        else if (strcmp(argv[i], "--core-input-projection-vjp-self-test") == 0) mode_core_input_projection_vjp_selftest = 1;
        else if (strcmp(argv[i], "--core-branch-optimizer-self-test") == 0) mode_core_branch_optimizer_selftest = 1;
        else if (strcmp(argv[i], "--core-candidate-self-test") == 0) mode_core_candidate_selftest = 1;
        else if (strcmp(argv[i], "--core-vision-pairs-self-test") == 0) mode_core_vision_pairs_selftest = 1;
        else if (strcmp(argv[i], "--core-event-tape-self-test") == 0) mode_core_event_tape_selftest = 1;
        else if (strcmp(argv[i], "--core-init-checkpoint") == 0 && i + 1 < argc) {
            mode_core_init_checkpoint = 1; core_init_path = argv[++i];
        }
        else if (strcmp(argv[i], "--core-load-checkpoint") == 0 && i + 1 < argc) {
            mode_core_load_checkpoint = 1; core_load_path = argv[++i];
        }
        else if (strcmp(argv[i], "--core-layer-self-test") == 0) mode_core_layer_selftest = 1;
        else if (strcmp(argv[i], "--core-layer-checkpoint") == 0 && i + 1 < argc)
            core_layer_path = argv[++i];
        else if (strcmp(argv[i], "--core-stack-self-test") == 0) {
            if (core_sequence_scan_path) {
                fprintf(stderr, "choose one CORE stack/sequence self-test mode\n");
                return -2;
            }
            mode_core_stack_selftest = 1;
        }
        else if (strcmp(argv[i], "--core-stack-checkpoint") == 0 && i + 1 < argc)
            core_stack_path = argv[++i];
        else if (strcmp(argv[i], "--core-sequence-scan-self-test") == 0 && i + 1 < argc) {
            if (mode_core_stack_selftest) {
                fprintf(stderr, "choose one CORE stack/sequence self-test mode\n");
                return -2;
            }
            mode_core_stack_selftest = 1;
            core_sequence_scan_path = argv[++i];
        }
        else if (strcmp(argv[i], "--core-vision-batch-smoke") == 0) mode_core_vision_batch_smoke = 1;
        else if (strcmp(argv[i], "--core-vision-predictor-step") == 0)
            mode_core_vision_predictor_step = 1;
        else if (strcmp(argv[i], "--core-vision-predictor-train") == 0)
            mode_core_vision_predictor_train = 1;
        else if (strcmp(argv[i], "--core-vision-branch-train") == 0)
            mode_core_vision_branch_train = 1;
        else if (strcmp(argv[i], "--core-c2ev-eval-dev") == 0)
            mode_core_c2ev_eval_dev = 1;
        else if (strcmp(argv[i], "--core-vision-heldout-eval") == 0)
            mode_core_vision_heldout_eval = 1;
        else if (strcmp(argv[i], "--core-predictor-steps") == 0 && i + 1 < argc) {
            unsigned long long value = strtoull(argv[++i], NULL, 10);
            if (value == 0u || value > 10000u) {
                fprintf(stderr, "invalid --core-predictor-steps (use 1..10000)\n");
                return -2;
            }
            core_predictor_steps = (uint32_t)value;
        }
        else if (strcmp(argv[i], "--core-branch-batch") == 0 && i + 1 < argc) {
            unsigned long long value = strtoull(argv[++i], NULL, 10);
            if (value < 2u || value > 64u) {
                fprintf(stderr, "invalid --core-branch-batch (use 2..64)\n");
                return -2;
            }
            core_branch_batch = (uint32_t)value;
        }
        else if (strcmp(argv[i], "--core-predictor-variance-weight") == 0 && i + 1 < argc) {
            double value = strtod(argv[++i], NULL);
            if (!isfinite(value) || value < 0.0 || value > 1000.0) {
                fprintf(stderr, "invalid --core-predictor-variance-weight (use 0..1000)\n");
                return -2;
            }
            core_predictor_variance_weight = (float)value;
        }
        else if (strcmp(argv[i], "--core-relational-weight") == 0 && i + 1 < argc) {
            double value = strtod(argv[++i], NULL);
            float parsed = (float)value;
            if (!isfinite(value) || value < 0.0 || !isfinite(parsed)) {
                fprintf(stderr, "invalid --core-relational-weight (use a finite value >= 0)\n");
                return -2;
            }
            core_relational_weight = parsed;
        }
        else if (strcmp(argv[i], "--core-relational-temperature") == 0 && i + 1 < argc) {
            double value = strtod(argv[++i], NULL);
            float parsed = (float)value;
            if (!isfinite(value) || value <= 0.0 || !isfinite(parsed) || parsed <= 0.0f) {
                fprintf(stderr, "invalid --core-relational-temperature (use a finite value > 0)\n");
                return -2;
            }
            core_relational_temperature = parsed;
        }
        else if (strcmp(argv[i], "--core-branch-lr") == 0 && i + 1 < argc) {
            double value = strtod(argv[++i], NULL);
            if (!isfinite(value) || value <= 0.0 || value > 1.0) {
                fprintf(stderr, "invalid --core-branch-lr (use 0..1)\n");
                return -2;
            }
            core_branch_lr = (float)value;
        }
        else if (strcmp(argv[i], "--core-branch-weight-decay") == 0 && i + 1 < argc) {
            double value = strtod(argv[++i], NULL);
            if (!isfinite(value) || value < 0.0 || value > 100.0) {
                fprintf(stderr, "invalid --core-branch-weight-decay (use 0..100)\n");
                return -2;
            }
            core_branch_weight_decay = (float)value;
        }
        else if (strcmp(argv[i], "--core-training-seed") == 0 && i + 1 < argc)
            core_training_seed = (uint64_t)strtoull(argv[++i], NULL, 0);
        else if (strcmp(argv[i], "--core-candidate-out") == 0 && i + 1 < argc)
            core_candidate_out = argv[++i];
        else if (strcmp(argv[i], "--core-eval-candidate") == 0 && i + 1 < argc)
            core_eval_candidate = argv[++i];
        else if (strcmp(argv[i], "--core-vision-filter-manifest") == 0 && i + 1 < argc)
            core_filter_manifest = argv[++i];
        else if (strcmp(argv[i], "--core-vision-heldout-manifest") == 0 && i + 1 < argc)
            core_heldout_manifest = argv[++i];
        else if (strcmp(argv[i], "--core-vision-pack") == 0 && i + 1 < argc)
            core_vision_pack = argv[++i];
        else if (strcmp(argv[i], "--core-vision-checkpoint") == 0 && i + 1 < argc)
            core_vision_checkpoint = argv[++i];
        else if (strcmp(argv[i], "--core-vision-target-checkpoint") == 0 && i + 1 < argc)
            core_vision_target_checkpoint = argv[++i];
        else if (strcmp(argv[i], "--core-c2ev-pack") == 0 && i + 1 < argc)
            core_c2ev_pack = argv[++i];
        else if (strcmp(argv[i], "--core-c2ev-target") == 0 && i + 1 < argc)
            core_c2ev_target_checkpoint = argv[++i];
        else if (strcmp(argv[i], "--core-c2ev-sample-count") == 0 && i + 1 < argc) {
            unsigned long long value = strtoull(argv[++i], NULL, 10);
            if (value != 0u &&
                (value < AMA10_CORE_C2EV_MIN_SAMPLE ||
                 value > AMA10_CORE_C2EV_DEV_RECORDS)) {
                fprintf(stderr, "invalid --core-c2ev-sample-count (use 0 or 32..2000)\n");
                return -2;
            }
            core_c2ev_sample_count = (uint32_t)value;
        }
        else if (strcmp(argv[i], "--core-c2ev-sample-seed") == 0 && i + 1 < argc)
            core_c2ev_sample_seed = (uint64_t)strtoull(argv[++i], NULL, 0);
        else if (strcmp(argv[i], "--core-seed") == 0 && i + 1 < argc)
            core_init_seed = (uint64_t)strtoull(argv[++i], NULL, 0);
        else if (strcmp(argv[i], "--prepare-typed-sft") == 0 && i + 2 < argc) { mode_prepare_typed_sft = 1; typed_sft_input = argv[++i]; typed_sft_output = argv[++i]; }
        else if (strcmp(argv[i], "--self-test") == 0) mode_selftest = 1;
        else if (strcmp(argv[i], "--pareto-edge") == 0) mode_pareto = 1;
        else if (strcmp(argv[i], "--train-unified") == 0) mode_train = 1;
        else if (strcmp(argv[i], "--train-multimodal") == 0) mode_train_mm = 1;
        else if (strcmp(argv[i], "--multimodal-eval") == 0) mode_mm = 1;
        else if (strcmp(argv[i], "--chat") == 0) mode_chat = 1;
        else if (strcmp(argv[i], "--tool-loop-self-test") == 0) mode_chat_tool_loop_selftest = 1;
        else if (strcmp(argv[i], "--sft-mask") == 0) sft_mask = 1;
        else if (strcmp(argv[i], "--unfreeze-core") == 0) unfreeze_core = 1;
        else if (strcmp(argv[i], "--generate") == 0 && i + 1 < argc) gen_prompt = argv[++i];
        else if (strcmp(argv[i], "--system") == 0 && i + 1 < argc) sys_prompt = argv[++i];
        else if (strcmp(argv[i], "--see") == 0 && i + 1 < argc) { see_img = argv[++i]; if (i + 1 < argc && argv[i + 1][0] != '-') see_prompt = argv[++i]; }
        else if (strcmp(argv[i], "--listen") == 0 && i + 1 < argc) listen_wav = argv[++i];
        else if (strcmp(argv[i], "--speak") == 0 && i + 1 < argc) speak_txt = argv[++i];
        else if (strcmp(argv[i], "--wav-out") == 0 && i + 1 < argc) wav_out = argv[++i];
        else if (strcmp(argv[i], "--imagine") == 0 && i + 1 < argc) imagine_prompt = argv[++i];
        else if (strcmp(argv[i], "--img-out") == 0 && i + 1 < argc) img_out = argv[++i];
        else if (strcmp(argv[i], "--cfg") == 0 && i + 1 < argc) cfg_scale = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) gen_seed = strtoull(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--jepa-seed") == 0 && i + 1 < argc) jepa_seed = strtoull(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--v224-pack") == 0 && i + 1 < argc) jepa_v224_pack = argv[++i];
        else if (strcmp(argv[i], "--vision-ckpt") == 0 && i + 1 < argc) jepa_v224_vision = argv[++i];
        else if (strcmp(argv[i], "--jepa-candidate") == 0 && i + 1 < argc) jepa_v224_candidate = argv[++i];
        else if (strcmp(argv[i], "--jepa-joint-ckpt") == 0 && i + 1 < argc) jepa_v224_joint_ckpt = argv[++i];
        else if (strcmp(argv[i], "--jepa-source-core") == 0 && i + 1 < argc) jepa_source_core = argv[++i];
        else if (strcmp(argv[i], "--jepa-filter") == 0 && i + 1 < argc) jepa_v224_filter = argv[++i];
        else if (strcmp(argv[i], "--c2ev-pack") == 0 && i + 1 < argc) jepa_c2ev_pack = argv[++i];
        else if (strcmp(argv[i], "--jepa-eval-out") == 0 && i + 1 < argc) jepa_eval_out = argv[++i];
        else if (strcmp(argv[i], "--jepa-eval-marker") == 0 && i + 1 < argc) jepa_eval_marker = argv[++i];
        else if (strcmp(argv[i], "--jepa-eval-prompt") == 0 && i + 1 < argc) jepa_eval_prompt = argv[++i];
        else if (strcmp(argv[i], "--jepa-lr") == 0 && i + 1 < argc) jepa_lr = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--jepa-retrieval-samples") == 0 && i + 1 < argc) {
            jepa_retrieval_samples = atoi(argv[++i]);
            if (jepa_retrieval_samples < 0 || jepa_retrieval_samples > 2000 ||
                (jepa_retrieval_samples > 0 && jepa_retrieval_samples < 16)) {
                fprintf(stderr, "invalid --jepa-retrieval-samples (use 0 or 16..2000)\n");
                return -2;
            }
        }
        else if (strcmp(argv[i], "--jepa-gate-init") == 0 && i + 1 < argc) {
            const char *mode = argv[++i];
            if (strcmp(mode, "direct") == 0) jepa_gate_mode = AMA10_JEPA_V224_GATE_INIT_DIRECT_RAW_HYPOTHESIS;
            else if (strcmp(mode, "sigmoid") == 0) jepa_gate_mode = AMA10_JEPA_V224_GATE_INIT_SIGMOID_VALUE;
            else { fprintf(stderr, "invalid --jepa-gate-init (use direct|sigmoid)\n"); return -2; }
        }
        else if (strcmp(argv[i], "--migrate-prune") == 0 && i + 2 < argc) { mig_src = argv[++i]; mig_dst = argv[++i]; }
        else if (strcmp(argv[i], "--platform") == 0 && i + 1 < argc) plat = atoi(argv[++i]);
        else if (strcmp(argv[i], "--device") == 0 && i + 1 < argc) dev = atoi(argv[++i]);
        else if (strcmp(argv[i], "--ckpt") == 0 && i + 1 < argc) ckpt = argv[++i];
        else if (strcmp(argv[i], "--shard-dir") == 0 && i + 1 < argc) shard_dir = argv[++i];
        else if (strcmp(argv[i], "--start-shard") == 0 && i + 1 < argc) start_shard = atoi(argv[++i]);
        else if (strcmp(argv[i], "--max-new") == 0 && i + 1 < argc) max_new = atoi(argv[++i]);
        else if (strcmp(argv[i], "--quant") == 0 && i + 1 < argc) quant_bits = atoi(argv[++i]);
        else if (strcmp(argv[i], "--temp") == 0 && i + 1 < argc) temp = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--top-p") == 0 && i + 1 < argc) top_p = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--batch") == 0 && i + 1 < argc) batch = atoi(argv[++i]);
        else if (strcmp(argv[i], "--seq") == 0 && i + 1 < argc) seq = atoi(argv[++i]);
        else if (strcmp(argv[i], "--ga") == 0 && i + 1 < argc) ga = atoi(argv[++i]);
        else if (strcmp(argv[i], "--steps") == 0 && i + 1 < argc) steps = atoi(argv[++i]);
        else if (strcmp(argv[i], "--epochs") == 0 && i + 1 < argc) mm_epochs = atoi(argv[++i]);
        else if (strcmp(argv[i], "--eval-every") == 0 && i + 1 < argc) eval_every = atoi(argv[++i]);
        else if (strcmp(argv[i], "--save-every") == 0 && i + 1 < argc) save_every = atoi(argv[++i]);
        else if (strcmp(argv[i], "--vram-cap") == 0 && i + 1 < argc) vram_cap = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--wsd-decay") == 0) wsd_decay = 1;
        else if (strcmp(argv[i], "--lr") == 0 && i + 1 < argc) lr = (float)atof(argv[++i]);
    }

    if (mode_core_dynamic_generate) {
        ama10_ocl_ctx_t ctx;
        ama10_ocl_kernels_t gemm;
        ama10_core_dynamic_generation_t generation;
        ama10_core_dynamic_generation_report_t report;
        size_t prompt_bytes = strlen(core_dynamic_prompt);
        int ctx_ready = 0, gemm_ready = 0, rc = -1;
        memset(&ctx, 0, sizeof(ctx));
        memset(&gemm, 0, sizeof(gemm));
        memset(&generation, 0, sizeof(generation));
        memset(&report, 0, sizeof(report));
        if (ama10_ocl_init(&ctx, plat < 0 ? 0 : plat,
                           dev < 0 ? 0 : dev) != 0) {
            fprintf(stderr, "[CORE DYNAMIC GENERATE] OpenCL initialization failed.\n");
            return -3;
        }
        ctx_ready = 1;
        if (ama10_ocl_kernels_init(&gemm, &ctx) != 0) {
            rc = -4;
            goto dynamic_generate_cleanup;
        }
        gemm_ready = 1;
        if (ama10_core_dynamic_generation_init(&generation, &ctx, &gemm,
                core_dynamic_generate_checkpoint) != 0) {
            rc = -5;
            goto dynamic_generate_cleanup;
        }
        if (fputs("Assistant: ", stdout) == EOF ||
            ama10_core_dynamic_generation_run(&generation,
                (const uint8_t *)core_dynamic_prompt, prompt_bytes,
                core_dynamic_max_new,
                core_dynamic_generation_emit_stdout, stdout, &report) != 0) {
            rc = -6;
            goto dynamic_generate_cleanup;
        }
        if (fputc('\n', stdout) == EOF || fflush(stdout) != 0) {
            rc = -7;
            goto dynamic_generate_cleanup;
        }
        fprintf(stderr, "[CORE DYNAMIC GENERATE] PASS prompt_events=%llu processed_events=%llu generated_tokens=%llu generated_bytes=%llu closed_cells=%llu mean_span=%.4f terminal=%u ended_by_control=%u last_cell=%llu\n",
                (unsigned long long)report.prompt_events,
                (unsigned long long)report.processed_events,
                (unsigned long long)report.generated_tokens,
                (unsigned long long)report.generated_bytes,
                (unsigned long long)report.closed_cells,
                report.mean_closed_span_events,
                (unsigned)report.terminal_token_id,
                (unsigned)report.ended_by_control_token,
                (unsigned long long)report.last_global_cell_position);
        rc = 0;
dynamic_generate_cleanup:
        ama10_core_dynamic_generation_destroy(&generation);
        if (gemm_ready) ama10_ocl_kernels_destroy(&gemm);
        if (ctx_ready) ama10_ocl_destroy(&ctx);
        return rc;
    }

    if (mode_core_dynamic_text_step && mode_core_dynamic_text_stream_step) {
        fprintf(stderr, "choose only one dynamic text training mode.\n");
        return -2;
    }

    if (mode_core_dynamic_text_step) {
        ama10_core_dynamic_text_step_config_t cfg;
        ama10_core_dynamic_text_step_result_t result;
        int rc;
        if (!core_dynamic_text_train_path) {
            fprintf(stderr, "--core-dynamic-text-step requires --core-dynamic-text-train PATH\n");
            return -2;
        }
        memset(&cfg, 0, sizeof(cfg));
        cfg.train_path = core_dynamic_text_train_path;
        cfg.seed_checkpoint = core_dynamic_text_seed;
        cfg.candidate_out = core_dynamic_text_candidate;
        cfg.platform_idx = plat < 0 ? 0 : plat;
        cfg.device_idx = dev < 0 ? 0 : dev;
        cfg.max_events = core_dynamic_text_events;
        cfg.chunk_size = core_dynamic_text_chunk > core_dynamic_text_events ?
            core_dynamic_text_events : core_dynamic_text_chunk;
        cfg.learning_rate = core_dynamic_text_lr;
        cfg.rate_lambda = core_dynamic_text_rate;
        cfg.target_span = core_dynamic_text_span;
        cfg.weight_decay = 1.0e-2f;
        cfg.target_ema_beta = 0.99f;
        cfg.stream_seed = UINT64_C(0x2026121701);
        cfg.stream_epoch = 0u;
        fprintf(stderr, "[CORE DYNAMIC TEXT] train=%s seed=%s candidate=%s P%d:D%d events=%u chunk=%u lr=%.8g rate_weight=%.8g target_span=%.4f\n",
                cfg.train_path, cfg.seed_checkpoint, cfg.candidate_out,
                cfg.platform_idx, cfg.device_idx, cfg.max_events,
                cfg.chunk_size, cfg.learning_rate, cfg.rate_lambda,
                cfg.target_span);
        rc = ama10_core_dynamic_text_train_step(&cfg, &result);
        if (rc != 0) {
            fprintf(stderr, "[CORE DYNAMIC TEXT] step failed rc=%d; candidate writer only touches the new candidate path.\n", rc);
            return rc;
        }
        printf("[CORE DYNAMIC TEXT] PASS events=%u cells=%u mean_span=%.4f target_span=%.4f learned_boundary_rate=%.5f soft_boundary_rate=%.5f learned_boundaries=%u forced_before=%u targets=%u loss_text=%.7g loss_rate=%.7g loss_total=%.7g router_grad_norm=%.7g active_bytes=%llu optimizer_step=%llu candidate=%s\n",
               result.event_count, result.cell_count, result.mean_span_events,
               result.target_span, result.learned_boundary_rate,
               result.soft_boundary_rate, result.learned_boundary_count,
               result.forced_boundary_count,
               result.active_targets, result.text_loss, result.rate_loss,
               result.total_loss, result.router_gradient_norm,
               (unsigned long long)result.active_bytes,
               (unsigned long long)result.optimizer_step,
               cfg.candidate_out);
        return 0;
    }

    if (mode_core_dynamic_text_stream_step) {
        ama10_core_dynamic_text_stream_train_config_t cfg;
        ama10_core_dynamic_text_stream_train_result_t result;
        const char *train_path = core_dynamic_text_train_path ?
            core_dynamic_text_train_path :
            "runs/p4_warehouse/shards_sft/sft_c001_train_bytes.bin";
        int rc;
        if (mode_core_dynamic_text_step) {
            fprintf(stderr, "choose only one dynamic text training mode.\n");
            return -2;
        }
        memset(&cfg, 0, sizeof(cfg));
        cfg.train_path = train_path;
        cfg.seed_checkpoint = core_dynamic_text_seed;
        cfg.candidate_out = core_dynamic_text_stream_candidate;
        cfg.platform_idx = plat < 0 ? 0 : plat;
        cfg.device_idx = dev < 0 ? 0 : dev;
        cfg.segment_cells = core_dynamic_text_segment_cells;
        cfg.max_cells = core_dynamic_text_max_cells;
        cfg.bptt_chunk_cells = core_dynamic_text_bptt_chunk;
        cfg.learning_rate = core_dynamic_text_lr;
        cfg.weight_decay = 1.0e-2f;
        cfg.target_ema_beta = 0.99f;
        cfg.rate_distortion_lambda = core_dynamic_text_rate;
        cfg.target_mean_span_events = core_dynamic_text_span;
        cfg.jepa_variance_floor = core_dynamic_jepa_variance_floor;
        cfg.jepa_prediction_variance_weight =
            core_dynamic_jepa_prediction_variance;
        cfg.jepa_contrastive_weight = core_dynamic_jepa_contrastive;
        cfg.jepa_temperature = core_dynamic_jepa_temperature;
        cfg.stream_seed = UINT64_C(0x2026121701);
        cfg.stream_epoch = 0u;
        fprintf(stderr, "[CORE DYNAMIC STREAM] train=%s seed=%s candidate=%s P%d:D%d max_cells=%llu segment_cells=%u bptt_chunk=%u lr=%.8g span=%.4f rate_weight=%.8g JEPA(cell/page horizons=1,2,4,8/1,2,4,8,16; var_floor=%.4g pred_var=%.4g contrastive=%.4g temp=%.4g)\n",
                cfg.train_path, cfg.seed_checkpoint, cfg.candidate_out,
                cfg.platform_idx, cfg.device_idx,
                (unsigned long long)cfg.max_cells, cfg.segment_cells,
                cfg.bptt_chunk_cells, cfg.learning_rate,
                cfg.target_mean_span_events, cfg.rate_distortion_lambda,
                cfg.jepa_variance_floor,
                cfg.jepa_prediction_variance_weight,
                cfg.jepa_contrastive_weight, cfg.jepa_temperature);
        rc = ama10_core_dynamic_text_stream_train_once(&cfg, &result);
        if (rc != 0) {
            fprintf(stderr, "[CORE DYNAMIC STREAM] update failed rc=%d; seed checkpoint remains untouched and candidate path is new-file only.\n",
                    rc);
            return rc;
        }
        printf("[CORE DYNAMIC STREAM] PASS segments=%llu cells=%llu raw_bytes=%llu assistant_targets=%llu text_loss=%.8g rate_loss=%.8g cell_jepa=%.8g cell_pairs=%llu/%llu cell_horizons=%llu,%llu,%llu,%llu page_jepa=%.8g page_pairs=%llu/%llu page_horizons=%llu,%llu,%llu,%llu,%llu base_span=%.4f base_rate=%.6f base_soft=%.6f page_span=%.4f page_rate=%.6f page_soft=%.6f p10=%.5f p50=%.5f p90=%.5f host_checkpoints=%llu runner_staging=%llu active_bytes=%llu optimizer_step=%llu candidate=%s\n",
               (unsigned long long)result.bptt.segments,
               (unsigned long long)result.bptt.cells,
               (unsigned long long)result.bptt.raw_bytes,
               (unsigned long long)result.assistant_targets,
               result.text_loss, result.rate_distortion_loss,
               result.jepa_loss,
               (unsigned long long)result.jepa_local_pairs,
               (unsigned long long)result.jepa_global_pairs,
               (unsigned long long)result.jepa_horizon_pair_counts[0],
               (unsigned long long)result.jepa_horizon_pair_counts[1],
               (unsigned long long)result.jepa_horizon_pair_counts[2],
               (unsigned long long)result.jepa_horizon_pair_counts[3],
               result.jepa_page_loss,
               (unsigned long long)result.jepa_page_local_pairs,
               (unsigned long long)result.jepa_page_global_pairs,
               (unsigned long long)result.jepa_page_horizon_pair_counts[0],
               (unsigned long long)result.jepa_page_horizon_pair_counts[1],
               (unsigned long long)result.jepa_page_horizon_pair_counts[2],
               (unsigned long long)result.jepa_page_horizon_pair_counts[3],
               (unsigned long long)result.jepa_page_horizon_pair_counts[4],
               result.target_mean_span_events,
               result.learned_boundary_rate,
               result.mean_boundary_probability,
               result.target_mean_supercell_span_cells,
               result.supercell_learned_boundary_rate,
               result.supercell_mean_boundary_probability,
               result.probability_q10, result.probability_q50,
               result.probability_q90,
               (unsigned long long)result.bptt.host_checkpoint_bytes,
               (unsigned long long)result.bptt.device_workspace_bytes,
               (unsigned long long)result.active_bytes,
               (unsigned long long)result.optimizer_step,
               cfg.candidate_out);
        return 0;
    }

    if (!mode_list && !mode_bgemm && !mode_bstep && !mode_upload_selftest && !mode_jepa_selftest && !mode_jepa_query_selftest && !mode_jepa_v224_pair_selftest && !mode_jepa_objective_selftest && !mode_jepa_qcps_selftest && !mode_jepa_checkpoint_selftest && !mode_generation_lock_selftest && !mode_jepa_v224_train_selftest && !mode_jepa_joint_stage_selftest && !mode_jepa_v224_eval_selftest && !mode_jepa_v224_eval_dev && !mode_jepa_v224_eval_final && !mode_jepa_v224_retrieval_dev && !mode_jepa_v224_dry && !mode_train_jepa_v224 && !mode_train_jepa_v224_typed_sft && !mode_typed_sft_selftest && !mode_chat_tool_loop_selftest && !mode_core_schema_selftest && !mode_core_dynamic_cells_selftest && !mode_core_predictive_trace_selftest && !mode_core_dynamic_decoder_selftest && !mode_core_graph_selftest && !mode_core_dynamics_selftest && !mode_core_ctc_selftest && !mode_core_istft_selftest && !mode_core_position_basis_selftest && !mode_core_step_update && !mode_core_train_stream_selftest && !mode_core_generate && !mode_core_project_selftest && !mode_core_objective_selftest && !mode_core_predictor_selftest && !mode_core_residual_vjp_selftest && !mode_core_synaptic_vjp_selftest && !mode_core_input_projection_vjp_selftest && !mode_core_branch_optimizer_selftest && !mode_core_candidate_selftest && !mode_core_vision_pairs_selftest && !mode_core_event_tape_selftest && !mode_core_init_checkpoint && !mode_core_load_checkpoint && !mode_core_layer_selftest && !mode_core_stack_selftest && !mode_core_vision_batch_smoke && !mode_core_vision_predictor_step && !mode_core_vision_predictor_train && !mode_core_vision_branch_train && !mode_core_c2ev_eval_dev && !mode_core_vision_heldout_eval && !mode_prepare_typed_sft && !mode_selftest && !mode_pareto && !mode_train && !mode_mm && !mode_train_mm && !mode_chat && !gen_prompt && !mig_src && !see_img && !listen_wav && !speak_txt && !imagine_prompt) {
        print_usage();
        return 0;
    }

    int multimodal_cli = see_img || listen_wav || speak_txt || imagine_prompt;
    unsigned command_mode_count =
        (unsigned)(mode_list != 0) + (unsigned)(mode_bgemm != 0) +
        (unsigned)(mode_bstep != 0) + (unsigned)(mode_upload_selftest != 0) +
        (unsigned)(mode_jepa_selftest != 0) + (unsigned)(mode_jepa_query_selftest != 0) +
        (unsigned)(mode_jepa_v224_pair_selftest != 0) + (unsigned)(mode_jepa_objective_selftest != 0) +
        (unsigned)(mode_jepa_qcps_selftest != 0) + (unsigned)(mode_jepa_checkpoint_selftest != 0) +
        (unsigned)(mode_generation_lock_selftest != 0) +
        (unsigned)(mode_jepa_v224_train_selftest != 0) + (unsigned)(mode_jepa_joint_stage_selftest != 0) +
        (unsigned)(mode_jepa_v224_eval_selftest != 0) +
        (unsigned)(mode_jepa_v224_eval_dev != 0) + (unsigned)(mode_jepa_v224_eval_final != 0) +
        (unsigned)(mode_jepa_v224_retrieval_dev != 0) +
        (unsigned)(mode_jepa_v224_dry != 0) +
        (unsigned)(mode_typed_sft_selftest != 0) + (unsigned)(mode_chat_tool_loop_selftest != 0) + (unsigned)(mode_core_schema_selftest != 0) +
        (unsigned)(mode_core_dynamic_cells_selftest != 0) +
        (unsigned)(mode_core_predictive_trace_selftest != 0) +
        (unsigned)(mode_core_dynamic_decoder_selftest != 0) +
        (unsigned)(mode_core_graph_selftest != 0) +
        (unsigned)(mode_core_dynamics_selftest != 0) +
        (unsigned)(mode_core_ctc_selftest != 0) +
        (unsigned)(mode_core_istft_selftest != 0) +
        (unsigned)(mode_core_position_basis_selftest != 0) +
        (unsigned)(mode_core_step_update != 0) +
        (unsigned)(mode_core_train_stream_selftest != 0) +
        (unsigned)(mode_core_generate != 0) +
        (unsigned)(mode_core_project_selftest != 0) +
        (unsigned)(mode_core_predictor_selftest != 0) +
        (unsigned)(mode_core_residual_vjp_selftest != 0) +
        (unsigned)(mode_core_synaptic_vjp_selftest != 0) +
        (unsigned)(mode_core_input_projection_vjp_selftest != 0) +
        (unsigned)(mode_core_branch_optimizer_selftest != 0) +
        (unsigned)(mode_core_objective_selftest != 0) +
        (unsigned)(mode_core_candidate_selftest != 0) +
        (unsigned)(mode_core_vision_pairs_selftest != 0) +
        (unsigned)(mode_core_event_tape_selftest != 0) +
        (unsigned)(mode_core_init_checkpoint != 0) +
        (unsigned)(mode_core_load_checkpoint != 0) +
        (unsigned)(mode_core_layer_selftest != 0) +
        (unsigned)(mode_core_stack_selftest != 0) +
        (unsigned)(mode_core_vision_batch_smoke != 0) +
        (unsigned)(mode_core_vision_predictor_step != 0) +
        (unsigned)(mode_core_vision_predictor_train != 0) +
        (unsigned)(mode_core_vision_branch_train != 0) +
        (unsigned)(mode_core_c2ev_eval_dev != 0) +
        (unsigned)(mode_core_vision_heldout_eval != 0) +
        (unsigned)(mode_prepare_typed_sft != 0) +
        (unsigned)(mode_train_jepa_v224 != 0) +
        (unsigned)(mode_train_jepa_v224_typed_sft != 0) + (unsigned)(mode_selftest != 0) +
        (unsigned)(mode_pareto != 0) + (unsigned)(mode_train != 0) +
        (unsigned)(mode_mm != 0) + (unsigned)(mode_train_mm != 0) +
        (unsigned)(mode_chat != 0) + (unsigned)(gen_prompt != NULL) +
        (unsigned)(mig_src != NULL) + (unsigned)(multimodal_cli != 0);
    if (command_mode_count > 1u) {
        fprintf(stderr, "[CLI] choose exactly one command mode; combine modality requests only within one multimodal CLI invocation.\n");
        return -2;
    }

    if (mode_core_step_update) {
        uint32_t plan_items = 0u;
        if ((!core_step_checkpoint && !core_step_resume_state) ||
            !core_step_candidate ||
            core_step_chunk > core_step_sequence ||
            ama10_core_multitask_step_validate_plan(core_step_plan,
                &plan_items) != 0) {
            fprintf(stderr, "[CORE-MULTITASK-STEP] supply an initial checkpoint or resume state, an output base, and a valid plan/chunk.\n");
            return -2;
        }
        ama10_core_multitask_step_config_t config;
        ama10_core_multitask_step_report_t report;
        memset(&config, 0, sizeof(config));
        memset(&report, 0, sizeof(report));
        config.checkpoint_path = core_step_checkpoint;
        config.target_checkpoint_path = core_step_target_checkpoint;
        config.candidate_path = core_step_candidate;
        config.resume_state_path = core_step_resume_state;
        config.task_plan = core_step_plan;
        config.platform_index = (int32_t)plat;
        config.device_index = (int32_t)dev;
        config.sequence_capacity = core_step_sequence;
        config.bptt_chunk_size = core_step_chunk;
        config.optimizer_steps = core_step_count;
        config.seed = core_step_seed;
        config.learning_rate = core_step_lr;
        config.weight_decay = core_step_weight_decay;
        config.target_beta = core_step_target_beta;
        config.task_weight = core_step_task_weight;
        int rc = ama10_core_multitask_step_run(&config, &report);
        printf("[CORE-MULTITASK-STEP] %s updates=%u tasks=%u/%u optimizer_step=%llu->%llu output_base=%s\n",
            rc == 0 ? "PASS" : "FAIL", (unsigned)report.completed_updates,
            (unsigned)report.completed_tasks,
            (unsigned)report.task_count,
            (unsigned long long)report.optimizer_step_before,
            (unsigned long long)report.optimizer_step_after,
            core_step_candidate);
        if (rc != 0)
            printf("[CORE-MULTITASK-STEP-DETAIL] stage=%s task_index=%u code=%d\n",
                (const char *)report.failure_stage,
                (unsigned)report.failed_task_index,
                (int)report.failure_code);
        for (uint32_t i = 0u; i < report.completed_tasks; ++i)
            printf("[CORE-STEP-TASK] name=%s record=%llu events=%u loss=%.8g jepa=%.8g\n",
                (const char *)report.task_names[i],
                (unsigned long long)report.record_ids[i],
                (unsigned)report.event_counts[i], report.task_losses[i],
                report.jepa_losses[i]);
        return rc == 0 ? 0 : -3;
    }

    if (mode_core_generate) {
        ama10_core_generation_report_t report;
        int rc;
        if (!core_generate_checkpoint || !core_generate_prompt) {
            fprintf(stderr, "[CORE-GENERATION] supply checkpoint and UTF-8 prompt.\n");
            return -2;
        }
        memset(&report, 0, sizeof(report));
        rc = ama10_core_generate_text(core_generate_checkpoint,
            (const uint8_t *)core_generate_prompt,
            strlen(core_generate_prompt), core_generate_max_new,
            (int32_t)plat, (int32_t)dev, stdout, &report);
        if (rc == 0) fputc('\n', stdout);
        fprintf(stderr, "[CORE-GENERATION] %s prompt_events=%u generated=%u final_position=%u eos=%d\n",
            rc == 0 ? "PASS" : "FAIL", (unsigned)report.prompt_events,
            (unsigned)report.generated_events, (unsigned)report.final_position,
            report.ended_by_control_token);
        return rc == 0 ? 0 : -3;
    }

    if ((mode_train || mode_train_mm) && ama10_unified_path_is_protected_baseline(ckpt)) {
        fprintf(stderr, "[CHECKPOINT] refusing training target in protected baseline family: %s\n", ckpt);
        return -6;
    }

    if (mode_typed_sft_selftest) {
        int rc = ama10_typed_sft_self_test();
        printf("[TYPED-SFT-SELF-TEST] %s assistant_mask=next-token eos_supervised=1 msg_end_supervised=0\n",
               rc == 0 ? "PASS" : "FAIL");
        return rc == 0 ? 0 : -1;
    }

    if (mode_core_train_stream_selftest) {
        int rc;
        if (!core_train_stream_path || core_train_stream_path[0] == '\0') {
            fprintf(stderr, "[CORE-TRAIN-STREAM] supply one explicit train source path.\n");
            return -2;
        }
        rc = ama10_core_train_stream_self_test(core_train_stream_path,
            UINT64_C(0x2026121701), core_train_stream_records);
        printf("[CORE-TRAIN-STREAM] %s path=%s records=%llu\n",
            rc == 0 ? "PASS" : "FAIL", core_train_stream_path,
            (unsigned long long)core_train_stream_records);
        return rc == 0 ? 0 : -1;
    }

    if (mode_core_schema_selftest) {
        int rc = ama10_core_schema_self_test();
        return rc == 0 ? 0 : -1;
    }

    if (mode_core_dynamic_cells_selftest) {
        ama10_ocl_ctx_t ctx;
        double max_forward_abs = 0.0, max_vjp_abs = 0.0;
        ama10_core_hier_memory_selftest_report_t memory_report;
        int memory_rc;
        memset(&memory_report, 0, sizeof(memory_report));
        if (ama10_ocl_init(&ctx, plat, dev) != 0) {
            fprintf(stderr, "[CORE-DYNAMIC-CELLS] OpenCL initialization failed for P%d:D%d.\n",
                    plat, dev);
            return -1;
        }
        fprintf(stderr, "[CORE-DYNAMIC-CELLS] begin device=%s\n",
                ctx.info.device_name);
        int rc = ama10_core_dynamic_cells_self_test(&ctx,
            &max_forward_abs, &max_vjp_abs);
        fprintf(stderr, "[CORE-DYNAMIC-CELLS] operator self-test ended rc=%d\n",
                rc);
        fprintf(stderr, "[CORE-HIER-MEMORY] begin\n");
        memory_rc = ama10_core_hier_memory_selftest_opencl_vs_cpu(
            &ctx, UINT64_C(1), 0.0f, &memory_report);
        fprintf(stderr, "[CORE-HIER-MEMORY] operator self-test ended rc=%d\n",
                memory_rc);
        printf("[CORE-DYNAMIC-CELLS] %s device=%s max_forward_abs_err=%.9g max_vjp_abs_err=%.9g\n",
            rc == 0 ? "PASS" : "FAIL", ctx.info.device_name,
            max_forward_abs, max_vjp_abs);
        printf("[CORE-HIER-MEMORY] %s device=%s fixture_cells=%u fixture_pages=%u pending_pages=%u forward_abs=%.6e state_abs=%.6e dcells_abs=%.6e dpages_abs=%.6e aux_abs=%.6e params_abs=%.6e query_fd_rel=%.6e output_fd_rel=%.6e merge_fd_rel=%.6e\n",
            memory_rc == 0 ? "PASS" : "FAIL", ctx.info.device_name,
            memory_report.fixture_cell_count, memory_report.fixture_page_count,
            memory_report.pending_page_count,
            memory_report.forward_max_abs_error,
            memory_report.state_max_abs_error,
            memory_report.d_cells_max_abs_error,
            memory_report.d_pages_max_abs_error,
            memory_report.aux_max_abs_error,
            memory_report.parameter_gradient_max_abs_error,
            memory_report.query_fd_relative_error,
            memory_report.output_fd_relative_error,
            memory_report.merge_fd_relative_error);
        ama10_ocl_destroy(&ctx);
        return rc == 0 && memory_rc == 0 ? 0 : -2;
    }

    if (mode_core_predictive_trace_selftest) {
        ama10_ocl_ctx_t ctx;
        double max_forward = 0.0, max_vjp = 0.0, max_fd = 0.0;
        if (ama10_ocl_init(&ctx, plat, dev) != 0) {
            fprintf(stderr, "[CORE-PREDICTIVE-TRACE] OpenCL initialization failed for P%d:D%d.\n",
                    plat, dev);
            return -1;
        }
        int rc = ama10_core_predictive_trace_self_test(&ctx,
            &max_forward, &max_vjp, &max_fd);
        printf("[CORE-PREDICTIVE-TRACE] %s device=%s max_forward_abs_err=%.9g max_vjp_abs_err=%.9g max_fd_abs_err=%.9g\n",
            rc == 0 ? "PASS" : "FAIL", ctx.info.device_name,
            max_forward, max_vjp, max_fd);
        ama10_ocl_destroy(&ctx);
        return rc == 0 ? 0 : -2;
    }

    if (mode_core_dynamic_decoder_selftest) {
        ama10_ocl_ctx_t ctx;
        double max_forward = 0.0, max_vjp = 0.0, max_fd = 0.0;
        if (ama10_ocl_init(&ctx, plat, dev) != 0) {
            fprintf(stderr, "[CORE-DYNAMIC-DECODER] OpenCL initialization failed for P%d:D%d.\n",
                    plat, dev);
            return -1;
        }
        int rc = ama10_core_dynamic_decoder_self_test(&ctx,
            &max_forward, &max_vjp, &max_fd);
        printf("[CORE-DYNAMIC-DECODER] %s device=%s max_forward_abs_err=%.9g max_vjp_abs_err=%.9g max_fd_rel_err=%.9g\n",
            rc == 0 ? "PASS" : "FAIL", ctx.info.device_name,
            max_forward, max_vjp, max_fd);
        ama10_ocl_destroy(&ctx);
        return rc == 0 ? 0 : -2;
    }

    if (mode_core_graph_selftest) {
        int rc = ama10_core_graph_self_test();
        return rc == 0 ? 0 : -1;
    }

    if (mode_core_dynamics_selftest) {
        ama10_ocl_ctx_t ctx;
        double max_abs = 0.0, trace_rms = 0.0;
        uint32_t active = 0;
        if (ama10_ocl_init(&ctx, plat, dev) != 0) {
            fprintf(stderr, "[CORE-DYNAMICS] OpenCL initialization failed for P%d:D%d.\n", plat, dev);
            return -1;
        }
        int rc = ama10_core_dynamics_self_test(&ctx, &max_abs, &trace_rms, &active);
        printf("[CORE-DYNAMICS] %s device=%s max_abs_err=%.3e trace_rms=%.6g active=%u/%u\n",
               rc == 0 ? "PASS" : "FAIL", ctx.info.device_name, max_abs, trace_rms,
               (unsigned)active, (unsigned)(2u * AMA10_CORE_NODES));
        ama10_ocl_destroy(&ctx);
        return rc == 0 ? 0 : -2;
    }

    if (mode_core_ctc_selftest) {
        ama10_ocl_ctx_t ctx;
        double max_loss_abs = 0.0, max_gradient_abs = 0.0;
        if (ama10_ocl_init(&ctx, plat, dev) != 0) {
            fprintf(stderr, "[CORE-CTC] OpenCL initialization failed for P%d:D%d.\n",
                    plat, dev);
            return -1;
        }
        int rc = ama10_core_ctc_opencl_self_test(&ctx, &max_loss_abs,
                                                 &max_gradient_abs);
        printf("[CORE-CTC] %s device=%s max_loss_abs_err=%.9g max_gradient_abs_err=%.9g\n",
               rc == 0 ? "PASS" : "FAIL", ctx.info.device_name,
               max_loss_abs, max_gradient_abs);
        ama10_ocl_destroy(&ctx);
        return rc == 0 ? 0 : -2;
    }

    if (mode_core_istft_selftest) {
        ama10_ocl_ctx_t ctx;
        double max_abs = 0.0, boundary_max_abs = 0.0;
        if (ama10_ocl_init(&ctx, plat, dev) != 0) {
            fprintf(stderr, "[CORE-ISTFT] OpenCL initialization failed for P%d:D%d.\n",
                    plat, dev);
            return -1;
        }
        int rc = ama10_core_istft_opencl_self_test(&ctx, &max_abs,
                                                    &boundary_max_abs);
        printf("[CORE-ISTFT] %s device=%s max_abs_err=%.9g boundary_max_abs_err=%.9g\n",
               rc == 0 ? "PASS" : "FAIL", ctx.info.device_name,
               max_abs, boundary_max_abs);
        ama10_ocl_destroy(&ctx);
        return rc == 0 ? 0 : -2;
    }

    if (mode_core_position_basis_selftest) {
        ama10_ocl_ctx_t ctx;
        ama10_ocl_kernels_t gemm;
        double basis_error = 0.0, gradient_error = 0.0;
        memset(&gemm, 0, sizeof(gemm));
        if (ama10_ocl_init(&ctx, plat, dev) != 0) {
            fprintf(stderr, "[CORE-POSITION-BASIS] OpenCL initialization failed for P%d:D%d.\n",
                    plat, dev);
            return -1;
        }
        if (ama10_ocl_kernels_init(&gemm, &ctx) != 0) {
            fprintf(stderr, "[CORE-POSITION-BASIS] GEMM initialization failed device=%s\n",
                    ctx.info.device_name);
            ama10_ocl_destroy(&ctx);
            return -2;
        }
        int rc = ama10_core_event_adapter_position_basis_self_test(&ctx,
            &gemm, &basis_error, &gradient_error);
        printf("[CORE-POSITION-BASIS] %s device=%s projection_max_abs=%.9g weight_gradient_max_abs=%.9g\n",
               rc == 0 ? "PASS" : "FAIL", ctx.info.device_name,
               basis_error, gradient_error);
        ama10_ocl_kernels_destroy(&gemm);
        ama10_ocl_destroy(&ctx);
        return rc == 0 ? 0 : -3;
    }

    if (mode_core_layer_selftest) {
        ama10_ocl_ctx_t ctx;
        ama10_ocl_kernels_t gemm;
        double hidden_max = 0.0, activity_max = 0.0, trace_max = 0.0, hidden_rms = 0.0;
        uint64_t extra_peak = 0;
        ama10_core_layer_diagnostics_t diagnostics;
        memset(&gemm, 0, sizeof(gemm));
        memset(&diagnostics, 0, sizeof(diagnostics));
        if (ama10_ocl_init(&ctx, plat, dev) != 0) {
            fprintf(stderr, "[CORE-LAYER] OpenCL initialization failed for P%d:D%d.\n", plat, dev);
            return -1;
        }
        if (ama10_ocl_kernels_init(&gemm, &ctx) != 0) {
            fprintf(stderr, "[CORE-LAYER] GEMM kernel initialization failed device=%s\n", ctx.info.device_name);
            ama10_ocl_destroy(&ctx);
            return -2;
        }
        int rc = ama10_core_layer_checkpoint_self_test(&ctx, &gemm, core_layer_path,
            &hidden_max, &activity_max, &trace_max, &hidden_rms, &diagnostics, &extra_peak);
        printf("[CORE-LAYER] %s device=%s batch=2 layer=0 hidden_max_abs=%.6e hidden_rms=%.6e activity_max_abs=%.6e trace_max_abs=%.6e extra_peak=%llu bytes\n",
               rc == 0 ? "PASS" : "FAIL", ctx.info.device_name, hidden_max, hidden_rms,
               activity_max, trace_max, (unsigned long long)extra_peak);
        printf("[CORE-LAYER-SCALE] stress_input_rms=%.6e norm_input_rms=%.6e W_in_rms=%.6e transition_message_rms=%.6e threshold_preact_rms=%.6e activity_rms=%.6e activity_max=%.6e active_fraction=%.6f trace_max=%.6e W_out_residual_rms=%.6e W_out_tanh_saturation=%.6f norm_ffn_input_rms=%.6e GELU_hidden_rms=%.6e FFN_residual_rms=%.6e FFN_tanh_saturation=%.6f final_hidden_rms=%.6e inplace_hidden_max_abs=%.6e\n",
               diagnostics.input_hidden_rms, diagnostics.normalized_input_rms,
               diagnostics.win_projection_rms, diagnostics.gated_message_rms,
               diagnostics.threshold_preactivation_rms, diagnostics.activity_rms,
               diagnostics.activity_max_abs, diagnostics.active_fraction,
               diagnostics.trace_max_abs,
               diagnostics.wout_residual_rms, diagnostics.wout_tanh_saturation_fraction,
               diagnostics.normalized_ffn_input_rms, diagnostics.gelu_hidden_rms,
               diagnostics.ffn_residual_rms, diagnostics.ffn_tanh_saturation_fraction,
               diagnostics.final_hidden_rms, diagnostics.inplace_hidden_max_abs);
        ama10_ocl_kernels_destroy(&gemm);
        ama10_ocl_destroy(&ctx);
        return rc == 0 ? 0 : -3;
    }

    if (core_sequence_scan_path) {
        ama10_ocl_ctx_t ctx;
        ama10_ocl_kernels_t gemm;
        double max_abs = 0.0, rms_error = 0.0;
        int rc;
        memset(&gemm, 0, sizeof(gemm));
        if (ama10_ocl_init(&ctx, plat, dev) != 0) {
            fprintf(stderr, "[CORE-SEQUENCE-SCAN] OpenCL initialization failed for P%d:D%d.\n",
                    plat, dev);
            return -1;
        }
        if (ama10_ocl_kernels_init(&gemm, &ctx) != 0) {
            fprintf(stderr, "[CORE-SEQUENCE-SCAN] GEMM initialization failed device=%s\n",
                    ctx.info.device_name);
            ama10_ocl_destroy(&ctx);
            return -2;
        }
        rc = core_sequence_scan_parity_command(&ctx, &gemm,
            core_sequence_scan_path, &max_abs, &rms_error);
        printf("[CORE-SEQUENCE-SCAN] %s device=%s lengths=1,16,128 fixture=deterministic max_abs=%.6e rms=%.6e\n",
            rc == 0 ? "PASS" : "FAIL", ctx.info.device_name,
            max_abs, rms_error);
        ama10_ocl_kernels_destroy(&gemm);
        ama10_ocl_destroy(&ctx);
        return rc == 0 ? 0 : -3;
    }

    if (mode_core_stack_selftest) {
        ama10_ocl_ctx_t ctx;
        ama10_ocl_kernels_t gemm;
        double hidden_rms = 0.0, event_delta_rms = 0.0;
        uint64_t extra_peak = 0;
        memset(&gemm, 0, sizeof(gemm));
        if (ama10_ocl_init(&ctx, plat, dev) != 0) {
            fprintf(stderr, "[CORE-STACK] OpenCL initialization failed for P%d:D%d.\n", plat, dev);
            return -1;
        }
        if (ama10_ocl_kernels_init(&gemm, &ctx) != 0) {
            fprintf(stderr, "[CORE-STACK] GEMM initialization failed device=%s\n", ctx.info.device_name);
            ama10_ocl_destroy(&ctx);
            return -2;
        }
        int rc = ama10_core_model_stack_self_test(&ctx, &gemm, core_stack_path,
            &hidden_rms, &event_delta_rms, &extra_peak);
        printf("[CORE-STACK] %s device=%s layers=%u hidden_rms=%.6e temporal_delta_rms=%.6e extra_peak=%llu bytes\n",
               rc == 0 ? "PASS" : "FAIL", ctx.info.device_name,
               (unsigned)AMA10_CORE_LAYERS, hidden_rms, event_delta_rms,
               (unsigned long long)extra_peak);
        ama10_ocl_kernels_destroy(&gemm);
        ama10_ocl_destroy(&ctx);
        return rc == 0 ? 0 : -3;
    }

    if (mode_core_vision_batch_smoke) {
        ama10_ocl_ctx_t ctx;
        ama10_ocl_kernels_t gemm;
        ama10_core_device_weights_t weights;
        ama10_cl_mem_t d_contexts = NULL, d_targets = NULL, d_queries = NULL;
        float *h_contexts = NULL, *h_targets = NULL;
        uint64_t record_ids[4] = {0u, 0u, 0u, 0u};
        ama10_core_vision_batch_stats_t stats;
        size_t latent_bytes = 4u * (size_t)AMA10_CORE_WIDTH * sizeof(float);
        size_t query_bytes = 4u * (size_t)AMA10_CORE_QUERY * sizeof(float);
        uint64_t live_before = 0u;
        double cosine_sum = 0.0;
        int rc = -1;
        memset(&gemm, 0, sizeof(gemm));
        memset(&weights, 0, sizeof(weights));
        memset(&stats, 0, sizeof(stats));
        if (ama10_ocl_init(&ctx, plat, dev) != 0) {
            fprintf(stderr, "[CORE-VISION-BATCH] OpenCL initialization failed for P%d:D%d.\n", plat, dev);
            return -1;
        }
        live_before = ctx.live_bytes;
        if (ama10_ocl_kernels_init(&gemm, &ctx) != 0) {
            fprintf(stderr, "[CORE-VISION-BATCH] GEMM initialization failed device=%s\n", ctx.info.device_name);
            ama10_ocl_destroy(&ctx);
            return -2;
        }
        if (ama10_core_checkpoint_load_device(&ctx, core_vision_checkpoint, &weights) != 0) {
            fprintf(stderr, "[CORE-VISION-BATCH] checkpoint load failed path=%s\n", core_vision_checkpoint);
            rc = -3; goto core_vision_batch_cleanup;
        }
        d_contexts = ama10_ocl_alloc(&ctx, latent_bytes);
        d_targets = ama10_ocl_alloc(&ctx, latent_bytes);
        d_queries = ama10_ocl_alloc(&ctx, query_bytes);
        h_contexts = (float *)malloc(latent_bytes);
        h_targets = (float *)malloc(latent_bytes);
        if (!d_contexts || !d_targets || !d_queries || !h_contexts || !h_targets) {
            fprintf(stderr, "[CORE-VISION-BATCH] batch allocation failed\n");
            rc = -4; goto core_vision_batch_cleanup;
        }
        if (ama10_core_vision_batch_encode(&ctx, &gemm, &weights, core_vision_pack,
                UINT64_C(0x2026121601), 0u, 4u, d_contexts, d_targets, d_queries,
                record_ids, &stats) != 0 ||
            ama10_ocl_d2h(&ctx, h_contexts, d_contexts, 0u, latent_bytes) != 0 ||
            ama10_ocl_d2h(&ctx, h_targets, d_targets, 0u, latent_bytes) != 0 ||
            ama10_ocl_finish(&ctx) != 0) {
            fprintf(stderr, "[CORE-VISION-BATCH] actual V224 train-batch encoding failed\n");
            rc = -5; goto core_vision_batch_cleanup;
        }
        for (uint32_t b = 0; b < 4u; ++b) {
            double dot = 0.0, cn = 0.0, tn = 0.0;
            for (uint32_t d = 0; d < AMA10_CORE_WIDTH; ++d) {
                double c = h_contexts[(size_t)b * AMA10_CORE_WIDTH + d];
                double t = h_targets[(size_t)b * AMA10_CORE_WIDTH + d];
                dot += c * t; cn += c * c; tn += t * t;
            }
            if (!(cn > 0.0) || !(tn > 0.0)) {
                fprintf(stderr, "[CORE-VISION-BATCH] zero-norm latent at row=%u\n", (unsigned)b);
                rc = -6; goto core_vision_batch_cleanup;
            }
            cosine_sum += dot / sqrt(cn * tn);
        }
        printf("[CORE-VISION-BATCH] PASS device=%s split=train records=%u patch_events=%u context_rms=%.6e target_rms=%.6e event_rms_mean=%.6e event_rms_max=%.6e active_fraction=%.6f mean_context_target_cosine=%.6f\n",
               ctx.info.device_name, stats.records, stats.patch_events, stats.context_rms,
               stats.target_rms, stats.visible_event_rms_mean, stats.visible_event_rms_max,
               stats.context_active_fraction, cosine_sum / 4.0);
        for (uint32_t l = 0; l < AMA10_CORE_LAYERS; ++l)
            printf("[CORE-VISION-LAYER-RMS] layer=%u max_train_event_rms=%.6e\n",
                   (unsigned)l, stats.visible_layer_rms_max[l]);
        for (uint32_t b = 0; b < 4u; ++b)
            printf("[CORE-VISION-RECORD] row=%u id=%llu\n", (unsigned)b,
                   (unsigned long long)record_ids[b]);
        rc = 0;

core_vision_batch_cleanup:
        if (d_contexts) ama10_ocl_free(&ctx, &d_contexts, latent_bytes);
        if (d_targets) ama10_ocl_free(&ctx, &d_targets, latent_bytes);
        if (d_queries) ama10_ocl_free(&ctx, &d_queries, query_bytes);
        free(h_contexts); free(h_targets);
        ama10_core_device_weights_release(&ctx, &weights);
        ama10_ocl_kernels_destroy(&gemm);
        if (ctx.live_bytes != live_before) {
            fprintf(stderr, "[CORE-VISION-BATCH] OpenCL allocation accounting mismatch before=%llu after=%llu\n",
                    (unsigned long long)live_before, (unsigned long long)ctx.live_bytes);
            if (rc == 0) rc = -7;
        }
        ama10_ocl_destroy(&ctx);
        return rc;
    }

    if (mode_core_vision_predictor_step) {
        int rc = run_core_v224_predictor_train(core_vision_pack,
            core_vision_checkpoint,
            core_candidate_out ? core_candidate_out : AMA10_CORE_V224_STEP_CANDIDATE,
            plat, dev, lr, core_predictor_variance_weight, 1u,
            core_training_seed);
        return rc == 0 ? 0 : -1;
    }

    if (mode_core_vision_predictor_train) {
        int rc = run_core_v224_predictor_train(core_vision_pack,
            core_vision_checkpoint,
            core_candidate_out ? core_candidate_out : AMA10_CORE_V224_TRAIN_CANDIDATE,
            plat, dev, lr, core_predictor_variance_weight,
            core_predictor_steps, core_training_seed);
        return rc == 0 ? 0 : -1;
    }

    if (mode_core_vision_branch_train) {
        const char *candidate = core_candidate_out ? core_candidate_out :
            "runs/p4_warehouse/checkpoints/image_jepa_train.ama";
        const char *target_checkpoint = core_vision_target_checkpoint ?
            core_vision_target_checkpoint : core_vision_checkpoint;
        int rc = run_core_vision_branch_train(core_vision_pack,
            core_vision_checkpoint, target_checkpoint, candidate, plat, dev, lr,
            core_branch_lr, core_branch_weight_decay,
            core_predictor_variance_weight, core_relational_weight,
            core_relational_temperature, core_predictor_steps,
            core_branch_batch,
            core_training_seed);
        return rc == 0 ? 0 : -1;
    }

    if (mode_core_c2ev_eval_dev) {
        const char *target_checkpoint = core_c2ev_target_checkpoint ?
            core_c2ev_target_checkpoint : core_vision_checkpoint;
        return run_core_c2ev_eval_dev(core_c2ev_pack,
            core_vision_checkpoint, target_checkpoint,
            core_c2ev_sample_seed, core_c2ev_sample_count, plat, dev);
    }

    if (mode_core_vision_heldout_eval) {
        int rc = run_core_v224_heldout_eval(core_vision_pack,
            core_filter_manifest, core_heldout_manifest,
            core_vision_checkpoint, core_eval_candidate, plat, dev);
        if (rc != 0) fprintf(stderr, "[CORE-HELDOUT] command returned rc=%d\n", rc);
        return rc == 0 ? 0 : -1;
    }

    if (mode_core_project_selftest) {
        ama10_ocl_ctx_t ctx;
        double max_abs = 0.0;
        if (ama10_ocl_init(&ctx, plat, dev) != 0) {
            fprintf(stderr, "[CORE-PROJECT] OpenCL initialization failed for P%d:D%d.\n", plat, dev);
            return -1;
        }
        int rc = ama10_core_project_self_test(&ctx, core_project_path, &max_abs);
        printf("[CORE-PROJECT] %s device=%s tensor=image_stem batch=2 max_abs_err=%.3e payload=BF16\n",
               rc == 0 ? "PASS" : "FAIL", ctx.info.device_name, max_abs);
        ama10_ocl_destroy(&ctx);
        return rc == 0 ? 0 : -2;
    }

    if (mode_core_objective_selftest) {
        ama10_ocl_ctx_t ctx;
        double loss_error = 0.0, gradient_error = 0.0;
        if (ama10_ocl_init(&ctx, plat, dev) != 0) {
            fprintf(stderr, "[CORE-OBJECTIVE] OpenCL initialization failed for P%d:D%d.\n", plat, dev);
            return -1;
        }
        int rc = ama10_core_objective_self_test(&ctx, &loss_error, &gradient_error);
        printf("[CORE-OBJECTIVE] %s device=%s loss_abs_err=%.3e gradient_max_abs_err=%.3e\n",
               rc == 0 ? "PASS" : "FAIL", ctx.info.device_name,
               loss_error, gradient_error);
        ama10_ocl_destroy(&ctx);
        return rc == 0 ? 0 : -2;
    }

    if (mode_core_predictor_selftest) {
        ama10_ocl_ctx_t ctx;
        double gradient_error = 0.0, mse_before = 0.0, mse_after = 0.0;
        if (ama10_ocl_init(&ctx, plat, dev) != 0) {
            fprintf(stderr, "[CORE-PREDICTOR] OpenCL initialization failed for P%d:D%d.\n", plat, dev);
            return -1;
        }
        int rc = ama10_core_predictor_self_test(&ctx, &gradient_error,
                                                 &mse_before, &mse_after);
        printf("[CORE-PREDICTOR] %s device=%s head_only=1 batch=4 H=1 "
               "gradient_max_abs_err=%.3e mse_before=%.7g mse_after=%.7g live_bytes=%llu\n",
               rc == 0 ? "PASS" : "FAIL", ctx.info.device_name, gradient_error,
               mse_before, mse_after, (unsigned long long)ctx.live_bytes);
        ama10_ocl_destroy(&ctx);
        return rc == 0 ? 0 : -2;
    }

    if (mode_core_residual_vjp_selftest) {
        ama10_ocl_ctx_t ctx;
        ama10_ocl_kernels_t gemm;
        double max_relative_error = 0.0;
        uint64_t extra_peak = 0u;
        int rc;
        memset(&gemm, 0, sizeof(gemm));
        if (ama10_ocl_init(&ctx, plat, dev) != 0) {
            fprintf(stderr, "[CORE-RESIDUAL-VJP] OpenCL initialization failed for P%d:D%d.\n",
                    plat, dev);
            return -1;
        }
        if (ama10_ocl_kernels_init(&gemm, &ctx) != 0) {
            fprintf(stderr, "[CORE-RESIDUAL-VJP] GEMM initialization failed device=%s\n",
                    ctx.info.device_name);
            ama10_ocl_destroy(&ctx);
            return -2;
        }
        rc = ama10_core_residual_vjp_self_test(&ctx, &gemm,
            &max_relative_error, &extra_peak);
        printf("[CORE-RESIDUAL-VJP] %s device=%s max_relative_error=%.6g extra_peak=%llu bytes\n",
               rc == 0 ? "PASS" : "FAIL", ctx.info.device_name,
               max_relative_error, (unsigned long long)extra_peak);
        ama10_ocl_kernels_destroy(&gemm);
        ama10_ocl_destroy(&ctx);
        return rc == 0 ? 0 : -3;
    }

    if (mode_core_synaptic_vjp_selftest) {
        ama10_ocl_ctx_t ctx;
        double max_abs_error = 0.0, max_fd_relative_error = 0.0;
        uint64_t extra_peak = 0u;
        int rc;
        if (ama10_ocl_init(&ctx, plat, dev) != 0) {
            fprintf(stderr, "[CORE-SYNAPTIC-VJP] OpenCL initialization failed for P%d:D%d.\n",
                    plat, dev);
            return -1;
        }
        rc = ama10_core_synaptic_vjp_self_test(&ctx, &max_abs_error,
                                                &max_fd_relative_error,
                                                &extra_peak);
        printf("[CORE-SYNAPTIC-VJP] %s device=%s fp64_max_abs_error=%.3e "
               "fd_max_relative_error=%.6g extra_peak=%llu bytes\n",
               rc == 0 ? "PASS" : "FAIL", ctx.info.device_name,
               max_abs_error, max_fd_relative_error,
               (unsigned long long)extra_peak);
        ama10_ocl_destroy(&ctx);
        return rc == 0 ? 0 : -3;
    }

    if (mode_core_input_projection_vjp_selftest) {
        ama10_ocl_ctx_t ctx;
        ama10_ocl_kernels_t gemm;
        double max_relative_error = 0.0;
        uint64_t extra_peak = 0u;
        int rc;
        memset(&gemm, 0, sizeof(gemm));
        if (ama10_ocl_init(&ctx, plat, dev) != 0) {
            fprintf(stderr, "[CORE-INPUT-VJP] OpenCL initialization failed for P%d:D%d.\n",
                    plat, dev);
            return -1;
        }
        if (ama10_ocl_kernels_init(&gemm, &ctx) != 0) {
            fprintf(stderr, "[CORE-INPUT-VJP] GEMM initialization failed device=%s\n",
                    ctx.info.device_name);
            ama10_ocl_destroy(&ctx);
            return -2;
        }
        rc = ama10_core_input_projection_vjp_self_test(&ctx, &gemm,
            &max_relative_error, &extra_peak);
        printf("[CORE-INPUT-VJP] %s device=%s max_relative_error=%.6g extra_peak=%llu bytes\n",
               rc == 0 ? "PASS" : "FAIL", ctx.info.device_name,
               max_relative_error, (unsigned long long)extra_peak);
        ama10_ocl_kernels_destroy(&gemm);
        ama10_ocl_destroy(&ctx);
        return rc == 0 ? 0 : -3;
    }

    if (mode_core_event_tape_selftest) {
        ama10_ocl_ctx_t ctx;
        ama10_ocl_kernels_t gemm;
        ama10_core_device_weights_t weights;
        double max_abs_error = 0.0;
        int rc = -1;
        memset(&gemm, 0, sizeof(gemm));
        memset(&weights, 0, sizeof(weights));
        if (ama10_ocl_init(&ctx, plat, dev) != 0) {
            fprintf(stderr, "[CORE-EVENT-TAPE] OpenCL initialization failed for P%d:D%d.\n",
                    plat, dev);
            return -1;
        }
        if (ama10_ocl_kernels_init(&gemm, &ctx) != 0 ||
            ama10_core_checkpoint_load_device(&ctx, core_vision_checkpoint,
                &weights) != 0) {
            fprintf(stderr, "[CORE-EVENT-TAPE] GEMM/checkpoint initialization failed.\n");
            ama10_core_device_weights_release(&ctx, &weights);
            ama10_ocl_kernels_destroy(&gemm);
            ama10_ocl_destroy(&ctx);
            return -2;
        }
        rc = ama10_core_vision_encoder_event_tape_self_test(&ctx, &gemm,
            &weights, core_vision_pack, core_training_seed,
            core_branch_batch, &max_abs_error);
        printf("[CORE-EVENT-TAPE] %s device=%s max_abs_error=%.3e batch=%u pack=%s seed=%llu\n",
               rc == 0 ? "PASS" : "FAIL", ctx.info.device_name,
               max_abs_error, core_branch_batch, core_vision_pack,
               (unsigned long long)core_training_seed);
        ama10_core_device_weights_release(&ctx, &weights);
        ama10_ocl_kernels_destroy(&gemm);
        ama10_ocl_destroy(&ctx);
        return rc == 0 ? 0 : -3;
    }

    if (mode_core_branch_optimizer_selftest) {
        ama10_ocl_ctx_t ctx;
        double max_abs_error = 0.0;
        uint64_t extra_peak = 0u;
        int rc;
        if (ama10_ocl_init(&ctx, plat, dev) != 0) {
            fprintf(stderr, "[CORE-BRANCH-OPT] OpenCL initialization failed for P%d:D%d.\n",
                    plat, dev);
            return -1;
        }
        rc = ama10_core_branch_optimizer_self_test(&ctx, &max_abs_error,
                                                    &extra_peak);
        printf("[CORE-BRANCH-OPT] %s device=%s max_abs_error=%.3e extra_peak=%llu bytes\n",
               rc == 0 ? "PASS" : "FAIL", ctx.info.device_name,
               max_abs_error, (unsigned long long)extra_peak);
        ama10_ocl_destroy(&ctx);
        return rc == 0 ? 0 : -2;
    }

    if (mode_core_candidate_selftest) {
        int rc = ama10_core_candidate_self_test();
        printf("[CORE-CANDIDATE] %s payload_bytes=%llu atomic_rename=1 overwrite=refused\n",
               rc == 0 ? "PASS" : "FAIL",
               (unsigned long long)AMA10_CORE_WEIGHT_BYTES);
        return rc == 0 ? 0 : -1;
    }

    if (mode_core_vision_pairs_selftest) {
        int rc = ama10_core_vision_pairs_self_test();
        printf("[CORE-VISION-PAIRS] %s patches=4x8x8xRGB query=32 train_only=1 caption_reads=0\n",
               rc == 0 ? "PASS" : "FAIL");
        return rc == 0 ? 0 : -1;
    }

    if (mode_core_load_checkpoint) {
        ama10_ocl_ctx_t ctx;
        ama10_core_device_weights_t weights;
        size_t actual_bytes = 0;
        uint64_t before_bytes, after_bytes, released_bytes;
        int cl_status = 0;
        memset(&weights, 0, sizeof(weights));
        if (ama10_ocl_init(&ctx, plat, dev) != 0) {
            fprintf(stderr, "[CORE-LOAD] OpenCL initialization failed for P%d:D%d.\n", plat, dev);
            return -1;
        }
        before_bytes = ctx.live_bytes;
        int load_rc = ama10_core_checkpoint_load_device(&ctx, core_load_path, &weights);
        if (load_rc == 0)
            (void)ama10_ocl_mem_size(&ctx, weights.bf16_weights, &actual_bytes, &cl_status);
        after_bytes = ctx.live_bytes;
        if (load_rc != 0 || actual_bytes < weights.payload_bytes || cl_status != 0 ||
            after_bytes < before_bytes || after_bytes - before_bytes < weights.payload_bytes) {
            fprintf(stderr, "[CORE-LOAD] FAIL device=%s rc=%d cl=%d requested=%llu allocated=%llu live_delta=%llu\n",
                    ctx.info.device_name, load_rc, cl_status,
                    (unsigned long long)weights.payload_bytes,
                    (unsigned long long)actual_bytes,
                    (unsigned long long)(after_bytes >= before_bytes ? after_bytes - before_bytes : 0u));
            ama10_core_device_weights_release(&ctx, &weights);
            ama10_ocl_destroy(&ctx);
            return -2;
        }
        printf("[CORE-LOAD] PASS device=%s seed=%llu tensors=%u payload=%llu allocated=%llu live_delta=%llu checksum=verified\n",
               ctx.info.device_name, (unsigned long long)weights.seed,
               (unsigned)weights.manifest.tensor_count,
               (unsigned long long)weights.payload_bytes,
               (unsigned long long)actual_bytes,
               (unsigned long long)(after_bytes - before_bytes));
        ama10_core_device_weights_release(&ctx, &weights);
        released_bytes = ctx.live_bytes;
        ama10_ocl_destroy(&ctx);
        if (released_bytes != before_bytes) {
            fprintf(stderr, "[CORE-LOAD] release accounting mismatch before=%llu after=%llu\n",
                    (unsigned long long)before_bytes, (unsigned long long)released_bytes);
            return -3;
        }
        return 0;
    }

    if (mode_core_init_checkpoint) {
        uint64_t seed = 0;
        ama10_core_manifest_t manifest;
        if (!core_init_path || ama10_core_checkpoint_create(core_init_path, core_init_seed) != 0 ||
            ama10_core_checkpoint_verify(core_init_path, &seed, &manifest) != 0) {
            fprintf(stderr, "[CORE-INIT] failed path=%s (target must be new and end in .ama)\n",
                    core_init_path ? core_init_path : "(null)");
            return -1;
        }
        printf("[CORE-INIT] PASS path=%s seed=%llu params=%llu bytes=%llu tensors=%u checksum=verified\n",
               core_init_path, (unsigned long long)seed,
               (unsigned long long)manifest.parameter_count,
               (unsigned long long)manifest.file_bytes, (unsigned)manifest.tensor_count);
        return 0;
    }

    if (mode_prepare_typed_sft) {
        if (seq < 2) {
            fprintf(stderr, "[TYPED-SFT-CONVERT] --seq must be at least 2.\n");
            return -1;
        }
        ama10_typed_sft_report_t report;
        memset(&report, 0, sizeof(report));
        int rc = ama10_typed_sft_prepare_file(typed_sft_input, typed_sft_output,
                                               (uint32_t)seq, &report);
        printf("[TYPED-SFT-CONVERT] %s rc=%d rows=%llu valid_records=%llu rejected_records=%llu width=%u input=%llu output=%llu\n",
               rc == 0 ? "PASS" : "FAIL", rc,
               (unsigned long long)report.output_rows,
               (unsigned long long)report.valid_records,
               (unsigned long long)report.rejected_records,
               report.input_width,
               (unsigned long long)report.input_bytes,
               (unsigned long long)report.output_bytes);
        if (report.input_sha256[0]) printf("[TYPED-SFT-INPUT-SHA256] %s\n", report.input_sha256);
        if (report.output_sha256[0]) printf("[TYPED-SFT-OUTPUT-SHA256] %s\n", report.output_sha256);
        return rc == 0 ? 0 : -1;
    }

    if (mode_jepa_query_selftest) {
        int rc = ama10_jepa_query_self_test();
        printf("[JEPA-QUERY-SELF-TEST] %s backend=CPU schema=%u features=%u\n",
               rc == 0 ? "PASS" : "FAIL",
               AMA10_JEPA_QUERY_SCHEMA_VERSION, AMA10_JEPA_QUERY_FEATURES);
        return rc == 0 ? 0 : -1;
    }

    if (mode_jepa_v224_pair_selftest) {
        const char *pack_path = "runs/multimodal_prod/vision_flickr224.bin";
        const char *manifest_path = "runs/multimodal_prod/vision_caption_expansion.json";
        ama10_jepa_v224_selftest_report_t report;
        memset(&report, 0, sizeof(report));
        int rc = ama10_jepa_v224_self_test(pack_path, manifest_path, &report);
        printf("[JEPA-V224-PAIR-CLI] %s raw_train=%llu eligible=%llu excluded=%llu pairs=%llu heldout_read_only=%llu exact_rgb=%llu exact_caption=%llu phash_hamming_le4=%llu\n",
               rc == 0 ? "PASS" : "FAIL",
               (unsigned long long)report.training_records_scanned,
               (unsigned long long)report.eligible_train_records,
               (unsigned long long)report.excluded_train_records,
               (unsigned long long)report.pairs_validated,
               (unsigned long long)report.heldout_records_hashed,
               (unsigned long long)report.exact_rgb_matches,
               (unsigned long long)report.exact_caption_matches,
               (unsigned long long)report.phash_near_matches);
        if (rc == 0) {
            printf("[JEPA-V224-PACK-SHA256] "); print_sha256_hex(report.pack_sha256); printf("\n");
            printf("[JEPA-V224-HELDOUT-SHA256] "); print_sha256_hex(report.heldout_sha256);
            printf(" manifest_sha256="); print_sha256_hex(report.expected_heldout_sha256); printf("\n");
            printf("[JEPA-V224-EXCLUSION] rule_version=%u excluded_ids_sha256=",
                   AMA10_JEPA_V224_CAPTION_FILTER_VERSION);
            print_sha256_hex(report.excluded_train_ids_sha256); printf("\n");
        }
        return rc == 0 ? 0 : -1;
    }

    if (mode_list) {
        ama10_ocl_device_info_t devs[16];
        int nd = ama10_ocl_list_devices(devs, 16);
        printf("=== AMA-10 UNIFIED OPENCL-ONLY DEVICE DISCOVERY (Found %d device(s)) ===\n", nd);
        for (int i = 0; i < nd; ++i) {
            ama10_ocl_ctx_t ctx;
            if (ama10_ocl_init(&ctx, devs[i].platform_idx, devs[i].device_idx) == 0) {
                ama10_ocl_device_info_t *d = &ctx.info;
                printf("  [P%d:D%d] %s | %s | %s\n", d->platform_idx, d->device_idx, d->device_name, d->platform_name, d->is_unified_mem ? "iGPU/Unified" : (d->is_gpu ? "dGPU" : "CPU"));
                printf("          CUs=%u @ %u MHz | Global=%.1f MB (MaxAlloc=%.1f MB) | Local=%u KB | MaxWG=%zu | BW=%.1f GB/s\n",
                       d->compute_units, d->max_clock_mhz, (double)d->global_mem_bytes / 1048576.0,
                       (double)d->max_mem_alloc_bytes / 1048576.0, (unsigned)(d->local_mem_bytes / 1024ULL), d->max_wg_size, d->probe_bw_gbs);
                printf("          EMPIRICAL PROBE: PTX_BF16_MMA=%d (err=%.2e) | PTX_SHFL=%d | PTX_DP4A=%d | PTX_F32_ATOM=%d | FP16=%d | SG=%d | CoopMatExt=%d\n",
                       d->verified_ptx_bf16_mma, d->probe_mma_err, d->verified_ptx_shfl, d->verified_ptx_dp4a, d->verified_ptx_f32_atom,
                       d->verified_fp16, d->verified_subgroups, d->has_coop_matrix_ext);
                ama10_ocl_destroy(&ctx);
            }
        }
        return 0;
    }

    if (mode_bgemm) {
        ama10_ocl_ctx_t ctx; ama10_ocl_kernels_t kern;
        if (ama10_ocl_init(&ctx, plat, dev) != 0) { fprintf(stderr, "OpenCL init failed!\n"); return -1; }
        if (ama10_ocl_kernels_init(&kern, &ctx) != 0) { fprintf(stderr, "Kernel build failed!\n"); ama10_ocl_destroy(&ctx); return -2; }
        ama10_ocl_autotune_gemm(&ctx, &kern, 1, 1);
        ama10_ocl_kernels_destroy(&kern);
        ama10_ocl_destroy(&ctx);
        return 0;
    }

    if (mode_selftest) {
        int rc = ama10_unified_self_test(plat, dev);
        int typed_sft_rc = ama10_typed_sft_self_test();
        printf("[TYPED-SFT-SELF-TEST] %s assistant_mask=next-token eos_supervised=1 msg_end_supervised=0\n",
               typed_sft_rc == 0 ? "PASS" : "FAIL");
        printf("  [INFO] Multimodal held-out metrics require --multimodal-eval with loaded weights and real datasets.\n");
        return (rc == 0 && typed_sft_rc == 0) ? 0 : -1;
    }

    if (mode_upload_selftest) {
        ama10_ocl_ctx_t ctx;
        if (ama10_ocl_init(&ctx, plat, dev) != 0) {
            fprintf(stderr, "[UPLOAD-SELF-TEST] OpenCL initialization failed for P%d:D%d.\n", plat, dev);
            return -1;
        }
        int rc = ama10_ocl_upload_chunk_self_test(&ctx);
        if (rc != 0)
            fprintf(stderr, "[UPLOAD-SELF-TEST] FAIL rc=%d device=%s\n", rc, ctx.info.device_name);
        ama10_ocl_destroy(&ctx);
        return rc == 0 ? 0 : -1;
    }

    if (mode_jepa_selftest) {
        ama10_ocl_ctx_t ctx;
        ama10_ocl_kernels_t kern;
        if (ama10_ocl_init(&ctx, plat, dev) != 0) {
            fprintf(stderr, "[JEPA-SEQ-SELF-TEST] OpenCL initialization failed for P%d:D%d.\n", plat, dev);
            return -1;
        }
        if (ama10_ocl_kernels_init(&kern, &ctx) != 0) {
            fprintf(stderr, "[JEPA-SEQ-SELF-TEST] OpenCL kernel build failed on %s.\n", ctx.info.device_name);
            ama10_ocl_destroy(&ctx);
            return -2;
        }
        double output_err = 0.0, state_err = 0.0, hub_sensitivity = 0.0, fd_rel = 0.0, fd_abs = 0.0;
        int rc = ama10_jepa_core_sequence_self_test(&ctx, &kern, &output_err, &state_err, &hub_sensitivity);
        int bwd_rc = rc == 0 ? ama10_jepa_core_backward_self_test(&ctx, &kern, &fd_rel, &fd_abs) : -1;
        printf("[JEPA-SEQ-SELF-TEST] %s device=%s output_max_err=%.3e state_max_err=%.3e hub_min_sensitivity=%.3e\n",
               rc == 0 ? "PASS" : "FAIL", ctx.info.device_name, output_err, state_err, hub_sensitivity);
        printf("[JEPA-BWD-SELF-TEST] %s max_rel_err=%.3e max_abs_err=%.3e\n",
               bwd_rc == 0 ? "PASS" : "FAIL", fd_rel, fd_abs);
        ama10_ocl_kernels_destroy(&kern);
        ama10_ocl_destroy(&ctx);
        return (rc == 0 && bwd_rc == 0) ? 0 : -3;
    }

    if (mode_jepa_objective_selftest) {
        ama10_ocl_ctx_t ctx;
        if (ama10_ocl_init(&ctx, plat, dev) != 0) {
            fprintf(stderr, "[JEPA-OBJECTIVE-SELF-TEST] OpenCL initialization failed for P%d:D%d.\n", plat, dev);
            return -1;
        }
        ama10_jepa_objective_test_metrics_t metrics;
        memset(&metrics, 0, sizeof(metrics));
        int rc = ama10_jepa_objective_self_test(&ctx, &metrics);
        printf("[JEPA-OBJECTIVE-SELF-TEST] %s device=%s fwd_norm_err=%.3e all_grad_norm_err=%.3e sampled_centered_fd_norm_err=%.3e modes=detached+symmetric N1_skip=checked\n",
               rc == 0 ? "PASS" : "FAIL", ctx.info.device_name,
               metrics.max_forward_normalized_error, metrics.max_gradient_normalized_error,
               metrics.max_sampled_centered_fd_normalized_error);
        ama10_ocl_destroy(&ctx);
        return rc == 0 ? 0 : -2;
    }

    if (mode_jepa_qcps_selftest) {
        ama10_ocl_ctx_t ctx;
        if (ama10_ocl_init(&ctx, plat, dev) != 0) {
            fprintf(stderr, "[JEPA-QCPS-SELF-TEST] OpenCL initialization failed for P%d:D%d.\n", plat, dev);
            return -1;
        }
        double fwd = 0.0, grad = 0.0, fd = 0.0, nonint = 0.0;
        int rc = ama10_jepa_qcps_self_test(&ctx, &fwd, &grad, &fd, &nonint);
        printf("[JEPA-QCPS-SELF-TEST] %s device=%s fwd_norm_err=%.3e all_grad_norm_err=%.3e sampled_fd_norm_err=%.3e replay_norm_err=%.3e target_api=absent horizon=3 rows=2\n",
               rc == 0 ? "PASS" : "FAIL", ctx.info.device_name, fwd, grad, fd, nonint);
        ama10_ocl_destroy(&ctx);
        return rc == 0 ? 0 : -2;
    }

    if (mode_jepa_checkpoint_selftest) {
        int rc = ama10_jepa_v224_checkpoint_self_test();
        return rc == 0 ? 0 : -1;
    }

    if (mode_generation_lock_selftest) {
        int rc = ama10_unified_checkpoint_self_test(plat, dev);
        return rc == 0 ? 0 : -1;
    }

    if (mode_jepa_v224_train_selftest) {
        int rc = ama10_jepa_v224_train_adam_self_test();
        printf("[JEPA-V224-TRAIN-SELF-TEST] %s backend=CPU adam=checked finite_rejection=no_partial_mutation\n",
               rc == 0 ? "PASS" : "FAIL");
        return rc == 0 ? 0 : -1;
    }

    if (mode_jepa_joint_stage_selftest) {
        int rc = ama10_jepa_v224_joint_stage_self_test();
        int codec_rc = ama10_unified_jepa_opt_codec_self_test();
        printf("[JEPA-JOINT-STAGE-SELF-TEST] %s backend=CPU candidate=QCPS+cursor atomic_staging=checked failure_rollback=checked generation_path=AMJ1 JVC_import=PASS protected_pending=byte_stable source_alias_pending=byte_stable traversal=PASS exclusive_lock=PASS optimizer_codec_roundtrip=%s qcps_flag_mismatch_reject=%s\n",
               rc == 0 && codec_rc == 0 ? "PASS" : "FAIL",
               codec_rc == 0 ? "PASS" : "FAIL",
               codec_rc == 0 ? "PASS" : "FAIL");
        return rc == 0 && codec_rc == 0 ? 0 : -1;
    }

    if (mode_jepa_v224_eval_selftest) {
        int rc = ama10_jepa_v224_eval_self_test();
        int validator_rc = ama10_jepa_v224_validator_self_test();
        printf("[C2EV-EVAL-SELF-TEST] %s backend=CPU split_hashes=isolated one_shot=checked caption_boundary=%s\n",
               rc == 0 && validator_rc == 0 ? "PASS" : "FAIL",
               validator_rc == 0 ? "PASS" : "FAIL");
        return rc == 0 && validator_rc == 0 ? 0 : -1;
    }

    if (mode_jepa_v224_eval_dev || mode_jepa_v224_eval_final) {
        return run_jepa_v224_c2ev_eval(ckpt, jepa_v224_vision, jepa_c2ev_pack,
            jepa_eval_out, jepa_eval_marker, jepa_eval_prompt,
            max_new > 0 ? max_new : 128, jepa_seed,
            mode_jepa_v224_eval_final, plat, dev);
    }

    if (mode_jepa_v224_retrieval_dev) {
        const char *source_core = jepa_source_core ? jepa_source_core :
            (path_has_extension_ascii_ci(ckpt, ".amj1") ?
             "runs/p4_warehouse/checkpoints/candidate.ama" : ckpt);
        return run_jepa_v224_paired_retrieval_dev(ckpt, source_core,
            jepa_v224_vision, jepa_v224_pack, jepa_v224_filter,
            jepa_c2ev_pack, (uint32_t)jepa_retrieval_samples,
            jepa_seed, plat, dev);
    }

    if (mode_jepa_v224_dry) {
        return run_jepa_v224_dry_step(ckpt, jepa_v224_vision, jepa_v224_pack,
                                      jepa_seed, jepa_gate_mode, plat, dev);
    }

    if (mode_train_jepa_v224) {
        return run_jepa_v224_train(ckpt, jepa_v224_joint_ckpt, jepa_v224_vision,
            jepa_v224_pack, jepa_v224_filter, jepa_v224_candidate, jepa_seed, jepa_gate_mode,
            steps, jepa_lr, plat, dev);
    }

    if (mode_train_jepa_v224_typed_sft) {
        if (jepa_text_grad_accum <= 0 || !isfinite(jepa_text_loss_scale) ||
            jepa_text_loss_scale <= 0.0f || !typed_sft_dataset || !typed_sft_dataset[0]) {
            fprintf(stderr, "[JEPA-V224-TYPED-SFT] invalid --typed-sft-dataset/--jepa-text-scale/--jepa-text-ga values\n");
            return -2;
        }
        return run_jepa_v224_typed_sft_train(ckpt, jepa_typed_sft_joint_ckpt,
            jepa_v224_vision, jepa_v224_pack, jepa_v224_filter,
            jepa_v224_candidate, jepa_seed, jepa_gate_mode, steps, jepa_lr,
            typed_sft_dataset, jepa_text_loss_scale,
            (uint32_t)jepa_text_grad_accum, plat, dev);
    }

    if (mig_src && mig_dst) {
        ama10_unified_cfg_t cfg; ama10_unified_default_cfg(&cfg);
        cfg.batch_size = 1; cfg.max_byte_len = 256; cfg.max_core_len = 256;
        ama10_unified_t m;
        if (ama10_unified_init(&m, &cfg, plat, dev) != 0) return -1;
        int rc = ama10_unified_migrate_prune_amu1(&m, mig_src, mig_dst);
        ama10_unified_destroy(&m);
        return rc;
    }

    if (see_img || listen_wav || speak_txt || imagine_prompt) {
        ama10_unified_cfg_t cfg; ama10_unified_default_cfg(&cfg);
        cfg.batch_size = 1; cfg.max_byte_len = 256; cfg.max_core_len = 256;
        ama10_unified_t m;
        if (ama10_unified_init(&m, &cfg, plat, dev) != 0) return -1;
        int source_load_rc = ama10_unified_load_readonly(&m, ckpt);
        if (source_load_rc != 0 || !m.weights_valid) {
            fprintf(stderr, "[MM-INFER] failed to read-only load source core %s rc=%d weights_valid=%d\n",
                    ckpt, source_load_rc, m.weights_valid);
            ama10_unified_destroy(&m);
            return -2;
        }
        const char *mm_ckpt = "runs/p4_warehouse/checkpoints/multimodal_checkpoint.mmb2";
        int rc = 0;
        if (see_img)        rc |= ama10_multimodal_cli_see(&m, mm_ckpt, see_img, see_prompt);
        if (listen_wav)     rc |= ama10_multimodal_cli_listen(&m, mm_ckpt, listen_wav);
        if (speak_txt)      rc |= ama10_multimodal_cli_speak(&m, mm_ckpt, speak_txt, wav_out);
        if (imagine_prompt) rc |= ama10_multimodal_cli_imagine(&m, mm_ckpt, imagine_prompt, img_out, (steps > 4 && steps <= 100) ? steps : 32, cfg_scale, gen_seed);
        ama10_unified_destroy(&m);
        return rc;
    }

    if (mode_train_mm) {
        ama10_unified_cfg_t cfg; ama10_unified_default_cfg(&cfg);
        cfg.batch_size = 1; cfg.max_byte_len = 256; cfg.max_core_len = 256;
        ama10_unified_t m;
        if (ama10_unified_init(&m, &cfg, plat, dev) != 0) { fprintf(stderr, "OpenCL init failed!\n"); return -1; }
        snprintf(m.opt_offload_path, sizeof(m.opt_offload_path), "%s.opt", ckpt);
        if (ama10_unified_generation_lock_acquire(&m, ckpt) != 0) {
            fprintf(stderr, "[MM-TRAIN] generation writer lock is held or stale; refusing load/recovery: %s.lock\n",
                    ckpt);
            ama10_unified_destroy(&m);
            return -4;
        }
        if (ama10_unified_load(&m, ckpt) != 0) { fprintf(stderr, "Cannot load CORE %s\n", ckpt); ama10_unified_destroy(&m); return -2; }
        if (unfreeze_core) {
            int opt_restore_rc = ama10_unified_restore_opt_cache(&m);
            if (opt_restore_rc == 0)
                printf("[MM-TRAIN] Restored checkpoint-bound core optimizer from %s.\n", m.opt_offload_path);
            else {
                fprintf(stderr, "[MM-TRAIN] Refusing core update without a matching versioned optimizer sidecar (rc=%d); no implicit optimizer reset is allowed.\n", opt_restore_rc);
                ama10_unified_destroy(&m);
                return -3;
            }
        }
        char mm_ckpt[600]; snprintf(mm_ckpt, sizeof(mm_ckpt), "runs/p4_warehouse/checkpoints/multimodal_checkpoint.mmb2");
        ama10_multimodal_report_t mm;
        printf("=== AMA-10 AMA-Synapse Omni (CORE) %.2fM OPENCL PRODUCTION MULTIMODAL TRAINING (%s | opt_step=%d) ===\n",
               (double)m.total_params / 1e6, m.ocl.info.device_name, m.opt_step);
        int rc = ama10_multimodal_train_unified(&m, "runs/multimodal_prod", mm_ckpt, mm_epochs, (lr > 5e-4f) ? lr : 8.0e-4f, unfreeze_core, &mm);
        if (rc == 0 && unfreeze_core) {
            int save_rc = ama10_unified_save(&m, ckpt);
            int opt_rc = save_rc == 0 ? ama10_unified_flush_opt_cache(&m) : -1;
            if (save_rc != 0 || opt_rc != 0) {
                fprintf(stderr, "[MM-TRAIN] Failed to persist core checkpoint/optimizer (%d/%d).\n", save_rc, opt_rc);
                rc = -3;
            }
        }
        ama10_unified_destroy(&m);
        return rc;
    }

    if (mode_mm) {
        ama10_unified_cfg_t cfg; ama10_unified_default_cfg(&cfg);
        cfg.batch_size = 1; cfg.max_byte_len = 256; cfg.max_core_len = 256;
        ama10_unified_t m;
        if (ama10_unified_init(&m, &cfg, plat, dev) != 0) { fprintf(stderr, "OpenCL init failed!\n"); return -1; }
        int source_load_rc = ama10_unified_load_readonly(&m, ckpt);
        if (source_load_rc != 0 || !m.weights_valid) {
            fprintf(stderr, "[MM-EVAL] Cannot read-only load source checkpoint %s rc=%d; refusing random-weight evaluation.\n",
                    ckpt, source_load_rc);
            ama10_unified_destroy(&m);
            return -2;
        }
        ama10_multimodal_report_t mm;
        int eval_rc = ama10_multimodal_run_full_eval(&m, "runs/multimodal_eval", &mm);
        printf("=== AMA-10 v2 PRODUCTION MULTIMODAL HELD-OUT EVALUATION (%s rc=%d | Thinker=%d real_data=%d) ===\n",
               eval_rc == 0 ? "COMPLETE" : "INCOMPLETE", eval_rc, mm.used_1b_backbone, mm.used_real_datasets);
        printf("  [Continuous Speech N=%d] ASR WER=%.4f CER=%.4f | Talker MelCorr=%.4f | Vocos L1=%.4f (%d wavs)\n",
               mm.asr_test_n, mm.asr_wer, mm.asr_cer, mm.tts_spectral_corr, mm.tts_vocos_l1, mm.tts_wavs_written);
        printf("  [Live 10ms PCM-VAD] speech_hits=%d/%d onset_fr=%d | pure_noise_false=%d/%d | lat=%.3f ms/clip\n",
               mm.vad_barge_in_hits, mm.vad_barge_in_total, mm.vad_barge_in_frame, mm.vad_false_triggers, mm.vad_noise_clips_tested, mm.vad_latency_ms);
        printf("  [224x224 Flickr8k Vision N=%d] Cap_BPB=%.4f | InfoNCE Top-1=%.2f%% Top-5=%.2f%% | Masked50%% Inpaint PSNR=%.2f dB\n",
               mm.vision_test_n, mm.vision_cap_bpb, mm.img_text_top1 * 100.0f, mm.img_text_top5 * 100.0f, mm.img_gen_psnr_db);
        printf("  [64x64 RGB Video/Physics Zero-Leak] Rollout MSE: %.3f -> %.3f (temp_cons=%.3f) | StatePSNR=%.2f dB\n",
               mm.physics_g_init, mm.physics_g_final, mm.video_temp_consistency, mm.video_next_psnr_db);
        printf("  [Shared Cognition] CSM=%d | BDH 8-Item Interfering Recall Acc=%.1f%% (cos=%.4f)\n",
               mm.shared_csm_verified, mm.bdh_multi_recall_acc * 100.0f, mm.bdh_xmodal_cos);
        ama10_unified_destroy(&m);
        return eval_rc;
    }

    if (mode_bstep) {
        ama10_unified_cfg_t cfg; ama10_unified_default_cfg(&cfg);
        cfg.batch_size = batch; cfg.max_byte_len = seq; cfg.max_core_len = seq;
        ama10_unified_t m;
        if (ama10_unified_init(&m, &cfg, plat, dev) != 0) { fprintf(stderr, "Init failed!\n"); return -1; }
        m.vram_cap_ratio = vram_cap;
        snprintf(m.opt_offload_path, sizeof(m.opt_offload_path), "%s.opt", ckpt);
        int source_load_rc = ama10_unified_load_readonly(&m, ckpt);
        int loaded = source_load_rc == 0 && m.weights_valid;
        if (!loaded) {
            fprintf(stderr, "[--bstep] Cannot read-only load source checkpoint %s rc=%d; refusing random-weight benchmark.\n",
                    ckpt, source_load_rc);
            ama10_unified_destroy(&m);
            return -2;
        }
        printf("=== AMA-10 FAIR PRODUCTION STEP BENCHMARK (%s | B=%d L=%d GA=%d | %d B/step | loaded=%d step=%d) ===\n",
               m.ocl.info.device_name, batch, seq, ga, batch * seq * ga, loaded, m.opt_step);

        char sp[512]; snprintf(sp, sizeof(sp), "%s/v3_c001_train_bytes.bin", shard_dir);
        size_t fsz = 0; uint8_t *raw = load_file_bytes(sp, &fsz);
        if (!raw) { snprintf(sp, sizeof(sp), "%s/p4_c001_train_bytes.bin", shard_dir); raw = load_file_bytes(sp, &fsz); }
        size_t need = (size_t)batch * (size_t)seq * (size_t)ga;
        uint16_t *b_ids = (uint16_t *)malloc(need * sizeof(uint16_t));
        for (size_t i = 0; i < need; ++i) b_ids[i] = raw ? (uint16_t)raw[i % fsz] : (uint16_t)((i * 37 + 65) & 127);

        ama10_unified_acquire_train_resources(&m);
        for (int pass = 0; pass < 2; ++pass) {
            /* Reload exact identical AMU1 weights before each pass for 100% fair A/B comparison! */
            if (loaded && pass == 1 && ama10_unified_load_readonly(&m, ckpt) != 0) {
                fprintf(stderr, "[--bstep] Cannot read-only reload source checkpoint %s for pass 2.\n", ckpt);
                free(raw); free(b_ids); ama10_unified_destroy(&m); return -2;
            }
            m.kern.force_portable_gemm = (pass == 0) ? 1 : 0;
            m.prof_fwd_ms = m.prof_bwd_ms = m.prof_opt_ms = m.prof_step_flops = 0.0;
            /* 1 warmup microbatch (not counted) */
            ama10_unified_zero_grads(&m);
            ama10_unified_accum_step(&m, b_ids, batch, seq);
            m.prof_fwd_ms = m.prof_bwd_ms = m.prof_opt_ms = m.prof_step_flops = 0.0;

            double t0 = ama10_time_ms();
            ama10_unified_zero_grads(&m);
            float ce_sum = 0.0f;
            for (int g = 0; g < ga; ++g)
                ce_sum += ama10_unified_accum_step(&m, b_ids + (size_t)g * (size_t)(batch * seq), batch, seq);
            ama10_unified_opt_step(&m, lr, 1.0f / (float)ga);
            double tot_ms = ama10_time_ms() - t0;
            double raw_bs = (double)(batch * seq * ga) / (tot_ms / 1000.0);
            double ref_ts = raw_bs / 3.632;
            double tflops = (m.prof_step_flops / 1e12) / (tot_ms / 1000.0);
            ama10_memory_audit_t aud; ama10_unified_audit_memory(&m, &aud);
            printf("  [%s] T_step=%.1f ms (fwd=%.1f bwd=%.1f opt=%.1f) | %.1f B/s | %.1f RefTok/s | %.2f TFLOP/s | bpb=%.4f R=%.2f | VRAM=%.0f MB RAM=%.0f MB\n",
                   (pass == 0) ? "BEFORE (Portable FP32 64x64)" : "AFTER  (PTX-MMA+Autotune+KUDA)",
                   tot_ms, m.prof_fwd_ms, m.prof_bwd_ms, m.prof_opt_ms, raw_bs, ref_ts, tflops,
                   (ce_sum / (float)ga) / 0.69314718f, m.last_comp_ratio, aud.m_total_dev_mb, aud.host_ram_mb);
        }
        free(raw); free(b_ids);
        ama10_unified_destroy(&m);
        return 0;
    }

    if (mode_pareto) {
        int q_modes[3] = {16, 8, 4};
        printf("=== AMA-10 FULL 265M AMA-SYNAPSE OMNI (CORE) CROSS-DEVICE OPENCL PARETO FRONTIER (ZERO MODEL SHRINKING!) ===\n");
        for (int qi = 0; qi < 3; ++qi) {
            ama10_unified_cfg_t cfg; ama10_unified_default_cfg(&cfg);
            cfg.batch_size = 1; cfg.max_byte_len = 256; cfg.max_core_len = 256;
            ama10_unified_t m;
            if (ama10_unified_init(&m, &cfg, plat, dev) != 0) return -1;
            int source_load_rc = ama10_unified_load_readonly(&m, ckpt);
            if (source_load_rc != 0 || !m.weights_valid) {
                fprintf(stderr, "[--pareto-edge] Cannot read-only load source checkpoint %s rc=%d.\n",
                        ckpt, source_load_rc);
                ama10_unified_destroy(&m);
                return -2;
            }
            if (q_modes[qi] < 16) ama10_unified_quantize_weights(&m, q_modes[qi]);
            double ttft = 0.0, tok_s = 0.0, b_s = 0.0;
            ama10_unified_bench_long_ctx(&m, 16, 16, &ttft, &tok_s, &b_s);
            ama10_memory_audit_t aud; ama10_unified_audit_memory(&m, &aud);
            printf("  [%s | %s] TTFT=%.1f ms | %.2f tok/s (~%.1f B/s) | DevMem=%.1f MB | RAM=%.1f MB | Grads=%.1f MB\n",
                   m.ocl.info.device_name, (q_modes[qi] == 16) ? "BF16" : (q_modes[qi] == 8 ? "INT8" : "INT4"),
                   ttft, tok_s, b_s, aud.m_total_dev_mb, aud.host_ram_mb, aud.m_grads_mb);
            ama10_unified_destroy(&m);
        }
        return 0;
    }

    if (mode_chat || mode_chat_tool_loop_selftest) {
        if (mode_chat_tool_loop_selftest) {
            int runtime_rc = ama10_tool_runtime_self_test();
            printf("[TOOL-RUNTIME-SELF-TEST] %s in_memory_callback=1 role_order=263,264\n",
                   runtime_rc == 0 ? "PASS" : "FAIL");
            if (runtime_rc != 0) return -1;
        }
        ama10_unified_cfg_t cfg; ama10_unified_default_cfg(&cfg);
        cfg.batch_size = 1; cfg.max_byte_len = 256; cfg.max_core_len = 256;
        ama10_unified_t m;
        if (ama10_unified_init(&m, &cfg, plat, dev) != 0) return -1;
        int source_load_rc = ama10_unified_load_readonly(&m, ckpt);
        if (source_load_rc != 0 || !m.weights_valid) {
            fprintf(stderr, "[--chat] Cannot read-only load source checkpoint %s rc=%d.\n", ckpt, source_load_rc);
            ama10_unified_destroy(&m); return -2;
        }
        if (quant_bits == 8 || quant_bits == 4) ama10_unified_quantize_weights(&m, quant_bits);
        ama10_dialogue_session_t sess;
        if (ama10_dialogue_init(&m, &sess, 16384) != 0) {
            fprintf(stderr, "[--chat] Failed to initialize persistent dialogue state.\n");
            ama10_unified_destroy(&m); return -3;
        }
        ama10_tool_dispatcher_t dispatcher;
        ama10_chat_memory_t memory;
        ama10_chat_tool_feed_t tool_feed;
        memset(&memory, 0, sizeof(memory));
        memset(&tool_feed, 0, sizeof(tool_feed));
        tool_feed.model = &m;
        tool_feed.session = &sess;
        ama10_tool_dispatcher_init(&dispatcher);
        if (ama10_tool_dispatcher_register(&dispatcher, "memory_put",
                ama10_chat_memory_put, &memory) != AMA10_TOOL_OK ||
            ama10_tool_dispatcher_register(&dispatcher, "memory_get",
                ama10_chat_memory_get, &memory) != AMA10_TOOL_OK) {
            fprintf(stderr, "[--chat] Failed to register process-local memory tools.\n");
            ama10_dialogue_free(&m, &sess); ama10_unified_destroy(&m); return -3;
        }
        int mn = (max_new > 0 && max_new <= 32768) ? max_new : 8192;
        uint8_t *out = (uint8_t *)malloc((size_t)mn + 16);
        char *line = (char *)malloc(65536);
        uint8_t *tool_args = (uint8_t *)malloc((size_t)mn + 1u);
        uint8_t *tool_result = (uint8_t *)malloc(4096u);
        const char *mm_ckpt = "runs/p4_warehouse/checkpoints/multimodal_checkpoint.mmb2";
        if (!out || !line || !tool_args || !tool_result ||
            ama10_chat_feed_system_context(&m, &sess, sys_prompt) != 0) {
            fprintf(stderr, "[--chat] Failed to initialize the typed conversation prefix.\n");
            free(out); free(line); free(tool_args); free(tool_result);
            ama10_dialogue_free(&m, &sess); ama10_unified_destroy(&m); return -3;
        }
        if (mode_chat_tool_loop_selftest) {
            static const uint8_t call[] =
                "{\"ama10_tool\":{\"name\":\"memory_put\",\"arguments\":\"protocol_check=callback_ok\"}}";
            char name[AMA10_TOOL_NAME_CAP];
            size_t name_len = 0u, argument_len = 0u, result_len = 0u;
            double ttft = 0.0, bytes_s = 0.0;
            uint64_t test_rng = UINT64_C(0x2026121701);
            int route_rc = -1, continuation_bytes = -1;
            const char *family = "AMA-10-CORE";
            int memory_verified = 0;
            int body_verified = 0;
            static const uint8_t expected_result[] = "stored";
            int setup_rc = ama10_dialogue_feed_message(&m, &sess, AMA10_PROTO_ROLE_ASSIST,
                    NULL, 0, 0) < 0 ||
                ama10_dialogue_feed_bytes(&m, &sess, call, (int)(sizeof(call) - 1u)) !=
                    (int)(sizeof(call) - 1u) ||
                ama10_dialogue_feed_token(&m, &sess, AMA10_PROTO_MSG_END) != 0;
            if (!setup_rc && ama10_tool_parse_call(call, sizeof(call) - 1u,
                    name, sizeof(name), &name_len, tool_args, (size_t)mn + 1u,
                    &argument_len) == AMA10_TOOL_OK && name_len == strlen("memory_put")) {
                route_rc = ama10_tool_route_response(&dispatcher, call, sizeof(call) - 1u,
                    tool_args, (size_t)mn + 1u, tool_result, 4096u, &result_len,
                    ama10_chat_tool_feed_message, &tool_feed);
            }
            int memory_slot = ama10_chat_memory_find(&memory,
                (const uint8_t *)"protocol_check", sizeof("protocol_check") - 1u);
            if (memory_slot >= 0) {
                const ama10_chat_memory_entry_t *entry = &memory.entries[(size_t)memory_slot];
                static const uint8_t expected_value[] = "callback_ok";
                memory_verified = entry->value_len == sizeof(expected_value) - 1u &&
                    memcmp(entry->value, expected_value, sizeof(expected_value) - 1u) == 0;
            }
            body_verified = tool_feed.observed_role_count == 2u &&
                tool_feed.observed_body_lengths[0] == sizeof(call) - 1u &&
                !tool_feed.observed_body_truncated[0] &&
                memcmp(tool_feed.observed_bodies[0], call, sizeof(call) - 1u) == 0 &&
                tool_feed.observed_body_lengths[1] == sizeof(expected_result) - 1u &&
                !tool_feed.observed_body_truncated[1] &&
                memcmp(tool_feed.observed_bodies[1], expected_result,
                       sizeof(expected_result) - 1u) == 0;
            if (!setup_rc && (route_rc == AMA10_TOOL_OK || route_rc == AMA10_TOOL_ROUTED_WITH_ERROR) &&
                tool_feed.observed_role_count == 2u &&
                tool_feed.observed_roles[0] == AMA10_PROTO_ROLE_TOOL_C &&
                tool_feed.observed_roles[1] == AMA10_PROTO_ROLE_TOOL_R &&
                body_verified &&
                memory_verified &&
                ama10_dialogue_feed_message(&m, &sess, AMA10_PROTO_ROLE_ASSIST,
                    NULL, 0, 0) >= 0) {
                continuation_bytes = ama10_dialogue_generate(&m, &sess, out, 4,
                    0.0f, 1.0f, NULL, 0, &test_rng, &ttft, &bytes_s);
                if (continuation_bytes >= 0)
                    (void)ama10_dialogue_feed_token(&m, &sess, AMA10_PROTO_MSG_END);
            }
            int passed = !setup_rc && (route_rc == AMA10_TOOL_OK ||
                    route_rc == AMA10_TOOL_ROUTED_WITH_ERROR) &&
                tool_feed.observed_role_count == 2u &&
                tool_feed.observed_roles[0] == AMA10_PROTO_ROLE_TOOL_C &&
                tool_feed.observed_roles[1] == AMA10_PROTO_ROLE_TOOL_R &&
                body_verified &&
                memory_verified &&
                continuation_bytes >= 0;
            printf("[TOOL-LOOP-SELF-TEST] %s family=%s device=%s callback=memory_put roles=%u,%u body_assert=%s continuation_bytes=%d\n",
                   passed ? "PASS" : "FAIL", family, m.ocl.info.device_name,
                   (unsigned)(tool_feed.observed_role_count > 0u ? tool_feed.observed_roles[0] : 0u),
                   (unsigned)(tool_feed.observed_role_count > 1u ? tool_feed.observed_roles[1] : 0u),
                   body_verified ? "PASS" : "FAIL",
                   continuation_bytes);
            free(out); free(line); free(tool_args); free(tool_result);
            ama10_dialogue_free(&m, &sess); ama10_unified_destroy(&m);
            return passed ? 0 : -4;
        }
        printf("=== AMA-10 Production Long-Dialogue Assistant (CORE dialogue path | %s | Q%d | max_ctx=16384 cells (~60KB) | max_out=%dB) ===\n",
               m.ocl.info.device_name, m.active_quant_bits, mn);
        printf("Commands: /see IMG.ppm [prompt] | /listen WAV | /speak TEXT | /reset | /stats | /quit\n");
        fflush(stdout);
        uint64_t rng = 0x20261215ULL;
        int turn = 0, chat_rc = 0;
        while (fgets(line, 65536, stdin)) {
            size_t ll = strlen(line);
            while (ll > 0 && (line[ll - 1] == '\n' || line[ll - 1] == '\r')) line[--ll] = '\0';
            if (ll == 0) continue;
            if (strcmp(line, "/quit") == 0 || strcmp(line, "/exit") == 0) break;
            if (strcmp(line, "/reset") == 0) {
                ama10_dialogue_reset(&m, &sess);
                memset(&memory, 0, sizeof(memory));
                if (ama10_chat_feed_system_context(&m, &sess, sys_prompt) != 0) {
                    fprintf(stderr, "[--chat] Failed to restore the typed conversation prefix.\n");
                    chat_rc = -3; break;
                }
                printf("[Session reset]\n"); fflush(stdout); continue;
            }
            if (strcmp(line, "/stats") == 0) {
                ama10_memory_audit_t aud; ama10_unified_audit_memory(&m, &aud);
                printf("[Stats] turns=%d | ctx_tokens=%d | core_cells=%d/%d | VRAM=%.1f MB | RAM=%.1f MB\n",
                       turn, sess.total_bytes, sess.core_pos, sess.max_cells, aud.m_total_dev_mb, aud.host_ram_mb);
                fflush(stdout); continue;
            }
            if (strncmp(line, "/see ", 5) == 0) {
                char imgp[512], pr[512] = "";
                if (sscanf(line + 5, "%511s %511[^\n]", imgp, pr) >= 1)
                    ama10_multimodal_cli_see(&m, mm_ckpt, imgp, pr[0] ? pr : "A ");
                fflush(stdout); continue;
            }
            if (strncmp(line, "/listen ", 8) == 0) {
                ama10_multimodal_cli_listen(&m, mm_ckpt, line + 8);
                fflush(stdout); continue;
            }
            if (strncmp(line, "/speak ", 7) == 0) {
                ama10_multimodal_cli_speak(&m, mm_ckpt, line + 7, wav_out);
                fflush(stdout); continue;
            }
            if (strncmp(line, "/imagine ", 9) == 0) {
                ama10_multimodal_cli_imagine(&m, mm_ckpt, line + 9, img_out, 32, cfg_scale, ++rng);
                fflush(stdout); continue;
            }
            turn++;
            if (ama10_dialogue_feed_message(&m, &sess, AMA10_PROTO_ROLE_USER,
                    (const uint8_t *)line, (int)ll, 1) < 0 ||
                ama10_dialogue_feed_message(&m, &sess, AMA10_PROTO_ROLE_ASSIST,
                    NULL, 0, 0) < 0) {
                fprintf(stderr, "[--chat] Failed to upload turn prompt to OpenCL.\n");
                chat_rc = -3; break;
            }
            double ttft = 0.0, bs = 0.0;
            int n = 0, turn_bytes = 0, tool_rounds = 0, allow_tools = 1;
            for (;;) {
                n = ama10_dialogue_generate(&m, &sess, out, mn, temp, top_p,
                                             NULL, 0, &rng, &ttft, &bs);
                if (n < 0) {
                    fprintf(stderr, "[--chat] OpenCL dialogue upload failed during generation (rc=%d).\n", n);
                    chat_rc = n; break;
                }
                turn_bytes += n;
                if (ama10_dialogue_feed_token(&m, &sess, AMA10_PROTO_MSG_END) != 0) {
                    fprintf(stderr, "[--chat] Failed to append typed assistant message end to OpenCL.\n");
                    chat_rc = -3; break;
                }
                char tool_name[AMA10_TOOL_NAME_CAP];
                size_t tool_name_len = 0u, argument_len = 0u, tool_result_len = 0u;
                int parsed = allow_tools ? ama10_tool_parse_call(out, (size_t)n,
                    tool_name, sizeof(tool_name), &tool_name_len, tool_args,
                    (size_t)mn + 1u, &argument_len) : AMA10_TOOL_NOT_CALL;
                (void)tool_name_len;
                (void)argument_len;
                if (parsed != AMA10_TOOL_OK) break;
                int route_rc = ama10_tool_route_response(&dispatcher, out, (size_t)n,
                    tool_args, (size_t)mn + 1u, tool_result, 4096u,
                    &tool_result_len, ama10_chat_tool_feed_message, &tool_feed);
                if (route_rc != AMA10_TOOL_OK && route_rc != AMA10_TOOL_ROUTED_WITH_ERROR) {
                    fprintf(stderr, "[--chat] Tool routing failed (rc=%d).\n", route_rc);
                    chat_rc = route_rc; break;
                }
                ++tool_rounds;
                if (ama10_dialogue_feed_message(&m, &sess, AMA10_PROTO_ROLE_ASSIST,
                        NULL, 0, 0) < 0) {
                    fprintf(stderr, "[--chat] Failed to open assistant continuation after tool result.\n");
                    chat_rc = -3; break;
                }
                if (tool_rounds >= 8) allow_tools = 0;
            }
            if (chat_rc != 0) break;
            fwrite(out, 1u, (size_t)n, stdout);
            float r4 = ama10_unified_ngram_rep_rate(out, n, 4);
            printf("\n  [Turn %d | %dB final / %dB generated | tool_calls=%d | TTFT=%.1fms | %.1f B/s (~%.1f tok/s) | ctx=%dtok (%d cells) | R4=%.3f]\n",
                   turn, n, turn_bytes, tool_rounds, ttft, bs, bs / 3.632,
                   sess.total_bytes, sess.core_pos, r4);
            fflush(stdout);
        }
        free(out); free(line); free(tool_args); free(tool_result);
        ama10_dialogue_free(&m, &sess);
        ama10_unified_destroy(&m);
        return chat_rc;
    }

    if (gen_prompt) {
        ama10_unified_cfg_t cfg; ama10_unified_default_cfg(&cfg);
        cfg.batch_size = 1; cfg.max_byte_len = 256; cfg.max_core_len = 256;
        ama10_unified_t m;
        if (ama10_unified_init(&m, &cfg, plat, dev) != 0) return -1;
        int source_load_rc = ama10_unified_load_readonly(&m, ckpt);
        if (source_load_rc != 0 || !m.weights_valid) {
            fprintf(stderr, "[--generate] Cannot read-only load source checkpoint %s rc=%d.\n", ckpt, source_load_rc);
            ama10_unified_destroy(&m); return -2;
        }
        if (quant_bits == 8 || quant_bits == 4) ama10_unified_quantize_weights(&m, quant_bits);
        ama10_cognitive_action_t act;
        ama10_unified_cognitive_decide(&m, (const uint8_t *)gen_prompt, strlen(gen_prompt), 0, &act);
        int mn = (max_new > 0 && max_new <= 32768) ? max_new : 2048;
        uint8_t *out = (uint8_t *)calloc((size_t)mn + 16, 1);
        double ttft = 0.0, bs = 0.0; uint64_t rng = 0x20261212ULL;
        int n = ama10_unified_generate(&m, (const uint8_t *)gen_prompt, (int)strlen(gen_prompt), out, mn, temp, &rng, &ttft, &bs);
        float r4 = ama10_unified_ngram_rep_rate(out, n, 4);
        printf("[GEN %s | Q%d | mod=%u K=%d | %dB] TTFT=%.1f ms | %.1f B/s (~%.1f tok/s) | R4=%.3f\n%s%s\n",
               m.ocl.info.device_name, m.active_quant_bits, act.modality_mask, act.think_loops, n, ttft, bs, bs / 3.632, r4, gen_prompt, (const char *)out);
        free(out);
        ama10_unified_destroy(&m);
        return 0;
    }

    if (mode_train) {
        signal(SIGINT, on_stop_signal);
        signal(SIGTERM, on_stop_signal);
        ama10_unified_cfg_t cfg; ama10_unified_default_cfg(&cfg);
        cfg.batch_size = batch; cfg.max_byte_len = seq; cfg.max_core_len = seq;
        ama10_unified_t m;
        if (ama10_unified_init(&m, &cfg, plat, dev) != 0) { fprintf(stderr, "OpenCL init failed!\n"); return -1; }
        m.vram_cap_ratio = vram_cap;
        snprintf(m.opt_offload_path, sizeof(m.opt_offload_path), "%s.opt", ckpt);
        if (ama10_unified_generation_lock_acquire(&m, ckpt) != 0) {
            fprintf(stderr, "[TRAIN] generation writer lock is held or stale; refusing load/recovery: %s.lock\n",
                    ckpt);
            ama10_unified_destroy(&m);
            return -7;
        }
        int loaded = (ama10_unified_load(&m, ckpt) == 0);
        if (!loaded) {
            fprintf(stderr, "[ERROR] Cannot load production checkpoint %s; training from fresh/random weights is disabled.\n", ckpt);
            ama10_unified_destroy(&m); return -2;
        }

        int generation_rc = ama10_unified_checkpoint_generation_verify(&m, ckpt);
        if (generation_rc != 0) {
            fprintf(stderr, "[TRAIN] Checkpoint and optimizer are not one committed ATX1 generation (rc=%d); refusing resume.\n",
                    generation_rc);
            ama10_unified_destroy(&m); return -4;
        }
        int opt_restore_rc = ama10_unified_restore_opt_cache(&m);
        if (opt_restore_rc != 0) {
            fprintf(stderr, "[TRAIN] Refusing resume without matching optimizer/checkpoint generation (rc=%d); implicit reset is disabled.\n",
                    opt_restore_rc);
            ama10_unified_destroy(&m); return -5;
        }
        int jepa_to_sft_transition = m.train_resume.valid != 0 &&
                                     m.train_resume.mode == AMA10_TRAIN_MODE_JEPA_V224;
        if (jepa_to_sft_transition && !sft_mask) {
            fprintf(stderr, "[TRAIN] A JEPA candidate can enter BYTE_STREAM mode only as an explicit masked SFT run (`--sft-mask`).\n");
            ama10_unified_destroy(&m); return -6;
        }
        int resuming = m.train_resume.valid != 0 && !jepa_to_sft_transition;
        if (!resuming && !jepa_to_sft_transition && m.opt_step != 0) {
            fprintf(stderr, "[TRAIN] Optimizer sidecar has no resumable cursor/scheduler record at nonzero opt_step; refusing implicit restart.\n");
            ama10_unified_destroy(&m); return -6;
        }
        if (resuming && (m.train_resume.mode != AMA10_TRAIN_MODE_BYTE_STREAM ||
                         m.train_resume.batch != batch || m.train_resume.seq != seq ||
                         m.train_resume.grad_accum != ga || m.train_resume.sft_mask != sft_mask ||
                         m.train_resume.eval_every != eval_every || m.train_resume.save_every != save_every ||
                         m.train_resume.wsd_decay != wsd_decay || m.train_resume.run_steps != steps ||
                         fabsf(m.train_resume.peak_lr - lr) > 1.0e-9f)) {
            fprintf(stderr, "[TRAIN] Resume config differs from committed batch/seq/GA/SFT/schedule/LR; refusing state drift.\n");
            ama10_unified_destroy(&m); return -6;
        }
        if (resuming && start_shard > 0) {
            fprintf(stderr, "[TRAIN] --start-shard cannot override a committed stream cursor.\n");
            ama10_unified_destroy(&m); return -5;
        }

        /* Cursor and scheduler restore from the same OPT9+ATX generation. */
        int cur_shard = resuming ? m.train_resume.cur_shard : 1;
        uint64_t byte_off = resuming ? m.train_resume.byte_offset : 0;
        if (!resuming && start_shard > 0) cur_shard = start_shard;
        printf("=== AMA-10 ACCELERATED UNIFIED OPENCL PRETRAINING ===\n");
        printf("  Device: %s | PTX_MMA=%d | PTX_SHFL=%d | FP16=%d | BW=%.1f GB/s | Peak=%.0f GFLOP/s\n",
               m.ocl.info.device_name, m.ocl.info.verified_ptx_bf16_mma, m.ocl.info.verified_ptx_shfl,
               m.ocl.info.verified_fp16, m.ocl.info.probe_bw_gbs, m.ocl.info.probe_peak_gflops);
        printf("  Inherited AMU1: %s | opt_step=%d | shard=%d off=%llu | B=%d L=%d GA=%d (%d B/step) | lr=%.2e\n",
               ckpt, m.opt_step, cur_shard, (unsigned long long)byte_off, batch, seq, ga, batch * seq * ga, lr);

        /* Auto-detect sft_c### vs v3_c### vs clean_c### vs p4_c### shard prefix in shard_dir */
        const char *shard_pfx = "p4_c";
        int is_clean_aligned = 0;
        {
            char probe_p[512];
            snprintf(probe_p, sizeof(probe_p), "%s/sft_c001_train_bytes.bin", shard_dir);
            FILE *pf = fopen(probe_p, "rb");
            if (pf) { fclose(pf); shard_pfx = "sft_c"; is_clean_aligned = 0; }
            else {
                snprintf(probe_p, sizeof(probe_p), "%s/v3_c001_train_bytes.bin", shard_dir);
                pf = fopen(probe_p, "rb");
                if (pf) { fclose(pf); shard_pfx = "v3_c"; is_clean_aligned = 0; }
                else {
                    snprintf(probe_p, sizeof(probe_p), "%s/clean_c001_train_bytes.bin", shard_dir);
                    pf = fopen(probe_p, "rb");
                    if (pf) { fclose(pf); shard_pfx = "clean_c"; is_clean_aligned = 1; }
                }
            }
        }
        uint8_t plan_sha[32];
        if (training_plan_sha256(shard_dir, shard_pfx, plan_sha) != 0) {
            fprintf(stderr, "[TRAIN] Cannot fingerprint the ordered train/validation shard plan; refusing resume/training.\n");
            ama10_unified_destroy(&m); return -6;
        }
        /* Load up to 4 independent held-out val shards for robust ValBPB! */
        const int val_ids[4] = {1, 2, 10, 20};
        uint8_t *val_bufs[4] = {NULL, NULL, NULL, NULL};
        size_t val_szs[4] = {0, 0, 0, 0};
        int n_val_shards = 0;
        for (int vi = 0; vi < 4; ++vi) {
            char vp[512]; snprintf(vp, sizeof(vp), "%s/%s%03d_val_bytes.bin", shard_dir, shard_pfx, val_ids[vi]);
            val_bufs[n_val_shards] = load_file_bytes(vp, &val_szs[n_val_shards]);
            if (val_bufs[n_val_shards] && val_szs[n_val_shards] > (size_t)seq + 1) n_val_shards++;
        }

        char tp[512]; snprintf(tp, sizeof(tp), "%s/%s%03d_train_bytes.bin", shard_dir, shard_pfx, cur_shard);
        size_t tr_sz = 0; uint8_t *tr_buf = load_file_bytes(tp, &tr_sz);
        if (!tr_buf) { fprintf(stderr, "[ERROR] Missing byte shard %s\n", tp); ama10_unified_destroy(&m); return -3; }
        uint8_t shard_sha[32];
        hash_bytes_sha256(tr_buf, tr_sz, shard_sha);
        if (resuming && (memcmp(shard_sha, m.train_resume.shard_data_sha256, sizeof(shard_sha)) != 0 ||
                         memcmp(plan_sha, m.train_resume.training_plan_sha256, sizeof(plan_sha)) != 0)) {
            fprintf(stderr, "[TRAIN] Current shard or ordered dataset/objective fingerprint differs from the committed state; refusing cursor restore.\n");
            free(tr_buf);
            for (int vi = 0; vi < n_val_shards; ++vi) free(val_bufs[vi]);
            ama10_unified_destroy(&m);
            return -6;
        }
        if (jepa_to_sft_transition)
            printf("[TRAIN] One-way JEPA->masked-SFT transition: preserve loaded model/optimizer/QCPS state, start text cursor at shard %d offset 0, commit BYTE_STREAM on first save.\n",
                   cur_shard);
        else if (!resuming) printf("[TRAIN] Native step-0 checkpoint; optimizer state initialized at zero.\n");
        printf("  [DATA] Shard prefix='%s' | CleanAligned=%d | TrainShard=%s (%.1f MB) | ValShards=%d\n",
               shard_pfx, is_clean_aligned, tp, (double)tr_sz / 1048576.0, n_val_shards);

        char best_ckpt[600]; snprintf(best_ckpt, sizeof(best_ckpt), "%s.best", ckpt);
        size_t mb_bytes = (size_t)batch * (size_t)seq;
        uint16_t *ids = (uint16_t *)malloc(mb_bytes * sizeof(uint16_t));
        uint8_t  *sft_m = sft_mask ? (uint8_t *)malloc(mb_bytes) : NULL;
        if (sft_mask) printf("  [SFT] Assistant-Only Loss Masking ENABLED (<|assistant|>..|end| = 1, <|user|>/<|system|> = 0, raw replay = 1)\n");
        uint64_t disk0 = ama10_ocl_process_disk_write_bytes();
        double t_run0 = ama10_time_ms();
        uint64_t bytes_run = 0;
        float bpb_ema = resuming ? m.train_resume.bpb_ema : 0.0f;
        float best_val_bpb = resuming ? m.train_resume.best_val_bpb : 99.0f;
        float last_saved_best = resuming ? m.train_resume.last_saved_best : 99.0f;
        float lr_scale = resuming ? m.train_resume.lr_scale : 1.0f;
        int stag_evals = resuming ? m.train_resume.stagnation_evals : 0;
        int checkpoint_error = 0;
        uint64_t shard_nblks = (uint64_t)(tr_sz / (size_t)seq);
        uint64_t shard_stride = shard_coprime_stride(shard_nblks);
        uint64_t blk_cursor = byte_off / (uint64_t)seq;

        /* Initial baseline multi-shard ValBPB before step 1 */
        if (n_val_shards > 0 && !resuming) {
            double vb_s = 0.0, vr_s = 0.0, vu_s = 0.0;
            for (int vi = 0; vi < n_val_shards; ++vi) {
                float vr = 0.0f, vu = 0.0f;
                vb_s += (double)ama10_unified_eval_bpb(&m, val_bufs[vi], val_szs[vi], &vr, &vu);
                vr_s += (double)vr; vu_s += (double)vu;
            }
            best_val_bpb = (float)(vb_s / (double)n_val_shards);
            last_saved_best = best_val_bpb;
            /* Keep best snapshot in Host RAM (0 bytes SSD write!) */
            if (ama10_unified_snapshot_to_ram(&m) != 0) ama10_unified_save(&m, best_ckpt);
            printf("  [Baseline Eval opt_step=%d | %d val shards] ValBPB=%.4f | R_comp=%.2f | U_batch=%.3f | Zero-SSD RAM Best=%s\n",
                   m.opt_step, n_val_shards, best_val_bpb, (float)(vr_s / n_val_shards), (float)(vu_s / n_val_shards),
                   m.ram_best_buf ? "ON (0 MB DiskW)" : "OFF");
            fflush(stdout);
        }

        if (resuming) {
            printf("[TRAIN] Restored OPT9 v4 generation step=%d/%d shard=%d off=%llu; GPU-cached=%.0f%% VRAM=%.0fMB\n",
                   m.train_resume.run_step, m.train_resume.run_steps, cur_shard,
                   (unsigned long long)byte_off,
                   100.0 * (double)m.opt_gpu_elems / (double)m.total_core_bf16_elems,
                   (double)m.ocl.live_bytes / 1048576.0);
        }

        int first_step = resuming ? m.train_resume.run_step + 1 : 1;
        for (int st = first_step; st <= steps; ++st) {
            m.prof_fwd_ms = m.prof_bwd_ms = m.prof_opt_ms = m.prof_step_flops = 0.0;
            double t_st0 = ama10_time_ms();
            ama10_unified_zero_grads(&m);
            float ce_acc = 0.0f;
            int ga_done = 0;
            for (int g = 0; g < ga; ++g) {
                if (blk_cursor + (uint64_t)batch > shard_nblks) {
                    /* Advance monotonically to next fresh deduplicated shard (NEVER repeat old batch!) */
                    cur_shard++;
                    blk_cursor = 0;
                    byte_off = 0;
                    snprintf(tp, sizeof(tp), "%s/%s%03d_train_bytes.bin", shard_dir, shard_pfx, cur_shard);
                    size_t nsz = 0; uint8_t *nbuf = load_file_bytes(tp, &nsz);
                    if (!nbuf) {
                        printf("  [STREAM] Reached end of available shards at %s%03d; pausing cleanly for warehouse.\n", shard_pfx, cur_shard);
                        cur_shard--; break;
                    }
                    free(tr_buf); tr_buf = nbuf; tr_sz = nsz;
                    shard_nblks = (uint64_t)(tr_sz / (size_t)seq);
                    shard_stride = shard_coprime_stride(shard_nblks);
                    printf("  [STREAM] Seamlessly advanced to fresh dedup shard %s%03d (%.1f MB | %llu shuffled blocks)\n",
                           shard_pfx, cur_shard, (double)tr_sz / 1048576.0, (unsigned long long)shard_nblks);
                }
                /* Deterministic bijective coprime-stride block shuffle: E=1.000, R_exp=0.000, clean UTF-8 + <EOS> aligned! */
                uint64_t sh_seed = (uint64_t)cur_shard * 2654435761ULL;
                for (int bi = 0; bi < batch; ++bi) {
                    uint64_t perm_blk = ((blk_cursor * shard_stride) + sh_seed) % shard_nblks;
                    load_aligned_byte_block(tr_buf, tr_sz, perm_blk, ids + (size_t)bi * (size_t)seq, seq, is_clean_aligned);
                    blk_cursor++;
                }
                byte_off = blk_cursor * (uint64_t)seq;
                m.d_unique_bytes += mb_bytes;
                bytes_run += mb_bytes;
                if (sft_mask && sft_m) {
                    build_sft_assistant_mask(ids, sft_m, batch, seq);
                    ce_acc += ama10_unified_accum_step_masked(&m, ids, sft_m, batch, seq);
                } else {
                    ce_acc += ama10_unified_accum_step(&m, ids, batch, seq);
                }
                ga_done++;
            }
            if (ga_done != ga) {
                fprintf(stderr, "[TRAIN] shard boundary interrupted gradient accumulation (%d/%d); no optimizer step or checkpoint was committed.\n",
                        ga_done, ga);
                break;
            }
            /* Data-driven Dynamic WSD schedule: warmup + plateau-responsive stable phase + optional cosine WSD cooldown */
            float wsd_mult = 1.0f;
            if (wsd_decay && steps >= 20) {
                int decay_start = (steps * 7) / 10;
                if (st > decay_start) {
                    float prog = (float)(st - decay_start) / (float)(steps - decay_start);
                    if (prog > 1.0f) prog = 1.0f;
                    wsd_mult = 0.10f + 0.90f * 0.5f * (1.0f + cosf(3.14159265f * prog));
                }
            }
            int warm_steps = (m.opt_step < 100) ? 100 : 4;
            int w_cur = (m.opt_step < 100) ? (m.opt_step + 1) : st;
            float dyn_lr = (w_cur <= warm_steps) ? (lr * (float)w_cur / (float)warm_steps) : (lr * lr_scale * wsd_mult);
            ama10_unified_opt_step(&m, dyn_lr, 1.0f / (float)ga);
            if (!m.checkpoint_boundary) {
                fprintf(stderr, "[TRAIN] optimizer synchronization failed; stopping at an uncommitted update boundary.\n");
                checkpoint_error = 1;
                break;
            }

            double st_ms = ama10_time_ms() - t_st0;
            float bpb = (ce_acc / (float)ga) / 0.69314718f;
            bpb_ema = (bpb_ema == 0.0f) ? bpb : (0.9f * bpb_ema + 0.1f * bpb);

            if (st == 1 || (st % 4) == 0 || st == steps) {
                double avg_bs = (double)bytes_run / ((ama10_time_ms() - t_run0) / 1000.0);
                double st_bs  = (double)(mb_bytes * (size_t)ga) / (st_ms / 1000.0);
                double tfl = (m.prof_step_flops / 1e12) / (st_ms / 1000.0);
                double E_exp = (double)m.d_seen_bytes / (double)(m.d_unique_bytes > 0 ? m.d_unique_bytes : 1);
                double R_exp = 1.0 - (double)m.d_unique_bytes / (double)(m.d_seen_bytes > 0 ? m.d_seen_bytes : 1);
                double dw_mb = (double)(ama10_ocl_process_disk_write_bytes() - disk0) / 1048576.0;
                printf("  [Step %4d/%d | opt=%d | lr=%.2e] bpb=%.4f (ema=%.4f) | R=%.2f | L_z=%.3f | %.0f B/s (avg %.0f B/s | %.1f RefTok/s | %.2f TF/s) | fwd=%.0f bwd=%.0f opt=%.0f ms | D_uniq=%.2fMB E=%.3f R_exp=%.3f | VRAM=%.0fMB RAM=%.0fMB DiskW=%.1fMB\n",
                       st, steps, m.opt_step, dyn_lr, bpb, bpb_ema, m.last_comp_ratio, m.last_loss_label,
                       st_bs, avg_bs, avg_bs / 3.632, tfl, m.prof_fwd_ms, m.prof_bwd_ms, m.prof_opt_ms,
                       (double)m.d_unique_bytes / 1048576.0, E_exp, R_exp,
                       (double)m.ocl.live_bytes / 1048576.0, ama10_ocl_process_ram_mb(), dw_mb);
                fflush(stdout);
            }

            int do_stop = (g_stop_requested || st == steps) ? 1 : 0;
            int do_eval = ((st % eval_every) == 0 || do_stop) ? 1 : 0;
            int do_disk_save = (do_stop || (save_every > 0 && (st % save_every) == 0)) ? 1 : 0;

            if (do_eval) {
                double vb_s = 0.0, vr_s = 0.0, vu_s = 0.0;
                if (n_val_shards > 0) {
                    for (int vi = 0; vi < n_val_shards; ++vi) {
                        float vr = 0.0f, vu = 0.0f;
                        vb_s += (double)ama10_unified_eval_bpb(&m, val_bufs[vi], val_szs[vi], &vr, &vu);
                        vr_s += (double)vr; vu_s += (double)vu;
                    }
                    vb_s /= (double)n_val_shards; vr_s /= (double)n_val_shards; vu_s /= (double)n_val_shards;
                } else { vb_s = bpb_ema; vr_s = m.last_comp_ratio; vu_s = m.last_u_batch; }
                float vb = (float)vb_s;

                if (vb < best_val_bpb - 0.002f) {
                    best_val_bpb = vb;
                    stag_evals = 0;
                    if (vb < last_saved_best - 0.015f) {
                        last_saved_best = vb;
                        /* Zero-SSD in-RAM best snapshot! (falls back to disk only if RAM alloc failed) */
                        if (ama10_unified_snapshot_to_ram(&m) != 0) ama10_unified_save(&m, best_ckpt);
                    }
                } else if (vb > best_val_bpb + 0.18f) {
                    /* Automatic Zero-SSD In-RAM Lerp(0.25) stability guard on sudden ValBPB divergence! */
                    int lrc = m.ram_best_buf ? ama10_unified_lerp_from_ram(&m, 0.25f) : -1;
                    if (lrc != 0) {
                        char cand_tmp[600]; snprintf(cand_tmp, sizeof(cand_tmp), "%s.cand", ckpt);
                        ama10_unified_save(&m, cand_tmp);
                        lrc = ama10_unified_lerp_files_chunked(&m, best_ckpt, cand_tmp, 0.25f);
                        remove(cand_tmp);
                    }
                    if (lrc == 0) {
                        lr_scale *= 0.65f; if (lr_scale < 0.1f) lr_scale = 0.1f;
                        printf("    [GUARD] ValBPB spike (%.4f vs best %.4f) -> Zero-SSD RAM Lerp(0.25) rollback & lr_scale=%.3f!\n", vb, best_val_bpb, lr_scale);
                    }
                } else {
                    stag_evals++;
                    if (stag_evals >= 3) {
                        lr_scale *= 0.85f; if (lr_scale < 0.15f) lr_scale = 0.15f;
                        stag_evals = 0;
                        printf("    [DYN-WSD] Plateau detected (3 evals) -> smoothly adapting lr_scale=%.3f (lr=%.2e)\n", lr_scale, lr * lr_scale);
                    }
                }

                if (do_disk_save) {
                    m.train_resume.valid = 1;
                    m.train_resume.mode = AMA10_TRAIN_MODE_BYTE_STREAM;
                    m.train_resume.run_step = st;
                    m.train_resume.run_steps = steps;
                    m.train_resume.eval_every = eval_every;
                    m.train_resume.save_every = save_every;
                    m.train_resume.wsd_decay = wsd_decay;
                    m.train_resume.batch = batch; m.train_resume.seq = seq;
                    m.train_resume.grad_accum = ga; m.train_resume.sft_mask = sft_mask;
                    m.train_resume.cur_shard = cur_shard;
                    m.train_resume.stagnation_evals = stag_evals;
                    m.train_resume.peak_lr = lr; m.train_resume.lr_scale = lr_scale;
                    m.train_resume.bpb_ema = bpb_ema;
                    m.train_resume.best_val_bpb = best_val_bpb;
                    m.train_resume.last_saved_best = last_saved_best;
                    m.train_resume.byte_offset = byte_off;
                    hash_bytes_sha256(tr_buf, tr_sz, m.train_resume.shard_data_sha256);
                    memcpy(m.train_resume.training_plan_sha256, plan_sha, sizeof(plan_sha));
                    int save_rc = ama10_unified_commit_training_checkpoint(&m, ckpt);
                    if (save_rc != 0) {
                        fprintf(stderr, "[CHECKPOINT] generation commit failed rc=%d path=%s; stopping without continuing from unsaved state.\n",
                                save_rc, ckpt);
                        checkpoint_error = 1;
                    }
                }
                if (checkpoint_error) { fflush(stderr); break; }
                /* Live zero-tag natural generation (128B full UTF-8, EN + ZH) & R4 audit */
                uint8_t gout[132], gout_zh[132];
                memset(gout, 0, sizeof(gout)); memset(gout_zh, 0, sizeof(gout_zh));
                double g_ttft = 0.0, g_bs = 0.0; uint64_t grng = (uint64_t)(m.opt_step * 1315423911ULL + 7ULL);
                const char *gp = "The theory of evolution";
                const char *gp_zh = "\xE4\xBA\xBA\xE5\xB7\xA5\xE6\x99\xBA\xE8\x83\xBD\xE7\x9A\x84\xE5\x8F\x91\xE5\xB1\x95"; /* 人工智能的发展 */
                int gn = ama10_unified_generate(&m, (const uint8_t *)gp, (int)strlen(gp), gout, 128, 0.45f, &grng, &g_ttft, &g_bs);
                int gn_zh = ama10_unified_generate(&m, (const uint8_t *)gp_zh, (int)strlen(gp_zh), gout_zh, 96, 0.45f, &grng, &g_ttft, &g_bs);
                float r4 = ama10_unified_ngram_rep_rate(gout, gn, 4);
                sanitize_utf8_preview(gout, gn);
                sanitize_utf8_preview(gout_zh, gn_zh);
                printf("    [%s step=%d | opt=%d] ValBPB=%.4f (best=%.4f) | R_comp=%.2f | U_batch=%.3f | R4=%.3f | OptSkip=%llu/%llu | shard=%d\n",
                       do_disk_save ? "Eval & Atomic Save" : "Eval Zero-SSD RAM",
                       st, m.opt_step, vb, best_val_bpb, (float)vr_s, (float)vu_s, r4,
                       (unsigned long long)m.opt_experts_skipped,
                       (unsigned long long)(m.opt_experts_skipped + m.opt_experts_updated), cur_shard);
                printf("      EN: \"%s%s\"\n      ZH: \"%s%s\"\n", gp, (const char *)gout, gp_zh, (const char *)gout_zh);
                fflush(stdout);
                if (do_stop) break;
            }
        }
        free(ids); free(sft_m); free(tr_buf);
        for (int vi = 0; vi < n_val_shards; ++vi) free(val_bufs[vi]);
        ama10_unified_destroy(&m);
        return checkpoint_error ? -7 : 0;
    }

    return 0;
}
