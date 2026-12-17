#include "ama10_core_token_objective.h"

#include <limits.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#define ATOK_V AMA10_CORE_VOCAB
#define ATOK_W AMA10_CORE_WIDTH
#define ATOK_STRING_INNER(value) #value
#define ATOK_STRING(value) ATOK_STRING_INNER(value)

static const char core_token_source[] =
"#define ATOK_V " ATOK_STRING(ATOK_V) "\n#define ATOK_W " ATOK_STRING(ATOK_W) "\n"
"inline float atok_bf16(__global const ushort *w,ulong i){return as_float(((uint)w[i])<<16);}\n"
"__kernel void atok_lookup(__global const ushort*w,ulong off,__global const uint*ids,__global float*out,ulong positions){ulong ix=get_global_id(0);if(ix>=positions*(ulong)ATOK_W)return;ulong p=ix/ATOK_W;uint d=(uint)(ix%(ulong)ATOK_W),id=ids[p];out[ix]=atok_bf16(w,off+(ulong)id*ATOK_W+d);}\n"
"__kernel void atok_softmax_ce(__global const float*logits,__global const uint*target,__global const uint*mask,__global float*dlogits,__global float*loss_terms,ulong positions,uint active_tokens){ulong p=get_global_id(0);if(p>=positions)return;ulong base=p*(ulong)ATOK_V;if(mask[p]==0u){loss_terms[p]=0.0f;for(uint v=0;v<ATOK_V;v++)dlogits[base+v]=0.0f;return;}float mx=-3.402823466e38f;for(uint v=0;v<ATOK_V;v++)mx=fmax(mx,logits[base+v]);float den=0.0f;for(uint v=0;v<ATOK_V;v++)den+=exp(logits[base+v]-mx);float logz=mx+log(den);uint y=target[p];loss_terms[p]=logz-logits[base+y];float inv=1.0f/(float)active_tokens;for(uint v=0;v<ATOK_V;v++){float prob=exp(logits[base+v]-mx)/den;dlogits[base+v]=(prob-((v==y)?1.0f:0.0f))*inv;}}\n"
"__kernel void atok_input_vjp(__global const uint*offsets,__global const uint*positions,__global const float*din,__global float*de){ulong ix=get_global_id(0);if(ix>=(ulong)ATOK_V*ATOK_W)return;uint v=(uint)(ix/ATOK_W),d=(uint)(ix%(ulong)ATOK_W);float s=0.0f;for(uint k=offsets[v];k<offsets[v+1u];k++)s+=din[(ulong)positions[k]*ATOK_W+d];de[ix]+=s;}\n"
"__kernel void atok_loss_reduce(__global const float*terms,__global float*out,ulong positions,uint active_tokens){if(get_global_id(0)!=0)return;float s=0.0f;for(ulong p=0;p<positions;p++)s+=terms[p];out[0]=s/(float)active_tokens;}\n";

static int atok_mul_size(size_t a, size_t b, size_t *out) {
    if (!out || (b && a > SIZE_MAX / b)) return -1;
    *out = a * b;
    return 0;
}

static int atok_local(ama10_ocl_ctx_t *ctx, size_t *local) {
    if (!ctx || !local || !ctx->info.max_wg_size) return -1;
    *local = ctx->info.max_wg_size < 64u ? ctx->info.max_wg_size : 64u;
    while (*local && ((*local & (*local - 1u)) != 0u)) *local &= *local - 1u;
    return *local ? 0 : -1;
}

static int atok_mem_ok(ama10_ocl_ctx_t *ctx, ama10_cl_mem_t mem,
                       size_t bytes) {
    size_t actual = 0u;
    int status = 0;
    return mem && ama10_ocl_mem_size(ctx, mem, &actual, &status) == 0 &&
           status == 0 && actual >= bytes;
}

static int atok_find_vocab(const ama10_core_device_weights_t *weights,
                           size_t *out_offset) {
    const ama10_core_tensor_desc_t *found = NULL;
    uint64_t relative;
    if (!weights || !out_offset || !weights->bf16_weights ||
        weights->payload_bytes != weights->manifest.payload_bytes ||
        weights->payload_bytes > SIZE_MAX ||
        ama10_core_manifest_validate(&weights->manifest) != 0) return -1;
    for (uint32_t i = 0u; i < weights->manifest.tensor_count; ++i) {
        const ama10_core_tensor_desc_t *d = &weights->manifest.tensors[i];
        if (d->tensor_id != AMA10_CORE_T_TOKEN_EMBED) continue;
        if (found) return -2;
        found = d;
    }
    if (!found || found->layer != UINT16_MAX || found->rank != 2u ||
        found->dtype != AMA10_CORE_DTYPE_BF16 ||
        found->dims[0] != ATOK_V || found->dims[1] != ATOK_W ||
        found->elements != (uint64_t)ATOK_V * ATOK_W ||
        found->bytes != found->elements * 2u ||
        found->offset < weights->manifest.metadata_bytes ||
        (found->offset & 1u) != 0u ||
        found->offset > UINT64_MAX - found->bytes) return -3;
    relative = found->offset - weights->manifest.metadata_bytes;
    if ((relative & 1u) != 0u || relative > SIZE_MAX ||
        relative > weights->payload_bytes ||
        found->bytes > weights->payload_bytes - relative ||
        relative / 2u > SIZE_MAX) return -3;
    *out_offset = (size_t)(relative / 2u);
    return 0;
}

static void atok_release(ama10_core_token_objective_t *o,
                         ama10_cl_mem_t *mem, size_t bytes) {
    if (o && o->ctx && o->ctx->initialized && mem && *mem)
        (void)ama10_ocl_free(o->ctx, mem, bytes);
}

static int atok_reserve(ama10_core_token_objective_t *o, size_t positions) {
    ama10_ocl_ctx_t *ctx;
    ama10_cl_mem_t fresh[7] = { NULL, NULL, NULL, NULL, NULL, NULL, NULL };
    size_t ids_bytes, logits_bytes, terms_bytes, indices_bytes, max_alloc;
    size_t old_ids, old_logits, old_terms, old_indices;
    if (!o || !o->initialized || !(ctx = o->ctx) || !positions ||
        positions > UINT32_MAX || o->capacity_positions >= positions ||
        atok_mul_size(positions, sizeof(uint32_t), &ids_bytes) != 0 ||
        atok_mul_size(positions, (size_t)ATOK_V * sizeof(float),
                      &logits_bytes) != 0 ||
        atok_mul_size(positions, sizeof(float), &terms_bytes) != 0 ||
        atok_mul_size(positions, sizeof(uint32_t), &indices_bytes) != 0)
        return o && o->capacity_positions >= positions ? 0 : -1;
    max_alloc = ctx->info.max_mem_alloc_bytes > SIZE_MAX ? SIZE_MAX :
                (size_t)ctx->info.max_mem_alloc_bytes;
    if (ids_bytes > max_alloc || logits_bytes > max_alloc ||
        terms_bytes > max_alloc || indices_bytes > max_alloc) return -2;
    for (size_t i = 0u; i < 7u; ++i) {
        size_t bytes = i < 3u ? ids_bytes : i < 5u ? logits_bytes :
                       i == 5u ? terms_bytes : indices_bytes;
        fresh[i] = ama10_ocl_alloc(ctx, bytes);
        if (!fresh[i]) {
            for (size_t j = 0u; j < 7u; ++j) {
                size_t fresh_bytes = j < 3u ? ids_bytes : j < 5u ? logits_bytes :
                                     j == 5u ? terms_bytes : indices_bytes;
                atok_release(o, &fresh[j], fresh_bytes);
            }
            return -3;
        }
    }
    old_ids = o->input_ids_bytes;
    old_logits = o->logits_bytes;
    old_terms = o->loss_terms_bytes;
    old_indices = o->position_indices_bytes;
    atok_release(o, &o->input_ids, old_ids);
    atok_release(o, &o->target_ids, old_ids);
    atok_release(o, &o->assistant_mask, old_ids);
    atok_release(o, &o->logits_f32, old_logits);
    atok_release(o, &o->d_logits_f32, old_logits);
    atok_release(o, &o->loss_terms_f32, old_terms);
    atok_release(o, &o->position_indices, old_indices);
    o->input_ids = fresh[0]; o->target_ids = fresh[1];
    o->assistant_mask = fresh[2]; o->logits_f32 = fresh[3];
    o->d_logits_f32 = fresh[4]; o->loss_terms_f32 = fresh[5];
    o->position_indices = fresh[6];
    o->capacity_positions = positions;
    o->input_ids_bytes = ids_bytes;
    o->target_ids_bytes = ids_bytes;
    o->mask_bytes = ids_bytes;
    o->logits_bytes = logits_bytes;
    o->loss_terms_bytes = terms_bytes;
    o->position_indices_bytes = indices_bytes;
    free(o->host_input_ids_copy);
    o->host_input_ids_copy = NULL;
    o->input_positions = 0u;
    o->input_weights_payload = NULL;
    memset(o->input_weights_table_sha256, 0,
           sizeof(o->input_weights_table_sha256));
    o->inputs_loaded = 0;
    return 0;
}

static int atok_check_external(ama10_core_token_objective_t *o,
                               ama10_cl_mem_t mem, size_t bytes) {
    ama10_cl_mem_t internal[9];
    if (!o || !atok_mem_ok(o->ctx, mem, bytes)) return 0;
    internal[0] = o->input_ids; internal[1] = o->target_ids;
    internal[2] = o->assistant_mask; internal[3] = o->logits_f32;
    internal[4] = o->d_logits_f32; internal[5] = o->loss_terms_f32;
    internal[6] = o->loss_f32; internal[7] = o->position_offsets;
    internal[8] = o->position_indices;
    for (size_t i = 0u; i < 9u; ++i)
        if (mem == internal[i]) return 0;
    return 1;
}

static int atok_set_mem(ama10_cl_kernel_t k, uint32_t index,
                        ama10_cl_mem_t mem) {
    return ama10_ocl_set_arg(k, index, sizeof(mem), &mem);
}

int ama10_core_token_objective_init(ama10_core_token_objective_t *o,
                                    ama10_ocl_ctx_t *ctx,
                                    ama10_ocl_kernels_t *gemm) {
    size_t local, max_alloc;
    if (!o || !ctx || !ctx->initialized || !gemm) return -1;
    memset(o, 0, sizeof(*o));
    o->ctx = ctx;
    o->gemm = gemm;
    o->vocab_weight_bytes = (size_t)ATOK_V * ATOK_W * sizeof(float);
    max_alloc = ctx->info.max_mem_alloc_bytes > SIZE_MAX ? SIZE_MAX :
                (size_t)ctx->info.max_mem_alloc_bytes;
    if (o->vocab_weight_bytes > max_alloc || atok_local(ctx, &local) != 0 ||
        ama10_ocl_build_program(ctx, core_token_source, NULL, &o->program) != 0 ||
        ama10_ocl_create_kernel(o->program, "atok_lookup", &o->lookup) != 0 ||
        ama10_ocl_create_kernel(o->program, "atok_softmax_ce", &o->softmax_ce) != 0 ||
        ama10_ocl_create_kernel(o->program, "atok_input_vjp",
                                &o->input_embedding_vjp) != 0 ||
        ama10_ocl_create_kernel(o->program, "atok_loss_reduce",
                                &o->loss_reduce) != 0) goto fail;
    o->loss_f32 = ama10_ocl_alloc(ctx, sizeof(float));
    o->position_offsets = ama10_ocl_alloc(ctx,
        ((size_t)ATOK_V + 1u) * sizeof(uint32_t));
    if (!o->loss_f32 || !o->position_offsets) goto fail;
    o->initialized = 1;
    return 0;
fail:
    ama10_core_token_objective_destroy(o);
    return -2;
}

void ama10_core_token_objective_destroy(ama10_core_token_objective_t *o) {
    if (!o) return;
    if (o->ctx && o->ctx->initialized) {
        atok_release(o, &o->input_ids, o->input_ids_bytes);
        atok_release(o, &o->target_ids, o->target_ids_bytes);
        atok_release(o, &o->assistant_mask, o->mask_bytes);
        atok_release(o, &o->logits_f32, o->logits_bytes);
        atok_release(o, &o->d_logits_f32, o->logits_bytes);
        atok_release(o, &o->loss_terms_f32, o->loss_terms_bytes);
        atok_release(o, &o->loss_f32, sizeof(float));
        atok_release(o, &o->position_offsets,
                     ((size_t)ATOK_V + 1u) * sizeof(uint32_t));
        atok_release(o, &o->position_indices, o->position_indices_bytes);
        if (o->lookup) ama10_ocl_release_kernel(o->lookup);
        if (o->softmax_ce) ama10_ocl_release_kernel(o->softmax_ce);
        if (o->input_embedding_vjp)
            ama10_ocl_release_kernel(o->input_embedding_vjp);
        if (o->loss_reduce) ama10_ocl_release_kernel(o->loss_reduce);
        if (o->program) ama10_ocl_release_program(o->program);
    }
    free(o->host_input_ids_copy);
    memset(o, 0, sizeof(*o));
}

static int atok_weights(ama10_core_token_objective_t *o,
                        const ama10_core_device_weights_t *weights,
                        size_t *offset) {
    if (!o || !weights || !offset || !o->ctx || !o->ctx->initialized ||
        weights->payload_bytes > SIZE_MAX ||
        atok_find_vocab(weights, offset) != 0 ||
        !atok_mem_ok(o->ctx, weights->bf16_weights,
                     (size_t)weights->payload_bytes)) return -1;
    return 0;
}

int ama10_core_token_objective_lookup(
    ama10_core_token_objective_t *o,
    const ama10_core_device_weights_t *weights,
    const uint32_t *host_input_ids,
    uint32_t batch, uint32_t sequence,
    ama10_cl_mem_t output_embeddings) {
    size_t positions, output_bytes, global, local, offset, ids_bytes;
    uint32_t *host_copy = NULL;
    uint64_t weight_offset;
    if (o && o->initialized) o->inputs_loaded = 0;
    if (!o || !o->initialized || !host_input_ids || !batch || !sequence ||
        atok_mul_size(batch, sequence, &positions) != 0 ||
        positions > UINT32_MAX ||
        atok_mul_size(positions, (size_t)ATOK_W * sizeof(float),
                      &output_bytes) != 0 ||
        atok_mul_size(positions, sizeof(uint32_t), &ids_bytes) != 0 ||
        atok_local(o->ctx, &local) != 0 || atok_weights(o, weights, &offset) != 0)
        return -1;
    for (size_t p = 0u; p < positions; ++p)
        if (host_input_ids[p] >= ATOK_V) return -2;
    if (atok_reserve(o, positions) != 0 ||
        !atok_check_external(o, output_embeddings, output_bytes) ||
        output_embeddings == weights->bf16_weights) return -3;
    host_copy = (uint32_t *)malloc(ids_bytes);
    if (!host_copy) return -3;
    memcpy(host_copy, host_input_ids, ids_bytes);
    if (ama10_ocl_h2d(o->ctx, o->input_ids, 0u, host_input_ids,
                      o->input_ids_bytes) != 0) {
        free(host_copy);
        return -4;
    }
    free(o->host_input_ids_copy);
    o->host_input_ids_copy = host_copy;
    o->input_positions = positions;
    o->input_weights_payload = weights->bf16_weights;
    memcpy(o->input_weights_table_sha256, weights->manifest.table_sha256,
           sizeof(o->input_weights_table_sha256));
    weight_offset = (uint64_t)offset;
    global = positions * (size_t)ATOK_W;
    if (atok_set_mem(o->lookup, 0u, weights->bf16_weights) != 0 ||
        ama10_ocl_set_arg(o->lookup, 1u, sizeof(weight_offset), &weight_offset) != 0 ||
        atok_set_mem(o->lookup, 2u, o->input_ids) != 0 ||
        atok_set_mem(o->lookup, 3u, output_embeddings) != 0 ||
        ama10_ocl_set_arg(o->lookup, 4u, sizeof(positions), &positions) != 0 ||
        ama10_ocl_launch_1d(o->ctx, o->lookup, global, local) != 0) return -5;
    o->inputs_loaded = 1;
    return 0;
}

int ama10_core_token_objective_project_logits(
    ama10_core_token_objective_t *o,
    const ama10_core_device_weights_t *weights,
    ama10_cl_mem_t hidden,
    uint32_t batch, uint32_t sequence,
    ama10_cl_mem_t *out_logits) {
    size_t positions, hidden_bytes, logits_bytes, weight_offset;
    if (out_logits) *out_logits = NULL;
    if (!o || !o->initialized || !weights || !hidden || !out_logits ||
        !batch || !sequence ||
        atok_mul_size(batch, sequence, &positions) != 0 ||
        positions > (size_t)INT_MAX ||
        atok_mul_size(positions, (size_t)ATOK_W * sizeof(float),
                      &hidden_bytes) != 0 ||
        atok_mul_size(positions, (size_t)ATOK_V * sizeof(float),
                      &logits_bytes) != 0 ||
        atok_local(o->ctx, &(size_t){0u}) != 0 ||
        atok_weights(o, weights, &weight_offset) != 0 ||
        atok_reserve(o, positions) != 0 ||
        !atok_check_external(o, hidden, hidden_bytes) ||
        hidden == weights->bf16_weights ||
        logits_bytes > o->logits_bytes) return -1;
    if (ama10_ocl_bgemm_f32_bf16(o->ctx, o->gemm, 0, 1,
            (int)positions, (int)ATOK_V, (int)ATOK_W, 1.0f,
            hidden, 0u, (int)ATOK_W, weights->bf16_weights,
            weight_offset, (int)ATOK_W, 0.0f,
            o->logits_f32, 0u, (int)ATOK_V) != 0) return -2;
    *out_logits = o->logits_f32;
    return 0;
}

int ama10_core_token_objective_compute(
    ama10_core_token_objective_t *o,
    const ama10_core_device_weights_t *weights,
    ama10_cl_mem_t hidden,
    const uint32_t *host_target_ids,
    const uint32_t *host_assistant_mask,
    uint32_t batch, uint32_t sequence, uint32_t active_tokens,
    ama10_cl_mem_t d_hidden,
    ama10_cl_mem_t d_embedding,
    float *out_loss) {
    size_t positions, hidden_bytes, embedding_bytes, local;
    size_t weight_element_offset;
    uint64_t counted = 0u;
    if (!o || !o->initialized || !weights || !host_target_ids ||
        !host_assistant_mask || !out_loss || !batch || !sequence ||
        !active_tokens || atok_mul_size(batch, sequence, &positions) != 0 ||
        positions > (size_t)INT_MAX || active_tokens > positions ||
        !o->inputs_loaded || o->input_positions != positions ||
        o->input_weights_payload != weights->bf16_weights ||
        memcmp(o->input_weights_table_sha256,
               weights->manifest.table_sha256,
               sizeof(o->input_weights_table_sha256)) != 0 ||
        atok_mul_size(positions, (size_t)ATOK_W * sizeof(float),
                      &hidden_bytes) != 0 ||
        atok_mul_size((size_t)ATOK_V, (size_t)ATOK_W * sizeof(float),
                      &embedding_bytes) != 0 ||
        atok_local(o->ctx, &local) != 0 ||
        atok_weights(o, weights, &weight_element_offset) != 0) return -1;
    for (size_t p = 0u; p < positions; ++p) {
        if (host_target_ids[p] >= ATOK_V || host_assistant_mask[p] > 1u)
            return -2;
        counted += host_assistant_mask[p];
    }
    if (counted != active_tokens) return -2;
    if (atok_reserve(o, positions) != 0 ||
        !atok_check_external(o, hidden, hidden_bytes) ||
        !atok_check_external(o, d_hidden, hidden_bytes) ||
        !atok_check_external(o, d_embedding, embedding_bytes) ||
        hidden == d_hidden || hidden == d_embedding || d_hidden == d_embedding ||
        hidden == weights->bf16_weights || d_hidden == weights->bf16_weights ||
        d_embedding == weights->bf16_weights) return -3;
    if (ama10_ocl_h2d(o->ctx, o->target_ids, 0u, host_target_ids,
                      o->target_ids_bytes) != 0 ||
        ama10_ocl_h2d(o->ctx, o->assistant_mask, 0u, host_assistant_mask,
                      o->mask_bytes) != 0) return -4;
    if (ama10_ocl_bgemm_f32_bf16(o->ctx, o->gemm, 0, 1,
            (int)positions, (int)ATOK_V, (int)ATOK_W, 1.0f,
            hidden, 0u, (int)ATOK_W, weights->bf16_weights,
            weight_element_offset, (int)ATOK_W, 0.0f,
            o->logits_f32, 0u, (int)ATOK_V) != 0 ||
        atok_set_mem(o->softmax_ce, 0u, o->logits_f32) != 0 ||
        atok_set_mem(o->softmax_ce, 1u, o->target_ids) != 0 ||
        atok_set_mem(o->softmax_ce, 2u, o->assistant_mask) != 0 ||
        atok_set_mem(o->softmax_ce, 3u, o->d_logits_f32) != 0 ||
        atok_set_mem(o->softmax_ce, 4u, o->loss_terms_f32) != 0 ||
        ama10_ocl_set_arg(o->softmax_ce, 5u, sizeof(positions), &positions) != 0 ||
        ama10_ocl_set_arg(o->softmax_ce, 6u, sizeof(active_tokens), &active_tokens) != 0 ||
        ama10_ocl_launch_1d(o->ctx, o->softmax_ce, positions, local) != 0 ||
        ama10_ocl_bgemm_f32_bf16(o->ctx, o->gemm, 0, 0,
            (int)positions, (int)ATOK_W, (int)ATOK_V, 1.0f,
            o->d_logits_f32, 0u, (int)ATOK_V, weights->bf16_weights,
            weight_element_offset, (int)ATOK_W, 0.0f,
            d_hidden, 0u, (int)ATOK_W) != 0 ||
        ama10_ocl_sgemm(o->ctx, o->gemm, 1, 0, (int)ATOK_V,
            (int)ATOK_W, (int)positions, 1.0f,
            o->d_logits_f32, 0u, (int)ATOK_V, hidden, 0u, (int)ATOK_W,
            0.0f, d_embedding, 0u, (int)ATOK_W) != 0 ||
        atok_set_mem(o->loss_reduce, 0u, o->loss_terms_f32) != 0 ||
        atok_set_mem(o->loss_reduce, 1u, o->loss_f32) != 0 ||
        ama10_ocl_set_arg(o->loss_reduce, 2u, sizeof(positions), &positions) != 0 ||
        ama10_ocl_set_arg(o->loss_reduce, 3u, sizeof(active_tokens), &active_tokens) != 0 ||
        ama10_ocl_launch_1d(o->ctx, o->loss_reduce, 1u, 1u) != 0 ||
        ama10_ocl_finish(o->ctx) != 0 ||
        ama10_ocl_d2h(o->ctx, out_loss, o->loss_f32, 0u, sizeof(float)) != 0 ||
        ama10_ocl_finish(o->ctx) != 0 || !isfinite(*out_loss)) return -5;
    return 0;
}

int ama10_core_token_objective_lookup_vjp(
    ama10_core_token_objective_t *o,
    ama10_cl_mem_t d_event_input,
    ama10_cl_mem_t d_embedding,
    uint32_t batch, uint32_t sequence) {
    size_t positions, input_bytes, embedding_bytes, local, global;
    uint32_t *offsets = NULL, *indices = NULL;
    size_t counts[ATOK_V] = {0u}, cursor[ATOK_V];
    int rc = -1;
    if (!o || !o->initialized || !o->host_input_ids_copy || !batch || !sequence ||
        atok_mul_size(batch, sequence, &positions) != 0 ||
        positions > UINT32_MAX || !o->inputs_loaded ||
        o->input_positions != positions ||
        atok_mul_size(positions, (size_t)ATOK_W * sizeof(float),
                      &input_bytes) != 0 ||
        atok_mul_size((size_t)ATOK_V, (size_t)ATOK_W * sizeof(float),
                      &embedding_bytes) != 0 ||
        atok_local(o->ctx, &local) != 0 ||
        !atok_check_external(o, d_event_input, input_bytes) ||
        !atok_check_external(o, d_embedding, embedding_bytes) ||
        d_event_input == d_embedding) return -1;
    offsets = (uint32_t *)calloc((size_t)ATOK_V + 1u, sizeof(uint32_t));
    indices = (uint32_t *)malloc(positions * sizeof(uint32_t));
    if (!offsets || !indices) goto cleanup;
    for (size_t p = 0u; p < positions; ++p) {
        uint32_t id = o->host_input_ids_copy[p];
        if (id >= ATOK_V || counts[id] == SIZE_MAX) goto cleanup;
        ++counts[id];
    }
    for (uint32_t v = 0u; v < ATOK_V; ++v) {
        size_t next = (size_t)offsets[v] + counts[v];
        if (next > UINT32_MAX) goto cleanup;
        offsets[v + 1u] = (uint32_t)next;
        cursor[v] = offsets[v];
    }
    for (size_t p = 0u; p < positions; ++p)
        indices[cursor[o->host_input_ids_copy[p]]++] = (uint32_t)p;
    if (ama10_ocl_h2d(o->ctx, o->position_offsets, 0u, offsets,
            ((size_t)ATOK_V + 1u) * sizeof(uint32_t)) != 0 ||
        ama10_ocl_h2d(o->ctx, o->position_indices, 0u, indices,
            positions * sizeof(uint32_t)) != 0) goto cleanup;
    global = (size_t)ATOK_V * ATOK_W;
    if (atok_set_mem(o->input_embedding_vjp, 0u, o->position_offsets) != 0 ||
        atok_set_mem(o->input_embedding_vjp, 1u, o->position_indices) != 0 ||
        atok_set_mem(o->input_embedding_vjp, 2u, d_event_input) != 0 ||
        atok_set_mem(o->input_embedding_vjp, 3u, d_embedding) != 0 ||
        ama10_ocl_launch_1d(o->ctx, o->input_embedding_vjp, global, local) != 0)
        goto cleanup;
    rc = 0;
cleanup:
    free(offsets);
    free(indices);
    return rc;
}
