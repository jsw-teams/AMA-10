#include "ama10_core_sequence_bptt.h"

#include <math.h>
#include <limits.h>
#include <string.h>

#define CORE_SEQ_W AMA10_CORE_WIDTH
#define CORE_SEQ_N AMA10_CORE_NODES
#define CORE_SEQ_E AMA10_CORE_EDGES
#define CORE_SEQ_Q AMA10_CORE_QUERY
#define CORE_SEQ_L AMA10_CORE_LAYERS

static const char ama10_core_sequence_bptt_source[] =
"#define SQ_W 1024u\n#define SQ_N 1024u\n#define SQ_E 8192u\n#define SQ_Q 32u\n#define SQ_L 16u\n"
"__kernel void sq_gather(__global const float *hidden_tape,__global const float *activity_tape,__global const float *fast_tape,__global const float *slow_tape,__global const float *boundary_activity,__global const float *boundary_fast,__global const float *boundary_slow,__global float *hidden,__global float *activity,__global float *previous_activity,__global float *fast_input,__global float *slow_input,uint event,uint layer,uint boundary){ulong i=get_global_id(0);ulong row=((ulong)event*SQ_L+layer);ulong prev=((ulong)(event?event-1u:0u)*SQ_L+layer);ulong bnd=((ulong)boundary*SQ_L+layer);if(i<SQ_W){hidden[i]=hidden_tape[row*SQ_W+i];activity[i]=activity_tape[row*SQ_N+i];previous_activity[i]=event?activity_tape[prev*SQ_N+i]:boundary_activity[bnd*SQ_N+i];}if(i<SQ_E){fast_input[i]=event?fast_tape[prev*SQ_E+i]:boundary_fast[bnd*SQ_E+i];slow_input[i]=event?slow_tape[prev*SQ_E+i]:boundary_slow[bnd*SQ_E+i];}}\n"
"__kernel void sq_add(__global const float *a,__global const float *b,__global float *out,uint count){uint i=(uint)get_global_id(0);if(i<count)out[i]=a[i]+b[i];}\n"
"__kernel void sq_accumulate(__global const float *source,__global float *gradient,ulong byte_offset,ulong elements){ulong i=get_global_id(0);if(i<elements)gradient[(byte_offset>>2)+i]+=source[i];}\n";

static int seq_mul(size_t a, size_t c, size_t *out) {
    if (!out || (c && a > SIZE_MAX / c)) return -1;
    *out = a * c;
    return 0;
}

static int seq_local(ama10_ocl_ctx_t *ctx, size_t *local) {
    if (!ctx || !local || !ctx->info.max_wg_size) return -1;
    *local = ctx->info.max_wg_size < 64u ? ctx->info.max_wg_size : 64u;
    while (*local && ((*local & (*local - 1u)) != 0u))
        *local &= (*local - 1u);
    return *local ? 0 : -1;
}

static int seq_has(ama10_ocl_ctx_t *ctx, ama10_cl_mem_t mem, size_t bytes) {
    size_t actual = 0u;
    int status = 0;
    return mem && ama10_ocl_mem_size(ctx, mem, &actual, &status) == 0 &&
           status == 0 && actual >= bytes;
}

static int seq_alloc(ama10_core_sequence_bptt_t *b,
                     ama10_cl_mem_t *mem, size_t bytes) {
    if (!b || !b->ctx || !mem || !bytes ||
        bytes > b->ctx->info.max_mem_alloc_bytes) return -1;
    *mem = ama10_ocl_alloc(b->ctx, bytes);
    return *mem ? 0 : -2;
}

static void seq_free(ama10_core_sequence_bptt_t *b,
                     ama10_cl_mem_t *mem, size_t bytes) {
    if (b && b->ctx && b->ctx->initialized && mem && *mem)
        (void)ama10_ocl_free(b->ctx, mem, bytes);
}

static int seq_mem_arg(ama10_cl_kernel_t kernel, uint32_t index,
                       ama10_cl_mem_t mem) {
    return ama10_ocl_set_arg(kernel, index, sizeof(mem), &mem);
}

static size_t seq_layer_elements(uint32_t group) {
    switch (group) {
        case AMA10_CORE_L_WIN: return (size_t)CORE_SEQ_W * CORE_SEQ_W;
        case AMA10_CORE_L_WOUT: return (size_t)CORE_SEQ_W * CORE_SEQ_N;
        case AMA10_CORE_L_FFN_UP: return (size_t)CORE_SEQ_W * AMA10_CORE_FFN;
        case AMA10_CORE_L_FFN_DOWN: return (size_t)AMA10_CORE_FFN * CORE_SEQ_W;
        case AMA10_CORE_L_EDGE_BASE:
        case AMA10_CORE_L_EDGE_FAST:
        case AMA10_CORE_L_EDGE_SLOW: return CORE_SEQ_E;
        case AMA10_CORE_L_EDGE_QUERY: return (size_t)CORE_SEQ_E * CORE_SEQ_Q;
        case AMA10_CORE_L_THRESHOLD: return CORE_SEQ_N;
        case AMA10_CORE_L_TIME_CONSTANTS: return 2u * (size_t)CORE_SEQ_N;
        default: return 0u;
    }
}

static ama10_cl_mem_t seq_param_gradient(
    const ama10_core_sequence_bptt_t *b, uint32_t group) {
    if (!b || group == 0u || group > AMA10_CORE_LAYER_TENSORS) return NULL;
    return b->parameter_gradient[group - 1u];
}

static uint32_t seq_tensor_id(uint32_t layer, uint32_t group) {
    return (uint32_t)AMA10_CORE_T_LAYER_BASE + layer * 16u + group;
}

static int seq_accumulate_tensor(ama10_core_sequence_bptt_t *b,
                                 ama10_core_joint_optimizer_t *optimizer,
                                 uint32_t layer, uint32_t group,
                                 ama10_cl_mem_t source, size_t elements,
                                 size_t local) {
    ama10_core_joint_gradient_view_t view;
    uint64_t byte_offset, end_element;
    uint64_t device_elements;
    if (!b || !optimizer || !source || !elements || layer >= CORE_SEQ_L ||
        ama10_core_joint_optimizer_gradient_view(optimizer,
            seq_tensor_id(layer, group), (uint16_t)layer, &view) != 0 ||
        view.buffer == source || view.elements != (uint64_t)elements ||
        view.element_offset > UINT64_MAX / sizeof(float) ||
        view.element_offset > UINT64_MAX - view.elements ||
        (end_element = view.element_offset + view.elements) > SIZE_MAX / sizeof(float) ||
        !seq_has(b->ctx, view.buffer,
            (size_t)end_element * sizeof(float)) ||
        !seq_has(b->ctx, source, elements * sizeof(float))) return -1;
    byte_offset = view.element_offset * sizeof(float);
    device_elements = view.elements;
    if (seq_mem_arg(b->accumulate, 0u, source) != 0 ||
        seq_mem_arg(b->accumulate, 1u, view.buffer) != 0 ||
        ama10_ocl_set_arg(b->accumulate, 2u, sizeof(byte_offset),
                          &byte_offset) != 0 ||
        ama10_ocl_set_arg(b->accumulate, 3u, sizeof(device_elements),
                          &device_elements) != 0 ||
        ama10_ocl_launch_1d(b->ctx, b->accumulate, elements, local) != 0 ||
        ama10_core_joint_optimizer_store_tensor(optimizer,
            seq_tensor_id(layer, group), (uint16_t)layer) != 0) return -2;
    return 0;
}

static int seq_store_layer(ama10_core_sequence_bptt_t *b,
                           ama10_core_joint_optimizer_t *optimizer,
                           uint32_t layer, size_t local) {
    static const uint32_t groups[AMA10_CORE_LAYER_TENSORS] = {
        AMA10_CORE_L_WIN, AMA10_CORE_L_WOUT, AMA10_CORE_L_FFN_UP,
        AMA10_CORE_L_FFN_DOWN, AMA10_CORE_L_EDGE_BASE,
        AMA10_CORE_L_EDGE_FAST, AMA10_CORE_L_EDGE_SLOW,
        AMA10_CORE_L_EDGE_QUERY, AMA10_CORE_L_THRESHOLD,
        AMA10_CORE_L_TIME_CONSTANTS
    };
    const ama10_cl_mem_t sources[AMA10_CORE_LAYER_TENSORS] = {
        b->projection_grads.w_in,
        b->residual_grads.wout,
        b->residual_grads.ffn_up,
        b->residual_grads.ffn_down,
        b->synaptic_outputs.d_edge_base,
        b->synaptic_outputs.d_edge_fast_gain,
        b->synaptic_outputs.d_edge_slow_gain,
        b->synaptic_outputs.d_edge_query,
        b->synaptic_outputs.d_threshold,
        b->synaptic_outputs.d_time_constants
    };
    for (size_t i = 0u; i < AMA10_CORE_LAYER_TENSORS; ++i) {
        size_t elements = seq_layer_elements(groups[i]);
        if (!elements || seq_accumulate_tensor(b, optimizer, layer,
                groups[i], sources[i], elements, local) != 0) return -1;
    }
    return 0;
}

static void seq_bind_gradients(ama10_core_sequence_bptt_t *b) {
    b->residual_grads.wout = seq_param_gradient(b, AMA10_CORE_L_WOUT);
    b->residual_grads.ffn_up = seq_param_gradient(b, AMA10_CORE_L_FFN_UP);
    b->residual_grads.ffn_down = seq_param_gradient(b, AMA10_CORE_L_FFN_DOWN);
    b->residual_grads.hidden_in = b->residual_hidden_gradient;
    b->residual_grads.activity = b->d_activity;
    b->projection_grads.w_in = seq_param_gradient(b, AMA10_CORE_L_WIN);
    b->projection_grads.hidden = b->projection_hidden_gradient;
    b->synaptic_outputs.d_edge_base =
        seq_param_gradient(b, AMA10_CORE_L_EDGE_BASE);
    b->synaptic_outputs.d_edge_fast_gain =
        seq_param_gradient(b, AMA10_CORE_L_EDGE_FAST);
    b->synaptic_outputs.d_edge_slow_gain =
        seq_param_gradient(b, AMA10_CORE_L_EDGE_SLOW);
    b->synaptic_outputs.d_edge_query =
        seq_param_gradient(b, AMA10_CORE_L_EDGE_QUERY);
    b->synaptic_outputs.d_threshold =
        seq_param_gradient(b, AMA10_CORE_L_THRESHOLD);
    b->synaptic_outputs.d_time_constants =
        seq_param_gradient(b, AMA10_CORE_L_TIME_CONSTANTS);
    b->synaptic_outputs.d_z = b->d_projection;
    b->synaptic_outputs.d_query = b->d_query;
    b->synaptic_outputs.d_fast = b->d_fast;
    b->synaptic_outputs.d_slow = b->d_slow;
    b->synaptic_outputs.d_activity = b->d_activity;
}

int ama10_core_sequence_bptt_init(ama10_core_sequence_bptt_t *b,
                                 ama10_ocl_ctx_t *ctx,
                                 ama10_ocl_kernels_t *gemm,
                                 uint32_t sequence_capacity,
                                 uint32_t chunk_size) {
    size_t local, boundary_slots, temp_hidden_bytes, temp_node_bytes;
    size_t temp_trace_bytes;
    size_t stage_elements[AMA10_CORE_LAYER_TENSORS];
    if (!b || !ctx || !ctx->initialized || !gemm || !sequence_capacity ||
        !chunk_size || chunk_size > sequence_capacity) return -1;
    memset(b, 0, sizeof(*b));
    b->ctx = ctx;
    b->gemm = gemm;
    b->sequence_capacity = sequence_capacity;
    b->chunk_size = chunk_size;
    b->chunk_capacity = 1u + (sequence_capacity - 1u) / chunk_size;
    b->width_bytes = (size_t)CORE_SEQ_W * sizeof(float);
    b->node_bytes = (size_t)CORE_SEQ_N * sizeof(float);
    b->edge_bytes = (size_t)CORE_SEQ_E * sizeof(float);
    b->query_bytes = (size_t)CORE_SEQ_Q * sizeof(float);
    if (seq_mul(chunk_size, CORE_SEQ_L, &stage_elements[0]) != 0 ||
        seq_mul(stage_elements[0], b->width_bytes,
                &b->chunk_hidden_bytes) != 0 ||
        seq_mul(stage_elements[0], b->node_bytes,
                &b->chunk_activity_bytes) != 0 ||
        seq_mul(stage_elements[0], b->edge_bytes,
                &b->chunk_trace_bytes) != 0 ||
        seq_mul(b->chunk_capacity, CORE_SEQ_L, &boundary_slots) != 0 ||
        seq_mul(boundary_slots, b->node_bytes,
                &b->boundary_node_bytes) != 0 ||
        seq_mul(boundary_slots, b->edge_bytes,
                &b->boundary_trace_bytes) != 0 ||
        seq_mul(CORE_SEQ_L, b->width_bytes, &temp_hidden_bytes) != 0 ||
        seq_mul(CORE_SEQ_L, b->node_bytes, &temp_node_bytes) != 0 ||
        seq_mul(CORE_SEQ_L, b->edge_bytes, &temp_trace_bytes) != 0)
        goto fail;
    if (ama10_core_model_init(&b->model, ctx, gemm, 1u) != 0) goto fail;
    b->model_ready = 1;
    if (ama10_core_residual_vjp_init(&b->residual_vjp, ctx, gemm, 1u) != 0)
        goto fail;
    b->residual_ready = 1;
    if (ama10_core_input_projection_vjp_init(&b->input_vjp, ctx, gemm, 1u) != 0)
        goto fail;
    b->input_ready = 1;
    if (ama10_core_synaptic_vjp_init(&b->synaptic_vjp, ctx, 1u) != 0)
        goto fail;
    b->synaptic_ready = 1;
    if (ama10_ocl_build_program(ctx, ama10_core_sequence_bptt_source, NULL,
                                &b->program) != 0 ||
        ama10_ocl_create_kernel(b->program, "sq_gather", &b->gather) != 0 ||
        ama10_ocl_create_kernel(b->program, "sq_add", &b->add) != 0 ||
        ama10_ocl_create_kernel(b->program, "sq_accumulate",
                                &b->accumulate) != 0 ||
        seq_local(ctx, &local) != 0) goto fail;
    if (seq_alloc(b, &b->chunk_hidden, b->chunk_hidden_bytes) != 0 ||
        seq_alloc(b, &b->chunk_activity, b->chunk_activity_bytes) != 0 ||
        seq_alloc(b, &b->chunk_fast, b->chunk_trace_bytes) != 0 ||
        seq_alloc(b, &b->chunk_slow, b->chunk_trace_bytes) != 0 ||
        seq_alloc(b, &b->stage_hidden, temp_hidden_bytes) != 0 ||
        seq_alloc(b, &b->stage_activity, temp_node_bytes) != 0 ||
        seq_alloc(b, &b->stage_fast, temp_trace_bytes) != 0 ||
        seq_alloc(b, &b->stage_slow, temp_trace_bytes) != 0 ||
        seq_alloc(b, &b->boundary_activity, b->boundary_node_bytes) != 0 ||
        seq_alloc(b, &b->boundary_fast, b->boundary_trace_bytes) != 0 ||
        seq_alloc(b, &b->boundary_slow, b->boundary_trace_bytes) != 0)
        goto fail;
    if (seq_alloc(b, &b->event_input, b->width_bytes) != 0 ||
        seq_alloc(b, &b->event_query, b->query_bytes) != 0 ||
        seq_alloc(b, &b->event_output, b->width_bytes) != 0 ||
        seq_alloc(b, &b->hidden, b->width_bytes) != 0 ||
        seq_alloc(b, &b->activity, b->node_bytes) != 0 ||
        seq_alloc(b, &b->previous_activity, b->node_bytes) != 0 ||
        seq_alloc(b, &b->fast_input, b->edge_bytes) != 0 ||
        seq_alloc(b, &b->slow_input, b->edge_bytes) != 0 ||
        seq_alloc(b, &b->projection, b->node_bytes) != 0 ||
        seq_alloc(b, &b->d_projection, b->node_bytes) != 0 ||
        seq_alloc(b, &b->projection_hidden_gradient, b->width_bytes) != 0 ||
        seq_alloc(b, &b->direct_activity, b->node_bytes) != 0 ||
        seq_alloc(b, &b->d_query, b->query_bytes) != 0 ||
        seq_alloc(b, &b->d_fast, b->edge_bytes) != 0 ||
        seq_alloc(b, &b->d_slow, b->edge_bytes) != 0 ||
        seq_alloc(b, &b->d_activity, b->node_bytes) != 0 ||
        seq_alloc(b, &b->hidden_gradient[0], b->width_bytes) != 0 ||
        seq_alloc(b, &b->hidden_gradient[1], b->width_bytes) != 0 ||
        seq_alloc(b, &b->query_gradient_accum[0], b->query_bytes) != 0 ||
        seq_alloc(b, &b->query_gradient_accum[1], b->query_bytes) != 0 ||
        seq_alloc(b, &b->residual_hidden_gradient, b->width_bytes) != 0)
        goto fail;
    for (uint32_t layer = 0u; layer < CORE_SEQ_L; ++layer)
        if (seq_alloc(b, &b->carry_activity[layer], b->node_bytes) != 0 ||
            seq_alloc(b, &b->carry_fast[layer], b->edge_bytes) != 0 ||
            seq_alloc(b, &b->carry_slow[layer], b->edge_bytes) != 0)
            goto fail;
    for (uint32_t group = 1u; group <= AMA10_CORE_LAYER_TENSORS; ++group) {
        size_t elements = seq_layer_elements(group);
        if (!elements || seq_mul(elements, sizeof(float), &stage_elements[0]) != 0 ||
            seq_alloc(b, &b->parameter_gradient[group - 1u],
                      stage_elements[0]) != 0) goto fail;
    }
    for (uint32_t l = 0u; l < CORE_SEQ_L; ++l) {
        ama10_core_synaptic_vjp_params_t *p = &b->synaptic_params_by_layer[l];
        if (seq_alloc(b, &p->edge_base, b->edge_bytes) != 0 ||
            seq_alloc(b, &p->edge_fast_gain, b->edge_bytes) != 0 ||
            seq_alloc(b, &p->edge_slow_gain, b->edge_bytes) != 0 ||
            seq_alloc(b, &p->edge_query,
                (size_t)CORE_SEQ_E * CORE_SEQ_Q * sizeof(float)) != 0 ||
            seq_alloc(b, &p->time_constants,
                2u * (size_t)CORE_SEQ_N * sizeof(float)) != 0 ||
            seq_alloc(b, &p->threshold, b->node_bytes) != 0) goto fail;
    }
    /* Reuse the previously checked group sizes to validate the ten descriptor
       staging allocations against each OpenCL allocation limit. */
    for (uint32_t group = 1u; group <= AMA10_CORE_LAYER_TENSORS; ++group)
        if (!seq_has(ctx, b->parameter_gradient[group - 1u],
                seq_layer_elements(group) * sizeof(float))) goto fail;
    seq_bind_gradients(b);
    b->synaptic_inputs.z = b->projection;
    b->synaptic_inputs.query = b->event_query;
    b->synaptic_inputs.previous_activity = b->previous_activity;
    b->synaptic_inputs.fast = b->fast_input;
    b->synaptic_inputs.slow = b->slow_input;
    b->synaptic_inputs.d_activity = b->direct_activity;
    b->synaptic_outputs.d_z = b->d_projection;
    b->synaptic_outputs.d_query = b->d_query;
    b->synaptic_outputs.d_fast = b->d_fast;
    b->synaptic_outputs.d_slow = b->d_slow;
    b->synaptic_outputs.d_activity = b->d_activity;
    b->initialized = 1;
    return 0;
fail:
    ama10_core_sequence_bptt_destroy(b);
    return -2;
}

void ama10_core_sequence_bptt_destroy(ama10_core_sequence_bptt_t *b) {
    size_t stage_node_bytes, stage_trace_bytes;
    if (!b) return;
    stage_node_bytes = (size_t)CORE_SEQ_L * b->node_bytes;
    stage_trace_bytes = (size_t)CORE_SEQ_L * b->edge_bytes;
    if (b->ctx && b->ctx->initialized) {
        if (b->synaptic_ready) ama10_core_synaptic_vjp_destroy(&b->synaptic_vjp);
        if (b->input_ready) ama10_core_input_projection_vjp_destroy(&b->input_vjp);
        if (b->residual_ready) ama10_core_residual_vjp_destroy(&b->residual_vjp);
        if (b->model_ready) ama10_core_model_destroy(&b->model);
        if (b->gather) ama10_ocl_release_kernel(b->gather);
        if (b->add) ama10_ocl_release_kernel(b->add);
        if (b->accumulate) ama10_ocl_release_kernel(b->accumulate);
        if (b->program) ama10_ocl_release_program(b->program);
        seq_free(b, &b->chunk_hidden, b->chunk_hidden_bytes);
        seq_free(b, &b->chunk_activity, b->chunk_activity_bytes);
        seq_free(b, &b->chunk_fast, b->chunk_trace_bytes);
        seq_free(b, &b->chunk_slow, b->chunk_trace_bytes);
        seq_free(b, &b->stage_hidden, (size_t)CORE_SEQ_L * b->width_bytes);
        seq_free(b, &b->stage_activity, stage_node_bytes);
        seq_free(b, &b->stage_fast, stage_trace_bytes);
        seq_free(b, &b->stage_slow, stage_trace_bytes);
        seq_free(b, &b->boundary_activity, b->boundary_node_bytes);
        seq_free(b, &b->boundary_fast, b->boundary_trace_bytes);
        seq_free(b, &b->boundary_slow, b->boundary_trace_bytes);
        seq_free(b, &b->event_input, b->width_bytes);
        seq_free(b, &b->event_query, b->query_bytes);
        seq_free(b, &b->event_output, b->width_bytes);
        seq_free(b, &b->hidden, b->width_bytes);
        seq_free(b, &b->activity, b->node_bytes);
        seq_free(b, &b->previous_activity, b->node_bytes);
        seq_free(b, &b->fast_input, b->edge_bytes);
        seq_free(b, &b->slow_input, b->edge_bytes);
        seq_free(b, &b->projection, b->node_bytes);
        seq_free(b, &b->d_projection, b->node_bytes);
        seq_free(b, &b->projection_hidden_gradient, b->width_bytes);
        seq_free(b, &b->direct_activity, b->node_bytes);
        seq_free(b, &b->d_query, b->query_bytes);
        seq_free(b, &b->d_fast, b->edge_bytes);
        seq_free(b, &b->d_slow, b->edge_bytes);
        seq_free(b, &b->d_activity, b->node_bytes);
        seq_free(b, &b->hidden_gradient[0], b->width_bytes);
        seq_free(b, &b->hidden_gradient[1], b->width_bytes);
        seq_free(b, &b->query_gradient_accum[0], b->query_bytes);
        seq_free(b, &b->query_gradient_accum[1], b->query_bytes);
        seq_free(b, &b->residual_hidden_gradient, b->width_bytes);
        for (uint32_t l = 0u; l < CORE_SEQ_L; ++l) {
            seq_free(b, &b->carry_activity[l], b->node_bytes);
            seq_free(b, &b->carry_fast[l], b->edge_bytes);
            seq_free(b, &b->carry_slow[l], b->edge_bytes);
        }
        for (uint32_t g = 1u; g <= AMA10_CORE_LAYER_TENSORS; ++g)
            seq_free(b, &b->parameter_gradient[g - 1u],
                seq_layer_elements(g) * sizeof(float));
        for (uint32_t l = 0u; l < CORE_SEQ_L; ++l) {
            ama10_core_synaptic_vjp_params_t *p =
                &b->synaptic_params_by_layer[l];
            seq_free(b, &p->edge_base, b->edge_bytes);
            seq_free(b, &p->edge_fast_gain, b->edge_bytes);
            seq_free(b, &p->edge_slow_gain, b->edge_bytes);
            seq_free(b, &p->edge_query,
                (size_t)CORE_SEQ_E * CORE_SEQ_Q * sizeof(float));
            seq_free(b, &p->time_constants,
                2u * (size_t)CORE_SEQ_N * sizeof(float));
            seq_free(b, &p->threshold, b->node_bytes);
        }
    }
    memset(b, 0, sizeof(*b));
}

static int seq_save_boundary(ama10_core_sequence_bptt_t *b,
                             uint32_t boundary) {
    size_t node_base = (size_t)boundary * CORE_SEQ_L * b->node_bytes;
    size_t edge_base = (size_t)boundary * CORE_SEQ_L * b->edge_bytes;
    for (uint32_t l = 0u; l < CORE_SEQ_L; ++l)
        if (ama10_ocl_copy_d2d(b->ctx, b->boundary_activity,
                node_base + (size_t)l * b->node_bytes,
                b->model.activity[l], 0u, b->node_bytes) != 0 ||
            ama10_ocl_copy_d2d(b->ctx, b->boundary_fast,
                edge_base + (size_t)l * b->edge_bytes,
                b->model.fast[l], 0u, b->edge_bytes) != 0 ||
            ama10_ocl_copy_d2d(b->ctx, b->boundary_slow,
                edge_base + (size_t)l * b->edge_bytes,
                b->model.slow[l], 0u, b->edge_bytes) != 0) return -1;
    return 0;
}

static size_t seq_state_floats(void) {
    return (size_t)CORE_SEQ_L *
        ((size_t)CORE_SEQ_N + 2u * (size_t)CORE_SEQ_E);
}

size_t ama10_core_sequence_bptt_state_float_count(void) {
    return seq_state_floats();
}

static int seq_validate_host_state(const float *state, size_t count) {
    if (!state || count != seq_state_floats()) return -1;
    for (size_t i = 0u; i < count; ++i)
        if (!isfinite(state[i])) return -1;
    return 0;
}

int ama10_core_sequence_bptt_state_export(
    ama10_core_sequence_bptt_t *b, float *host_state, size_t host_state_floats) {
    size_t offset = 0u;
    if (!b || !b->initialized || !host_state ||
        host_state_floats != seq_state_floats() ||
        ama10_ocl_finish(b->ctx) != 0) return -1;
    for (uint32_t l = 0u; l < CORE_SEQ_L; ++l) {
        if (ama10_ocl_d2h(b->ctx, host_state + offset, b->model.activity[l],
                0u, b->node_bytes) != 0) return -2;
        offset += CORE_SEQ_N;
        if (ama10_ocl_d2h(b->ctx, host_state + offset, b->model.fast[l],
                0u, b->edge_bytes) != 0) return -2;
        offset += CORE_SEQ_E;
        if (ama10_ocl_d2h(b->ctx, host_state + offset, b->model.slow[l],
                0u, b->edge_bytes) != 0) return -2;
        offset += CORE_SEQ_E;
    }
    return offset == host_state_floats ? 0 : -3;
}

int ama10_core_sequence_bptt_state_import(
    ama10_core_sequence_bptt_t *b, const float *host_state,
    size_t host_state_floats) {
    size_t offset = 0u;
    if (!b || !b->initialized ||
        seq_validate_host_state(host_state, host_state_floats) != 0 ||
        ama10_core_model_reset(&b->model) != 0) return -1;
    for (uint32_t l = 0u; l < CORE_SEQ_L; ++l) {
        if (ama10_ocl_h2d(b->ctx, b->model.activity[l], 0u,
                host_state + offset, b->node_bytes) != 0) return -2;
        offset += CORE_SEQ_N;
        if (ama10_ocl_h2d(b->ctx, b->model.fast[l], 0u,
                host_state + offset, b->edge_bytes) != 0) return -2;
        offset += CORE_SEQ_E;
        if (ama10_ocl_h2d(b->ctx, b->model.slow[l], 0u,
                host_state + offset, b->edge_bytes) != 0) return -2;
        offset += CORE_SEQ_E;
    }
    return offset == host_state_floats ? 0 : -3;
}

int ama10_core_sequence_bptt_cotangent_export(
    ama10_core_sequence_bptt_t *b, float *host_cotangent,
    size_t host_cotangent_floats) {
    size_t offset = 0u;
    if (!b || !b->initialized || !host_cotangent ||
        host_cotangent_floats != seq_state_floats() ||
        ama10_ocl_finish(b->ctx) != 0) return -1;
    for (uint32_t l = 0u; l < CORE_SEQ_L; ++l) {
        if (ama10_ocl_d2h(b->ctx, host_cotangent + offset,
                b->carry_activity[l], 0u, b->node_bytes) != 0) return -2;
        offset += CORE_SEQ_N;
        if (ama10_ocl_d2h(b->ctx, host_cotangent + offset,
                b->carry_fast[l], 0u, b->edge_bytes) != 0) return -2;
        offset += CORE_SEQ_E;
        if (ama10_ocl_d2h(b->ctx, host_cotangent + offset,
                b->carry_slow[l], 0u, b->edge_bytes) != 0) return -2;
        offset += CORE_SEQ_E;
    }
    return offset == host_cotangent_floats ? 0 : -3;
}

int ama10_core_sequence_bptt_cotangent_import(
    ama10_core_sequence_bptt_t *b, const float *host_cotangent,
    size_t host_cotangent_floats) {
    size_t offset = 0u;
    if (!b || !b->initialized ||
        seq_validate_host_state(host_cotangent,
            host_cotangent_floats) != 0) return -1;
    for (uint32_t l = 0u; l < CORE_SEQ_L; ++l) {
        if (ama10_ocl_h2d(b->ctx, b->carry_activity[l], 0u,
                host_cotangent + offset, b->node_bytes) != 0) return -2;
        offset += CORE_SEQ_N;
        if (ama10_ocl_h2d(b->ctx, b->carry_fast[l], 0u,
                host_cotangent + offset, b->edge_bytes) != 0) return -2;
        offset += CORE_SEQ_E;
        if (ama10_ocl_h2d(b->ctx, b->carry_slow[l], 0u,
                host_cotangent + offset, b->edge_bytes) != 0) return -2;
        offset += CORE_SEQ_E;
    }
    return offset == host_cotangent_floats ? 0 : -3;
}

static int seq_restore_boundary(ama10_core_sequence_bptt_t *b,
                                uint32_t boundary) {
    size_t node_base = (size_t)boundary * CORE_SEQ_L * b->node_bytes;
    size_t edge_base = (size_t)boundary * CORE_SEQ_L * b->edge_bytes;
    if (ama10_core_model_reset(&b->model) != 0) return -1;
    for (uint32_t l = 0u; l < CORE_SEQ_L; ++l)
        if (ama10_ocl_copy_d2d(b->ctx, b->model.activity[l], 0u,
                b->boundary_activity, node_base + (size_t)l * b->node_bytes,
                b->node_bytes) != 0 ||
            ama10_ocl_copy_d2d(b->ctx, b->model.fast[l], 0u,
                b->boundary_fast, edge_base + (size_t)l * b->edge_bytes,
                b->edge_bytes) != 0 ||
            ama10_ocl_copy_d2d(b->ctx, b->model.slow[l], 0u,
                b->boundary_slow, edge_base + (size_t)l * b->edge_bytes,
                b->edge_bytes) != 0) return -2;
    return 0;
}

static int seq_workspace_alias(const ama10_core_sequence_bptt_t *b,
                               ama10_cl_mem_t mem) {
    if (!b || !mem) return 0;
    const ama10_cl_mem_t fixed[] = {
        b->chunk_hidden, b->chunk_activity, b->chunk_fast, b->chunk_slow,
        b->stage_hidden, b->stage_activity, b->stage_fast, b->stage_slow,
        b->boundary_activity, b->boundary_fast, b->boundary_slow,
        b->event_input, b->event_query, b->event_output, b->hidden,
        b->activity, b->previous_activity, b->fast_input, b->slow_input,
        b->projection, b->d_projection, b->projection_hidden_gradient,
        b->direct_activity, b->d_query, b->d_fast, b->d_slow, b->d_activity,
        b->hidden_gradient[0], b->hidden_gradient[1],
        b->query_gradient_accum[0], b->query_gradient_accum[1],
        b->residual_hidden_gradient
    };
    for (size_t i = 0u; i < sizeof(fixed) / sizeof(fixed[0]); ++i)
        if (fixed[i] == mem) return 1;
    for (uint32_t l = 0u; l < CORE_SEQ_L; ++l) {
        if (b->carry_activity[l] == mem || b->carry_fast[l] == mem ||
            b->carry_slow[l] == mem || b->model.activity[l] == mem ||
            b->model.activity_next[l] == mem || b->model.fast[l] == mem ||
            b->model.fast_next[l] == mem || b->model.slow[l] == mem ||
            b->model.slow_next[l] == mem) return 1;
        const ama10_core_synaptic_vjp_params_t *p =
            &b->synaptic_params_by_layer[l];
        if (p->edge_base == mem || p->edge_fast_gain == mem ||
            p->edge_slow_gain == mem || p->edge_query == mem ||
            p->time_constants == mem || p->threshold == mem) return 1;
    }
    for (uint32_t g = 0u; g < AMA10_CORE_LAYER_TENSORS; ++g)
        if (b->parameter_gradient[g] == mem) return 1;
    return b->model.hidden_scratch[0] == mem ||
           b->model.hidden_scratch[1] == mem;
}

static int seq_joint_owned(const ama10_core_joint_optimizer_t *o,
                           ama10_cl_mem_t mem) {
    if (!o || !mem) return 0;
    return mem == o->master || mem == o->moment1 || mem == o->moment2 ||
           mem == o->gradient || mem == o->target_master ||
           mem == o->validation_status ||
           (o->weights && mem == o->weights->bf16_weights) ||
           (o->target_weights && mem == o->target_weights->bf16_weights);
}

static int seq_validate_buffers(ama10_core_sequence_bptt_t *b,
                                uint32_t n, ama10_cl_mem_t inputs,
                                ama10_cl_mem_t queries,
                                ama10_cl_mem_t output_a,
                                ama10_cl_mem_t output_b) {
    size_t input_bytes, query_bytes, output_bytes;
    if (seq_mul(n, b->width_bytes, &input_bytes) != 0 ||
        seq_mul(n, b->query_bytes, &query_bytes) != 0 ||
        seq_mul(n, b->width_bytes, &output_bytes) != 0 ||
        !seq_has(b->ctx, inputs, input_bytes) ||
        !seq_has(b->ctx, queries, query_bytes) ||
        !seq_has(b->ctx, output_a, output_bytes) ||
        seq_workspace_alias(b, inputs) || seq_workspace_alias(b, queries) ||
        seq_workspace_alias(b, output_a) || inputs == queries ||
        inputs == output_a || queries == output_a ||
        (output_b && (!seq_has(b->ctx, output_b, output_bytes) ||
            seq_workspace_alias(b, output_b) || inputs == output_b ||
            queries == output_b || output_a == output_b)))
        return -1;
    return 0;
}

static int seq_forward_impl(
    ama10_core_sequence_bptt_t *b,
    const ama10_core_device_weights_t *weights,
    uint32_t sequence_length,
    ama10_cl_mem_t inputs,
    ama10_cl_mem_t queries,
    ama10_cl_mem_t outputs,
    const float *host_initial_state,
    size_t host_initial_state_floats,
    float *host_final_state,
    size_t host_final_state_floats) {
    size_t input_row_bytes, output_row_bytes, query_row_bytes;
    if (!b || !b->initialized || !weights || !sequence_length ||
        sequence_length > b->sequence_capacity ||
        (host_initial_state &&
         seq_validate_host_state(host_initial_state,
             host_initial_state_floats) != 0) ||
        (!host_initial_state && host_initial_state_floats != 0u) ||
        (host_final_state &&
         host_final_state_floats != seq_state_floats()) ||
        (!host_final_state && host_final_state_floats != 0u) ||
        weights->payload_bytes != AMA10_CORE_WEIGHT_BYTES ||
        weights->manifest.payload_bytes != AMA10_CORE_WEIGHT_BYTES ||
        !weights->bf16_weights ||
        ama10_core_manifest_validate(&weights->manifest) != 0 ||
        seq_validate_buffers(b, sequence_length, inputs, queries,
                             outputs, NULL) != 0 ||
        inputs == weights->bf16_weights || queries == weights->bf16_weights ||
        outputs == weights->bf16_weights || inputs == b->event_input ||
        queries == b->event_query || outputs == b->event_output) return -1;
    b->forward_ready = 0;
    if (seq_mul(sequence_length, b->width_bytes, &input_row_bytes) != 0 ||
        seq_mul(sequence_length, b->width_bytes, &output_row_bytes) != 0 ||
        seq_mul(sequence_length, b->query_bytes, &query_row_bytes) != 0 ||
        (host_initial_state ?
            ama10_core_sequence_bptt_state_import(b, host_initial_state,
                host_initial_state_floats) :
            ama10_core_model_reset(&b->model)) != 0) return -2;
    for (uint32_t event = 0u; event < sequence_length;) {
        uint32_t block_count = sequence_length - event;
        uint32_t chunk_remaining = b->chunk_size - event % b->chunk_size;
        size_t input_offset = (size_t)event * b->width_bytes;
        size_t query_offset = (size_t)event * b->query_bytes;
        size_t output_offset = (size_t)event * b->width_bytes;
        size_t block_input_bytes, block_query_bytes;
        size_t block_output_bytes;
        if (block_count > chunk_remaining) block_count = chunk_remaining;
        if (block_count > AMA10_CORE_CAUSAL_SEQUENCE_MAX)
            block_count = AMA10_CORE_CAUSAL_SEQUENCE_MAX;
        if ((event % b->chunk_size) == 0u &&
            seq_save_boundary(b, event / b->chunk_size) != 0) return -3;
        if (seq_mul(block_count, b->width_bytes, &block_input_bytes) != 0 ||
            seq_mul(block_count, b->query_bytes, &block_query_bytes) != 0 ||
            seq_mul(block_count, b->width_bytes, &block_output_bytes) != 0 ||
            input_offset > input_row_bytes ||
            block_input_bytes > input_row_bytes - input_offset ||
            query_offset > query_row_bytes ||
            block_query_bytes > query_row_bytes - query_offset ||
            output_offset > output_row_bytes ||
            block_output_bytes > output_row_bytes - output_offset ||
            ama10_ocl_copy_d2d(b->ctx, b->chunk_hidden, 0u, inputs,
                input_offset, block_input_bytes) != 0 ||
            ama10_ocl_copy_d2d(b->ctx, b->chunk_fast, 0u, queries,
                query_offset, block_query_bytes) != 0 ||
            ama10_core_model_forward_event_sequence(&b->model, weights,
                block_count, b->chunk_hidden, b->chunk_fast,
                b->chunk_activity) != 0 ||
            ama10_ocl_copy_d2d(b->ctx, outputs, output_offset,
                b->chunk_activity, 0u, block_output_bytes) != 0) return -4;
        event += block_count;
    }
    if (ama10_ocl_finish(b->ctx) != 0) return -5;
    if (host_final_state &&
        ama10_core_sequence_bptt_state_export(b, host_final_state,
            host_final_state_floats) != 0) return -6;
    b->forward_length = sequence_length;
    b->forward_payload = weights->bf16_weights;
    b->forward_inputs = inputs;
    b->forward_queries = queries;
    memcpy(b->forward_table_sha256, weights->manifest.table_sha256,
           sizeof(b->forward_table_sha256));
    b->forward_ready = 1;
    return 0;
}

int ama10_core_sequence_bptt_forward(
    ama10_core_sequence_bptt_t *b,
    const ama10_core_device_weights_t *weights,
    uint32_t sequence_length,
    ama10_cl_mem_t inputs,
    ama10_cl_mem_t queries,
    ama10_cl_mem_t outputs) {
    return seq_forward_impl(b, weights, sequence_length, inputs, queries,
        outputs, NULL, 0u, NULL, 0u);
}

int ama10_core_sequence_bptt_forward_stateful(
    ama10_core_sequence_bptt_t *b,
    const ama10_core_device_weights_t *weights,
    uint32_t sequence_length,
    ama10_cl_mem_t inputs,
    ama10_cl_mem_t queries,
    ama10_cl_mem_t outputs,
    const float *host_initial_state,
    size_t state_floats,
    float *host_final_state) {
    if (!host_initial_state || !host_final_state ||
        state_floats != seq_state_floats()) return -1;
    return seq_forward_impl(b, weights, sequence_length, inputs, queries,
        outputs, host_initial_state, state_floats, host_final_state,
        state_floats);
}

static int seq_replay_event(ama10_core_sequence_bptt_t *b,
                            const ama10_core_device_weights_t *weights,
                            uint32_t local_event) {
    size_t hidden_row = (size_t)CORE_SEQ_L * b->width_bytes;
    size_t activity_row = (size_t)CORE_SEQ_L * b->node_bytes;
    size_t trace_row = (size_t)CORE_SEQ_L * b->edge_bytes;
    size_t hidden_offset = (size_t)local_event * hidden_row;
    size_t activity_offset = (size_t)local_event * activity_row;
    size_t trace_offset = (size_t)local_event * trace_row;
    if (ama10_core_model_forward_event_state_tape(&b->model, weights, 1u,
            b->event_input, b->event_query, b->event_output,
            b->stage_hidden, b->stage_activity, b->stage_fast,
            b->stage_slow) != 0 ||
        ama10_ocl_copy_d2d(b->ctx, b->chunk_hidden, hidden_offset,
            b->stage_hidden, 0u, hidden_row) != 0 ||
        ama10_ocl_copy_d2d(b->ctx, b->chunk_activity, activity_offset,
            b->stage_activity, 0u, activity_row) != 0 ||
        ama10_ocl_copy_d2d(b->ctx, b->chunk_fast, trace_offset,
            b->stage_fast, 0u, trace_row) != 0 ||
        ama10_ocl_copy_d2d(b->ctx, b->chunk_slow, trace_offset,
            b->stage_slow, 0u, trace_row) != 0) return -2;
    return 0;
}

static int seq_backward_impl(
    ama10_core_sequence_bptt_t *b,
    const ama10_core_device_weights_t *weights,
    uint32_t sequence_length,
    ama10_cl_mem_t inputs,
    ama10_cl_mem_t queries,
    ama10_cl_mem_t d_outputs,
    ama10_core_joint_optimizer_t *optimizer,
    ama10_cl_mem_t d_inputs,
    ama10_cl_mem_t d_queries,
    const float *host_final_state_cotangent,
    size_t host_final_state_cotangent_floats,
    float *host_initial_state_cotangent,
    size_t host_initial_state_cotangent_floats) {
    size_t local, input_bytes, query_bytes, grad_bytes, query_gradient_bytes;
    uint32_t chunk_count;
    if (!b || !b->initialized || !weights || !optimizer ||
        !optimizer->initialized || optimizer->ctx != b->ctx ||
        !optimizer->weights || !sequence_length ||
        (host_final_state_cotangent &&
         seq_validate_host_state(host_final_state_cotangent,
             host_final_state_cotangent_floats) != 0) ||
        (!host_final_state_cotangent &&
         host_final_state_cotangent_floats != 0u) ||
        (host_initial_state_cotangent &&
         host_initial_state_cotangent_floats != seq_state_floats()) ||
        (!host_initial_state_cotangent &&
         host_initial_state_cotangent_floats != 0u) ||
        sequence_length != b->forward_length || !b->forward_ready ||
        sequence_length > b->sequence_capacity ||
        weights->bf16_weights != b->forward_payload ||
        inputs != b->forward_inputs || queries != b->forward_queries ||
        weights->payload_bytes != AMA10_CORE_WEIGHT_BYTES ||
        memcmp(weights->manifest.table_sha256,
               b->forward_table_sha256, 32u) != 0 ||
        optimizer->weights->bf16_weights != weights->bf16_weights ||
        !optimizer->target_weights ||
        memcmp(optimizer->weights->manifest.table_sha256,
               weights->manifest.table_sha256, 32u) != 0 ||
        inputs == weights->bf16_weights || queries == weights->bf16_weights ||
        d_outputs == weights->bf16_weights || d_inputs == weights->bf16_weights ||
        ama10_core_manifest_validate(&weights->manifest) != 0 ||
        seq_local(b->ctx, &local) != 0 ||
        seq_validate_buffers(b, sequence_length, inputs, queries,
                             d_outputs, d_inputs) != 0 ||
        seq_mul(sequence_length, b->query_bytes,
                &query_gradient_bytes) != 0 ||
        !seq_has(b->ctx, d_queries, query_gradient_bytes) ||
        seq_workspace_alias(b, d_queries) || d_queries == inputs ||
        d_queries == queries || d_queries == d_outputs ||
        d_queries == d_inputs || d_queries == weights->bf16_weights ||
        d_queries == optimizer->target_weights->bf16_weights ||
        seq_joint_owned(optimizer, inputs) ||
        seq_joint_owned(optimizer, queries) ||
        seq_joint_owned(optimizer, d_outputs) ||
        seq_joint_owned(optimizer, d_inputs) ||
        seq_joint_owned(optimizer, d_queries) ||
        seq_mul(sequence_length, b->width_bytes, &input_bytes) != 0 ||
        seq_mul(sequence_length, b->query_bytes, &query_bytes) != 0 ||
        seq_mul(sequence_length, b->width_bytes, &grad_bytes) != 0)
        return -1;
    (void)input_bytes;
    (void)query_bytes;
    b->forward_ready = 0;
    chunk_count = 1u + (sequence_length - 1u) / b->chunk_size;
    if (host_final_state_cotangent) {
        if (ama10_core_sequence_bptt_cotangent_import(b,
                host_final_state_cotangent,
                host_final_state_cotangent_floats) != 0) return -2;
    } else {
        for (uint32_t l = 0u; l < CORE_SEQ_L; ++l)
            if (ama10_ocl_zero(b->ctx, b->carry_activity[l], 0u,
                               b->node_bytes) != 0 ||
                ama10_ocl_zero(b->ctx, b->carry_fast[l], 0u,
                               b->edge_bytes) != 0 ||
                ama10_ocl_zero(b->ctx, b->carry_slow[l], 0u,
                               b->edge_bytes) != 0) return -2;
    }
    /* Decode each layer once per sequence; replaying one decoder per event
       would make the fixed BF16-to-FP32 conversions dominate a long window. */
    for (uint32_t layer = 0u; layer < CORE_SEQ_L; ++layer)
        if (ama10_core_synaptic_vjp_load_params(&b->synaptic_vjp, weights,
                layer, &b->synaptic_params_by_layer[layer]) != 0) return -2;

    for (uint32_t chunk_reverse = 0u;
         chunk_reverse < chunk_count; ++chunk_reverse) {
        uint32_t chunk = chunk_count - 1u - chunk_reverse;
        uint32_t start = chunk * b->chunk_size;
        uint32_t length = sequence_length - start;
        if (length > b->chunk_size) length = b->chunk_size;
        if (seq_restore_boundary(b, chunk) != 0) return -3;

        /* Recompute one chunk from its exact incoming synaptic state and keep
           only this chunk's activations for the reverse sweep. */
        for (uint32_t local_event = 0u; local_event < length; ++local_event) {
            uint32_t event = start + local_event;
            size_t input_offset = (size_t)event * b->width_bytes;
            size_t query_offset = (size_t)event * b->query_bytes;
            if (ama10_ocl_copy_d2d(b->ctx, b->event_input, 0u, inputs,
                    input_offset, b->width_bytes) != 0 ||
                ama10_ocl_copy_d2d(b->ctx, b->event_query, 0u, queries,
                    query_offset, b->query_bytes) != 0 ||
                seq_replay_event(b, weights, local_event) != 0)
                return -4;
        }

        for (uint32_t event_reverse = 0u;
             event_reverse < length; ++event_reverse) {
            uint32_t local_event = length - 1u - event_reverse;
            uint32_t event = start + local_event;
            size_t event_offset = (size_t)event * b->width_bytes;
            uint32_t upstream_slot = 0u;
            uint32_t query_slot = 0u;
            if (ama10_ocl_zero(b->ctx, b->query_gradient_accum[query_slot],
                               0u, b->query_bytes) != 0) return -5;
            if (ama10_ocl_copy_d2d(b->ctx, b->hidden_gradient[0], 0u,
                    d_outputs, event_offset, b->width_bytes) != 0 ||
                ama10_ocl_copy_d2d(b->ctx, b->event_query, 0u, queries,
                    (size_t)event * b->query_bytes, b->query_bytes) != 0)
                return -5;
            for (uint32_t layer_reverse = 0u;
                 layer_reverse < CORE_SEQ_L; ++layer_reverse) {
                uint32_t layer = CORE_SEQ_L - 1u - layer_reverse;
                uint32_t next_slot = 1u - upstream_slot;
                ama10_cl_mem_t upstream = b->hidden_gradient[upstream_slot];
                ama10_cl_mem_t next_hidden = b->hidden_gradient[next_slot];
                uint32_t width_count = CORE_SEQ_W;
                uint32_t node_count = CORE_SEQ_N;
                uint32_t query_count = CORE_SEQ_Q;
                if (seq_mem_arg(b->gather, 0u, b->chunk_hidden) != 0 ||
                    seq_mem_arg(b->gather, 1u, b->chunk_activity) != 0 ||
                    seq_mem_arg(b->gather, 2u, b->chunk_fast) != 0 ||
                    seq_mem_arg(b->gather, 3u, b->chunk_slow) != 0 ||
                    seq_mem_arg(b->gather, 4u, b->boundary_activity) != 0 ||
                    seq_mem_arg(b->gather, 5u, b->boundary_fast) != 0 ||
                    seq_mem_arg(b->gather, 6u, b->boundary_slow) != 0 ||
                    seq_mem_arg(b->gather, 7u, b->hidden) != 0 ||
                    seq_mem_arg(b->gather, 8u, b->activity) != 0 ||
                    seq_mem_arg(b->gather, 9u, b->previous_activity) != 0 ||
                    seq_mem_arg(b->gather, 10u, b->fast_input) != 0 ||
                    seq_mem_arg(b->gather, 11u, b->slow_input) != 0 ||
                    ama10_ocl_set_arg(b->gather, 12u, sizeof(local_event),
                                      &local_event) != 0 ||
                    ama10_ocl_set_arg(b->gather, 13u, sizeof(layer),
                                      &layer) != 0 ||
                    ama10_ocl_set_arg(b->gather, 14u, sizeof(chunk),
                                      &chunk) != 0 ||
                    ama10_ocl_launch_1d(b->ctx, b->gather,
                                        CORE_SEQ_E, local) != 0)
                    return -6;
                b->residual_grads.hidden_in = b->residual_hidden_gradient;
                b->residual_grads.activity = b->d_activity;
                if (ama10_core_residual_vjp_compute(&b->residual_vjp,
                        weights, layer, 1u, b->hidden, b->activity,
                        upstream, &b->residual_grads) != 0 ||
                    seq_mem_arg(b->add, 0u, b->d_activity) != 0 ||
                    seq_mem_arg(b->add, 1u, b->carry_activity[layer]) != 0 ||
                    seq_mem_arg(b->add, 2u, b->direct_activity) != 0 ||
                    ama10_ocl_set_arg(b->add, 3u, sizeof(node_count),
                                      &node_count) != 0 ||
                    ama10_ocl_launch_1d(b->ctx, b->add,
                                        CORE_SEQ_N, local) != 0 ||
                    ama10_core_input_projection_vjp_forward(&b->input_vjp,
                        weights, layer, 1u, b->hidden, b->projection) != 0)
                    return -7;
                b->synaptic_inputs.d_activity = b->direct_activity;
                b->synaptic_inputs.d_next_fast = b->carry_fast[layer];
                b->synaptic_inputs.d_next_slow = b->carry_slow[layer];
                b->synaptic_outputs.d_previous_activity =
                    b->carry_activity[layer];
                if (ama10_core_synaptic_vjp_compute(&b->synaptic_vjp, 1u,
                        &b->synaptic_params_by_layer[layer], &b->synaptic_inputs,
                        &b->synaptic_outputs) != 0 ||
                    seq_mem_arg(b->add, 0u,
                        b->query_gradient_accum[query_slot]) != 0 ||
                    seq_mem_arg(b->add, 1u, b->d_query) != 0 ||
                    seq_mem_arg(b->add, 2u,
                        b->query_gradient_accum[1u - query_slot]) != 0 ||
                    ama10_ocl_set_arg(b->add, 3u, sizeof(query_count),
                                      &query_count) != 0 ||
                    ama10_ocl_launch_1d(b->ctx, b->add,
                        CORE_SEQ_Q, local) != 0 ||
                    ama10_core_input_projection_vjp_compute(&b->input_vjp,
                        weights, layer, 1u, b->hidden, b->d_projection,
                        &b->projection_grads) != 0 ||
                    seq_mem_arg(b->add, 0u,
                        b->residual_hidden_gradient) != 0 ||
                    seq_mem_arg(b->add, 1u,
                        b->projection_hidden_gradient) != 0 ||
                    seq_mem_arg(b->add, 2u, next_hidden) != 0 ||
                    ama10_ocl_set_arg(b->add, 3u, sizeof(width_count),
                                      &width_count) != 0 ||
                    ama10_ocl_launch_1d(b->ctx, b->add,
                                        CORE_SEQ_W, local) != 0 ||
                    ama10_ocl_copy_d2d(b->ctx, b->carry_fast[layer], 0u,
                        b->d_fast, 0u, b->edge_bytes) != 0 ||
                    ama10_ocl_copy_d2d(b->ctx, b->carry_slow[layer], 0u,
                        b->d_slow, 0u, b->edge_bytes) != 0 ||
                    seq_store_layer(b, optimizer, layer, local) != 0)
                    return -8;
                query_slot = 1u - query_slot;
                upstream_slot = next_slot;
            }
            if (ama10_ocl_copy_d2d(b->ctx, d_inputs, event_offset,
                    b->hidden_gradient[upstream_slot], 0u,
                    b->width_bytes) != 0 ||
                ama10_ocl_copy_d2d(b->ctx, d_queries,
                    (size_t)event * b->query_bytes,
                    b->query_gradient_accum[query_slot], 0u,
                    b->query_bytes) != 0) return -9;
        }
    }
    if (ama10_ocl_finish(b->ctx) != 0) return -10;
    if (host_initial_state_cotangent &&
        ama10_core_sequence_bptt_cotangent_export(b,
            host_initial_state_cotangent,
            host_initial_state_cotangent_floats) != 0) return -11;
    return 0;
}

int ama10_core_sequence_bptt_backward(
    ama10_core_sequence_bptt_t *b,
    const ama10_core_device_weights_t *weights,
    uint32_t sequence_length,
    ama10_cl_mem_t inputs,
    ama10_cl_mem_t queries,
    ama10_cl_mem_t d_outputs,
    ama10_core_joint_optimizer_t *optimizer,
    ama10_cl_mem_t d_inputs,
    ama10_cl_mem_t d_queries) {
    return seq_backward_impl(b, weights, sequence_length, inputs, queries,
        d_outputs, optimizer, d_inputs, d_queries, NULL, 0u, NULL, 0u);
}

int ama10_core_sequence_bptt_backward_stateful(
    ama10_core_sequence_bptt_t *b,
    const ama10_core_device_weights_t *weights,
    uint32_t sequence_length,
    ama10_cl_mem_t inputs,
    ama10_cl_mem_t queries,
    ama10_cl_mem_t d_outputs,
    ama10_core_joint_optimizer_t *optimizer,
    ama10_cl_mem_t d_inputs,
    ama10_cl_mem_t d_queries,
    const float *host_final_state_cotangent,
    size_t state_cotangent_floats,
    float *host_initial_state_cotangent) {
    if (!host_final_state_cotangent || !host_initial_state_cotangent ||
        state_cotangent_floats != seq_state_floats()) return -1;
    return seq_backward_impl(b, weights, sequence_length, inputs, queries,
        d_outputs, optimizer, d_inputs, d_queries,
        host_final_state_cotangent, state_cotangent_floats,
        host_initial_state_cotangent, state_cotangent_floats);
}

int ama10_core_sequence_bptt_query_accum_self_test(
    ama10_core_sequence_bptt_t *b,
    double *out_max_abs_error) {
    float layer_gradient[CORE_SEQ_Q];
    float actual[CORE_SEQ_Q];
    double reference[CORE_SEQ_Q] = {0.0};
    double max_abs = 0.0;
    size_t local;
    uint32_t count = CORE_SEQ_Q;
    uint32_t slot = 0u;
    if (out_max_abs_error) *out_max_abs_error = 0.0;
    if (!b || !b->initialized || !b->ctx || !b->ctx->initialized ||
        !out_max_abs_error || seq_local(b->ctx, &local) != 0 ||
        ama10_ocl_zero(b->ctx, b->query_gradient_accum[0], 0u,
                       b->query_bytes) != 0) return -1;
    for (uint32_t layer = 0u; layer < CORE_SEQ_L; ++layer) {
        for (uint32_t q = 0u; q < CORE_SEQ_Q; ++q) {
            double angle = 0.013 * (double)(layer + 1u) * (double)(q + 3u);
            layer_gradient[q] = (float)(sin(angle) +
                0.25 * cos(angle * 0.7 + 0.1 * (double)layer));
            reference[q] += (double)layer_gradient[q];
        }
        if (ama10_ocl_h2d(b->ctx, b->d_query, 0u, layer_gradient,
                          b->query_bytes) != 0 ||
            seq_mem_arg(b->add, 0u, b->query_gradient_accum[slot]) != 0 ||
            seq_mem_arg(b->add, 1u, b->d_query) != 0 ||
            seq_mem_arg(b->add, 2u,
                        b->query_gradient_accum[1u - slot]) != 0 ||
            ama10_ocl_set_arg(b->add, 3u, sizeof(count), &count) != 0 ||
            ama10_ocl_launch_1d(b->ctx, b->add, CORE_SEQ_Q, local) != 0)
            return -2;
        slot = 1u - slot;
    }
    if (ama10_ocl_finish(b->ctx) != 0 ||
        ama10_ocl_d2h(b->ctx, actual, b->query_gradient_accum[slot], 0u,
                      b->query_bytes) != 0 ||
        ama10_ocl_finish(b->ctx) != 0) return -3;
    for (uint32_t q = 0u; q < CORE_SEQ_Q; ++q) {
        double error;
        if (!isfinite(actual[q])) return -4;
        error = fabs((double)actual[q] - reference[q]);
        if (error > max_abs) max_abs = error;
    }
    *out_max_abs_error = max_abs;
    return max_abs <= 1.0e-5 ? 0 : -5;
}
