#ifndef AMA10_CORE_DYNAMIC_CELLS_H
#define AMA10_CORE_DYNAMIC_CELLS_H

#include "ama10_core.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* The cell layer does not enumerate subwords. Every cell is an online latent
 * span over base events; byte/control symbols remain in the caller's exact
 * sidecar. Router inputs concatenate the fast prediction error and the
 * fast-minus-slow predictive state (newness). */
#define AMA10_CORE_DYNAMIC_MODALITY_COUNT 4u
#define AMA10_CORE_DYNAMIC_ROUTER_HIDDEN 16u
#define AMA10_CORE_DYNAMIC_ROUTER_INPUT_WIDTH (2u * AMA10_CORE_WIDTH)
#define AMA10_CORE_DYNAMIC_ROUTER_PARAM_COUNT \
    (AMA10_CORE_DYNAMIC_ROUTER_HIDDEN * \
     (AMA10_CORE_DYNAMIC_ROUTER_INPUT_WIDTH + 1u) + \
     AMA10_CORE_DYNAMIC_MODALITY_COUNT * \
     (AMA10_CORE_DYNAMIC_ROUTER_HIDDEN + 1u))
#define AMA10_CORE_DYNAMIC_SCHEMA_VERSION 3u

typedef enum {
    AMA10_CORE_DYNAMIC_MODALITY_TOKEN = 0,
    AMA10_CORE_DYNAMIC_MODALITY_IMAGE = 1,
    AMA10_CORE_DYNAMIC_MODALITY_AUDIO = 2,
    AMA10_CORE_DYNAMIC_MODALITY_PHYSICAL = 3
} ama10_core_dynamic_modality_t;

typedef struct {
    float input_weights[AMA10_CORE_DYNAMIC_ROUTER_HIDDEN]
                       [AMA10_CORE_DYNAMIC_ROUTER_INPUT_WIDTH];
    float hidden_bias[AMA10_CORE_DYNAMIC_ROUTER_HIDDEN];
    float modality_weights[AMA10_CORE_DYNAMIC_MODALITY_COUNT]
                          [AMA10_CORE_DYNAMIC_ROUTER_HIDDEN];
    float modality_bias[AMA10_CORE_DYNAMIC_MODALITY_COUNT];
    float threshold; /* learned boundary after event iff p >= threshold */
    /* Shared checkpointed BDH residual scan, also used by the cell->page pass. */
    float cell_scan_decay_logit[AMA10_CORE_WIDTH];
    float cell_prediction_gain[AMA10_CORE_WIDTH];
    float cell_novelty_gain[AMA10_CORE_WIDTH];
} ama10_core_dynamic_router_params_t;

typedef struct {
    uint64_t cell_id;
    uint64_t first_event_offset;
    uint64_t event_count;
    uint64_t first_byte_offset;
    uint64_t byte_count;
    uint32_t role_id;
    uint32_t modality_id;
    uint32_t assistant_target_mask;
    uint32_t reserved;
} ama10_core_dynamic_cell_span_t;

typedef struct {
    uint32_t event_count;
    uint64_t event_offset;
    uint64_t byte_offset;
    const float *features;      /* [event_count, feature_width] */
    /* Production caller derives these from the shared BDH recurrent
     * synapses, not constants: columns [0,1024) are x-p_fast and
     * [1024,2048) are p_fast-p_slow, where x is the current event
     * representation and p_fast/p_slow are its fast/slow synaptic
     * predictions. Random values belong only in numerical fixtures. */
    const float *router_inputs; /* [event_count,2*1024], exact residual vectors */
    const uint16_t *symbols;    /* bytes 0..255 or structural control IDs */
    const uint8_t *byte_values; /* exact raw byte sidecar; meaningful if present */
    const uint8_t *byte_present;
    const uint32_t *role_ids;
    const uint32_t *modality_ids;
    const uint8_t *assistant_target_mask;
    /* Optional source-record boundary; a one forces the current event to
     * start a new cell even when role/modality/target metadata is unchanged. */
    const uint8_t *record_boundary;
} ama10_core_dynamic_cell_input_t;

/* State is per independent stream. `device_accumulator` stores the open span
 * ordered-scan state; offsets, counts and transition metadata are host-owned.
 * Destroy/reset it at the caller's chosen stream/document boundary. */
typedef struct {
    uint64_t next_event_offset;
    uint64_t next_byte_offset;
    uint64_t next_cell_id;
    uint64_t open_first_event_offset;
    uint64_t open_first_byte_offset;
    uint64_t open_event_count;
    uint64_t open_byte_count;
    uint32_t open_role_id;
    uint32_t open_modality_id;
    uint32_t open_assistant_target_mask;
    uint32_t previous_role_id;
    uint32_t previous_modality_id;
    uint32_t previous_assistant_target_mask;
    uint32_t has_previous;
    uint32_t feature_width;
    float *host_accumulator;
    ama10_ocl_ctx_t *ctx;
    ama10_cl_mem_t device_accumulator;
} ama10_core_dynamic_cell_state_t;

typedef struct {
    ama10_ocl_ctx_t *ctx;
    ama10_cl_program_t program;
    ama10_cl_kernel_t route;
    ama10_cl_kernel_t route_probability;
    ama10_cl_kernel_t accumulate;
    ama10_cl_kernel_t route_vjp;
    ama10_cl_kernel_t rate_penalty;
    ama10_cl_kernel_t ratio_penalty;
    ama10_cl_kernel_t pool_scan_vjp;
    ama10_cl_kernel_t pool_reduce_vjp;
    ama10_cl_kernel_t scan_tape_forward;
    ama10_cl_kernel_t scan_reverse_vjp;
    ama10_cl_kernel_t add_router_gradient;
    ama10_cl_mem_t router_inputs;
    ama10_cl_mem_t router_hidden;
    ama10_cl_mem_t router_input_weights;
    ama10_cl_mem_t router_hidden_bias;
    ama10_cl_mem_t router_modality_weights;
    ama10_cl_mem_t router_modality_bias;
    ama10_cl_mem_t cell_scan_decay_logit;
    ama10_cl_mem_t cell_prediction_gain;
    ama10_cl_mem_t cell_novelty_gain;
    ama10_cl_mem_t features;
    ama10_cl_mem_t roles;
    ama10_cl_mem_t modalities;
    ama10_cl_mem_t target_masks;
    ama10_cl_mem_t probabilities;
    ama10_cl_mem_t boundaries;
    ama10_cl_mem_t forced_boundaries;
    ama10_cl_mem_t reset_before;
    ama10_cl_mem_t close_before;
    ama10_cl_mem_t close_after;
    ama10_cl_mem_t inverse_before;
    ama10_cl_mem_t inverse_after;
    ama10_cl_mem_t cell_features;
    ama10_cl_mem_t vjp_boundary_cotangent;
    ama10_cl_mem_t vjp_input_gradient;
    ama10_cl_mem_t vjp_parameter_gradient;
    ama10_cl_mem_t rate_loss;
    ama10_cl_mem_t pool_cell_index;
    ama10_cl_mem_t pool_inverse_span;
    ama10_cl_mem_t pool_gate_parts;
    ama10_cl_mem_t pool_boundary_gradient;
    ama10_cl_mem_t pool_feature_gradient;
    ama10_cl_mem_t pool_cell_gradient;
    ama10_cl_mem_t scan_tape;
    ama10_cl_mem_t scan_cell_index;
    ama10_cl_mem_t scan_close_event;
    ama10_cl_mem_t scan_router_gradient;
    ama10_cl_mem_t scan_router_sum;
    ama10_cl_mem_t scan_parameter_gradient;
    ama10_cl_mem_t pool_initial_accumulator;
    ama10_cl_mem_t pool_open_cotangent;
    uint32_t max_events;
    uint32_t feature_width;
    size_t router_inputs_bytes;
    size_t router_hidden_bytes;
    size_t router_input_weights_bytes;
    size_t router_modality_weights_bytes;
    size_t router_parameter_gradient_bytes;
    size_t features_bytes;
    size_t event_u32_bytes;
    size_t event_f32_bytes;
    size_t cell_features_bytes;
    size_t initialized;
    int parameters_bound; /* read-only inference binding; see bind/unbind */
    /* CPU-built compact metadata and route outputs, retained until next call. */
    uint32_t *host_roles;
    uint32_t *host_modalities;
    uint32_t *host_masks;
    uint32_t *host_boundaries;
    uint32_t *host_forced;
    uint32_t *host_reset;
    uint32_t *host_close_before;
    uint32_t *host_close_after;
    float *host_probabilities;
    float *host_inverse_before;
    float *host_inverse_after;
    size_t host_scratch_bytes;
} ama10_core_dynamic_cells_t;

typedef struct {
    float input_weights[AMA10_CORE_DYNAMIC_ROUTER_HIDDEN]
                       [AMA10_CORE_DYNAMIC_ROUTER_INPUT_WIDTH];
    float hidden_bias[AMA10_CORE_DYNAMIC_ROUTER_HIDDEN];
    float modality_weights[AMA10_CORE_DYNAMIC_MODALITY_COUNT]
                          [AMA10_CORE_DYNAMIC_ROUTER_HIDDEN];
    float modality_bias[AMA10_CORE_DYNAMIC_MODALITY_COUNT];
    float cell_scan_decay_logit[AMA10_CORE_WIDTH];
    float cell_prediction_gain[AMA10_CORE_WIDTH];
    float cell_novelty_gain[AMA10_CORE_WIDTH];
} ama10_core_dynamic_router_gradient_t;

int ama10_core_dynamic_cells_init(ama10_core_dynamic_cells_t *cells,
                                 ama10_ocl_ctx_t *ctx,
                                 uint32_t feature_width,
                                 uint32_t max_events);
/* Uploads the fixed router tensors once for online inference. Calls to the
 * forward/VJP helpers reuse them until unbind; training callers should leave
 * this disabled or unbind before changing the parameter values. */
int ama10_core_dynamic_cells_bind_params(
    ama10_core_dynamic_cells_t *cells,
    const ama10_core_dynamic_router_params_t *params);
void ama10_core_dynamic_cells_unbind_params(
    ama10_core_dynamic_cells_t *cells);
void ama10_core_dynamic_cells_destroy(ama10_core_dynamic_cells_t *cells);

int ama10_core_dynamic_cell_state_init_cpu(
    ama10_core_dynamic_cell_state_t *state, uint32_t feature_width,
    uint64_t event_offset, uint64_t byte_offset, uint64_t cell_id);
int ama10_core_dynamic_cell_state_init_opencl(
    ama10_core_dynamic_cell_state_t *state,
    const ama10_core_dynamic_cells_t *cells,
    uint64_t event_offset, uint64_t byte_offset, uint64_t cell_id);
int ama10_core_dynamic_cell_state_reset(
    ama10_core_dynamic_cell_state_t *state,
    uint64_t event_offset, uint64_t byte_offset, uint64_t cell_id);
void ama10_core_dynamic_cell_state_destroy(
    ama10_core_dynamic_cell_state_t *state);

void ama10_core_dynamic_router_default(
    ama10_core_dynamic_router_params_t *params, uint64_t seed);

/* Deterministic CPU reference and OpenCL implementation. The learned router
 * evaluates p_t from event t and `boundaries_after[t]` closes the current span
 * only after feature x_t has entered it. Role/modality/assistant-mask changes
 * independently set `forced_boundaries_before[t]`, closing the prior span
 * before x_t. This also permits both decisions on one event. Finalization
 * flushes a pending span; otherwise its sum/count remain in stream state for
 * the next chunk. Output capacity is at most event_count+1 because an incoming
 * pending span can close before the first new event, while each event can
 * close one span after itself. `cell_features` is row-major.
 * Probability and learned-boundary arrays have event_count entries; CPU may
 * omit them, OpenCL requires both. A closed cell is the final state of the
 * learned ordered scan, not a mean or a token ID. */
int ama10_core_dynamic_cells_forward_cpu(
    ama10_core_dynamic_cell_state_t *state,
    const ama10_core_dynamic_router_params_t *params,
    const ama10_core_dynamic_cell_input_t *input,
    int finalize_open_cell,
    float *cell_features, size_t cell_capacity,
    ama10_core_dynamic_cell_span_t *spans, size_t span_capacity,
    float *probabilities, uint8_t *boundaries_after,
    uint8_t *forced_boundaries_before, uint32_t *out_cell_count);

int ama10_core_dynamic_cells_forward_opencl(
    ama10_core_dynamic_cells_t *cells,
    ama10_core_dynamic_cell_state_t *state,
    const ama10_core_dynamic_router_params_t *params,
    const ama10_core_dynamic_cell_input_t *input,
    int finalize_open_cell,
    float *cell_features, size_t cell_capacity,
    ama10_core_dynamic_cell_span_t *spans, size_t span_capacity,
    float *probabilities, uint8_t *boundaries_after,
    uint8_t *forced_boundaries_before, uint32_t *out_cell_count);

/* Zero-copy OpenCL variant of the same forward. `input` supplies CPU protocol
 * and sidecar metadata; its `features` and `router_inputs` pointers may be
 * NULL. `features_device` is [event_count,feature_width] and
 * `router_inputs_device` is [event_count,2048], both owned by the caller and
 * allocated in `cells->ctx`. Routing and span accumulation consume these
 * buffers directly. Only probabilities, boundary flags, forced-before flags,
 * and compact span metadata return to host memory. The returned cell feature
 * handle points to the module's reusable internal buffer and is valid until
 * the next forward call on this module or module destruction; it contains
 * `out_cell_count * feature_width` row-major floats.
 */
int ama10_core_dynamic_cells_forward_opencl_device(
    ama10_core_dynamic_cells_t *cells,
    ama10_core_dynamic_cell_state_t *state,
    const ama10_core_dynamic_router_params_t *params,
    const ama10_core_dynamic_cell_input_t *input,
    ama10_cl_mem_t features_device,
    ama10_cl_mem_t router_inputs_device,
    int finalize_open_cell,
    ama10_cl_mem_t *cell_features_device,
    ama10_core_dynamic_cell_span_t *spans, size_t span_capacity,
    float *probabilities, uint8_t *boundaries_after,
    uint8_t *forced_boundaries_before, uint32_t *out_cell_count);

/* EMA target path: reuse the online page partition exactly while scanning
 * target-core latents through the same ordered BDH cell recurrence. Masks are
 * byte arrays of `input->event_count`; forced-before[0] may close a carried
 * open cell before this segment's first event. This path does not return or
 * train router probabilities/gradients. */
int ama10_core_dynamic_cells_forward_partition_opencl_device(
    ama10_core_dynamic_cells_t *cells,
    ama10_core_dynamic_cell_state_t *state,
    const ama10_core_dynamic_router_params_t *shared_params,
    const ama10_core_dynamic_cell_input_t *input,
    ama10_cl_mem_t features_device,
    ama10_cl_mem_t router_inputs_device,
    const uint8_t *boundaries_after,
    const uint8_t *forced_before,
    int finalize,
    ama10_cl_mem_t *out_cell_features_device,
    ama10_core_dynamic_cell_span_t *spans,
    size_t span_capacity,
    uint32_t *out_cell_count);

/* VJP of the schema-3 learned ordered scan. Closed cells use the final scan
 * state; trace residuals receive gradients along with event features. The
 * boundary cotangent remains the documented hard-boundary STE surrogate.
 * `parameter_gradient` receives scan gradients and preserves any router
 * gradients already accumulated by the caller.
 */
int ama10_core_dynamic_cells_scan_vjp_cpu(
    uint32_t event_count, uint64_t event_offset,
    const float *features, const float *router_inputs,
    const ama10_core_dynamic_router_params_t *params,
    const uint8_t *boundaries_after,
    const uint8_t *forced_boundaries_before,
    const ama10_core_dynamic_cell_span_t *spans, uint32_t cell_count,
    const float *d_cell_features,
    const float *initial_open_state, uint64_t initial_open_event_count,
    const float *d_open_after,
    float *d_features, float *d_router_inputs,
    float *d_boundary_after, float *d_open_before,
    ama10_core_dynamic_router_gradient_t *parameter_gradient);

int ama10_core_dynamic_cells_scan_vjp_opencl_device(
    ama10_core_dynamic_cells_t *cells,
    uint32_t event_count, uint64_t event_offset,
    ama10_cl_mem_t features_device, ama10_cl_mem_t router_inputs_device,
    const ama10_core_dynamic_router_params_t *params,
    const uint8_t *boundaries_after,
    const uint8_t *forced_boundaries_before,
    const ama10_core_dynamic_cell_span_t *spans, uint32_t cell_count,
    ama10_cl_mem_t d_cell_features_device,
    const float *initial_open_state, uint64_t initial_open_event_count,
    const float *d_open_after,
    ama10_cl_mem_t *d_features_device,
    ama10_cl_mem_t *d_router_inputs_device,
    float *d_boundary_after, float *d_open_before,
    ama10_core_dynamic_router_gradient_t *parameter_gradient);

int ama10_core_dynamic_cells_add_router_input_gradients(
    ama10_core_dynamic_cells_t *cells, uint32_t event_count,
    ama10_cl_mem_t route_gradient_device,
    ama10_cl_mem_t scan_gradient_device,
    ama10_cl_mem_t *out_sum_device);

/* Legacy mean-pool VJP helpers remain available for old numerical fixtures;
 * schema-7 production code must use scan_vjp above. */
/* VJP of the old exact hard-span mean pooling forward. Closed cells use
 * dfeature[t]=dcell[cell(t)]/span_count. An open tail receives the
 * caller-supplied cotangent of its running sum; `d_open_before` composes that
 * cotangent backward, or returns dcell/span_count when an incoming open cell
 * closes in this chunk. The boundary cotangent is a declared smooth surrogate
 * utility, not the derivative of the discrete partition. For each event t,
 * let a_after_t be the current span sum after forced-before reset (if any) and
 * after adding x_t. If t belongs to a closed cell c(t) with event count n_c,
 * define u_t=dot(dcell[c(t)],a_after_t)/n_c. For an open-tail event define
 * u_t=dot(d_open_after,a_after_t), where d_open_after is the cotangent of the
 * outgoing sum. The pool VJP returns d_boundary_after[t]=u_t, the cotangent
 * with respect to p_t for L_sur=sum_t p_t*u_t; forced-before transitions do
 * not suppress this event's learned after-decision. Router VJP then applies
 * sigmoid Jacobian and the declared hard-boundary STE. This score evaluates
 * the current event as part of its span, matching the after-event decision.
 * Spans must be ordered, non-overlapping completed outputs from the paired
 * forward call; any uncovered events form one open suffix.
 */
int ama10_core_dynamic_cells_pool_vjp_cpu(
    uint32_t event_count, uint64_t event_offset,
    const float *features, const uint8_t *boundaries_after,
    const uint8_t *forced_boundaries_before,
    const ama10_core_dynamic_cell_span_t *spans, uint32_t cell_count,
    const float *d_cell_features,
    const float *initial_open_sum, uint64_t initial_open_event_count,
    const float *d_open_after,
    float *d_features, float *d_boundary_after, float *d_open_before);
int ama10_core_dynamic_cells_pool_vjp_opencl(
    ama10_core_dynamic_cells_t *cells,
    uint32_t event_count, uint64_t event_offset,
    const float *features, const uint8_t *boundaries_after,
    const uint8_t *forced_boundaries_before,
    const ama10_core_dynamic_cell_span_t *spans, uint32_t cell_count,
    const float *d_cell_features,
    const float *initial_open_sum, uint64_t initial_open_event_count,
    const float *d_open_after,
    float *d_features, float *d_boundary_after, float *d_open_before);

/* Zero-copy OpenCL pool VJP. The event features and closed-cell cotangents
 * stay on the device; only compact span/sidecar metadata and the D-wide open
 * state vectors cross the host boundary. Returns d_features_device as a
 * module-owned reusable buffer, valid until the next VJP call or destroy.
 * d_boundary_after and d_open_before remain host outputs. */
int ama10_core_dynamic_cells_pool_vjp_opencl_device(
    ama10_core_dynamic_cells_t *cells,
    uint32_t event_count, uint64_t event_offset,
    ama10_cl_mem_t features_device,
    const uint8_t *boundaries_after,
    const uint8_t *forced_boundaries_before,
    const ama10_core_dynamic_cell_span_t *spans, uint32_t cell_count,
    ama10_cl_mem_t d_cell_features_device,
    const float *initial_open_sum, uint64_t initial_open_event_count,
    const float *d_open_after,
    ama10_cl_mem_t *d_features_device, float *d_boundary_after,
    float *d_open_before);

/* Explicit hard-forward/STE-surrogate VJP for the router. The caller supplies
 * d_boundary=dL/dp from the pooling surrogate above or another downstream
 * objective. Forward uses b_after=(p>=threshold), independently of forced
 * before transitions; the declared surrogate is db/dz=p*(1-p) at every event.
 * `router_input_gradient` is [event_count,2048]. Parameter-gradient layout is
 * identical to the parameter struct (W[16,2048], hidden bias[16],
 * modality output W[4,16], modality bias[4]); gradients sum across events. */
int ama10_core_dynamic_cells_route_vjp_cpu(
    uint32_t event_count, const float *router_inputs,
    const uint32_t *modality_ids, const float *probabilities,
    const float *boundary_after_cotangent,
    const ama10_core_dynamic_router_params_t *params,
    float *router_input_gradient,
    ama10_core_dynamic_router_gradient_t *parameter_gradient);
int ama10_core_dynamic_cells_route_vjp_opencl(
    ama10_core_dynamic_cells_t *cells,
    uint32_t event_count, const float *router_inputs,
    const uint32_t *modality_ids, const float *probabilities,
    const float *boundary_after_cotangent,
    const ama10_core_dynamic_router_params_t *params,
    float *router_input_gradient,
    ama10_core_dynamic_router_gradient_t *parameter_gradient);

/* Zero-copy OpenCL router VJP. `router_inputs_device` is caller-owned and
 * remains on-device throughout the forward-hidden/VJP kernels. Returns the
 * module-owned router-input gradient handle (valid until the next VJP call or
 * destroy); only the small router parameter gradient is copied to host. */
int ama10_core_dynamic_cells_route_vjp_opencl_device(
    ama10_core_dynamic_cells_t *cells,
    uint32_t event_count, ama10_cl_mem_t router_inputs_device,
    const uint32_t *modality_ids, const float *probabilities,
    const float *boundary_after_cotangent,
    const ama10_core_dynamic_router_params_t *params,
    ama10_cl_mem_t *router_input_gradient_device,
    ama10_core_dynamic_router_gradient_t *parameter_gradient);

/* Compute-cost regularizer with no preset compression ratio:
 * L_rate=lambda*mean(p_t) over learned after-event decisions. A forced-before
 * transition at event t does not suppress its independent p_t decision. Its
 * cotangent is dL/dp=lambda/event_count and feeds the route STE VJP. */
int ama10_core_dynamic_cells_rate_penalty_cpu(
    uint32_t event_count, const float *probabilities, float lambda,
    float *out_loss, float *out_boundary_after_cotangent);
int ama10_core_dynamic_cells_rate_penalty_opencl(
    ama10_core_dynamic_cells_t *cells,
    uint32_t event_count, const float *probabilities, float lambda,
    float *out_loss, float *out_boundary_after_cotangent);

/* Predictive rate-distortion controller. `target_span` N>1 defines a target
 * learned-boundary rate 1/N. F is the observed hard boundary fraction and G
 * is mean router probability. The loss couples both values so the router is
 * steered toward the requested compute rate while retaining content-dependent
 * hard decisions; only G is differentiated. Forced-before protocol changes
 * are excluded because `learned_boundaries_after` records the independent
 * learned decision after each event. */
int ama10_core_dynamic_cells_ratio_objective_cpu(
    uint32_t event_count, const float *probabilities,
    const uint8_t *learned_boundaries_after, float target_span,
    float weight, float *out_loss, float *out_hard_rate,
    float *out_soft_rate, float *out_boundary_after_cotangent);
int ama10_core_dynamic_cells_ratio_objective_from_rates(
    uint64_t total_events, float hard_rate, float soft_rate,
    float target_span, float weight, float *out_loss,
    float *out_per_event_probability_cotangent);
int ama10_core_dynamic_cells_ratio_objective_opencl(
    ama10_core_dynamic_cells_t *cells, uint32_t event_count,
    const float *probabilities, const uint8_t *learned_boundaries_after,
    float target_span, float weight, float *out_loss,
    float *out_hard_rate, float *out_soft_rate,
    float *out_boundary_after_cotangent);
int ama10_core_dynamic_cells_ratio_objective_eligible_cpu(
    uint32_t event_count, const float *probabilities,
    const uint8_t *learned_boundaries_after, const uint8_t *eligible_mask,
    float target_span, float weight, float *out_loss,
    float *out_hard_rate, float *out_soft_rate,
    uint32_t *out_eligible_count, float *out_boundary_after_cotangent);
int ama10_core_dynamic_cells_ratio_objective_eligible_opencl(
    ama10_core_dynamic_cells_t *cells, uint32_t event_count,
    const float *probabilities, const uint8_t *learned_boundaries_after,
    const uint8_t *eligible_mask, float target_span, float weight,
    float *out_loss, float *out_hard_rate, float *out_soft_rate,
    uint32_t *out_eligible_count, float *out_boundary_after_cotangent);

/* Validates span coverage and copies symbols in source event order. Bytes,
 * controls and modality placeholders remain distinguishable via byte_present. */
int ama10_core_dynamic_cells_sidecar_roundtrip(
    uint64_t first_event_offset, uint32_t event_count,
    const ama10_core_dynamic_cell_span_t *spans, uint32_t span_count,
    const uint16_t *symbols, const uint8_t *byte_values,
    const uint8_t *byte_present, const uint32_t *role_ids,
    const uint32_t *modality_ids, const uint8_t *assistant_target_mask,
    uint16_t *out_symbols, uint8_t *out_byte_values,
    uint8_t *out_byte_present, uint8_t *out_assistant_target_mask);

/* Small deterministic CPU/OpenCL parity and chunk-composition audit. Passing
 * ctx==NULL executes the CPU reference checks only. */
int ama10_core_dynamic_cells_self_test(
    ama10_ocl_ctx_t *ctx, double *out_max_forward_abs_error,
    double *out_max_vjp_abs_error);

#ifdef __cplusplus
}
#endif

#endif /* AMA10_CORE_DYNAMIC_CELLS_H */
