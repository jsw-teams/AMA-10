#ifndef AMA10_CORE_H
#define AMA10_CORE_H

#include <stddef.h>
#include <stdint.h>

#include "ama10_opencl.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Fresh, self-describing AMA-10 predictive synaptic architecture. */
#define AMA10_CORE_FORMAT_VERSION 1u
#define AMA10_CORE_ARCH_SCHEMA 7u
#define AMA10_CORE_DYNAMICS_SCHEMA 3u
#define AMA10_CORE_WIDTH 1024u
#define AMA10_CORE_MAX_POSITIONS 65536u
#define AMA10_CORE_CAUSAL_SEQUENCE_MAX 128u
#define AMA10_CORE_POSITION_BASIS_WIDTH 32u
#define AMA10_CORE_NODES 1024u
#define AMA10_CORE_EDGES 8192u
#define AMA10_CORE_LAYERS 16u
#define AMA10_CORE_FFN 3072u
#define AMA10_CORE_QUERY 32u
#define AMA10_CORE_VOCAB 320u
#define AMA10_CORE_PHYSICAL_INPUTS 8u
#define AMA10_CORE_PHYSICAL_TARGETS 4u
#define AMA10_CORE_AUDIO_SPECTRUM_WIDTH 771u
#define AMA10_CORE_ROUTER_HIDDEN 16u
#define AMA10_CORE_ROUTER_INPUT_WIDTH (2u * AMA10_CORE_WIDTH)
#define AMA10_CORE_TEXT_DECODER_HISTORY 8u
#define AMA10_CORE_TEXT_DECODER_HIDDEN 128u
#define AMA10_CORE_HIER_MEMORY_WIDTH 128u
#define AMA10_CORE_GLOBAL_TENSORS 31u
#define AMA10_CORE_LAYER_TENSORS 10u
#define AMA10_CORE_TENSOR_COUNT \
    (AMA10_CORE_GLOBAL_TENSORS + AMA10_CORE_LAYERS * AMA10_CORE_LAYER_TENSORS)
#define AMA10_CORE_HEADER_BYTES 168u
#define AMA10_CORE_ENTRY_BYTES 48u
#define AMA10_CORE_FOOTER_BYTES 32u
#define AMA10_CORE_PARAMETER_COUNT UINT64_C(142453268)
#define AMA10_CORE_WEIGHT_BYTES UINT64_C(284906536)
#define AMA10_CORE_METADATA_BYTES UINT64_C(9336)
#define AMA10_CORE_FILE_BYTES UINT64_C(284915904)

typedef enum {
    AMA10_CORE_DTYPE_BF16 = 1
} ama10_core_dtype_t;

typedef enum {
    AMA10_CORE_T_TOKEN_EMBED = 1,
    AMA10_CORE_T_IMAGE_STEM = 2,
    AMA10_CORE_T_AUDIO_STEM = 3,
    AMA10_CORE_T_PHYSICAL_STEM = 4,
    AMA10_CORE_T_POSITION_BASIS = 5,
    AMA10_CORE_T_MODALITY_EMBED = 6,
    AMA10_CORE_T_QUERY_EMBED = 7,
    AMA10_CORE_T_PREDICTOR = 8,
    AMA10_CORE_T_IMAGE_FLOW = 9,
    AMA10_CORE_T_AUDIO_OUTPUT = 10,
    AMA10_CORE_T_PHYSICAL_OUTPUT = 11,
    AMA10_CORE_T_HORIZON_EMBED = 12,
    AMA10_CORE_T_AUDIO_SPECTRUM = 13,
    AMA10_CORE_T_DYNAMIC_ROUTER_INPUT = 14,
    AMA10_CORE_T_DYNAMIC_ROUTER_HIDDEN_BIAS = 15,
    AMA10_CORE_T_DYNAMIC_ROUTER_MODALITY = 16,
    AMA10_CORE_T_DYNAMIC_ROUTER_MODALITY_BIAS = 17,
    AMA10_CORE_T_PREDICTIVE_DECAY = 18,
    AMA10_CORE_T_TEXT_DECODER_CONTEXT = 19,
    AMA10_CORE_T_TEXT_DECODER_HISTORY = 20,
    AMA10_CORE_T_TEXT_DECODER_HISTORY_GAIN = 21,
    AMA10_CORE_T_TEXT_DECODER_BIAS = 22,
    AMA10_CORE_T_TEXT_DECODER_OUTPUT = 23,
    AMA10_CORE_T_TEXT_DECODER_OUTPUT_BIAS = 24,
    AMA10_CORE_T_DYNAMIC_CELL_SCAN_DECAY = 25,
    AMA10_CORE_T_DYNAMIC_CELL_SCAN_RESIDUAL = 26,
    AMA10_CORE_T_DYNAMIC_MEMORY_QUERY = 27,
    AMA10_CORE_T_DYNAMIC_MEMORY_KEY = 28,
    AMA10_CORE_T_DYNAMIC_MEMORY_VALUE = 29,
    AMA10_CORE_T_DYNAMIC_MEMORY_OUTPUT = 30,
    AMA10_CORE_T_DYNAMIC_MEMORY_MERGE_DECAY = 31,
    AMA10_CORE_T_LAYER_BASE = 0x10000
} ama10_core_tensor_id_t;

typedef enum {
    AMA10_CORE_L_WIN = 1,
    AMA10_CORE_L_WOUT = 2,
    AMA10_CORE_L_FFN_UP = 3,
    AMA10_CORE_L_FFN_DOWN = 4,
    AMA10_CORE_L_EDGE_BASE = 5,
    AMA10_CORE_L_EDGE_FAST = 6,
    AMA10_CORE_L_EDGE_SLOW = 7,
    AMA10_CORE_L_EDGE_QUERY = 8,
    AMA10_CORE_L_THRESHOLD = 9,
    AMA10_CORE_L_TIME_CONSTANTS = 10
} ama10_core_layer_tensor_id_t;

typedef struct {
    uint32_t tensor_id;
    uint16_t layer;
    uint8_t rank;
    uint8_t dtype;
    uint32_t dims[4];
    uint64_t offset;
    uint64_t elements;
    uint64_t bytes;
} ama10_core_tensor_desc_t;

typedef struct {
    uint32_t tensor_count;
    uint64_t parameter_count;
    uint64_t payload_bytes;
    uint64_t metadata_bytes;
    uint64_t file_bytes;
    uint8_t topology_sha256[32];
    uint8_t table_sha256[32];
    ama10_core_tensor_desc_t tensors[AMA10_CORE_TENSOR_COUNT];
} ama10_core_manifest_t;

typedef struct {
    uint32_t source[AMA10_CORE_EDGES];
    uint32_t target[AMA10_CORE_EDGES];
    uint32_t incoming_offsets[AMA10_CORE_NODES + 1u];
    uint32_t incoming_edges[AMA10_CORE_EDGES];
    uint32_t outgoing_offsets[AMA10_CORE_NODES + 1u];
    uint32_t outgoing_edges[AMA10_CORE_EDGES];
} ama10_core_graph_t;

typedef struct {
    ama10_ocl_ctx_t *ctx;
    ama10_cl_program_t program;
    ama10_cl_kernel_t node_step;
    ama10_cl_kernel_t trace_step;
    ama10_cl_kernel_t bf16_project;
    ama10_cl_mem_t d_source;
    ama10_cl_mem_t d_target;
    ama10_cl_mem_t d_incoming_offsets;
    ama10_cl_mem_t d_incoming_edges;
    int initialized;
} ama10_core_dynamics_t;

typedef struct {
    ama10_cl_mem_t input;
    ama10_cl_mem_t query;
    ama10_cl_mem_t previous_activity;
    ama10_cl_mem_t fast_trace;
    ama10_cl_mem_t slow_trace;
    ama10_cl_mem_t w_input;
    ama10_cl_mem_t edge_base;
    ama10_cl_mem_t edge_fast_gain;
    ama10_cl_mem_t edge_slow_gain;
    ama10_cl_mem_t edge_query;
    ama10_cl_mem_t time_constants;
    ama10_cl_mem_t threshold;
    ama10_cl_mem_t next_activity;
    ama10_cl_mem_t next_fast_trace;
    ama10_cl_mem_t next_slow_trace;
    uint32_t batch_size;
} ama10_core_step_buffers_t;

typedef struct {
    ama10_cl_mem_t bf16_weights;
    uint64_t payload_bytes;
    uint64_t seed;
    ama10_core_manifest_t manifest;
} ama10_core_device_weights_t;

int ama10_core_manifest_build(ama10_core_manifest_t *out);
int ama10_core_manifest_validate(const ama10_core_manifest_t *manifest);
int ama10_core_manifest_encode_table(const ama10_core_manifest_t *manifest,
                                     uint8_t *out, size_t out_bytes);
int ama10_core_schema_self_test(void);
int ama10_core_graph_build(ama10_core_graph_t *out);
int ama10_core_graph_validate(const ama10_core_graph_t *graph);
int ama10_core_graph_self_test(void);
int ama10_core_dynamics_init(ama10_core_dynamics_t *dynamics,
                             ama10_ocl_ctx_t *ctx);
void ama10_core_dynamics_destroy(ama10_core_dynamics_t *dynamics);
int ama10_core_dynamics_step(ama10_core_dynamics_t *dynamics,
                             const ama10_core_step_buffers_t *buffers);
int ama10_core_project_bf16(ama10_core_dynamics_t *dynamics,
                            const ama10_core_device_weights_t *weights,
                            uint32_t tensor_id, uint16_t layer,
                            ama10_cl_mem_t input, ama10_cl_mem_t output,
                            uint32_t batch_size);
int ama10_core_project_self_test(ama10_ocl_ctx_t *ctx, const char *checkpoint,
                                 double *out_max_abs_error);
int ama10_core_dynamics_self_test(ama10_ocl_ctx_t *ctx,
                                  double *out_max_abs_error,
                                  double *out_trace_rms,
                                  uint32_t *out_active_nodes);
int ama10_core_checkpoint_create(const char *path, uint64_t seed);
int ama10_core_checkpoint_verify(const char *path, uint64_t *out_seed,
                                 ama10_core_manifest_t *out_manifest);
int ama10_core_checkpoint_load_device(ama10_ocl_ctx_t *ctx, const char *path,
                                      ama10_core_device_weights_t *out_weights);
void ama10_core_device_weights_release(ama10_ocl_ctx_t *ctx,
                                       ama10_core_device_weights_t *weights);

#ifdef __cplusplus
}
#endif
#endif
