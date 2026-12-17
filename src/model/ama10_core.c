#include "ama10_core.h"

#include "ama10_sha256.h"

#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

_Static_assert(sizeof(ama10_core_tensor_desc_t) == AMA10_CORE_ENTRY_BYTES,
               "CORE tensor descriptor ABI must match encoded entry width");

static void put_u16le(uint8_t *p, uint16_t value) {
    p[0] = (uint8_t)value;
    p[1] = (uint8_t)(value >> 8);
}

static void put_u32le(uint8_t *p, uint32_t value) {
    for (unsigned i = 0; i < 4; ++i) p[i] = (uint8_t)(value >> (i * 8u));
}

static void put_u64le(uint8_t *p, uint64_t value) {
    for (unsigned i = 0; i < 8; ++i) p[i] = (uint8_t)(value >> (i * 8u));
}

static int mul_u64(uint64_t a, uint64_t b, uint64_t *out) {
    if (!out || (b != 0 && a > UINT64_MAX / b)) return -1;
    *out = a * b;
    return 0;
}

static int add_u64(uint64_t a, uint64_t b, uint64_t *out) {
    if (!out || a > UINT64_MAX - b) return -1;
    *out = a + b;
    return 0;
}

static int add_desc(ama10_core_manifest_t *m, uint32_t id, uint16_t layer,
                    uint8_t rank, uint32_t d0, uint32_t d1, uint64_t *cursor) {
    ama10_core_tensor_desc_t *d;
    uint64_t elements = d0;
    uint64_t bytes;
    if (!m || !cursor || m->tensor_count >= AMA10_CORE_TENSOR_COUNT ||
        (rank != 1u && rank != 2u) || d0 == 0u ||
        (rank == 2u && d1 == 0u)) return -1;
    if (rank == 2u && mul_u64(elements, d1, &elements) != 0) return -1;
    if (mul_u64(elements, 2u, &bytes) != 0) return -1;
    d = &m->tensors[m->tensor_count++];
    memset(d, 0, sizeof(*d));
    d->tensor_id = id;
    d->layer = layer;
    d->rank = rank;
    d->dtype = AMA10_CORE_DTYPE_BF16;
    d->dims[0] = d0;
    d->dims[1] = rank == 2u ? d1 : 0u;
    d->offset = *cursor;
    d->elements = elements;
    d->bytes = bytes;
    if (add_u64(*cursor, bytes, cursor) != 0 ||
        add_u64(m->parameter_count, elements, &m->parameter_count) != 0 ||
        add_u64(m->payload_bytes, bytes, &m->payload_bytes) != 0) return -1;
    return 0;
}

static void topology_digest(uint8_t out[32]) {
    static const char topology[] =
        "AMA10-CORE-GRAPH-v1;N=1024;CIRCUITS=8;CELLS=128;"
        "INTRA_OFFSETS=1,3,5,9,17,33,65;INTER=NEXT_CIRCUIT_SAME_CELL;"
        "DIRECTED;NO_SELF_EDGE;E=8192;STATE=FAST_SLOW_PREDICTIVE_TRACE;"
        "TIME_CONSTANTS=2xNODES;DYNAMIC_CELLS=ORDERED_BDH_SCAN;"
        "HIER_MEMORY=64_RECENT+12x16_DYADIC;ARCH_SCHEMA=7";
    ama10_sha256_bytes(topology, sizeof(topology) - 1u, out);
}

int ama10_core_manifest_encode_table(const ama10_core_manifest_t *m,
                                     uint8_t *out, size_t out_bytes) {
    if (!m || !out || out_bytes != (size_t)AMA10_CORE_TENSOR_COUNT * AMA10_CORE_ENTRY_BYTES ||
        m->tensor_count != AMA10_CORE_TENSOR_COUNT) return -1;
    for (uint32_t i = 0; i < m->tensor_count; ++i) {
        const ama10_core_tensor_desc_t *d = &m->tensors[i];
        uint8_t *p = out + (size_t)i * AMA10_CORE_ENTRY_BYTES;
        put_u32le(p + 0, d->tensor_id);
        put_u16le(p + 4, d->layer);
        p[6] = d->rank;
        p[7] = d->dtype;
        for (unsigned j = 0; j < 4; ++j) put_u32le(p + 8u + j * 4u, d->dims[j]);
        put_u64le(p + 24, d->offset);
        put_u64le(p + 32, d->elements);
        put_u64le(p + 40, d->bytes);
    }
    return 0;
}

int ama10_core_manifest_build(ama10_core_manifest_t *out) {
    static const struct { uint32_t id, d0, d1; uint8_t rank; } global[] = {
        {AMA10_CORE_T_TOKEN_EMBED, AMA10_CORE_VOCAB, AMA10_CORE_WIDTH, 2},
        {AMA10_CORE_T_IMAGE_STEM, 192, AMA10_CORE_WIDTH, 2},
        {AMA10_CORE_T_AUDIO_STEM, 80, AMA10_CORE_WIDTH, 2},
        {AMA10_CORE_T_PHYSICAL_STEM, AMA10_CORE_PHYSICAL_INPUTS, AMA10_CORE_WIDTH, 2},
        {AMA10_CORE_T_POSITION_BASIS, AMA10_CORE_POSITION_BASIS_WIDTH,
            AMA10_CORE_WIDTH, 2},
        {AMA10_CORE_T_MODALITY_EMBED, 4, AMA10_CORE_WIDTH, 2},
        {AMA10_CORE_T_QUERY_EMBED, AMA10_CORE_QUERY, AMA10_CORE_WIDTH, 2},
        {AMA10_CORE_T_PREDICTOR, AMA10_CORE_WIDTH, AMA10_CORE_WIDTH, 2},
        {AMA10_CORE_T_IMAGE_FLOW, AMA10_CORE_WIDTH, 192, 2},
        {AMA10_CORE_T_AUDIO_OUTPUT, AMA10_CORE_WIDTH, 80, 2},
        {AMA10_CORE_T_PHYSICAL_OUTPUT, AMA10_CORE_WIDTH, AMA10_CORE_PHYSICAL_TARGETS, 2},
        {AMA10_CORE_T_HORIZON_EMBED, 16, AMA10_CORE_WIDTH, 2},
        {AMA10_CORE_T_AUDIO_SPECTRUM, AMA10_CORE_WIDTH, AMA10_CORE_AUDIO_SPECTRUM_WIDTH, 2},
        {AMA10_CORE_T_DYNAMIC_ROUTER_INPUT, AMA10_CORE_ROUTER_HIDDEN,
            AMA10_CORE_ROUTER_INPUT_WIDTH, 2},
        {AMA10_CORE_T_DYNAMIC_ROUTER_HIDDEN_BIAS,
            AMA10_CORE_ROUTER_HIDDEN, 0, 1},
        {AMA10_CORE_T_DYNAMIC_ROUTER_MODALITY, 4,
            AMA10_CORE_ROUTER_HIDDEN, 2},
        {AMA10_CORE_T_DYNAMIC_ROUTER_MODALITY_BIAS, 4, 0, 1},
        {AMA10_CORE_T_PREDICTIVE_DECAY, 2, AMA10_CORE_WIDTH, 2},
        {AMA10_CORE_T_TEXT_DECODER_CONTEXT, AMA10_CORE_WIDTH,
            AMA10_CORE_TEXT_DECODER_HIDDEN, 2},
        {AMA10_CORE_T_TEXT_DECODER_HISTORY, AMA10_CORE_VOCAB,
            AMA10_CORE_TEXT_DECODER_HIDDEN, 2},
        {AMA10_CORE_T_TEXT_DECODER_HISTORY_GAIN,
            AMA10_CORE_TEXT_DECODER_HISTORY,
            AMA10_CORE_TEXT_DECODER_HIDDEN, 2},
        {AMA10_CORE_T_TEXT_DECODER_BIAS,
            AMA10_CORE_TEXT_DECODER_HIDDEN, 0, 1},
        {AMA10_CORE_T_TEXT_DECODER_OUTPUT,
            AMA10_CORE_TEXT_DECODER_HIDDEN, AMA10_CORE_VOCAB, 2},
        {AMA10_CORE_T_TEXT_DECODER_OUTPUT_BIAS, AMA10_CORE_VOCAB, 0, 1},
        {AMA10_CORE_T_DYNAMIC_CELL_SCAN_DECAY, AMA10_CORE_WIDTH, 0, 1},
        {AMA10_CORE_T_DYNAMIC_CELL_SCAN_RESIDUAL, 2, AMA10_CORE_WIDTH, 2},
        {AMA10_CORE_T_DYNAMIC_MEMORY_QUERY, 128, AMA10_CORE_WIDTH, 2},
        {AMA10_CORE_T_DYNAMIC_MEMORY_KEY, 128, AMA10_CORE_WIDTH, 2},
        {AMA10_CORE_T_DYNAMIC_MEMORY_VALUE, 128, AMA10_CORE_WIDTH, 2},
        {AMA10_CORE_T_DYNAMIC_MEMORY_OUTPUT, AMA10_CORE_WIDTH, 128, 2},
        {AMA10_CORE_T_DYNAMIC_MEMORY_MERGE_DECAY, AMA10_CORE_WIDTH, 0, 1}
    };
    uint64_t cursor = AMA10_CORE_HEADER_BYTES +
                      (uint64_t)AMA10_CORE_TENSOR_COUNT * AMA10_CORE_ENTRY_BYTES;
    uint8_t table[(size_t)AMA10_CORE_TENSOR_COUNT * AMA10_CORE_ENTRY_BYTES];
    if (!out) return -1;
    memset(out, 0, sizeof(*out));
    out->metadata_bytes = cursor;
    for (size_t i = 0; i < sizeof(global) / sizeof(global[0]); ++i)
        if (add_desc(out, global[i].id, UINT16_MAX, global[i].rank,
                     global[i].d0, global[i].d1, &cursor) != 0) return -2;
    for (uint16_t layer = 0; layer < AMA10_CORE_LAYERS; ++layer) {
        const uint32_t base = (uint32_t)AMA10_CORE_T_LAYER_BASE +
                              (uint32_t)layer * 16u;
#define ADD_LAYER(group, rank_value, dim0, dim1) \
        do { if (add_desc(out, base + (group), layer, (rank_value), \
                          (dim0), (dim1), &cursor) != 0) return -3; } while (0)
        ADD_LAYER(AMA10_CORE_L_WIN, 2, AMA10_CORE_NODES, AMA10_CORE_WIDTH);
        ADD_LAYER(AMA10_CORE_L_WOUT, 2, AMA10_CORE_WIDTH, AMA10_CORE_NODES);
        ADD_LAYER(AMA10_CORE_L_FFN_UP, 2, AMA10_CORE_WIDTH, AMA10_CORE_FFN);
        ADD_LAYER(AMA10_CORE_L_FFN_DOWN, 2, AMA10_CORE_FFN, AMA10_CORE_WIDTH);
        ADD_LAYER(AMA10_CORE_L_EDGE_BASE, 1, AMA10_CORE_EDGES, 0);
        ADD_LAYER(AMA10_CORE_L_EDGE_FAST, 1, AMA10_CORE_EDGES, 0);
        ADD_LAYER(AMA10_CORE_L_EDGE_SLOW, 1, AMA10_CORE_EDGES, 0);
        ADD_LAYER(AMA10_CORE_L_EDGE_QUERY, 2, AMA10_CORE_EDGES, AMA10_CORE_QUERY);
        ADD_LAYER(AMA10_CORE_L_THRESHOLD, 1, AMA10_CORE_NODES, 0);
        ADD_LAYER(AMA10_CORE_L_TIME_CONSTANTS, 2, 2, AMA10_CORE_NODES);
#undef ADD_LAYER
    }
    if (out->tensor_count != AMA10_CORE_TENSOR_COUNT ||
        out->parameter_count != AMA10_CORE_PARAMETER_COUNT ||
        out->payload_bytes != AMA10_CORE_WEIGHT_BYTES ||
        ama10_core_manifest_encode_table(out, table, sizeof(table)) != 0) return -4;
    ama10_sha256_bytes(table, sizeof(table), out->table_sha256);
    topology_digest(out->topology_sha256);
    if (add_u64(cursor, AMA10_CORE_FOOTER_BYTES, &out->file_bytes) != 0 ||
        out->file_bytes != AMA10_CORE_FILE_BYTES) return -5;
    return ama10_core_manifest_validate(out);
}

int ama10_core_manifest_validate(const ama10_core_manifest_t *m) {
    uint64_t expected_offset, params = 0, payload = 0, cursor;
    uint8_t table[(size_t)AMA10_CORE_TENSOR_COUNT * AMA10_CORE_ENTRY_BYTES];
    uint8_t digest[32], topology[32];
    if (!m || m->tensor_count != AMA10_CORE_TENSOR_COUNT ||
        m->metadata_bytes != AMA10_CORE_METADATA_BYTES ||
        m->parameter_count != AMA10_CORE_PARAMETER_COUNT ||
        m->payload_bytes != AMA10_CORE_WEIGHT_BYTES ||
        m->file_bytes != AMA10_CORE_FILE_BYTES) return -1;
    expected_offset = m->metadata_bytes;
    for (uint32_t i = 0; i < m->tensor_count; ++i) {
        const ama10_core_tensor_desc_t *d = &m->tensors[i];
        uint64_t elements = d->dims[0], bytes;
        if ((d->rank != 1u && d->rank != 2u) || d->dtype != AMA10_CORE_DTYPE_BF16 ||
            d->dims[0] == 0u || (d->rank == 2u && d->dims[1] == 0u) ||
            (d->rank == 1u && (d->dims[1] != 0u || d->dims[2] != 0u || d->dims[3] != 0u)) ||
            d->dims[2] != 0u || d->dims[3] != 0u || d->offset != expected_offset) return -2;
        if (d->rank == 2u && mul_u64(elements, d->dims[1], &elements) != 0) return -3;
        if (mul_u64(elements, 2u, &bytes) != 0 || elements != d->elements || bytes != d->bytes ||
            add_u64(expected_offset, bytes, &expected_offset) != 0 ||
            add_u64(params, elements, &params) != 0 || add_u64(payload, bytes, &payload) != 0)
            return -3;
        for (uint32_t j = 0; j < i; ++j)
            if (m->tensors[j].tensor_id == d->tensor_id) return -4;
    }
    if (params != m->parameter_count || payload != m->payload_bytes ||
        expected_offset - m->metadata_bytes != m->payload_bytes ||
        add_u64(expected_offset, AMA10_CORE_FOOTER_BYTES, &cursor) != 0 ||
        cursor != m->file_bytes ||
        ama10_core_manifest_encode_table(m, table, sizeof(table)) != 0) return -5;
    ama10_sha256_bytes(table, sizeof(table), digest);
    topology_digest(topology);
    if (memcmp(digest, m->table_sha256, 32) != 0 ||
        memcmp(topology, m->topology_sha256, 32) != 0) return -6;
    return 0;
}

int ama10_core_schema_self_test(void) {
    ama10_core_manifest_t manifest;
    uint8_t table[(size_t)AMA10_CORE_TENSOR_COUNT * AMA10_CORE_ENTRY_BYTES];
    if (ama10_core_manifest_build(&manifest) != 0 ||
        ama10_core_manifest_validate(&manifest) != 0 ||
        ama10_core_manifest_encode_table(&manifest, table, sizeof(table)) != 0 ||
        manifest.tensors[0].tensor_id != AMA10_CORE_T_TOKEN_EMBED ||
        manifest.tensors[3].dims[0] != AMA10_CORE_PHYSICAL_INPUTS ||
        manifest.tensors[4].tensor_id != AMA10_CORE_T_POSITION_BASIS ||
        manifest.tensors[4].dims[0] != AMA10_CORE_POSITION_BASIS_WIDTH ||
        manifest.tensors[4].dims[1] != AMA10_CORE_WIDTH ||
        manifest.tensors[4].elements !=
            (uint64_t)AMA10_CORE_POSITION_BASIS_WIDTH * AMA10_CORE_WIDTH ||
        manifest.tensors[4].bytes !=
            UINT64_C(2) * AMA10_CORE_POSITION_BASIS_WIDTH * AMA10_CORE_WIDTH ||
        manifest.tensors[10].dims[1] != AMA10_CORE_PHYSICAL_TARGETS ||
        manifest.tensors[12].tensor_id != AMA10_CORE_T_AUDIO_SPECTRUM ||
        manifest.tensors[12].dims[1] != AMA10_CORE_AUDIO_SPECTRUM_WIDTH ||
        manifest.tensors[13].tensor_id != AMA10_CORE_T_DYNAMIC_ROUTER_INPUT ||
        manifest.tensors[13].dims[0] != AMA10_CORE_ROUTER_HIDDEN ||
        manifest.tensors[13].dims[1] != AMA10_CORE_ROUTER_INPUT_WIDTH ||
        manifest.tensors[17].tensor_id != AMA10_CORE_T_PREDICTIVE_DECAY ||
        manifest.tensors[17].dims[0] != 2u ||
        manifest.tensors[17].dims[1] != AMA10_CORE_WIDTH ||
        manifest.tensors[23].tensor_id != AMA10_CORE_T_TEXT_DECODER_OUTPUT_BIAS ||
        manifest.tensors[23].dims[0] != AMA10_CORE_VOCAB ||
        manifest.tensors[24].tensor_id != AMA10_CORE_T_DYNAMIC_CELL_SCAN_DECAY ||
        manifest.tensors[24].dims[0] != AMA10_CORE_WIDTH ||
        manifest.tensors[25].tensor_id != AMA10_CORE_T_DYNAMIC_CELL_SCAN_RESIDUAL ||
        manifest.tensors[25].dims[0] != 2u || manifest.tensors[25].dims[1] != AMA10_CORE_WIDTH ||
        manifest.tensors[29].tensor_id != AMA10_CORE_T_DYNAMIC_MEMORY_OUTPUT ||
        manifest.tensors[29].dims[0] != AMA10_CORE_WIDTH || manifest.tensors[29].dims[1] != 128u ||
        manifest.tensors[30].tensor_id != AMA10_CORE_T_DYNAMIC_MEMORY_MERGE_DECAY ||
        manifest.tensors[30].dims[0] != AMA10_CORE_WIDTH ||
        manifest.tensors[AMA10_CORE_GLOBAL_TENSORS].tensor_id != AMA10_CORE_T_LAYER_BASE +
            AMA10_CORE_L_WIN ||
        manifest.tensors[AMA10_CORE_TENSOR_COUNT - 1u].bytes !=
            (uint64_t)2u * AMA10_CORE_NODES * 2u) return -1;
    printf("[CORE-SCHEMA] PASS schema=%u positions=%u basis=%u params=%llu bf16=%llu tensors=%u metadata=%llu file=%llu topology=8x128/8-out sparse predictive traces=fast+slow\n",
           (unsigned)AMA10_CORE_ARCH_SCHEMA,
           (unsigned)AMA10_CORE_MAX_POSITIONS,
           (unsigned)AMA10_CORE_POSITION_BASIS_WIDTH,
           (unsigned long long)manifest.parameter_count,
           (unsigned long long)manifest.payload_bytes,
           (unsigned)manifest.tensor_count,
           (unsigned long long)manifest.metadata_bytes,
           (unsigned long long)manifest.file_bytes);
    return 0;
}

int ama10_core_graph_build(ama10_core_graph_t *g) {
    static const uint32_t offsets[7] = {1u, 3u, 5u, 9u, 17u, 33u, 65u};
    uint32_t in_cursor[AMA10_CORE_NODES], out_cursor[AMA10_CORE_NODES];
    uint32_t edge = 0;
    if (!g || AMA10_CORE_NODES % 8u != 0u || AMA10_CORE_NODES % 128u != 0u ||
        AMA10_CORE_EDGES != AMA10_CORE_NODES * 8u) return -1;
    memset(g, 0, sizeof(*g));
    for (uint32_t src = 0; src < AMA10_CORE_NODES; ++src) {
        uint32_t circuit = src / 128u, pos = src % 128u;
        for (uint32_t j = 0; j < 7u; ++j) {
            uint32_t dst = circuit * 128u + (pos + offsets[j]) % 128u;
            g->source[edge] = src;
            g->target[edge++] = dst;
        }
        g->source[edge] = src;
        g->target[edge++] = ((circuit + 1u) % 8u) * 128u + pos;
    }
    if (edge != AMA10_CORE_EDGES) return -2;
    for (uint32_t e = 0; e < AMA10_CORE_EDGES; ++e) {
        g->incoming_offsets[g->target[e] + 1u]++;
        g->outgoing_offsets[g->source[e] + 1u]++;
    }
    for (uint32_t i = 0; i < AMA10_CORE_NODES; ++i) {
        g->incoming_offsets[i + 1u] += g->incoming_offsets[i];
        g->outgoing_offsets[i + 1u] += g->outgoing_offsets[i];
    }
    memcpy(in_cursor, g->incoming_offsets, sizeof(in_cursor));
    memcpy(out_cursor, g->outgoing_offsets, sizeof(out_cursor));
    for (uint32_t e = 0; e < AMA10_CORE_EDGES; ++e) {
        g->incoming_edges[in_cursor[g->target[e]]++] = e;
        g->outgoing_edges[out_cursor[g->source[e]]++] = e;
    }
    return ama10_core_graph_validate(g);
}

int ama10_core_graph_validate(const ama10_core_graph_t *g) {
    static const uint32_t offsets[7] = {1u, 3u, 5u, 9u, 17u, 33u, 65u};
    if (!g || g->incoming_offsets[0] != 0u || g->outgoing_offsets[0] != 0u ||
        g->incoming_offsets[AMA10_CORE_NODES] != AMA10_CORE_EDGES ||
        g->outgoing_offsets[AMA10_CORE_NODES] != AMA10_CORE_EDGES) return -1;
    for (uint32_t node = 0; node < AMA10_CORE_NODES; ++node) {
        uint32_t out_start = g->outgoing_offsets[node], out_end = g->outgoing_offsets[node + 1u];
        uint32_t in_start = g->incoming_offsets[node], in_end = g->incoming_offsets[node + 1u];
        if (out_end - out_start != 8u || in_end - in_start != 8u) return -2;
        for (uint32_t p = out_start; p < out_end; ++p) {
            uint32_t e = g->outgoing_edges[p], rank = p - out_start;
            uint32_t circuit = node / 128u, pos = node % 128u;
            uint32_t expected = rank < 7u ? circuit * 128u + (pos + offsets[rank]) % 128u :
                ((circuit + 1u) % 8u) * 128u + pos;
            if (e >= AMA10_CORE_EDGES || g->source[e] != node ||
                g->target[e] != expected || expected == node) return -3;
        }
        for (uint32_t p = in_start; p < in_end; ++p) {
            uint32_t e = g->incoming_edges[p];
            if (e >= AMA10_CORE_EDGES || g->target[e] != node) return -4;
        }
    }
    return 0;
}

int ama10_core_graph_self_test(void) {
    ama10_core_graph_t graph;
    if (ama10_core_graph_build(&graph) != 0 || ama10_core_graph_validate(&graph) != 0)
        return -1;
    printf("[CORE-GRAPH] PASS nodes=%u edges=%u in_degree=8 out_degree=8 circuits=8 cells=128 offsets=1,3,5,9,17,33,65 cross=next-circuit self_edges=0\n",
           (unsigned)AMA10_CORE_NODES, (unsigned)AMA10_CORE_EDGES);
    return 0;
}

static const char *const core_dynamics_source =
"inline float core_sigmoid(float x){return 1.0f/(1.0f+exp(-x));}\n"
"inline float core_bf16(__global const ushort *w,ulong i){return as_float(((uint)w[i])<<16);}\n"
"__kernel void core_project_bf16(__global const ushort *weights,ulong offset,uint in_dim,uint out_dim,__global const float *input,__global float *output,uint batch){\n"
" ulong x=get_global_id(0);if(x>=(ulong)batch*out_dim)return;uint b=(uint)(x/out_dim),o=(uint)(x%out_dim);float sum=0.0f;\n"
" ulong ib=(ulong)b*in_dim;for(uint i=0;i<in_dim;i++)sum=fma(core_bf16(weights,offset+(ulong)i*out_dim+o),input[ib+i],sum);output[x]=sum;}\n"
"__kernel void core_node_step(__global const float *input,__global const float *win,\n"
" __global const float *previous,__global const float *fast,__global const float *slow,\n"
" __global const float *edge_base,__global const float *edge_fast,__global const float *edge_slow,\n"
" __global const float *edge_query,__global const float *time_constants,__global const float *threshold,\n"
" __global const float *query,__global const uint *source,__global const uint *in_offsets,\n"
" __global const uint *in_edges,__global float *next_activity,int batch){\n"
" ulong x=get_global_id(0);if(x>=(ulong)batch*1024UL)return;int b=(int)(x/1024UL),i=(int)(x%1024UL);\n"
" float z=0.0f;for(int d=0;d<1024;d++)z=fma(win[(ulong)i*1024UL+(ulong)d],input[(ulong)b*1024UL+(ulong)d],z);\n"
" float msg=0.0f;for(uint p=in_offsets[i];p<in_offsets[i+1];p++){uint e=in_edges[p];float g=edge_base[e]+edge_fast[e]*fast[(ulong)b*8192UL+e]+edge_slow[e]*slow[(ulong)b*8192UL+e];\n"
" for(int q=0;q<32;q++)g=fma(edge_query[(ulong)e*32UL+(ulong)q],query[(ulong)b*32UL+(ulong)q],g);\n"
" msg+=core_sigmoid(g)*previous[(ulong)b*1024UL+source[e]];}\n"
" float rho=core_sigmoid(time_constants[i]);float pre=z+0.3535533905932738f*msg+rho*previous[x]-threshold[i];\n"
" next_activity[x]=fmax(pre,0.0f);}\n"
"__kernel void core_trace_step(__global const float *activity,__global const float *fast,\n"
" __global const float *slow,__global const float *edge_base,__global const float *time_constants,\n"
" __global const uint *source,__global const uint *target,__global float *next_fast,\n"
" __global float *next_slow,int batch){ulong x=get_global_id(0);if(x>=(ulong)batch*8192UL)return;\n"
" int b=(int)(x/8192UL);uint e=(uint)(x%8192UL),s=source[e],t=target[e];\n"
" float pre=activity[(ulong)b*1024UL+s],post=activity[(ulong)b*1024UL+t];\n"
" float err=post-tanh(edge_base[e]*pre),eligibility=pre*err;\n"
" float rf=core_sigmoid(time_constants[s]),rs=core_sigmoid(time_constants[1024UL+s]);\n"
" float fn=rf*fast[x]+(1.0f-rf)*eligibility;next_fast[x]=fn;\n"
" next_slow[x]=rs*slow[x]+(1.0f-rs)*fn;}\n";

static int core_buffer_has_bytes(ama10_ocl_ctx_t *ctx, ama10_cl_mem_t mem, size_t required) {
    size_t available = 0;
    int cl_status = 0;
    return mem && ama10_ocl_mem_size(ctx, mem, &available, &cl_status) == 0 &&
           cl_status == 0 && available >= required;
}

static int core_local_size(const ama10_ocl_ctx_t *ctx, size_t *out) {
    if (!ctx || !out || ctx->info.max_wg_size == 0) return -1;
    *out = ctx->info.max_wg_size < 64u ? ctx->info.max_wg_size : 64u;
    return *out > 0 ? 0 : -1;
}

int ama10_core_dynamics_init(ama10_core_dynamics_t *d, ama10_ocl_ctx_t *ctx) {
    ama10_core_graph_t graph;
    if (!d || !ctx || !ctx->initialized) return -1;
    memset(d, 0, sizeof(*d));
    if (ama10_core_graph_build(&graph) != 0) return -2;
    d->ctx = ctx;
    if (ama10_ocl_build_program(ctx, core_dynamics_source, NULL, &d->program) != 0 ||
        ama10_ocl_create_kernel(d->program, "core_node_step", &d->node_step) != 0 ||
        ama10_ocl_create_kernel(d->program, "core_trace_step", &d->trace_step) != 0 ||
        ama10_ocl_create_kernel(d->program, "core_project_bf16", &d->bf16_project) != 0) {
        ama10_core_dynamics_destroy(d);
        return -3;
    }
    d->d_source = ama10_ocl_alloc(ctx, (size_t)AMA10_CORE_EDGES * sizeof(uint32_t));
    d->d_target = ama10_ocl_alloc(ctx, (size_t)AMA10_CORE_EDGES * sizeof(uint32_t));
    d->d_incoming_offsets = ama10_ocl_alloc(ctx,
        ((size_t)AMA10_CORE_NODES + 1u) * sizeof(uint32_t));
    d->d_incoming_edges = ama10_ocl_alloc(ctx, (size_t)AMA10_CORE_EDGES * sizeof(uint32_t));
    if (!d->d_source || !d->d_target || !d->d_incoming_offsets || !d->d_incoming_edges ||
        ama10_ocl_h2d(ctx, d->d_source, 0, graph.source,
                      (size_t)AMA10_CORE_EDGES * sizeof(uint32_t)) != 0 ||
        ama10_ocl_h2d(ctx, d->d_target, 0, graph.target,
                      (size_t)AMA10_CORE_EDGES * sizeof(uint32_t)) != 0 ||
        ama10_ocl_h2d(ctx, d->d_incoming_offsets, 0, graph.incoming_offsets,
                      ((size_t)AMA10_CORE_NODES + 1u) * sizeof(uint32_t)) != 0 ||
        ama10_ocl_h2d(ctx, d->d_incoming_edges, 0, graph.incoming_edges,
                      (size_t)AMA10_CORE_EDGES * sizeof(uint32_t)) != 0) {
        ama10_core_dynamics_destroy(d);
        return -4;
    }
    d->initialized = 1;
    return 0;
}

void ama10_core_dynamics_destroy(ama10_core_dynamics_t *d) {
    if (!d) return;
    if (d->ctx) {
        ama10_ocl_free(d->ctx, &d->d_source, (size_t)AMA10_CORE_EDGES * sizeof(uint32_t));
        ama10_ocl_free(d->ctx, &d->d_target, (size_t)AMA10_CORE_EDGES * sizeof(uint32_t));
        ama10_ocl_free(d->ctx, &d->d_incoming_offsets,
                       ((size_t)AMA10_CORE_NODES + 1u) * sizeof(uint32_t));
        ama10_ocl_free(d->ctx, &d->d_incoming_edges,
                       (size_t)AMA10_CORE_EDGES * sizeof(uint32_t));
    }
    if (d->node_step) ama10_ocl_release_kernel(d->node_step);
    if (d->trace_step) ama10_ocl_release_kernel(d->trace_step);
    if (d->bf16_project) ama10_ocl_release_kernel(d->bf16_project);
    if (d->program) ama10_ocl_release_program(d->program);
    memset(d, 0, sizeof(*d));
}

static int core_get_matrix(const ama10_core_device_weights_t *weights,
                           uint32_t tensor_id, uint16_t layer,
                           const ama10_core_tensor_desc_t **out) {
    if (!weights || !out || !weights->bf16_weights ||
        ama10_core_manifest_validate(&weights->manifest) != 0) return -1;
    for (uint32_t i = 0; i < weights->manifest.tensor_count; ++i) {
        const ama10_core_tensor_desc_t *d = &weights->manifest.tensors[i];
        if (d->tensor_id == tensor_id && d->layer == layer) {
            if (d->rank != 2u || d->offset % 2u != 0u || d->dims[0] == 0u ||
                d->dims[1] == 0u || d->bytes != d->elements * 2u) return -2;
            *out = d;
            return 0;
        }
    }
    return -3;
}

int ama10_core_project_bf16(ama10_core_dynamics_t *d,
                            const ama10_core_device_weights_t *weights,
                            uint32_t tensor_id, uint16_t layer,
                            ama10_cl_mem_t input, ama10_cl_mem_t output,
                            uint32_t batch_size) {
    const ama10_core_tensor_desc_t *tensor = NULL;
    ama10_ocl_ctx_t *ctx;
    size_t local, work;
    uint64_t offset;
    if (!d || !d->initialized || !d->bf16_project || !weights || !input || !output ||
        batch_size == 0u || batch_size > (uint32_t)INT_MAX ||
        core_get_matrix(weights, tensor_id, layer, &tensor) != 0) return -1;
    ctx = d->ctx;
    if (!ctx || !ctx->initialized || weights->payload_bytes != AMA10_CORE_WEIGHT_BYTES ||
        tensor->offset < weights->manifest.metadata_bytes ||
        tensor->offset - weights->manifest.metadata_bytes > weights->payload_bytes ||
        tensor->bytes > weights->payload_bytes -
            (tensor->offset - weights->manifest.metadata_bytes) ||
        core_local_size(ctx, &local) != 0) return -2;
    if (!core_buffer_has_bytes(ctx, weights->bf16_weights, (size_t)weights->payload_bytes) ||
        !core_buffer_has_bytes(ctx, input,
            (size_t)batch_size * tensor->dims[0] * sizeof(float)) ||
        !core_buffer_has_bytes(ctx, output,
            (size_t)batch_size * tensor->dims[1] * sizeof(float))) return -3;
    offset = (tensor->offset - weights->manifest.metadata_bytes) / 2u;
    {
        uint32_t in_dim = tensor->dims[0], out_dim = tensor->dims[1], batch = batch_size;
        uint64_t weight_offset = offset;
        if (ama10_ocl_set_arg(d->bf16_project, 0, sizeof(weights->bf16_weights),
                              &weights->bf16_weights) != 0 ||
            ama10_ocl_set_arg(d->bf16_project, 1, sizeof(weight_offset), &weight_offset) != 0 ||
            ama10_ocl_set_arg(d->bf16_project, 2, sizeof(in_dim), &in_dim) != 0 ||
            ama10_ocl_set_arg(d->bf16_project, 3, sizeof(out_dim), &out_dim) != 0 ||
            ama10_ocl_set_arg(d->bf16_project, 4, sizeof(input), &input) != 0 ||
            ama10_ocl_set_arg(d->bf16_project, 5, sizeof(output), &output) != 0 ||
            ama10_ocl_set_arg(d->bf16_project, 6, sizeof(batch), &batch) != 0) return -4;
    }
    work = (size_t)batch_size * tensor->dims[1];
    if (ama10_ocl_launch_1d(ctx, d->bf16_project,
            ((work + local - 1u) / local) * local, local) != 0) return -5;
    return 0;
}

static float core_bf16_to_float(const uint8_t bytes[2]) {
    uint32_t bits = ((uint32_t)bytes[1] << 24) | ((uint32_t)bytes[0] << 16);
    float value;
    memcpy(&value, &bits, sizeof(value));
    return value;
}

int ama10_core_project_self_test(ama10_ocl_ctx_t *ctx, const char *checkpoint,
                                 double *out_max_abs_error) {
    enum { BATCH = 2, INPUT = 192, OUTPUT = 1024 };
    ama10_core_device_weights_t weights;
    ama10_core_dynamics_t dynamics;
    const ama10_core_tensor_desc_t *tensor = NULL;
    ama10_cl_mem_t d_input = NULL, d_output = NULL;
    float input[BATCH * INPUT], output[BATCH * OUTPUT];
    double max_error = 0.0;
    uint64_t live_before;
    FILE *fp = NULL;
    uint8_t *raw = NULL;
    int rc = -1, stage = 0;
    memset(&weights, 0, sizeof(weights));
    memset(&dynamics, 0, sizeof(dynamics));
    if (!ctx || !ctx->initialized || !checkpoint || !out_max_abs_error) return -1;
    live_before = ctx->live_bytes;
    stage = 1;
    if (ama10_core_checkpoint_load_device(ctx, checkpoint, &weights) != 0) goto cleanup;
    stage = 2;
    if (core_get_matrix(&weights, AMA10_CORE_T_IMAGE_STEM, UINT16_MAX, &tensor) != 0 ||
        tensor->dims[0] != INPUT || tensor->dims[1] != OUTPUT) goto cleanup;
    stage = 3;
    if (ama10_core_dynamics_init(&dynamics, ctx) != 0) goto cleanup;
    stage = 4;
    d_input = ama10_ocl_alloc(ctx, sizeof(input));
    d_output = ama10_ocl_alloc(ctx, sizeof(output));
    if (!d_input || !d_output) goto cleanup;
    for (size_t i = 0; i < sizeof(input) / sizeof(input[0]); ++i)
        input[i] = (float)((int)((i * 13u + 5u) % 37u) - 18) * (1.0f / 19.0f);
    if (ama10_ocl_h2d(ctx, d_input, 0, input, sizeof(input)) != 0) goto cleanup;
    stage = 5;
    if (ama10_core_project_bf16(&dynamics, &weights, AMA10_CORE_T_IMAGE_STEM,
                               UINT16_MAX, d_input, d_output, BATCH) != 0) goto cleanup;
    stage = 6;
    if (ama10_ocl_finish(ctx) != 0 ||
        ama10_ocl_d2h(ctx, output, d_output, 0, sizeof(output)) != 0) goto cleanup;
    stage = 7;
    raw = (uint8_t *)malloc((size_t)tensor->bytes);
    fp = fopen(checkpoint, "rb");
    if (!raw || !fp || tensor->offset > (uint64_t)LONG_MAX ||
        fseek(fp, (long)tensor->offset, SEEK_SET) != 0 ||
        fread(raw, 1u, (size_t)tensor->bytes, fp) != (size_t)tensor->bytes) goto cleanup;
    stage = 8;
    for (uint32_t b = 0; b < BATCH; ++b) {
        for (uint32_t o = 0; o < OUTPUT; ++o) {
            float sum = 0.0f;
            for (uint32_t i = 0; i < INPUT; ++i) {
                size_t wi = ((size_t)i * OUTPUT + o) * 2u;
                sum += core_bf16_to_float(raw + wi) * input[(size_t)b * INPUT + i];
            }
            double error = fabs((double)sum - (double)output[(size_t)b * OUTPUT + o]);
            if (!isfinite(output[(size_t)b * OUTPUT + o]) || error > max_error)
                max_error = error;
        }
    }
    stage = 9;
    if (max_error > 5e-4) goto cleanup;
    *out_max_abs_error = max_error;
    rc = 0;
cleanup:
    if (rc != 0) fprintf(stderr, "[CORE-PROJECT] failure_stage=%d max_abs=%.6g\n", stage, max_error);
    if (fp) fclose(fp);
    free(raw);
    if (d_input) ama10_ocl_free(ctx, &d_input, sizeof(input));
    if (d_output) ama10_ocl_free(ctx, &d_output, sizeof(output));
    ama10_core_dynamics_destroy(&dynamics);
    ama10_core_device_weights_release(ctx, &weights);
    if (ctx->live_bytes != live_before) return -2;
    return rc;
}

int ama10_core_dynamics_step(ama10_core_dynamics_t *d,
                             const ama10_core_step_buffers_t *b) {
    ama10_ocl_ctx_t *ctx;
    int batch;
    size_t local, work_nodes, work_edges;
    if (!d || !d->initialized || !b || b->batch_size == 0 || b->batch_size > (uint32_t)INT_MAX)
        return -1;
    ctx = d->ctx;
    batch = (int)b->batch_size;
#define NEED_BUFFER(field, bytes) \
    do { if (!core_buffer_has_bytes(ctx, b->field, (bytes))) return -2; } while (0)
    NEED_BUFFER(input, (size_t)batch * AMA10_CORE_WIDTH * sizeof(float));
    NEED_BUFFER(query, (size_t)batch * AMA10_CORE_QUERY * sizeof(float));
    NEED_BUFFER(previous_activity, (size_t)batch * AMA10_CORE_NODES * sizeof(float));
    NEED_BUFFER(fast_trace, (size_t)batch * AMA10_CORE_EDGES * sizeof(float));
    NEED_BUFFER(slow_trace, (size_t)batch * AMA10_CORE_EDGES * sizeof(float));
    NEED_BUFFER(w_input, (size_t)AMA10_CORE_NODES * AMA10_CORE_WIDTH * sizeof(float));
    NEED_BUFFER(edge_base, (size_t)AMA10_CORE_EDGES * sizeof(float));
    NEED_BUFFER(edge_fast_gain, (size_t)AMA10_CORE_EDGES * sizeof(float));
    NEED_BUFFER(edge_slow_gain, (size_t)AMA10_CORE_EDGES * sizeof(float));
    NEED_BUFFER(edge_query, (size_t)AMA10_CORE_EDGES * AMA10_CORE_QUERY * sizeof(float));
    NEED_BUFFER(time_constants, 2u * (size_t)AMA10_CORE_NODES * sizeof(float));
    NEED_BUFFER(threshold, (size_t)AMA10_CORE_NODES * sizeof(float));
    NEED_BUFFER(next_activity, (size_t)batch * AMA10_CORE_NODES * sizeof(float));
    NEED_BUFFER(next_fast_trace, (size_t)batch * AMA10_CORE_EDGES * sizeof(float));
    NEED_BUFFER(next_slow_trace, (size_t)batch * AMA10_CORE_EDGES * sizeof(float));
#undef NEED_BUFFER
    if (core_local_size(ctx, &local) != 0) return -3;
    work_nodes = (size_t)batch * AMA10_CORE_NODES;
    work_edges = (size_t)batch * AMA10_CORE_EDGES;
#define SET_MEM(kernel, index, field) \
    do { if (ama10_ocl_set_arg((kernel), (index), sizeof(b->field), &b->field) != 0) return -4; } while (0)
#define SET_INT(kernel, index) \
    do { if (ama10_ocl_set_arg((kernel), (index), sizeof(batch), &batch) != 0) return -4; } while (0)
    SET_MEM(d->node_step, 0, input); SET_MEM(d->node_step, 1, w_input);
    SET_MEM(d->node_step, 2, previous_activity); SET_MEM(d->node_step, 3, fast_trace);
    SET_MEM(d->node_step, 4, slow_trace); SET_MEM(d->node_step, 5, edge_base);
    SET_MEM(d->node_step, 6, edge_fast_gain); SET_MEM(d->node_step, 7, edge_slow_gain);
    SET_MEM(d->node_step, 8, edge_query); SET_MEM(d->node_step, 9, time_constants);
    SET_MEM(d->node_step, 10, threshold); SET_MEM(d->node_step, 11, query);
    if (ama10_ocl_set_arg(d->node_step, 12, sizeof(d->d_source), &d->d_source) != 0 ||
        ama10_ocl_set_arg(d->node_step, 13, sizeof(d->d_incoming_offsets),
                          &d->d_incoming_offsets) != 0 ||
        ama10_ocl_set_arg(d->node_step, 14, sizeof(d->d_incoming_edges),
                          &d->d_incoming_edges) != 0) return -4;
    SET_MEM(d->node_step, 15, next_activity); SET_INT(d->node_step, 16);
    SET_MEM(d->trace_step, 0, next_activity); SET_MEM(d->trace_step, 1, fast_trace);
    SET_MEM(d->trace_step, 2, slow_trace); SET_MEM(d->trace_step, 3, edge_base);
    SET_MEM(d->trace_step, 4, time_constants);
    if (ama10_ocl_set_arg(d->trace_step, 5, sizeof(d->d_source), &d->d_source) != 0 ||
        ama10_ocl_set_arg(d->trace_step, 6, sizeof(d->d_target), &d->d_target) != 0) return -4;
    SET_MEM(d->trace_step, 7, next_fast_trace); SET_MEM(d->trace_step, 8, next_slow_trace);
    SET_INT(d->trace_step, 9);
#undef SET_MEM
#undef SET_INT
    if (ama10_ocl_launch_1d(ctx, d->node_step,
            ((work_nodes + local - 1u) / local) * local, local) != 0 ||
        ama10_ocl_launch_1d(ctx, d->trace_step,
            ((work_edges + local - 1u) / local) * local, local) != 0) return -5;
    return 0;
}

static float core_cpu_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

static int core_cpu_step(const ama10_core_graph_t *g, uint32_t batch,
                         const float *input, const float *query,
                         const float *previous, const float *fast, const float *slow,
                         const float *w_input, const float *edge_base,
                         const float *edge_fast, const float *edge_slow,
                         const float *edge_query, const float *time_constants,
                         const float *threshold, float *next_activity,
                         float *next_fast, float *next_slow) {
    if (!g || !input || !query || !previous || !fast || !slow || !w_input ||
        !edge_base || !edge_fast || !edge_slow || !edge_query || !time_constants ||
        !threshold || !next_activity || !next_fast || !next_slow) return -1;
    for (uint32_t b = 0; b < batch; ++b) {
        for (uint32_t i = 0; i < AMA10_CORE_NODES; ++i) {
            float z = 0.0f, msg = 0.0f;
            for (uint32_t d = 0; d < AMA10_CORE_WIDTH; ++d)
                z += w_input[(size_t)i * AMA10_CORE_WIDTH + d] *
                     input[(size_t)b * AMA10_CORE_WIDTH + d];
            for (uint32_t p = g->incoming_offsets[i]; p < g->incoming_offsets[i + 1u]; ++p) {
                uint32_t e = g->incoming_edges[p];
                float gate = edge_base[e] + edge_fast[e] * fast[(size_t)b * AMA10_CORE_EDGES + e] +
                    edge_slow[e] * slow[(size_t)b * AMA10_CORE_EDGES + e];
                for (uint32_t q = 0; q < AMA10_CORE_QUERY; ++q)
                    gate += edge_query[(size_t)e * AMA10_CORE_QUERY + q] *
                            query[(size_t)b * AMA10_CORE_QUERY + q];
                msg += core_cpu_sigmoid(gate) *
                       previous[(size_t)b * AMA10_CORE_NODES + g->source[e]];
            }
            float rho = core_cpu_sigmoid(time_constants[i]);
            float pre = z + 0.3535533905932738f * msg +
                        rho * previous[(size_t)b * AMA10_CORE_NODES + i] - threshold[i];
            next_activity[(size_t)b * AMA10_CORE_NODES + i] = fmaxf(pre, 0.0f);
        }
    }
    for (uint32_t b = 0; b < batch; ++b) {
        for (uint32_t e = 0; e < AMA10_CORE_EDGES; ++e) {
            uint32_t s = g->source[e], t = g->target[e];
            float pre = next_activity[(size_t)b * AMA10_CORE_NODES + s];
            float post = next_activity[(size_t)b * AMA10_CORE_NODES + t];
            float eligibility = pre * (post - tanhf(edge_base[e] * pre));
            float rf = core_cpu_sigmoid(time_constants[s]);
            float rs = core_cpu_sigmoid(time_constants[AMA10_CORE_NODES + s]);
            size_t ix = (size_t)b * AMA10_CORE_EDGES + e;
            next_fast[ix] = rf * fast[ix] + (1.0f - rf) * eligibility;
            next_slow[ix] = rs * slow[ix] + (1.0f - rs) * next_fast[ix];
        }
    }
    return 0;
}

int ama10_core_dynamics_self_test(ama10_ocl_ctx_t *ctx, double *out_error,
                                  double *out_trace_rms, uint32_t *out_active) {
    enum { B = 2 };
    const size_t count[] = {
        B * AMA10_CORE_WIDTH, B * AMA10_CORE_QUERY, B * AMA10_CORE_NODES,
        B * AMA10_CORE_EDGES, B * AMA10_CORE_EDGES,
        AMA10_CORE_NODES * AMA10_CORE_WIDTH, AMA10_CORE_EDGES, AMA10_CORE_EDGES,
        AMA10_CORE_EDGES, AMA10_CORE_EDGES * AMA10_CORE_QUERY,
        2u * AMA10_CORE_NODES, AMA10_CORE_NODES,
        B * AMA10_CORE_NODES, B * AMA10_CORE_EDGES, B * AMA10_CORE_EDGES
    };
    ama10_core_dynamics_t dyn;
    ama10_core_graph_t graph;
    ama10_core_step_buffers_t b;
    ama10_cl_mem_t device[15] = {0};
    float *host[15] = {0};
    double max_error = 0.0, trace_sq = 0.0;
    uint32_t active = 0;
    int rc = -1;
    memset(&dyn, 0, sizeof(dyn)); memset(&b, 0, sizeof(b));
    if (!ctx || !ctx->initialized || !out_error || !out_trace_rms || !out_active ||
        ama10_core_graph_build(&graph) != 0 || ama10_core_dynamics_init(&dyn, ctx) != 0)
        goto cleanup;
    for (size_t k = 0; k < 15u; ++k) {
        host[k] = (float *)calloc(count[k], sizeof(float));
        device[k] = ama10_ocl_alloc(ctx, count[k] * sizeof(float));
        if (!host[k] || !device[k]) goto cleanup;
    }
    for (size_t i = 0; i < count[0]; ++i) host[0][i] = (float)((int)((i * 17u + 3u) % 31u) - 15) * 0.01f;
    for (size_t i = 0; i < count[1]; ++i) host[1][i] = (float)((int)((i * 7u + 1u) % 13u) - 6) * 0.1f;
    for (size_t i = 0; i < count[2]; ++i) host[2][i] = 0.02f + (float)((i * 13u) % 31u) * 0.003f;
    for (size_t i = 0; i < count[3]; ++i) host[3][i] = (float)((int)(i % 9u) - 4) * 0.001f;
    for (size_t i = 0; i < count[4]; ++i) host[4][i] = (float)((int)(i % 7u) - 3) * 0.001f;
    for (size_t i = 0; i < count[5]; ++i) host[5][i] = (float)((int)((i * 5u) % 17u) - 8) * 0.00015f;
    for (size_t i = 0; i < count[6]; ++i) host[6][i] = (float)((int)(i % 13u) - 6) * 0.03f;
    for (size_t i = 0; i < count[7]; ++i) host[7][i] = 0.08f + (float)(i % 5u) * 0.01f;
    for (size_t i = 0; i < count[8]; ++i) host[8][i] = 0.05f + (float)(i % 3u) * 0.01f;
    for (size_t i = 0; i < count[9]; ++i) host[9][i] = (float)((int)(i % 11u) - 5) * 0.0003f;
    for (uint32_t i = 0; i < AMA10_CORE_NODES; ++i) {
        host[10][i] = 2.0f;
        host[10][AMA10_CORE_NODES + i] = 4.5f;
        host[11][i] = 0.12f + (float)(i % 11u) * 0.004f;
    }
    for (size_t i = 0; i < 12u; ++i)
        if (ama10_ocl_h2d(ctx, device[i], 0, host[i], count[i] * sizeof(float)) != 0)
            goto cleanup;
    b.input = device[0]; b.query = device[1]; b.previous_activity = device[2];
    b.fast_trace = device[3]; b.slow_trace = device[4]; b.w_input = device[5];
    b.edge_base = device[6]; b.edge_fast_gain = device[7]; b.edge_slow_gain = device[8];
    b.edge_query = device[9]; b.time_constants = device[10]; b.threshold = device[11];
    b.next_activity = device[12]; b.next_fast_trace = device[13]; b.next_slow_trace = device[14];
    b.batch_size = B;
    if (ama10_core_dynamics_step(&dyn, &b) != 0 ||
        ama10_ocl_finish(ctx) != 0 ||
        ama10_ocl_d2h(ctx, host[12], device[12], 0, count[12] * sizeof(float)) != 0 ||
        ama10_ocl_d2h(ctx, host[13], device[13], 0, count[13] * sizeof(float)) != 0 ||
        ama10_ocl_d2h(ctx, host[14], device[14], 0, count[14] * sizeof(float)) != 0) goto cleanup;
    /* Recompute the reference after downloading device outputs into host slots. */
    {
        float *reference_activity = (float *)calloc(count[12], sizeof(float));
        float *reference_fast = (float *)calloc(count[13], sizeof(float));
        float *reference_slow = (float *)calloc(count[14], sizeof(float));
        if (!reference_activity || !reference_fast || !reference_slow) {
            free(reference_activity); free(reference_fast); free(reference_slow); goto cleanup;
        }
        if (core_cpu_step(&graph, B, host[0], host[1], host[2], host[3], host[4], host[5],
                host[6], host[7], host[8], host[9], host[10], host[11],
                reference_activity, reference_fast, reference_slow) != 0) {
            free(reference_activity); free(reference_fast); free(reference_slow); goto cleanup;
        }
        for (size_t i = 0; i < count[12]; ++i) {
            double e = fabs((double)host[12][i] - (double)reference_activity[i]);
            if (e > max_error) max_error = e;
            if (host[12][i] > 0.0f) active++;
        }
        for (size_t i = 0; i < count[13]; ++i) {
            double ef = (double)host[13][i] - (double)reference_fast[i];
            double es = (double)host[14][i] - (double)reference_slow[i];
            double e = fmax(fabs(ef), fabs(es));
            if (e > max_error) max_error = e;
            trace_sq += (double)host[13][i] * host[13][i] +
                        (double)host[14][i] * host[14][i];
        }
        free(reference_activity); free(reference_fast); free(reference_slow);
    }
    if (active == 0u || max_error > 5e-5) goto cleanup;
    *out_error = max_error;
    *out_trace_rms = sqrt(trace_sq / (2.0 * (double)count[13]));
    *out_active = active;
    rc = 0;
cleanup:
    for (size_t i = 0; i < 15u; ++i) {
        if (device[i]) ama10_ocl_free(ctx, &device[i], count[i] * sizeof(float));
        free(host[i]);
    }
    ama10_core_dynamics_destroy(&dyn);
    return rc;
}

static int core_write(FILE *fp, ama10_sha256_ctx_t *hash, const void *data, size_t bytes) {
    if (!fp || (!data && bytes) || fwrite(data, 1u, bytes, fp) != bytes) return -1;
    if (hash) ama10_sha256_update(hash, data, bytes);
    return 0;
}

static int core_path_suffix(const char *path, const char *suffix) {
    size_t n, m;
    if (!path || !suffix) return 0;
    n = strlen(path); m = strlen(suffix);
    return n >= m && memcmp(path + n - m, suffix, m) == 0;
}

static void core_encode_header(const ama10_core_manifest_t *m, uint64_t seed,
                               uint8_t header[AMA10_CORE_HEADER_BYTES]) {
    memset(header, 0, AMA10_CORE_HEADER_BYTES);
    memcpy(header, "AMU5", 4u);
    put_u32le(header + 4, AMA10_CORE_FORMAT_VERSION);
    put_u32le(header + 8, AMA10_CORE_ARCH_SCHEMA);
    put_u32le(header + 12, m->tensor_count);
    put_u32le(header + 16, AMA10_CORE_HEADER_BYTES);
    put_u32le(header + 20, AMA10_CORE_ENTRY_BYTES);
    put_u32le(header + 24, AMA10_CORE_WIDTH);
    put_u32le(header + 28, AMA10_CORE_NODES);
    put_u32le(header + 32, AMA10_CORE_EDGES);
    put_u32le(header + 36, AMA10_CORE_LAYERS);
    put_u32le(header + 40, AMA10_CORE_FFN);
    put_u32le(header + 44, AMA10_CORE_QUERY);
    put_u32le(header + 48, AMA10_CORE_VOCAB);
    put_u32le(header + 52, AMA10_CORE_GLOBAL_TENSORS);
    put_u32le(header + 56, AMA10_CORE_LAYER_TENSORS);
    put_u32le(header + 60, AMA10_CORE_DTYPE_BF16);
    put_u64le(header + 64, m->parameter_count);
    put_u64le(header + 72, m->payload_bytes);
    put_u64le(header + 80, m->metadata_bytes);
    put_u64le(header + 88, m->file_bytes);
    memcpy(header + 96, m->topology_sha256, 32u);
    memcpy(header + 128, m->table_sha256, 32u);
    put_u64le(header + 160, seed);
}

static uint32_t core_rng_next(uint32_t *state) {
    uint32_t x = *state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x;
    return x;
}

static uint16_t core_float_to_bf16(float value) {
    uint32_t bits;
    memcpy(&bits, &value, sizeof(bits));
    bits += UINT32_C(0x7fff) + ((bits >> 16) & 1u);
    return (uint16_t)(bits >> 16);
}

static float core_uniform(uint32_t *state, float scale) {
    uint32_t x = core_rng_next(state);
    float unit = (float)(x >> 8) * (1.0f / 16777215.0f);
    return (2.0f * unit - 1.0f) * scale;
}

static float core_tensor_init_value(const ama10_core_tensor_desc_t *d,
                                    uint64_t index, uint32_t *state) {
    float scale = 0.02f;
    uint32_t fan_in = AMA10_CORE_WIDTH, fan_out = AMA10_CORE_WIDTH;
    if (d->tensor_id >= AMA10_CORE_T_LAYER_BASE) {
        uint32_t group = (d->tensor_id - AMA10_CORE_T_LAYER_BASE) % 16u;
        if (group == AMA10_CORE_L_WIN || group == AMA10_CORE_L_WOUT) {
            fan_in = AMA10_CORE_WIDTH; fan_out = AMA10_CORE_NODES;
        } else if (group == AMA10_CORE_L_FFN_UP) {
            fan_in = AMA10_CORE_WIDTH; fan_out = AMA10_CORE_FFN;
        } else if (group == AMA10_CORE_L_FFN_DOWN) {
            fan_in = AMA10_CORE_FFN; fan_out = AMA10_CORE_WIDTH;
        } else if (group == AMA10_CORE_L_EDGE_QUERY) {
            fan_in = AMA10_CORE_QUERY; fan_out = AMA10_CORE_EDGES;
        }
        if (group == AMA10_CORE_L_THRESHOLD) return 0.18f + core_uniform(state, 0.01f);
        if (group == AMA10_CORE_L_TIME_CONSTANTS) {
            return index < AMA10_CORE_NODES ? 2.0f + core_uniform(state, 0.05f) :
                                               4.5f + core_uniform(state, 0.05f);
        }
        if (group == AMA10_CORE_L_EDGE_BASE) return core_uniform(state, 0.15f);
        if (group == AMA10_CORE_L_EDGE_FAST || group == AMA10_CORE_L_EDGE_SLOW)
            return core_uniform(state, 0.10f);
    } else if (d->tensor_id == AMA10_CORE_T_TOKEN_EMBED) {
        fan_in = AMA10_CORE_WIDTH; fan_out = AMA10_CORE_VOCAB;
    } else if (d->tensor_id == AMA10_CORE_T_IMAGE_STEM) {
        fan_in = 192u; fan_out = AMA10_CORE_WIDTH;
    } else if (d->tensor_id == AMA10_CORE_T_AUDIO_STEM) {
        fan_in = 80u; fan_out = AMA10_CORE_WIDTH;
    } else if (d->tensor_id == AMA10_CORE_T_PHYSICAL_STEM) {
        fan_in = AMA10_CORE_PHYSICAL_INPUTS; fan_out = AMA10_CORE_WIDTH;
    } else if (d->tensor_id == AMA10_CORE_T_POSITION_BASIS) {
        fan_in = AMA10_CORE_POSITION_BASIS_WIDTH;
        fan_out = AMA10_CORE_WIDTH;
    } else if (d->tensor_id == AMA10_CORE_T_MODALITY_EMBED) {
        fan_in = 4u; fan_out = AMA10_CORE_WIDTH;
    } else if (d->tensor_id == AMA10_CORE_T_QUERY_EMBED) {
        fan_in = AMA10_CORE_QUERY; fan_out = AMA10_CORE_WIDTH;
    } else if (d->tensor_id == AMA10_CORE_T_PREDICTOR) {
        fan_in = AMA10_CORE_WIDTH; fan_out = AMA10_CORE_WIDTH;
    } else if (d->tensor_id == AMA10_CORE_T_IMAGE_FLOW) {
        fan_in = AMA10_CORE_WIDTH; fan_out = 192u;
    } else if (d->tensor_id == AMA10_CORE_T_AUDIO_OUTPUT) {
        fan_in = AMA10_CORE_WIDTH; fan_out = 80u;
    } else if (d->tensor_id == AMA10_CORE_T_PHYSICAL_OUTPUT) {
        fan_in = AMA10_CORE_WIDTH; fan_out = AMA10_CORE_PHYSICAL_TARGETS;
    } else if (d->tensor_id == AMA10_CORE_T_AUDIO_SPECTRUM) {
        fan_in = AMA10_CORE_WIDTH; fan_out = AMA10_CORE_AUDIO_SPECTRUM_WIDTH;
    } else if (d->tensor_id == AMA10_CORE_T_HORIZON_EMBED) {
        fan_in = 16u; fan_out = AMA10_CORE_WIDTH;
    } else if (d->tensor_id == AMA10_CORE_T_DYNAMIC_ROUTER_INPUT) {
        fan_in = AMA10_CORE_ROUTER_INPUT_WIDTH;
        fan_out = AMA10_CORE_ROUTER_HIDDEN;
    } else if (d->tensor_id == AMA10_CORE_T_DYNAMIC_ROUTER_HIDDEN_BIAS ||
               d->tensor_id == AMA10_CORE_T_DYNAMIC_ROUTER_MODALITY_BIAS ||
               d->tensor_id == AMA10_CORE_T_TEXT_DECODER_BIAS ||
               d->tensor_id == AMA10_CORE_T_TEXT_DECODER_OUTPUT_BIAS) {
        return 0.0f;
    } else if (d->tensor_id == AMA10_CORE_T_DYNAMIC_ROUTER_MODALITY) {
        fan_in = AMA10_CORE_ROUTER_HIDDEN; fan_out = 4u;
    } else if (d->tensor_id == AMA10_CORE_T_PREDICTIVE_DECAY) {
        return index < AMA10_CORE_WIDTH ? 0.0f : 4.0f;
    } else if (d->tensor_id == AMA10_CORE_T_TEXT_DECODER_CONTEXT) {
        fan_in = AMA10_CORE_WIDTH; fan_out = AMA10_CORE_TEXT_DECODER_HIDDEN;
    } else if (d->tensor_id == AMA10_CORE_T_TEXT_DECODER_HISTORY) {
        fan_in = AMA10_CORE_VOCAB; fan_out = AMA10_CORE_TEXT_DECODER_HIDDEN;
    } else if (d->tensor_id == AMA10_CORE_T_TEXT_DECODER_HISTORY_GAIN) {
        return 1.0f / sqrtf((float)AMA10_CORE_TEXT_DECODER_HISTORY);
    } else if (d->tensor_id == AMA10_CORE_T_TEXT_DECODER_OUTPUT) {
        fan_in = AMA10_CORE_TEXT_DECODER_HIDDEN; fan_out = AMA10_CORE_VOCAB;
    } else if (d->tensor_id == AMA10_CORE_T_DYNAMIC_CELL_SCAN_DECAY) {
        return 1.734601f; /* sigmoid(logit) = 0.85 */
    } else if (d->tensor_id == AMA10_CORE_T_DYNAMIC_CELL_SCAN_RESIDUAL) {
        return 0.1f;
    } else if (d->tensor_id == AMA10_CORE_T_DYNAMIC_MEMORY_QUERY ||
               d->tensor_id == AMA10_CORE_T_DYNAMIC_MEMORY_KEY ||
               d->tensor_id == AMA10_CORE_T_DYNAMIC_MEMORY_VALUE) {
        fan_in = AMA10_CORE_WIDTH; fan_out = 128u;
    } else if (d->tensor_id == AMA10_CORE_T_DYNAMIC_MEMORY_OUTPUT) {
        fan_in = 128u; fan_out = AMA10_CORE_WIDTH;
    } else if (d->tensor_id == AMA10_CORE_T_DYNAMIC_MEMORY_MERGE_DECAY) {
        return 0.0f; /* sigmoid(logit) = 0.5 */
    }
    scale = sqrtf(6.0f / (float)(fan_in + fan_out));
    return core_uniform(state, scale);
}

static int core_init_seed_for_tensor(const ama10_core_tensor_desc_t *d,
                                     uint64_t seed, uint32_t *out) {
    uint64_t mixed;
    if (!d || !out) return -1;
    mixed = seed ^ ((uint64_t)d->tensor_id << 32) ^ (uint64_t)d->layer * UINT64_C(0x9e3779b97f4a7c15);
    *out = (uint32_t)(mixed ^ (mixed >> 32));
    if (*out == 0u) *out = UINT32_C(0x6d2b79f5);
    return 0;
}

int ama10_core_checkpoint_create(const char *path, uint64_t seed) {
    ama10_core_manifest_t manifest;
    uint8_t header[AMA10_CORE_HEADER_BYTES];
    uint8_t table[(size_t)AMA10_CORE_TENSOR_COUNT * AMA10_CORE_ENTRY_BYTES];
    uint8_t footer[32], bytes[16384];
    char tmp[4096];
    FILE *fp = NULL;
    ama10_sha256_ctx_t hash;
    int rc = -1;
    if (!path || !core_path_suffix(path, ".ama") || strlen(path) >= sizeof(tmp) - 5u)
        return -1;
    fp = fopen(path, "rb");
    if (fp) { fclose(fp); return -2; }
    if (snprintf(tmp, sizeof(tmp), "%s.tmp", path) < 0 || strlen(tmp) >= sizeof(tmp)) return -3;
    fp = fopen(tmp, "wbx");
    if (!fp) return -4;
    if (ama10_core_manifest_build(&manifest) != 0 ||
        ama10_core_manifest_encode_table(&manifest, table, sizeof(table)) != 0) goto cleanup;
    core_encode_header(&manifest, seed, header);
    ama10_sha256_init(&hash);
    if (core_write(fp, &hash, header, sizeof(header)) != 0 ||
        core_write(fp, &hash, table, sizeof(table)) != 0) goto cleanup;
    for (uint32_t ti = 0; ti < manifest.tensor_count; ++ti) {
        const ama10_core_tensor_desc_t *d = &manifest.tensors[ti];
        uint64_t cursor = 0;
        uint32_t rng;
        if (core_init_seed_for_tensor(d, seed, &rng) != 0) goto cleanup;
        while (cursor < d->elements) {
            size_t n = (size_t)((d->elements - cursor) < 8192u ? d->elements - cursor : 8192u);
            for (size_t j = 0; j < n; ++j) {
                uint16_t bf16 = core_float_to_bf16(
                    core_tensor_init_value(d, cursor + j, &rng));
                bytes[j * 2u] = (uint8_t)bf16;
                bytes[j * 2u + 1u] = (uint8_t)(bf16 >> 8);
            }
            size_t nbytes = n * 2u;
            if (core_write(fp, &hash, bytes, nbytes) != 0) goto cleanup;
            cursor += n;
        }
    }
    ama10_sha256_final(&hash, footer);
    if (fwrite(footer, 1u, sizeof(footer), fp) != sizeof(footer) || fflush(fp) != 0) goto cleanup;
    if (fclose(fp) != 0) { fp = NULL; goto cleanup; }
    fp = NULL;
    if (rename(tmp, path) != 0) goto cleanup;
    rc = 0;
cleanup:
    if (fp) fclose(fp);
    if (rc != 0) remove(tmp);
    return rc;
}

int ama10_core_checkpoint_verify(const char *path, uint64_t *out_seed,
                                ama10_core_manifest_t *out_manifest) {
    ama10_core_manifest_t manifest;
    uint8_t header[AMA10_CORE_HEADER_BYTES], expected_header[AMA10_CORE_HEADER_BYTES];
    uint8_t table[(size_t)AMA10_CORE_TENSOR_COUNT * AMA10_CORE_ENTRY_BYTES];
    uint8_t expected_table[(size_t)AMA10_CORE_TENSOR_COUNT * AMA10_CORE_ENTRY_BYTES];
    uint8_t buffer[65536], footer[32], digest[32];
    FILE *fp = NULL;
    long end;
    uint64_t remaining;
    ama10_sha256_ctx_t hash;
    int rc = -1;
    if (!path || !core_path_suffix(path, ".ama") || !out_seed || !out_manifest) return -1;
    fp = fopen(path, "rb");
    if (!fp) return -2;
    if (fseek(fp, 0, SEEK_END) != 0 || (end = ftell(fp)) < 0 ||
        (uint64_t)end != AMA10_CORE_FILE_BYTES || fseek(fp, 0, SEEK_SET) != 0 ||
        fread(header, 1u, sizeof(header), fp) != sizeof(header) ||
        fread(table, 1u, sizeof(table), fp) != sizeof(table) ||
        ama10_core_manifest_build(&manifest) != 0 ||
        ama10_core_manifest_encode_table(&manifest, expected_table, sizeof(expected_table)) != 0)
        goto cleanup;
    uint64_t seed = 0;
    for (unsigned i = 0; i < 8u; ++i) seed |= (uint64_t)header[160u + i] << (i * 8u);
    core_encode_header(&manifest, seed, expected_header);
    if (memcmp(header, expected_header, sizeof(header)) != 0 ||
        memcmp(table, expected_table, sizeof(table)) != 0) goto cleanup;
    ama10_sha256_init(&hash);
    ama10_sha256_update(&hash, header, sizeof(header));
    ama10_sha256_update(&hash, table, sizeof(table));
    remaining = manifest.payload_bytes;
    while (remaining > 0u) {
        size_t n = (size_t)(remaining < sizeof(buffer) ? remaining : sizeof(buffer));
        if (fread(buffer, 1u, n, fp) != n) goto cleanup;
        ama10_sha256_update(&hash, buffer, n);
        remaining -= n;
    }
    if (fread(footer, 1u, sizeof(footer), fp) != sizeof(footer)) goto cleanup;
    ama10_sha256_final(&hash, digest);
    if (memcmp(footer, digest, sizeof(footer)) != 0) goto cleanup;
    if (fclose(fp) != 0) { fp = NULL; goto cleanup; }
    fp = NULL;
    *out_seed = seed;
    *out_manifest = manifest;
    rc = 0;
cleanup:
    if (fp) fclose(fp);
    return rc;
}
