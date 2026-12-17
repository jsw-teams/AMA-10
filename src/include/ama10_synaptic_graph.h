#ifndef AMA10_SYNAPTIC_GRAPH_H
#define AMA10_SYNAPTIC_GRAPH_H

#include "ama10_ocl_kernels.h"

#include <stdint.h>

#define AMA10_SYN_CIRCUITS 12
#define AMA10_SYN_MICRO_PER_CIRCUIT 4
#define AMA10_SYN_NEURONS_PER_MICRO 16
#define AMA10_SYN_NEURONS (AMA10_SYN_CIRCUITS * AMA10_SYN_MICRO_PER_CIRCUIT * AMA10_SYN_NEURONS_PER_MICRO)
#define AMA10_SYN_MICRO_HUBS (AMA10_SYN_CIRCUITS * AMA10_SYN_MICRO_PER_CIRCUIT)
#define AMA10_SYN_NODES (AMA10_SYN_NEURONS + AMA10_SYN_MICRO_HUBS + AMA10_SYN_CIRCUITS)
#define AMA10_SYN_EDGES 4836

typedef struct {
    int32_t *source;
    int32_t *target;
    int32_t *incoming_offsets;
    int32_t *incoming_edges;
    int32_t edge_count;
    int32_t node_count;
} ama10_synaptic_graph_t;

int ama10_synaptic_graph_build(ama10_synaptic_graph_t *graph);
void ama10_synaptic_graph_destroy(ama10_synaptic_graph_t *graph);

int ama10_synaptic_graph_self_test(
    ama10_ocl_ctx_t *ctx,
    ama10_ocl_kernels_t *kernels,
    double *out_trace_max_error,
    double *out_readout_max_error);

#endif
