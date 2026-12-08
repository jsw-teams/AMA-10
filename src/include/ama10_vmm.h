/*
 * AMA-10 Pure C11 CUDA VMM Virtual Memory Stitching + ggml_gallocr Static Arena
 * Implements GMLake (ASPLOS'24), vAttention (ASPLOS'25), and ggml_gallocr (llama.cpp):
 *   - Contiguous virtual address space backed by 2 MB physical CUDA VMM pages
 *   - Demand-grow & deterministic physical page shrink/release (ZERO caching bloat!)
 *   - Topological liveness-aliasing static graph arena planner (ZERO runtime malloc!)
 */
#ifndef AMA10_VMM_H
#define AMA10_VMM_H

#include "ama10_cuda.h"
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define AMA10_VMM_MAX_PAGES 2048  /* Up to 4 GB of 2MB pages per VMM arena */

typedef struct {
    int device_id;
    size_t granularity;
    size_t va_capacity;
    size_t mapped_bytes;
    size_t used_bytes;
    CUdeviceptr va_base;
    int num_pages;
    CUmemGenericAllocationHandle page_handles[AMA10_VMM_MAX_PAGES];
    size_t page_sizes[AMA10_VMM_MAX_PAGES];
    /* PART 7.5 EwokOS-inspired Resource Lifecycle: Release(b) = (owner_count == 0) && (pending_events == 0) */
    int owner_count;
    int pending_events;
} ama10_vmm_arena_t;

/* Resource ownership & async event pinning (PART 7.5) */
void ama10_vmm_pin(ama10_vmm_arena_t *a);
void ama10_vmm_unpin(ama10_vmm_arena_t *a);
void ama10_vmm_event_begin(ama10_vmm_arena_t *a);
void ama10_vmm_event_end(ama10_vmm_arena_t *a);
int  ama10_vmm_can_release(const ama10_vmm_arena_t *a);

/* Reserve virtual address range (0 physical VRAM until committed!) */
int ama10_vmm_arena_init(ama10_vmm_arena_t *a, int device_id, size_t max_va_bytes);

/* Commit enough 2MB physical pages to reach target_bytes (contiguous VA!) */
int ama10_vmm_arena_commit(ama10_vmm_arena_t *a, size_t target_bytes);

/* Sub-allocate aligned slice inside the VMM arena (0 runtime cudaMalloc!) */
CUdeviceptr ama10_vmm_arena_alloc(ama10_vmm_arena_t *a, size_t nbytes, size_t align);

/* Reset bump offset to 0 (instant reuse for next step/graph!) */
void ama10_vmm_arena_reset(ama10_vmm_arena_t *a);

/* Physically UNMAP & RELEASE excess 2MB pages above keep_bytes back to NVIDIA driver! */
int ama10_vmm_arena_shrink(ama10_vmm_arena_t *a, size_t keep_bytes);

/* Destroy entire VMM arena (unmap + release all physical pages + free VA) */
void ama10_vmm_arena_destroy(ama10_vmm_arena_t *a);

/* External declaration of ggml_gallocr-style static liveness-aliasing graph planner in ama10_kernels.c */
uint64_t ama10_arena_plan_graph(
    int n_tensors,
    const uint64_t *sizes,
    const int32_t *first_op,
    const int32_t *last_op,
    uint64_t align_bytes,
    uint64_t *out_offsets
);

#ifdef __cplusplus
}
#endif

#endif /* AMA10_VMM_H */
