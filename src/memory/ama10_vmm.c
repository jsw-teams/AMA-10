/*
 * AMA-10 Pure C11 CUDA VMM 2MB Physical Page Stitching Arena Implementation
 * (GMLake ASPLOS'24 + vAttention ASPLOS'25 + ggml_gallocr)
 */
#include "ama10_vmm.h"
#include <stdio.h>
#include <string.h>

static size_t align_up(size_t val, size_t gran) {
    return ((val + gran - 1) / gran) * gran;
}

int ama10_vmm_arena_init(ama10_vmm_arena_t *a, int device_id, size_t max_va_bytes) {
    memset(a, 0, sizeof(*a));
    a->device_id = device_id;
    a->granularity = ama10_cuda_vmm_granularity(device_id);
    a->va_capacity = align_up(max_va_bytes, a->granularity);
    if (ama10_cuda_vmm_reserve(&a->va_base, a->va_capacity, a->granularity) != 0) {
        fprintf(stderr, "[AMA10-VMM] Failed to reserve VA %zu MB\n", a->va_capacity / (1024 * 1024));
        return -1;
    }
    return 0;
}

int ama10_vmm_arena_commit(ama10_vmm_arena_t *a, size_t target_bytes) {
    size_t want = align_up(target_bytes, a->granularity);
    if (want > a->va_capacity) {
        fprintf(stderr, "[AMA10-VMM] Requested %zu MB exceeds VA cap %zu MB\n",
                want / (1024 * 1024), a->va_capacity / (1024 * 1024));
        return -1;
    }
    /* Map new physical chunks on demand (e.g. 2MB pages stitched contiguously in VA) */
    while (a->mapped_bytes < want) {
        if (a->num_pages >= AMA10_VMM_MAX_PAGES) return -2;
        size_t chunk = a->granularity;
        /* Coalesce larger initial commits into 8MB chunks for fast startup while keeping fine shrink */
        size_t rem = want - a->mapped_bytes;
        if (rem >= 4 * a->granularity && (a->num_pages + 4) < AMA10_VMM_MAX_PAGES) {
            chunk = 4 * a->granularity;
        }
        CUmemGenericAllocationHandle h = 0;
        if (ama10_cuda_vmm_create_phys(&h, chunk, a->device_id) != 0) {
            return -3;
        }
        CUdeviceptr va_pos = a->va_base + a->mapped_bytes;
        if (ama10_cuda_vmm_map(va_pos, chunk, h, a->device_id) != 0) {
            ama10_cuda_vmm_release_phys(h);
            return -4;
        }
        a->page_handles[a->num_pages] = h;
        a->page_sizes[a->num_pages] = chunk;
        a->num_pages++;
        a->mapped_bytes += chunk;
    }
    return 0;
}

CUdeviceptr ama10_vmm_arena_alloc(ama10_vmm_arena_t *a, size_t nbytes, size_t align) {
    if (align == 0) align = 256;
    size_t off = align_up(a->used_bytes, align);
    size_t end = off + nbytes;
    if (end > a->mapped_bytes) {
        if (ama10_vmm_arena_commit(a, end) != 0) return 0;
    }
    a->used_bytes = end;
    return a->va_base + off;
}

void ama10_vmm_arena_reset(ama10_vmm_arena_t *a) {
    a->used_bytes = 0;
}

void ama10_vmm_pin(ama10_vmm_arena_t *a) {
    if (a) a->owner_count++;
}

void ama10_vmm_unpin(ama10_vmm_arena_t *a) {
    if (a && a->owner_count > 0) a->owner_count--;
}

void ama10_vmm_event_begin(ama10_vmm_arena_t *a) {
    if (a) a->pending_events++;
}

void ama10_vmm_event_end(ama10_vmm_arena_t *a) {
    if (a && a->pending_events > 0) a->pending_events--;
}

int ama10_vmm_can_release(const ama10_vmm_arena_t *a) {
    if (!a) return 1;
    return (a->owner_count == 0) && (a->pending_events == 0);
}

int ama10_vmm_arena_shrink(ama10_vmm_arena_t *a, size_t keep_bytes) {
    if (!ama10_vmm_can_release(a)) return -10; /* Refuse physical unmap while pinned or pending async events! */
    size_t keep = align_up(keep_bytes, a->granularity);
    if (keep < a->used_bytes) keep = align_up(a->used_bytes, a->granularity);
    while (a->num_pages > 0) {
        size_t last_sz = a->page_sizes[a->num_pages - 1];
        if (a->mapped_bytes - last_sz < keep) break;
        size_t new_end = a->mapped_bytes - last_sz;
        ama10_cuda_vmm_unmap(a->va_base + new_end, last_sz);
        ama10_cuda_vmm_release_phys(a->page_handles[a->num_pages - 1]);
        a->num_pages--;
        a->mapped_bytes = new_end;
    }
    return 0;
}

void ama10_vmm_arena_destroy(ama10_vmm_arena_t *a) {
    if (!a || !a->va_base) return;
    a->used_bytes = 0;
    ama10_vmm_arena_shrink(a, 0);
    ama10_cuda_vmm_free_va(a->va_base, a->va_capacity);
    memset(a, 0, sizeof(*a));
}
