/*
 * AMA-10 100% Pure C11 Unified OpenCL 1.2/3.0 Compute & Memory Backend
 * - SINGLE compute backend for NVIDIA, AMD, Intel iGPU, OpenCL CPU & Edge devices
 * - ZERO CUDA Runtime, ZERO NVRTC, ZERO cuBLAS, ZERO CUDA VMM, ZERO OpenCL SDK headers
 * - Empirical Hardware Probing (NEVER trusts CL_DEVICE_EXTENSIONS strings alone!):
 *     actually compiles, runs & accuracy-verifies inline PTX BF16 MMA (sm_89 Tensor Cores),
 *     PTX warp-shuffle, INT8 DP4A, FP16 half4, subgroups, cooperative matrix & streaming BW!
 * - Automatic On-Disk OpenCL Program Binary Cache (runs/ocl_cache/<hash>.clbin)
 * - KUDA-inspired batched submission, deferred sync (CL_FALSE) & dual compute/transfer queues!
 */
#ifndef AMA10_OPENCL_H
#define AMA10_OPENCL_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef void *ama10_cl_mem_t;
typedef void *ama10_cl_program_t;
typedef void *ama10_cl_kernel_t;
typedef void *ama10_cl_event_t;

typedef struct {
    int platform_idx;
    int device_idx;
    char platform_name[128];
    char device_name[128];
    char device_version[128];
    char driver_version[128];
    uint32_t compute_units;
    uint32_t max_clock_mhz;
    uint32_t pref_vec_float;
    uint32_t mem_align_bytes;
    size_t   max_wg_size;
    uint64_t global_mem_bytes;
    uint64_t max_mem_alloc_bytes;
    uint64_t local_mem_bytes;
    int is_gpu;
    int is_cpu;
    int is_unified_mem;
    /* String-reported extensions (informational only; never solely trusted!) */
    int has_fp16;
    int has_subgroups;
    int has_int64_atomics;
    int has_float_atomics;
    int has_coop_matrix_ext;
    /* EMPIRICALLY VERIFIED hardware capabilities (compiled, executed & accuracy-checked!) */
    int verified_ptx_bf16_mma;   /* NVIDIA sm_80+/sm_89 mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 */
    int verified_ptx_shfl;       /* NVIDIA shfl.sync.bfly.b32 warp reduction */
    int verified_ptx_dp4a;       /* NVIDIA dp4a.s32.s32 INT8 dot4 acceleration */
    int verified_ptx_f32_atom;   /* NVIDIA red.global.add.f32 hardware FP32 atomic add (eliminates CAS stalls!) */
    int verified_ptx_ldmatrix;   /* NVIDIA sm_75+/sm_89 ldmatrix.sync.aligned.m8n8.x4 (.trans) warp shared loads */
    int verified_ptx_cp_async;   /* NVIDIA sm_80+/sm_89 cp.async.cg.shared.global 16B async DRAM->LDS pipeline */
    int verified_fp16;           /* Real cl_khr_fp16 half4 compute verified */
    int verified_subgroups;      /* Real cl_khr_subgroups sub_group_reduce_add verified */
    int verified_coop_matrix;    /* Real cl_khr_cooperative_matrix / Intel subgroup matrix verified */
    double probe_mma_err;        /* Measured numerical error vs CPU FP32 reference */
    double probe_peak_gflops;    /* Measured hardware peak GFLOP/s for Roofline analysis */
    double probe_bw_gbs;         /* Measured device memory bandwidth GB/s for Roofline analysis */
    /* Adaptive strategy */
    int gemm_tile_m;
    int gemm_tile_n;
    int gemm_tile_k;
    int default_wg_1d;
} ama10_ocl_device_info_t;

typedef struct {
    ama10_ocl_device_info_t info;
    void *platform;
    void *device;
    void *context;
    void *queue;            /* primary compute command queue */
    void *xfer_queue;       /* async transfer command queue */
    uint64_t identity;      /* unique process-local owner id; never a host pointer */
    uint64_t live_bytes;
    uint64_t peak_bytes;
    uint64_t alloc_count;
    int initialized;
} ama10_ocl_ctx_t;

int ama10_ocl_list_devices(ama10_ocl_device_info_t *out_devs, int max_devs);
int ama10_ocl_init(ama10_ocl_ctx_t *ctx, int platform_idx, int device_idx);
void ama10_ocl_destroy(ama10_ocl_ctx_t *ctx);

/* Empirical hardware capability probe (compiles, runs, verifies accuracy & Roofline BW!) */
void ama10_ocl_probe_capabilities(ama10_ocl_ctx_t *ctx);

/* Program compilation with automatic on-disk OpenCL Program Binary Cache (runs/ocl_cache/<hash>.clbin) */
int ama10_ocl_build_program(ama10_ocl_ctx_t *ctx, const char *src, const char *extra_opts, ama10_cl_program_t *out_prog);
int ama10_ocl_build_program_quiet(ama10_ocl_ctx_t *ctx, const char *src, const char *extra_opts, ama10_cl_program_t *out_prog);
void ama10_ocl_release_program(ama10_cl_program_t prog);
int ama10_ocl_create_kernel(ama10_cl_program_t prog, const char *name, ama10_cl_kernel_t *out_k);
void ama10_ocl_release_kernel(ama10_cl_kernel_t k);

int ama10_ocl_set_arg(ama10_cl_kernel_t k, uint32_t idx, size_t sz, const void *val);
int ama10_ocl_launch_1d(ama10_ocl_ctx_t *ctx, ama10_cl_kernel_t k, size_t global_x, size_t local_x);
int ama10_ocl_launch_2d(ama10_ocl_ctx_t *ctx, ama10_cl_kernel_t k, size_t gx, size_t gy, size_t lx, size_t ly);

ama10_cl_mem_t ama10_ocl_alloc(ama10_ocl_ctx_t *ctx, size_t nbytes);
ama10_cl_mem_t ama10_ocl_alloc_host_mapped(ama10_ocl_ctx_t *ctx, size_t nbytes);
void ama10_ocl_free(ama10_ocl_ctx_t *ctx, ama10_cl_mem_t *buf_ptr, size_t nbytes);
int ama10_ocl_mem_size(ama10_ocl_ctx_t *ctx, ama10_cl_mem_t mem, size_t *out_size,
                       int *out_cl_status);

int ama10_ocl_h2d(ama10_ocl_ctx_t *ctx, ama10_cl_mem_t dst, size_t dst_off, const void *src, size_t nbytes);
int ama10_ocl_d2h(ama10_ocl_ctx_t *ctx, void *dst, ama10_cl_mem_t src, size_t src_off, size_t nbytes);
/* KUDA-style deferred/non-blocking transfers on compute queue (zero intermediate pipeline stalls!) */
int ama10_ocl_h2d_noblock(ama10_ocl_ctx_t *ctx, ama10_cl_mem_t dst, size_t dst_off, const void *src, size_t nbytes);
int ama10_ocl_d2h_noblock(ama10_ocl_ctx_t *ctx, void *dst, ama10_cl_mem_t src, size_t src_off, size_t nbytes);
int ama10_ocl_h2d_async(ama10_ocl_ctx_t *ctx, ama10_cl_mem_t dst, size_t dst_off, const void *src, size_t nbytes);
int ama10_ocl_d2h_async(ama10_ocl_ctx_t *ctx, void *dst, ama10_cl_mem_t src, size_t src_off, size_t nbytes);
/* Same-compute-queue write with a completion event for host-owned staging memory. */
int ama10_ocl_h2d_compute_event(ama10_ocl_ctx_t *ctx, ama10_cl_mem_t dst, size_t dst_off,
                                const void *src, size_t nbytes, ama10_cl_event_t *out_ev,
                                int *out_cl_status);
int ama10_ocl_h2d_compute_status(ama10_ocl_ctx_t *ctx, ama10_cl_mem_t dst, size_t dst_off,
                                 const void *src, size_t nbytes, int *out_cl_status);
/* Wait for an event and return its CL_EVENT_COMMAND_EXECUTION_STATUS value. */
int ama10_ocl_event_wait_status(ama10_ocl_ctx_t *ctx, ama10_cl_event_t ev,
                                int *out_exec_status, int *out_wait_status, int *out_info_status);
int ama10_ocl_flush_status(ama10_ocl_ctx_t *ctx, int *out_cl_status);
int ama10_ocl_finish_status(ama10_ocl_ctx_t *ctx, int *out_cl_status);
/* Dual-queue event-synchronized async DMA (overlaps xfer_queue PCIe DMA with compute queue Tensor Cores!) */
int ama10_ocl_h2d_xfer_ev(ama10_ocl_ctx_t *ctx, ama10_cl_mem_t dst, size_t dst_off, const void *src, size_t nbytes, ama10_cl_event_t wait_ev, ama10_cl_event_t *out_ev);
int ama10_ocl_d2h_xfer_ev(ama10_ocl_ctx_t *ctx, void *dst, ama10_cl_mem_t src, size_t src_off, size_t nbytes, ama10_cl_event_t wait_ev, ama10_cl_event_t *out_ev);
int ama10_ocl_marker_compute(ama10_ocl_ctx_t *ctx, ama10_cl_event_t *out_ev);
int ama10_ocl_wait_compute(ama10_ocl_ctx_t *ctx, ama10_cl_event_t wait_ev);
void ama10_ocl_release_event(ama10_cl_event_t ev);
int ama10_ocl_flush_xfer(ama10_ocl_ctx_t *ctx);
int ama10_ocl_copy_d2d(ama10_ocl_ctx_t *ctx, ama10_cl_mem_t dst, size_t dst_off, ama10_cl_mem_t src, size_t src_off, size_t nbytes);
int ama10_ocl_zero(ama10_ocl_ctx_t *ctx, ama10_cl_mem_t dst, size_t dst_off, size_t nbytes);
void *ama10_ocl_map_rw(ama10_ocl_ctx_t *ctx, ama10_cl_mem_t buf, size_t nbytes);
int ama10_ocl_unmap(ama10_ocl_ctx_t *ctx, ama10_cl_mem_t buf, void *mapped_ptr);
int ama10_ocl_flush(ama10_ocl_ctx_t *ctx);
int ama10_ocl_finish(ama10_ocl_ctx_t *ctx);
int ama10_ocl_finish_xfer(ama10_ocl_ctx_t *ctx);

double   ama10_ocl_process_ram_mb(void);
double   ama10_ocl_system_free_ram_mb(void);
uint64_t ama10_ocl_process_disk_write_bytes(void);

#ifdef __cplusplus
}
#endif

#endif /* AMA10_OPENCL_H */
