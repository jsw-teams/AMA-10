/*
 * AMA-10 Pure C11 OpenCL 1.2/3.0 Compute Backend Header (PART 11)
 * Zero OpenCL SDK headers required: dynamically loads OpenCL.dll / libOpenCL.so.
 * Supports NVIDIA RTX, Intel Iris Xe, AMD, and CPU OpenCL devices with
 * runtime extension detection (fp16, subgroups, local_mem, max_wg).
 */
#ifndef AMA10_OPENCL_H
#define AMA10_OPENCL_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef void *ama10_cl_mem_t;

typedef struct {
    int platform_idx;
    int device_idx;
    char platform_name[128];
    char device_name[128];
    char device_version[128];
    char driver_version[128];
    uint32_t compute_units;
    uint32_t max_clock_mhz;
    size_t max_wg_size;
    uint64_t global_mem_bytes;
    uint64_t local_mem_bytes;
    int is_gpu;
    int has_fp16;
    int has_subgroups;
    int has_int64_atomics;
    int has_float_atomics;
} ama10_ocl_device_info_t;

typedef struct {
    ama10_ocl_device_info_t info;
    void *platform;
    void *device;
    void *context;
    void *queue;
    void *program;
    void *k_rmsnorm_fwd;
    void *k_silu_mul_fwd;
    void *k_rope_fwd;
    void *k_sgemm_nt;
    void *k_attn_fwd;
    void *k_add_residual;
    void *k_f32_to_f16;
    void *k_hgemm_nt;
    int initialized;
} ama10_ocl_ctx_t;

/* Enumerate all available OpenCL devices (returns count written, up to max_devs) */
int ama10_ocl_list_devices(ama10_ocl_device_info_t *out_devs, int max_devs);

/* Initialize OpenCL context, queue, and compile AMA-10 OpenCL C 1.2 kernels on target (platform, device) */
int ama10_ocl_init(ama10_ocl_ctx_t *ctx, int platform_idx, int device_idx);
void ama10_ocl_destroy(ama10_ocl_ctx_t *ctx);

/* Buffer management & synchronous host/device transfer */
ama10_cl_mem_t ama10_ocl_alloc(ama10_ocl_ctx_t *ctx, size_t nbytes);
void ama10_ocl_free(ama10_cl_mem_t buf);
int ama10_ocl_h2d(ama10_ocl_ctx_t *ctx, ama10_cl_mem_t dst, const void *src, size_t nbytes);
int ama10_ocl_d2h(ama10_ocl_ctx_t *ctx, void *dst, ama10_cl_mem_t src, size_t nbytes);
int ama10_ocl_finish(ama10_ocl_ctx_t *ctx);

/* Core AMA-10 OpenCL Transformer Operators (exact numerical parity with CUDA kernels!) */
int ama10_ocl_rmsnorm_fwd(ama10_ocl_ctx_t *ctx, ama10_cl_mem_t x, ama10_cl_mem_t w, ama10_cl_mem_t y, ama10_cl_mem_t rstd, int BT, int D, float eps);
int ama10_ocl_silu_mul_fwd(ama10_ocl_ctx_t *ctx, ama10_cl_mem_t g, ama10_cl_mem_t u, ama10_cl_mem_t out, int n);
int ama10_ocl_rope_fwd(ama10_ocl_ctx_t *ctx, ama10_cl_mem_t q, ama10_cl_mem_t k, int B, int T, int Hq, int Hk, int Dh, int is_nope, int pos_offset);
/* C[M, N] = A[M, K] @ B[N, K]^T (row-major, local-memory tiled + 4x4 register blocked!) */
int ama10_ocl_sgemm_nt(ama10_ocl_ctx_t *ctx, ama10_cl_mem_t A, ama10_cl_mem_t B, ama10_cl_mem_t C, int M, int N, int K);
int ama10_ocl_attn_fwd(ama10_ocl_ctx_t *ctx, ama10_cl_mem_t q, ama10_cl_mem_t k, ama10_cl_mem_t v, ama10_cl_mem_t out, ama10_cl_mem_t lse, int B, int T, int Hq, int Hk, int Dh, int window);
int ama10_ocl_add_residual(ama10_ocl_ctx_t *ctx, ama10_cl_mem_t a, ama10_cl_mem_t b, ama10_cl_mem_t out, int n);
/* FP16 path (available when ctx->info.has_fp16 == 1, e.g., Intel Iris Xe): C_f32 = A_f16 @ B_f16^T */
int ama10_ocl_f32_to_f16(ama10_ocl_ctx_t *ctx, ama10_cl_mem_t src_f32, ama10_cl_mem_t dst_f16, int n);
int ama10_ocl_hgemm_nt(ama10_ocl_ctx_t *ctx, ama10_cl_mem_t A_f16, ama10_cl_mem_t B_f16, ama10_cl_mem_t C_f32, int M, int N, int K);

#ifdef __cplusplus
}
#endif

#endif /* AMA10_OPENCL_H */
