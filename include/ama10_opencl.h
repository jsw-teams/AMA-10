#ifndef AMA10_OPENCL_H
#define AMA10_OPENCL_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * AMA-10 Zero-SDK Pure-C11 Dynamic OpenCL GPU Backend
 * Dynamically loads OpenCL.dll (Windows) / libOpenCL.so (Linux) at runtime,
 * automatically targets NVIDIA RTX 4050 (or specified platform/device), and
 * compiles tiled 16x16 shared-local-memory SGEMM kernels for forward/backward/Muon.
 */

typedef struct {
    int      available;
    int      enabled;
    int      platform_idx;
    int      device_idx;
    char     platform_name[128];
    char     device_name[128];
    uint32_t compute_units;
    uint64_t global_mem_bytes;
    uint64_t local_mem_bytes;
    uint64_t gpu_calls;
    uint64_t vram_cache_hits;
    double   gpu_flops;
} AMA10OpenCLInfo;

/* Initialize OpenCL backend on target platform/device (-1,-1 = auto-select discrete NVIDIA/AMD GPU).
   Returns 0 on success, non-zero if unavailable (clean CPU fallback). */
int  ama10_ocl_init(int platform_idx, int device_idx);
void ama10_ocl_shutdown(void);

int  ama10_ocl_is_enabled(void);
void ama10_ocl_set_enabled(int enabled);
void ama10_ocl_invalidate_weights(void); /* Call after optimizer step to refresh VRAM weight cache */
void ama10_ocl_core_set_accum_flags(int zero_on_entry, int flush_to_host); /* VRAM-resident grad accum */
AMA10OpenCLInfo ama10_ocl_get_info(void);

/* GPU-accelerated Linear Forward/Backward (thread-safe, persistent device scratch buffers):
   Y[T, out] = X[T, in] @ W[out, in]^T + b[out]
   Returns 0 if executed on GPU, non-zero to fall back to CPU. */
int ama10_ocl_linear_forward(float *y, const float *x, const float *w, const float *b,
                             int T, int in_dim, int out_dim);

int ama10_ocl_linear_backward_dx(float *dx, const float *dy, const float *w,
                                 int T, int in_dim, int out_dim);

int ama10_ocl_linear_backward_dw(float *dw, const float *dy, const float *x,
                                 int T, int in_dim, int out_dim);

int ama10_ocl_linear_backward_both(float *dx, float *dw, const float *dy,
                                   const float *x, const float *w,
                                   int T, int in_dim, int out_dim);

/* GPU-accelerated VRAM-Resident Ragged-Batched Gated DeltaNet Forward & Backward.
   state_key identifies the layer cache slot (keeps S_t states 100% resident in RTX 4050 VRAM,
   avoiding all PCIe traffic for S_t). Returns 0 if executed on GPU, non-zero for CPU fallback. */
int ama10_ocl_gdn_batched_forward(const void *state_key,
                                  const float *q_norm, const float *k_norm, const float *v,
                                  const float *a_sig, const float *b_sig,
                                  float *gdn_u, float *mix_out,
                                  const int *M_list, const int *M_offsets,
                                  int B, int M_total, int H, int hd);

int ama10_ocl_gdn_batched_backward(const void *state_key,
                                   const float *q_norm, const float *k_norm, const float *v,
                                   const float *a_sig, const float *b_sig,
                                   const float *gdn_u, const float *dmix_out,
                                   float *dq_norm, float *dk_norm, float *dv,
                                   float *da_pre, float *db_pre,
                                   const int *M_list, const int *M_offsets,
                                   int B, int M_total, int H, int hd);

/* GPU-accelerated VRAM-Resident Quintic Newton-Schulz orthogonalization for Muon optimizer.
   Assumes R <= C and W[R, C] is already Frobenius-normalized. Returns 0 if executed on GPU. */
int ama10_ocl_newton_schulz_5(float *W, int R, int C, int steps);

/* Self-test: validates RTX 4050 OpenCL SGEMM numerical parity vs CPU and reports GFLOP/s */
int ama10_ocl_self_test(double *out_gflops, float *out_max_err);

#ifdef __cplusplus
}
#endif

#endif /* AMA10_OPENCL_H */
