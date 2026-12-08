/*
 * AMA-10 Pure C11 Dynamic CUDA 12 Driver + cuBLAS + NVRTC Runtime Header
 * Zero Python, Zero nvcc, Zero CUDA SDK link dependency:
 * Loads nvcuda.dll + cublas64_12.dll + nvrtc64_120_0.dll directly in C11.
 */
#ifndef AMA10_CUDA_H
#define AMA10_CUDA_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef int CUresult;
typedef uint64_t CUdeviceptr;
typedef int CUdevice;
typedef void *CUcontext;
typedef void *CUstream;
typedef void *CUmodule;
typedef void *CUfunction;
typedef void *CUmemoryPool;
typedef uint64_t CUmemGenericAllocationHandle;

typedef void *cublasHandle_t;
typedef int cublasStatus_t;
typedef void *nvrtcProgram;
typedef int nvrtcResult;

#define AMA10_CU_SUCCESS 0
#define AMA10_CUBLAS_OP_N 0
#define AMA10_CUBLAS_OP_T 1
#define AMA10_CUBLAS_TF32_TENSOR_OP_MATH 3

typedef struct {
    int type;
    int id;
} ama10_cu_mem_loc_t;

typedef struct {
    int type;
    int requestedHandleTypes;
    ama10_cu_mem_loc_t location;
    void *win32HandleMetaData;
    struct {
        unsigned char compressionType;
        unsigned char gpuDirectRDMACapable;
        unsigned short usage;
        unsigned char reserved[4];
    } allocFlags;
} ama10_cu_mem_prop_t;

typedef struct {
    ama10_cu_mem_loc_t location;
    int flags;
} ama10_cu_mem_access_t;

typedef struct {
    int initialized;
    int device_id;
    char device_name[128];
    int compute_major;
    int compute_minor;
    size_t total_vram_bytes;
    CUdevice cu_dev;
    CUcontext cu_ctx;
    CUstream stream;
    CUmemoryPool default_pool;
    cublasHandle_t cublas;
    int has_vmm;
    int has_cublas;
    int has_nvrtc;
} ama10_cuda_ctx_t;

/* Initialize CUDA 12 Driver + cuBLAS + NVRTC on GPU device_id */
int ama10_cuda_init(ama10_cuda_ctx_t *ctx, int device_id);
void ama10_cuda_shutdown(ama10_cuda_ctx_t *ctx);
void ama10_cuda_set_fp32_strict(ama10_cuda_ctx_t *ctx, int strict_fp32);

/* Hardware memory info straight from nvcuda.dll (cuMemGetInfo_v2) */
int ama10_cuda_mem_info(size_t *free_bytes, size_t *total_bytes);

/* Synchronize default stream / context */
int ama10_cuda_sync(ama10_cuda_ctx_t *ctx);

/* Device memory transfers & memset */
int ama10_cuda_memcpy_h2d(CUdeviceptr dst, const void *src, size_t nbytes);
int ama10_cuda_memcpy_d2h(void *dst, CUdeviceptr src, size_t nbytes);
int ama10_cuda_memcpy_d2d(CUdeviceptr dst, CUdeviceptr src, size_t nbytes);
int ama10_cuda_memset_d8(CUdeviceptr dst, uint8_t val, size_t nbytes);
int ama10_cuda_memcpy_d2d_async(ama10_cuda_ctx_t *ctx, CUdeviceptr dst, CUdeviceptr src, size_t nbytes);
int ama10_cuda_memset_d8_async(ama10_cuda_ctx_t *ctx, CUdeviceptr dst, uint8_t val, size_t nbytes);

/* Stream-ordered memory pool alloc/free/trim (zero Python caching bloat) */
int ama10_cuda_pool_set_threshold(ama10_cuda_ctx_t *ctx, uint64_t threshold_bytes);
int ama10_cuda_pool_trim(ama10_cuda_ctx_t *ctx, size_t min_bytes_to_keep);
CUdeviceptr ama10_cuda_alloc_async(ama10_cuda_ctx_t *ctx, size_t nbytes);
void ama10_cuda_free_async(ama10_cuda_ctx_t *ctx, CUdeviceptr ptr);

/* CUDA VMM 2MB physical page stitching primitives (GMLake ASPLOS'24 / vAttention ASPLOS'25) */
size_t ama10_cuda_vmm_granularity(int device_id);
int ama10_cuda_vmm_reserve(CUdeviceptr *va_out, size_t size, size_t align);
int ama10_cuda_vmm_free_va(CUdeviceptr va, size_t size);
int ama10_cuda_vmm_create_phys(CUmemGenericAllocationHandle *h_out, size_t size, int device_id);
int ama10_cuda_vmm_release_phys(CUmemGenericAllocationHandle h);
int ama10_cuda_vmm_map(CUdeviceptr va, size_t size, CUmemGenericAllocationHandle h, int device_id);
int ama10_cuda_vmm_unmap(CUdeviceptr va, size_t size);

/* NVRTC runtime compilation -> PTX -> CUmodule -> CUfunction */
int ama10_nvrtc_compile_module(
    ama10_cuda_ctx_t *ctx,
    const char *cuda_src,
    const char *prog_name,
    CUmodule *mod_out
);
int ama10_cuda_get_func(CUmodule mod, const char *name, CUfunction *fn_out);
int ama10_cuda_launch(
    CUfunction fn,
    unsigned int gx, unsigned int gy, unsigned int gz,
    unsigned int bx, unsigned int by, unsigned int bz,
    unsigned int shared_mem_bytes,
    CUstream stream,
    void **kernel_params
);
void ama10_cuda_unload_module(CUmodule mod);

/* cuBLAS SGEMM wrapper (row-major convenience: C[M, N] = alpha * op(A) * op(B) + beta * C) */
int ama10_cublas_sgemm_rm(
    ama10_cuda_ctx_t *ctx,
    int trans_a, int trans_b,
    int M, int N, int K,
    float alpha,
    CUdeviceptr A, int lda,
    CUdeviceptr B, int ldb,
    float beta,
    CUdeviceptr C, int ldc
);

/* cuBLAS FP16 Tensor Core GEMM wrapper (A_f16, B_f16 -> C_f32 with exact FP32 accumulation!) */
int ama10_cublas_hgemm_rm(
    ama10_cuda_ctx_t *ctx,
    int trans_a, int trans_b,
    int M, int N, int K,
    float alpha,
    CUdeviceptr A_f16, int lda,
    CUdeviceptr B_f16, int ldb,
    float beta,
    CUdeviceptr C_f32, int ldc
);

/* cuBLAS Strided-Batched BF16 Tensor Core GEMM wrapper (C[b,M,N] = alpha*op(A[b])*op(B[b]) + beta*C[b]) */
int ama10_cublas_hgemm_strided_batched_rm(
    ama10_cuda_ctx_t *ctx,
    int trans_a, int trans_b,
    int M, int N, int K,
    float alpha,
    CUdeviceptr A_bf16, int lda, long long stride_a,
    CUdeviceptr B_bf16, int ldb, long long stride_b,
    float beta,
    CUdeviceptr C_f32, int ldc, long long stride_c,
    int batch_count
);

#ifdef __cplusplus
}
#endif

#endif /* AMA10_CUDA_H */
