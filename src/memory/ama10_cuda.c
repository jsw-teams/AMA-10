/*
 * AMA-10 Pure C11 Dynamic CUDA 12 Driver + cuBLAS + NVRTC Loader
 * Zero link-time CUDA SDK, Zero nvcc, Zero Python.
 */
#include "ama10_cuda.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#define CU_CALL __stdcall
typedef HMODULE lib_handle_t;
#else
#include <dlfcn.h>
#define CU_CALL
typedef void *lib_handle_t;
#endif

#define CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR 75
#define CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR 76
#define CU_MEMPOOL_ATTR_RELEASE_THRESHOLD 4
#define CU_MEM_ALLOCATION_TYPE_PINNED 1
#define CU_MEM_LOCATION_TYPE_DEVICE 1
#define CU_MEM_ACCESS_FLAGS_PROT_READWRITE 3
#define CU_MEM_ALLOC_GRANULARITY_MINIMUM 0

/* Driver function pointers */
typedef CUresult (CU_CALL *pfn_cuInit)(unsigned int);
typedef CUresult (CU_CALL *pfn_cuDeviceGet)(CUdevice *, int);
typedef CUresult (CU_CALL *pfn_cuDeviceGetName)(char *, int, CUdevice);
typedef CUresult (CU_CALL *pfn_cuDeviceTotalMem_v2)(size_t *, CUdevice);
typedef CUresult (CU_CALL *pfn_cuDeviceGetAttribute)(int *, int, CUdevice);
typedef CUresult (CU_CALL *pfn_cuCtxCreate_v2)(CUcontext *, unsigned int, CUdevice);
typedef CUresult (CU_CALL *pfn_cuCtxDestroy_v2)(CUcontext);
typedef CUresult (CU_CALL *pfn_cuCtxSynchronize)(void);
typedef CUresult (CU_CALL *pfn_cuStreamCreate)(CUstream *, unsigned int);
typedef CUresult (CU_CALL *pfn_cuStreamDestroy_v2)(CUstream);
typedef CUresult (CU_CALL *pfn_cuStreamSynchronize)(CUstream);
typedef CUresult (CU_CALL *pfn_cuMemGetInfo_v2)(size_t *, size_t *);
typedef CUresult (CU_CALL *pfn_cuMemcpyHtoD_v2)(CUdeviceptr, const void *, size_t);
typedef CUresult (CU_CALL *pfn_cuMemcpyDtoH_v2)(void *, CUdeviceptr, size_t);
typedef CUresult (CU_CALL *pfn_cuMemcpyDtoD_v2)(CUdeviceptr, CUdeviceptr, size_t);
typedef CUresult (CU_CALL *pfn_cuMemcpyDtoDAsync_v2)(CUdeviceptr, CUdeviceptr, size_t, CUstream);
typedef CUresult (CU_CALL *pfn_cuMemsetD8_v2)(CUdeviceptr, unsigned char, size_t);
typedef CUresult (CU_CALL *pfn_cuMemsetD8Async)(CUdeviceptr, unsigned char, size_t, CUstream);
typedef CUresult (CU_CALL *pfn_cuDeviceGetDefaultMemPool)(CUmemoryPool *, CUdevice);
typedef CUresult (CU_CALL *pfn_cuMemPoolSetAttribute)(CUmemoryPool, int, void *);
typedef CUresult (CU_CALL *pfn_cuMemPoolTrimTo)(CUmemoryPool, size_t);
typedef CUresult (CU_CALL *pfn_cuMemAllocAsync)(CUdeviceptr *, size_t, CUstream);
typedef CUresult (CU_CALL *pfn_cuMemFreeAsync)(CUdeviceptr, CUstream);
typedef CUresult (CU_CALL *pfn_cuMemGetAllocationGranularity)(size_t *, const ama10_cu_mem_prop_t *, int);
typedef CUresult (CU_CALL *pfn_cuMemAddressReserve)(CUdeviceptr *, size_t, size_t, CUdeviceptr, uint64_t);
typedef CUresult (CU_CALL *pfn_cuMemAddressFree)(CUdeviceptr, size_t);
typedef CUresult (CU_CALL *pfn_cuMemCreate)(CUmemGenericAllocationHandle *, size_t, const ama10_cu_mem_prop_t *, uint64_t);
typedef CUresult (CU_CALL *pfn_cuMemRelease)(CUmemGenericAllocationHandle);
typedef CUresult (CU_CALL *pfn_cuMemMap)(CUdeviceptr, size_t, size_t, CUmemGenericAllocationHandle, uint64_t);
typedef CUresult (CU_CALL *pfn_cuMemUnmap)(CUdeviceptr, size_t);
typedef CUresult (CU_CALL *pfn_cuMemSetAccess)(CUdeviceptr, size_t, const ama10_cu_mem_access_t *, size_t);
typedef CUresult (CU_CALL *pfn_cuModuleLoadDataEx)(CUmodule *, const void *, unsigned int, void *, void **);
typedef CUresult (CU_CALL *pfn_cuModuleUnload)(CUmodule);
typedef CUresult (CU_CALL *pfn_cuModuleGetFunction)(CUfunction *, CUmodule, const char *);
typedef CUresult (CU_CALL *pfn_cuLaunchKernel)(
    CUfunction, unsigned int, unsigned int, unsigned int,
    unsigned int, unsigned int, unsigned int,
    unsigned int, CUstream, void **, void **
);

/* cuBLAS function pointers */
typedef cublasStatus_t (CU_CALL *pfn_cublasCreate_v2)(cublasHandle_t *);
typedef cublasStatus_t (CU_CALL *pfn_cublasDestroy_v2)(cublasHandle_t);
typedef cublasStatus_t (CU_CALL *pfn_cublasSetStream_v2)(cublasHandle_t, CUstream);
typedef cublasStatus_t (CU_CALL *pfn_cublasSetMathMode)(cublasHandle_t, int);
typedef cublasStatus_t (CU_CALL *pfn_cublasSgemm_v2)(
    cublasHandle_t, int, int, int, int, int,
    const float *, const void *, int,
    const void *, int, const float *, void *, int
);
typedef cublasStatus_t (CU_CALL *pfn_cublasGemmEx)(
    cublasHandle_t, int, int, int, int, int,
    const void *,
    const void *, int, int,
    const void *, int, int,
    const void *,
    void *, int, int,
    int, int
);
typedef cublasStatus_t (CU_CALL *pfn_cublasGemmStridedBatchedEx)(
    cublasHandle_t, int, int, int, int, int,
    const void *,
    const void *, int, int, long long,
    const void *, int, int, long long,
    const void *,
    void *, int, int, long long,
    int, int, int
);

/* NVRTC function pointers (cdecl even on Windows) */
typedef nvrtcResult (*pfn_nvrtcCreateProgram)(nvrtcProgram *, const char *, const char *, int, const char *const *, const char *const *);
typedef nvrtcResult (*pfn_nvrtcCompileProgram)(nvrtcProgram, int, const char *const *);
typedef nvrtcResult (*pfn_nvrtcGetPTXSize)(nvrtcProgram, size_t *);
typedef nvrtcResult (*pfn_nvrtcGetPTX)(nvrtcProgram, char *);
typedef nvrtcResult (*pfn_nvrtcGetProgramLogSize)(nvrtcProgram, size_t *);
typedef nvrtcResult (*pfn_nvrtcGetProgramLog)(nvrtcProgram, char *);
typedef nvrtcResult (*pfn_nvrtcDestroyProgram)(nvrtcProgram *);

static struct {
    lib_handle_t h_cuda;
    lib_handle_t h_cublas;
    lib_handle_t h_nvrtc;
    pfn_cuInit cuInit;
    pfn_cuDeviceGet cuDeviceGet;
    pfn_cuDeviceGetName cuDeviceGetName;
    pfn_cuDeviceTotalMem_v2 cuDeviceTotalMem_v2;
    pfn_cuDeviceGetAttribute cuDeviceGetAttribute;
    pfn_cuCtxCreate_v2 cuCtxCreate_v2;
    pfn_cuCtxDestroy_v2 cuCtxDestroy_v2;
    pfn_cuCtxSynchronize cuCtxSynchronize;
    pfn_cuStreamCreate cuStreamCreate;
    pfn_cuStreamDestroy_v2 cuStreamDestroy_v2;
    pfn_cuStreamSynchronize cuStreamSynchronize;
    pfn_cuMemGetInfo_v2 cuMemGetInfo_v2;
    pfn_cuMemcpyHtoD_v2 cuMemcpyHtoD_v2;
    pfn_cuMemcpyDtoH_v2 cuMemcpyDtoH_v2;
    pfn_cuMemcpyDtoD_v2 cuMemcpyDtoD_v2;
    pfn_cuMemcpyDtoDAsync_v2 cuMemcpyDtoDAsync_v2;
    pfn_cuMemsetD8_v2 cuMemsetD8_v2;
    pfn_cuMemsetD8Async cuMemsetD8Async;
    pfn_cuDeviceGetDefaultMemPool cuDeviceGetDefaultMemPool;
    pfn_cuMemPoolSetAttribute cuMemPoolSetAttribute;
    pfn_cuMemPoolTrimTo cuMemPoolTrimTo;
    pfn_cuMemAllocAsync cuMemAllocAsync;
    pfn_cuMemFreeAsync cuMemFreeAsync;
    pfn_cuMemGetAllocationGranularity cuMemGetAllocationGranularity;
    pfn_cuMemAddressReserve cuMemAddressReserve;
    pfn_cuMemAddressFree cuMemAddressFree;
    pfn_cuMemCreate cuMemCreate;
    pfn_cuMemRelease cuMemRelease;
    pfn_cuMemMap cuMemMap;
    pfn_cuMemUnmap cuMemUnmap;
    pfn_cuMemSetAccess cuMemSetAccess;
    pfn_cuModuleLoadDataEx cuModuleLoadDataEx;
    pfn_cuModuleUnload cuModuleUnload;
    pfn_cuModuleGetFunction cuModuleGetFunction;
    pfn_cuLaunchKernel cuLaunchKernel;
    pfn_cublasCreate_v2 cublasCreate_v2;
    pfn_cublasDestroy_v2 cublasDestroy_v2;
    pfn_cublasSetStream_v2 cublasSetStream_v2;
    pfn_cublasSetMathMode cublasSetMathMode;
    pfn_cublasSgemm_v2 cublasSgemm_v2;
    pfn_cublasGemmEx cublasGemmEx;
    pfn_cublasGemmStridedBatchedEx cublasGemmStridedBatchedEx;
    pfn_nvrtcCreateProgram nvrtcCreateProgram;
    pfn_nvrtcCompileProgram nvrtcCompileProgram;
    pfn_nvrtcGetPTXSize nvrtcGetPTXSize;
    pfn_nvrtcGetPTX nvrtcGetPTX;
    pfn_nvrtcGetProgramLogSize nvrtcGetProgramLogSize;
    pfn_nvrtcGetProgramLog nvrtcGetProgramLog;
    pfn_nvrtcDestroyProgram nvrtcDestroyProgram;
} g_cu = {0};

static lib_handle_t load_dyn_lib(const char *const *paths, int n_paths) {
    for (int i = 0; i < n_paths; ++i) {
#ifdef _WIN32
        HMODULE h = LoadLibraryA(paths[i]);
        if (h) return h;
#else
        void *h = dlopen(paths[i], RTLD_LAZY);
        if (h) return h;
#endif
    }
    return NULL;
}

static void *load_sym(lib_handle_t h, const char *name) {
    if (!h) return NULL;
#ifdef _WIN32
    return (void *)(uintptr_t)GetProcAddress(h, name);
#else
    return dlsym(h, name);
#endif
}

int ama10_cuda_init(ama10_cuda_ctx_t *ctx, int device_id) {
    memset(ctx, 0, sizeof(*ctx));
    ctx->device_id = device_id;

#ifdef _WIN32
    const char *cuda_paths[] = {"nvcuda.dll"};
    const char *cublas_paths[] = {
        "cublas64_12.dll",
        ".venv\\Lib\\site-packages\\torch\\lib\\cublas64_12.dll",
        "D:\\project\\codex\\AMA-10\\.venv\\Lib\\site-packages\\torch\\lib\\cublas64_12.dll"
    };
    const char *nvrtc_paths[] = {
        "nvrtc64_120_0.dll",
        ".venv\\Lib\\site-packages\\torch\\lib\\nvrtc64_120_0.dll",
        "D:\\project\\codex\\AMA-10\\.venv\\Lib\\site-packages\\torch\\lib\\nvrtc64_120_0.dll"
    };
    /* Ensure cublasLt / nvrtc-builtins sibling DLLs are searchable */
    SetDllDirectoryA("D:\\project\\codex\\AMA-10\\.venv\\Lib\\site-packages\\torch\\lib");
#else
    const char *cuda_paths[] = {"libcuda.so.1", "libcuda.so"};
    const char *cublas_paths[] = {"libcublas.so.12", "libcublas.so"};
    const char *nvrtc_paths[] = {"libnvrtc.so.12", "libnvrtc.so"};
#endif

    if (!g_cu.h_cuda) {
        g_cu.h_cuda = load_dyn_lib(cuda_paths, (int)(sizeof(cuda_paths) / sizeof(cuda_paths[0])));
        if (!g_cu.h_cuda) {
            fprintf(stderr, "[AMA10-C] ERROR: Failed to load nvcuda.dll / libcuda.so.1\n");
            return -1;
        }
        #define SYM(name) g_cu.name = (pfn_##name)load_sym(g_cu.h_cuda, #name)
        SYM(cuInit); SYM(cuDeviceGet); SYM(cuDeviceGetName); SYM(cuDeviceTotalMem_v2);
        SYM(cuDeviceGetAttribute); SYM(cuCtxCreate_v2); SYM(cuCtxDestroy_v2); SYM(cuCtxSynchronize);
        SYM(cuStreamCreate); SYM(cuStreamDestroy_v2); SYM(cuStreamSynchronize);
        SYM(cuMemGetInfo_v2); SYM(cuMemcpyHtoD_v2); SYM(cuMemcpyDtoH_v2); SYM(cuMemcpyDtoD_v2); SYM(cuMemcpyDtoDAsync_v2);
        SYM(cuMemsetD8_v2); SYM(cuMemsetD8Async); SYM(cuDeviceGetDefaultMemPool); SYM(cuMemPoolSetAttribute);
        SYM(cuMemPoolTrimTo); SYM(cuMemAllocAsync); SYM(cuMemFreeAsync);
        SYM(cuMemGetAllocationGranularity); SYM(cuMemAddressReserve); SYM(cuMemAddressFree);
        SYM(cuMemCreate); SYM(cuMemRelease); SYM(cuMemMap); SYM(cuMemUnmap); SYM(cuMemSetAccess);
        SYM(cuModuleLoadDataEx); SYM(cuModuleUnload); SYM(cuModuleGetFunction); SYM(cuLaunchKernel);
        #undef SYM
    }

    if (g_cu.cuInit(0) != AMA10_CU_SUCCESS) return -2;
    if (g_cu.cuDeviceGet(&ctx->cu_dev, device_id) != AMA10_CU_SUCCESS) return -3;
    g_cu.cuDeviceGetName(ctx->device_name, (int)sizeof(ctx->device_name), ctx->cu_dev);
    g_cu.cuDeviceTotalMem_v2(&ctx->total_vram_bytes, ctx->cu_dev);
    g_cu.cuDeviceGetAttribute(&ctx->compute_major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, ctx->cu_dev);
    g_cu.cuDeviceGetAttribute(&ctx->compute_minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, ctx->cu_dev);

    if (g_cu.cuCtxCreate_v2(&ctx->cu_ctx, 0, ctx->cu_dev) != AMA10_CU_SUCCESS) return -4;
    if (g_cu.cuStreamCreate(&ctx->stream, 0) != AMA10_CU_SUCCESS) return -5;

    if (g_cu.cuDeviceGetDefaultMemPool && g_cu.cuDeviceGetDefaultMemPool(&ctx->default_pool, ctx->cu_dev) == AMA10_CU_SUCCESS) {
        uint64_t tight_thresh = (uint64_t)64 * 1024 * 1024; /* 64 MB tight hardware pool slack */
        if (g_cu.cuMemPoolSetAttribute) {
            g_cu.cuMemPoolSetAttribute(ctx->default_pool, CU_MEMPOOL_ATTR_RELEASE_THRESHOLD, &tight_thresh);
        }
    }
    ctx->has_vmm = (g_cu.cuMemAddressReserve && g_cu.cuMemCreate && g_cu.cuMemMap && g_cu.cuMemSetAccess) ? 1 : 0;

    /* Load cuBLAS */
    if (!g_cu.h_cublas) {
        g_cu.h_cublas = load_dyn_lib(cublas_paths, (int)(sizeof(cublas_paths) / sizeof(cublas_paths[0])));
        if (g_cu.h_cublas) {
            g_cu.cublasCreate_v2 = (pfn_cublasCreate_v2)load_sym(g_cu.h_cublas, "cublasCreate_v2");
            g_cu.cublasDestroy_v2 = (pfn_cublasDestroy_v2)load_sym(g_cu.h_cublas, "cublasDestroy_v2");
            g_cu.cublasSetStream_v2 = (pfn_cublasSetStream_v2)load_sym(g_cu.h_cublas, "cublasSetStream_v2");
            g_cu.cublasSetMathMode = (pfn_cublasSetMathMode)load_sym(g_cu.h_cublas, "cublasSetMathMode");
            g_cu.cublasSgemm_v2 = (pfn_cublasSgemm_v2)load_sym(g_cu.h_cublas, "cublasSgemm_v2");
            g_cu.cublasGemmEx = (pfn_cublasGemmEx)load_sym(g_cu.h_cublas, "cublasGemmEx");
            g_cu.cublasGemmStridedBatchedEx = (pfn_cublasGemmStridedBatchedEx)load_sym(g_cu.h_cublas, "cublasGemmStridedBatchedEx");
        }
    }
    if (g_cu.cublasCreate_v2 && g_cu.cublasCreate_v2(&ctx->cublas) == 0) {
        if (g_cu.cublasSetStream_v2) g_cu.cublasSetStream_v2(ctx->cublas, ctx->stream);
        if (g_cu.cublasSetMathMode) g_cu.cublasSetMathMode(ctx->cublas, AMA10_CUBLAS_TF32_TENSOR_OP_MATH);
        ctx->has_cublas = 1;
    }

    /* Load NVRTC */
    if (!g_cu.h_nvrtc) {
        g_cu.h_nvrtc = load_dyn_lib(nvrtc_paths, (int)(sizeof(nvrtc_paths) / sizeof(nvrtc_paths[0])));
        if (g_cu.h_nvrtc) {
            g_cu.nvrtcCreateProgram = (pfn_nvrtcCreateProgram)load_sym(g_cu.h_nvrtc, "nvrtcCreateProgram");
            g_cu.nvrtcCompileProgram = (pfn_nvrtcCompileProgram)load_sym(g_cu.h_nvrtc, "nvrtcCompileProgram");
            g_cu.nvrtcGetPTXSize = (pfn_nvrtcGetPTXSize)load_sym(g_cu.h_nvrtc, "nvrtcGetPTXSize");
            g_cu.nvrtcGetPTX = (pfn_nvrtcGetPTX)load_sym(g_cu.h_nvrtc, "nvrtcGetPTX");
            g_cu.nvrtcGetProgramLogSize = (pfn_nvrtcGetProgramLogSize)load_sym(g_cu.h_nvrtc, "nvrtcGetProgramLogSize");
            g_cu.nvrtcGetProgramLog = (pfn_nvrtcGetProgramLog)load_sym(g_cu.h_nvrtc, "nvrtcGetProgramLog");
            g_cu.nvrtcDestroyProgram = (pfn_nvrtcDestroyProgram)load_sym(g_cu.h_nvrtc, "nvrtcDestroyProgram");
        }
    }
    ctx->has_nvrtc = (g_cu.nvrtcCreateProgram && g_cu.nvrtcCompileProgram && g_cu.nvrtcGetPTX) ? 1 : 0;
    ctx->initialized = 1;
    return 0;
}

void ama10_cuda_set_fp32_strict(ama10_cuda_ctx_t *ctx, int strict_fp32) {
    if (!ctx || !ctx->has_cublas || !g_cu.cublasSetMathMode) return;
    /* CUBLAS_DEFAULT_MATH = 0 (exact 24-bit IEEE FP32); AMA10_CUBLAS_TF32_TENSOR_OP_MATH = 3 */
    g_cu.cublasSetMathMode(ctx->cublas, strict_fp32 ? 0 : AMA10_CUBLAS_TF32_TENSOR_OP_MATH);
}

void ama10_cuda_shutdown(ama10_cuda_ctx_t *ctx) {
    if (!ctx || !ctx->initialized) return;
    if (ctx->cublas && g_cu.cublasDestroy_v2) g_cu.cublasDestroy_v2(ctx->cublas);
    if (ctx->default_pool && g_cu.cuMemPoolTrimTo) g_cu.cuMemPoolTrimTo(ctx->default_pool, 0);
    if (ctx->stream && g_cu.cuStreamDestroy_v2) g_cu.cuStreamDestroy_v2(ctx->stream);
    if (ctx->cu_ctx && g_cu.cuCtxDestroy_v2) g_cu.cuCtxDestroy_v2(ctx->cu_ctx);
    memset(ctx, 0, sizeof(*ctx));
}

int ama10_cuda_mem_info(size_t *free_bytes, size_t *total_bytes) {
    if (!g_cu.cuMemGetInfo_v2) return -1;
    return (g_cu.cuMemGetInfo_v2(free_bytes, total_bytes) == AMA10_CU_SUCCESS) ? 0 : -2;
}

int ama10_cuda_sync(ama10_cuda_ctx_t *ctx) {
    if (ctx && ctx->stream && g_cu.cuStreamSynchronize) {
        return (g_cu.cuStreamSynchronize(ctx->stream) == AMA10_CU_SUCCESS) ? 0 : -1;
    }
    if (g_cu.cuCtxSynchronize) return (g_cu.cuCtxSynchronize() == AMA10_CU_SUCCESS) ? 0 : -1;
    return 0;
}

int ama10_cuda_memcpy_h2d(CUdeviceptr dst, const void *src, size_t nbytes) {
    return (g_cu.cuMemcpyHtoD_v2(dst, src, nbytes) == AMA10_CU_SUCCESS) ? 0 : -1;
}
int ama10_cuda_memcpy_d2h(void *dst, CUdeviceptr src, size_t nbytes) {
    return (g_cu.cuMemcpyDtoH_v2(dst, src, nbytes) == AMA10_CU_SUCCESS) ? 0 : -1;
}
int ama10_cuda_memcpy_d2d(CUdeviceptr dst, CUdeviceptr src, size_t nbytes) {
    return (g_cu.cuMemcpyDtoD_v2(dst, src, nbytes) == AMA10_CU_SUCCESS) ? 0 : -1;
}
int ama10_cuda_memset_d8(CUdeviceptr dst, uint8_t val, size_t nbytes) {
    return (g_cu.cuMemsetD8_v2(dst, val, nbytes) == AMA10_CU_SUCCESS) ? 0 : -1;
}
int ama10_cuda_memcpy_d2d_async(ama10_cuda_ctx_t *ctx, CUdeviceptr dst, CUdeviceptr src, size_t nbytes) {
    if (ctx && ctx->stream && g_cu.cuMemcpyDtoDAsync_v2) {
        return (g_cu.cuMemcpyDtoDAsync_v2(dst, src, nbytes, ctx->stream) == AMA10_CU_SUCCESS) ? 0 : -1;
    }
    return ama10_cuda_memcpy_d2d(dst, src, nbytes);
}
int ama10_cuda_memset_d8_async(ama10_cuda_ctx_t *ctx, CUdeviceptr dst, uint8_t val, size_t nbytes) {
    if (ctx && ctx->stream && g_cu.cuMemsetD8Async) {
        return (g_cu.cuMemsetD8Async(dst, val, nbytes, ctx->stream) == AMA10_CU_SUCCESS) ? 0 : -1;
    }
    return ama10_cuda_memset_d8(dst, val, nbytes);
}

int ama10_cuda_pool_set_threshold(ama10_cuda_ctx_t *ctx, uint64_t threshold_bytes) {
    if (!ctx || !ctx->default_pool || !g_cu.cuMemPoolSetAttribute) return -1;
    uint64_t t = threshold_bytes;
    return (g_cu.cuMemPoolSetAttribute(ctx->default_pool, CU_MEMPOOL_ATTR_RELEASE_THRESHOLD, &t) == AMA10_CU_SUCCESS) ? 0 : -2;
}
int ama10_cuda_pool_trim(ama10_cuda_ctx_t *ctx, size_t min_bytes_to_keep) {
    if (!ctx || !ctx->default_pool || !g_cu.cuMemPoolTrimTo) return -1;
    ama10_cuda_sync(ctx);
    return (g_cu.cuMemPoolTrimTo(ctx->default_pool, min_bytes_to_keep) == AMA10_CU_SUCCESS) ? 0 : -2;
}
CUdeviceptr ama10_cuda_alloc_async(ama10_cuda_ctx_t *ctx, size_t nbytes) {
    CUdeviceptr p = 0;
    if (g_cu.cuMemAllocAsync(&p, nbytes, ctx->stream) != AMA10_CU_SUCCESS) {
        ama10_cuda_pool_trim(ctx, 0);
        if (g_cu.cuMemAllocAsync(&p, nbytes, ctx->stream) != AMA10_CU_SUCCESS) return 0;
    }
    return p;
}
void ama10_cuda_free_async(ama10_cuda_ctx_t *ctx, CUdeviceptr ptr) {
    if (ptr) g_cu.cuMemFreeAsync(ptr, ctx->stream);
}

size_t ama10_cuda_vmm_granularity(int device_id) {
    size_t g = 2 * 1024 * 1024;
    if (!g_cu.cuMemGetAllocationGranularity) return g;
    ama10_cu_mem_prop_t prop;
    memset(&prop, 0, sizeof(prop));
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = device_id;
    g_cu.cuMemGetAllocationGranularity(&g, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM);
    return g ? g : (2 * 1024 * 1024);
}
int ama10_cuda_vmm_reserve(CUdeviceptr *va_out, size_t size, size_t align) {
    return (g_cu.cuMemAddressReserve(va_out, size, align, 0, 0) == AMA10_CU_SUCCESS) ? 0 : -1;
}
int ama10_cuda_vmm_free_va(CUdeviceptr va, size_t size) {
    return (g_cu.cuMemAddressFree(va, size) == AMA10_CU_SUCCESS) ? 0 : -1;
}
int ama10_cuda_vmm_create_phys(CUmemGenericAllocationHandle *h_out, size_t size, int device_id) {
    ama10_cu_mem_prop_t prop;
    memset(&prop, 0, sizeof(prop));
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = device_id;
    return (g_cu.cuMemCreate(h_out, size, &prop, 0) == AMA10_CU_SUCCESS) ? 0 : -1;
}
int ama10_cuda_vmm_release_phys(CUmemGenericAllocationHandle h) {
    return (g_cu.cuMemRelease(h) == AMA10_CU_SUCCESS) ? 0 : -1;
}
int ama10_cuda_vmm_map(CUdeviceptr va, size_t size, CUmemGenericAllocationHandle h, int device_id) {
    if (g_cu.cuMemMap(va, size, 0, h, 0) != AMA10_CU_SUCCESS) return -1;
    ama10_cu_mem_access_t acc;
    memset(&acc, 0, sizeof(acc));
    acc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    acc.location.id = device_id;
    acc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    return (g_cu.cuMemSetAccess(va, size, &acc, 1) == AMA10_CU_SUCCESS) ? 0 : -2;
}
int ama10_cuda_vmm_unmap(CUdeviceptr va, size_t size) {
    return (g_cu.cuMemUnmap(va, size) == AMA10_CU_SUCCESS) ? 0 : -1;
}

int ama10_nvrtc_compile_module(
    ama10_cuda_ctx_t *ctx,
    const char *cuda_src,
    const char *prog_name,
    CUmodule *mod_out
) {
    if (!ctx || !ctx->has_nvrtc) return -1;
    nvrtcProgram prog = NULL;
    if (g_cu.nvrtcCreateProgram(&prog, cuda_src, prog_name, 0, NULL, NULL) != 0) return -2;

    char arch_opt[64];
    snprintf(arch_opt, sizeof(arch_opt), "--gpu-architecture=compute_%d%d", ctx->compute_major, ctx->compute_minor);
    const char *opts[] = {arch_opt, "--use_fast_math"};
    nvrtcResult rc = g_cu.nvrtcCompileProgram(prog, 2, opts);
    if (rc != 0) {
        size_t log_sz = 0;
        g_cu.nvrtcGetProgramLogSize(prog, &log_sz);
        if (log_sz > 1) {
            char *log = (char *)malloc(log_sz + 1);
            if (log) {
                g_cu.nvrtcGetProgramLog(prog, log);
                log[log_sz] = '\0';
                fprintf(stderr, "[AMA10-NVRTC] Compile error (%d):\n%s\n", rc, log);
                free(log);
            }
        }
        g_cu.nvrtcDestroyProgram(&prog);
        return -3;
    }
    size_t ptx_sz = 0;
    g_cu.nvrtcGetPTXSize(prog, &ptx_sz);
    char *ptx = (char *)malloc(ptx_sz + 1);
    if (!ptx) { g_cu.nvrtcDestroyProgram(&prog); return -4; }
    g_cu.nvrtcGetPTX(prog, ptx);
    ptx[ptx_sz] = '\0';
    g_cu.nvrtcDestroyProgram(&prog);

    CUresult lrc = g_cu.cuModuleLoadDataEx(mod_out, ptx, 0, NULL, NULL);
    free(ptx);
    if (lrc != AMA10_CU_SUCCESS) {
        fprintf(stderr, "[AMA10-CUDA] cuModuleLoadDataEx failed: %d\n", lrc);
        return -5;
    }
    return 0;
}

int ama10_cuda_get_func(CUmodule mod, const char *name, CUfunction *fn_out) {
    return (g_cu.cuModuleGetFunction(fn_out, mod, name) == AMA10_CU_SUCCESS) ? 0 : -1;
}

int ama10_cuda_launch(
    CUfunction fn,
    unsigned int gx, unsigned int gy, unsigned int gz,
    unsigned int bx, unsigned int by, unsigned int bz,
    unsigned int shared_mem_bytes,
    CUstream stream,
    void **kernel_params
) {
    CUresult r = g_cu.cuLaunchKernel(fn, gx, gy, gz, bx, by, bz, shared_mem_bytes, stream, kernel_params, NULL);
    return (r == AMA10_CU_SUCCESS) ? 0 : (int)r;
}

void ama10_cuda_unload_module(CUmodule mod) {
    if (mod && g_cu.cuModuleUnload) g_cu.cuModuleUnload(mod);
}

/* Row-major C[M, N] = alpha * op(A) * op(B) + beta * C via col-major cuBLAS identity:
 * C^T[N, M] = op(B)^T * op(A)^T */
int ama10_cublas_sgemm_rm(
    ama10_cuda_ctx_t *ctx,
    int trans_a, int trans_b,
    int M, int N, int K,
    float alpha,
    CUdeviceptr A, int lda,
    CUdeviceptr B, int ldb,
    float beta,
    CUdeviceptr C, int ldc
) {
    if (!ctx || !ctx->has_cublas) return -1;
    int op_b = trans_b ? AMA10_CUBLAS_OP_T : AMA10_CUBLAS_OP_N;
    int op_a = trans_a ? AMA10_CUBLAS_OP_T : AMA10_CUBLAS_OP_N;
    cublasStatus_t st = g_cu.cublasSgemm_v2(
        ctx->cublas, op_b, op_a,
        N, M, K,
        &alpha,
        (const void *)(uintptr_t)B, ldb,
        (const void *)(uintptr_t)A, lda,
        &beta,
        (void *)(uintptr_t)C, ldc
    );
    return (st == 0) ? 0 : (int)st;
}

int ama10_cublas_hgemm_rm(
    ama10_cuda_ctx_t *ctx,
    int trans_a, int trans_b,
    int M, int N, int K,
    float alpha,
    CUdeviceptr A_f16, int lda,
    CUdeviceptr B_f16, int ldb,
    float beta,
    CUdeviceptr C_f32, int ldc
) {
    if (!ctx || !ctx->has_cublas || !g_cu.cublasGemmEx) return -1;
    int op_b = trans_b ? AMA10_CUBLAS_OP_T : AMA10_CUBLAS_OP_N;
    int op_a = trans_a ? AMA10_CUBLAS_OP_T : AMA10_CUBLAS_OP_N;
    /* CUDA_R_16BF = 14 (sm_89 native BF16 Tensor Cores, full FP32 exponent range, zero grad underflow!),
     * CUDA_R_32F = 0, CUBLAS_COMPUTE_32F = 68, CUBLAS_GEMM_DEFAULT_TENSOR_OP = 99 */
    cublasStatus_t st = g_cu.cublasGemmEx(
        ctx->cublas, op_b, op_a,
        N, M, K,
        &alpha,
        (const void *)(uintptr_t)B_f16, 14, ldb,
        (const void *)(uintptr_t)A_f16, 14, lda,
        &beta,
        (void *)(uintptr_t)C_f32, 0, ldc,
        68, 99
    );
    return (st == 0) ? 0 : (int)st;
}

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
) {
    if (!ctx || !ctx->has_cublas || !g_cu.cublasGemmStridedBatchedEx) return -1;
    int op_b = trans_b ? AMA10_CUBLAS_OP_T : AMA10_CUBLAS_OP_N;
    int op_a = trans_a ? AMA10_CUBLAS_OP_T : AMA10_CUBLAS_OP_N;
    cublasStatus_t st = g_cu.cublasGemmStridedBatchedEx(
        ctx->cublas, op_b, op_a,
        N, M, K,
        &alpha,
        (const void *)(uintptr_t)B_bf16, 14, ldb, stride_b,
        (const void *)(uintptr_t)A_bf16, 14, lda, stride_a,
        &beta,
        (void *)(uintptr_t)C_f32, 0, ldc, stride_c,
        batch_count,
        68, 99
    );
    return (st == 0) ? 0 : (int)st;
}
