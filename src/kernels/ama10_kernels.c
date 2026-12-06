/*
 * AMA-10 Reusable C11 Edge Inference Kernel Library (Shared Library / DLL, ZERO .exe)
 *
 * Implements high-throughput CPU/edge kernels inspired by bitnet.cpp, Litespark-Inference,
 * llama.cpp Q8 KV cache, and VPRune:
 *   1. ama10_ternary_gemv_2bit : 1.58-bit ternary {-1, 0, +1} 2-bit packed add/sub GEMV
 *   2. ama10_int4_gemv         : Per-group symmetric packed INT4 dequant + GEMV
 *   3. ama10_q8_kv_scores      : Quantized int8 KV-cache scaled dot-product scores
 *   4. ama10_rmsnorm           : Fused RMSNorm
 *   5. ama10_vds_select        : VPRune farthest-point cosine Visual Diversity Selection
 *
 * Compiled ONCE into a single shared library (ama10_kernels.dll / libama10_kernels.so)
 * and cached by SHA-256 of this source file. Loaded in-process via Python ctypes.
 */

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#define AMA10_API __declspec(dllexport)
#else
#include <dlfcn.h>
#include <pthread.h>
#define AMA10_API __attribute__((visibility("default")))
#endif

/*
 * 1. Native 1.58-bit Ternary GEMV on 2-bit packed weights {-1, 0, +1}
 * Packing format (matches src/export/onnx_bitnet.py):
 *   Each byte holds 4 ternary codes c in {0, 1, 2} representing {-1, 0, +1}:
 *   c0 = (b >> 6) & 3, c1 = (b >> 4) & 3, c2 = (b >> 2) & 3, c3 = b & 3
 *   Pure branchless/addition inner loop (zero weight multiplications).
 */
AMA10_API void ama10_ternary_gemv_2bit(
    const uint8_t *packed_w,
    const float *x,
    float *y,
    int out_features,
    int in_features,
    float absmean_scale
) {
    /* Flat stream packed in row-major order across (out_features * in_features) */
    const int64_t total_elems = (int64_t)out_features * (int64_t)in_features;
    (void)total_elems;

    for (int r = 0; r < out_features; ++r) {
        float acc = 0.0f;
        const int64_t row_base = (int64_t)r * (int64_t)in_features;
        int c = 0;

        /* Fast aligned 4-element unrolled path when row_base is 4-aligned */
        if ((row_base & 3) == 0) {
            const uint8_t *p = packed_w + (row_base >> 2);
            const int n4 = in_features & ~3;
            for (; c < n4; c += 4) {
                const uint8_t byte = *p++;
                const int w0 = ((byte >> 6) & 3) - 1;
                const int w1 = ((byte >> 4) & 3) - 1;
                const int w2 = ((byte >> 2) & 3) - 1;
                const int w3 = (byte & 3) - 1;
                if (w0 == 1) acc += x[c];
                else if (w0 == -1) acc -= x[c];
                if (w1 == 1) acc += x[c + 1];
                else if (w1 == -1) acc -= x[c + 1];
                if (w2 == 1) acc += x[c + 2];
                else if (w2 == -1) acc -= x[c + 2];
                if (w3 == 1) acc += x[c + 3];
                else if (w3 == -1) acc -= x[c + 3];
            }
        }

        /* Tail / unaligned elements */
        for (; c < in_features; ++c) {
            const int64_t idx = row_base + c;
            const uint8_t byte = packed_w[idx >> 2];
            const int shift = 6 - 2 * (int)(idx & 3);
            const int w = ((byte >> shift) & 3) - 1;
            if (w == 1) acc += x[c];
            else if (w == -1) acc -= x[c];
        }
        y[r] = acc * absmean_scale;
    }
}

/*
 * 2. Per-Group Symmetric Packed INT4 GEMV
 * Matches src/quant/qat_torchao.py export_packed_int4():
 *   Each byte packs two unsigned 4-bit nibbles u4 = q_int + 8 in [0..15]:
 *     high nibble -> col 2k, low nibble -> col 2k+1
 *   scales: [out_features, num_groups] float32
 */
AMA10_API void ama10_int4_gemv(
    const uint8_t *packed_w,
    const float *scales,
    const float *x,
    float *y,
    int out_features,
    int in_features,
    int group_size,
    int packed_row_stride
) {
    const int num_groups = (in_features + group_size - 1) / group_size;

    for (int r = 0; r < out_features; ++r) {
        const uint8_t *row_p = packed_w + (size_t)r * (size_t)packed_row_stride;
        const float *row_s = scales + (size_t)r * (size_t)num_groups;
        float total = 0.0f;

        for (int g = 0; g < num_groups; ++g) {
            const int col_start = g * group_size;
            int col_end = col_start + group_size;
            if (col_end > in_features) col_end = in_features;

            float g_acc = 0.0f;
            int c = col_start;
            for (; c + 1 < col_end; c += 2) {
                const uint8_t byte = row_p[c >> 1];
                const int q0 = (int)((byte >> 4) & 0x0F) - 8;
                const int q1 = (int)(byte & 0x0F) - 8;
                g_acc += (float)q0 * x[c] + (float)q1 * x[c + 1];
            }
            if (c < col_end) {
                const uint8_t byte = row_p[c >> 1];
                const int q0 = (int)((byte >> 4) & 0x0F) - 8;
                g_acc += (float)q0 * x[c];
            }
            total += g_acc * row_s[g];
        }
        y[r] = total;
    }
}

/*
 * 3. Q8 Quantized KV-Cache Scaled Dot-Product Scoring
 * q: [head_dim] float32
 * k_q8: [kv_len, head_dim] int8
 * k_scales: [kv_len] float32 (per-token symmetric absmax / 127.0)
 * out_scores: [kv_len] float32
 */
AMA10_API void ama10_q8_kv_scores(
    const float *q,
    const int8_t *k_q8,
    const float *k_scales,
    float *out_scores,
    int kv_len,
    int head_dim,
    float inv_sqrt_d
) {
    for (int t = 0; t < kv_len; ++t) {
        const int8_t *kt = k_q8 + (size_t)t * (size_t)head_dim;
        float dot = 0.0f;
        for (int d = 0; d < head_dim; ++d) {
            dot += q[d] * (float)kt[d];
        }
        out_scores[t] = dot * k_scales[t] * inv_sqrt_d;
    }
}

/*
 * 4. Fused RMSNorm across [rows, dim]
 */
AMA10_API void ama10_rmsnorm(
    const float *x,
    const float *weight,
    float *y,
    int rows,
    int dim,
    float eps
) {
    const float inv_dim = 1.0f / (float)dim;
    for (int r = 0; r < rows; ++r) {
        const float *xr = x + (size_t)r * (size_t)dim;
        float *yr = y + (size_t)r * (size_t)dim;
        float sum_sq = 0.0f;
        for (int d = 0; d < dim; ++d) {
            sum_sq += xr[d] * xr[d];
        }
        const float inv_rms = 1.0f / sqrtf(sum_sq * inv_dim + eps);
        for (int d = 0; d < dim; ++d) {
            yr[d] = xr[d] * inv_rms * weight[d];
        }
    }
}

/*
 * 5. VPRune Visual Diversity Selection (VDS) in pure C
 * norm_tokens: [n_tokens, dim] L2-normalized float32 vectors
 * out_indices: [k] int32 selected token indices (greedy farthest-point cosine)
 */
AMA10_API void ama10_vds_select(
    const float *norm_tokens,
    int n_tokens,
    int dim,
    int k,
    int32_t *out_indices
) {
    if (k <= 0 || n_tokens <= 0) return;
    if (k > n_tokens) k = n_tokens;

    float *mean_vec = (float *)calloc((size_t)dim, sizeof(float));
    float *max_sim = (float *)malloc((size_t)n_tokens * sizeof(float));
    if (!mean_vec || !max_sim) {
        free(mean_vec);
        free(max_sim);
        return;
    }

    for (int i = 0; i < n_tokens; ++i) {
        const float *row = norm_tokens + (size_t)i * (size_t)dim;
        for (int d = 0; d < dim; ++d) {
            mean_vec[d] += row[d];
        }
    }
    float mean_norm = 0.0f;
    for (int d = 0; d < dim; ++d) {
        mean_vec[d] /= (float)n_tokens;
        mean_norm += mean_vec[d] * mean_vec[d];
    }
    mean_norm = sqrtf(mean_norm + 1e-12f);
    for (int d = 0; d < dim; ++d) {
        mean_vec[d] /= mean_norm;
    }

    /* Seed with token farthest from mean visual representation */
    int first_idx = 0;
    float min_init_sim = 1e9f;
    for (int i = 0; i < n_tokens; ++i) {
        const float *row = norm_tokens + (size_t)i * (size_t)dim;
        float sim = 0.0f;
        for (int d = 0; d < dim; ++d) sim += row[d] * mean_vec[d];
        if (sim < min_init_sim) {
            min_init_sim = sim;
            first_idx = i;
        }
    }
    out_indices[0] = first_idx;

    const float *first_row = norm_tokens + (size_t)first_idx * (size_t)dim;
    for (int i = 0; i < n_tokens; ++i) {
        const float *row = norm_tokens + (size_t)i * (size_t)dim;
        float sim = 0.0f;
        for (int d = 0; d < dim; ++d) sim += row[d] * first_row[d];
        max_sim[i] = sim;
    }
    max_sim[first_idx] = 2.0f;

    for (int step = 1; step < k; ++step) {
        int next_idx = 0;
        float best_val = 1e9f;
        for (int i = 0; i < n_tokens; ++i) {
            if (max_sim[i] < best_val) {
                best_val = max_sim[i];
                next_idx = i;
            }
        }
        out_indices[step] = next_idx;
        const float *new_row = norm_tokens + (size_t)next_idx * (size_t)dim;
        for (int i = 0; i < n_tokens; ++i) {
            if (max_sim[i] >= 1.99f) continue;
            const float *row = norm_tokens + (size_t)i * (size_t)dim;
            float sim = 0.0f;
            for (int d = 0; d < dim; ++d) sim += row[d] * new_row[d];
            if (sim > max_sim[i]) max_sim[i] = sim;
        }
        max_sim[next_idx] = 2.0f;
    }

    free(mean_vec);
    free(max_sim);
}

/*
 * 6. BDH-GPU / BDH-CQ Sparse Positive Hebbian Synaptic Update & Readout Kernel
 * Exploits high ReLU neuron sparsity (~85-95% zeros): skips inactive neurons completely!
 *   state: [n_neurons, val_dim] float32 (in-place updated: Sigma <- decay*Sigma + x_sparse * v^T)
 *   x_sparse: [n_neurons] non-negative sparse neuron vector (pre-scaled by 1/sqrt(n_neurons))
 *   v: [val_dim] float32 value vector
 *   out: [val_dim] float32 readout o = x_sparse^T * Sigma
 */
AMA10_API void ama10_bdh_hebbian_step(
    float *state,
    const float *x_sparse,
    const float *v,
    float *out,
    int n_neurons,
    int val_dim,
    float decay
) {
    for (int d = 0; d < val_dim; ++d) {
        out[d] = 0.0f;
    }

    for (int n = 0; n < n_neurons; ++n) {
        float *row = state + (size_t)n * (size_t)val_dim;
        const float xn = x_sparse[n];
        if (xn <= 0.0f) {
            /* Inactive neuron: only apply synaptic decay (skip outer-product & readout!) */
            if (decay != 1.0f) {
                for (int d = 0; d < val_dim; ++d) {
                    row[d] *= decay;
                }
            }
            continue;
        }
        /* Active firing neuron: Hebbian fast-weight update + associative readout */
        for (int d = 0; d < val_dim; ++d) {
            const float s_new = row[d] * decay + xn * v[d];
            row[d] = s_new;
            out[d] += xn * s_new;
        }
    }
}

/* ============================================================================
 * 7. PURE C11 CUDA STREAM-ORDERED & VMM MEMORY MANAGER
 *    (Inspired by GMLake ASPLOS'24, vAttention ASPLOS'25, & PyTorch
 *     CUDAPluggableAllocator ABI — dynamically binds nvcuda.dll / libcuda.so.1
 *     with ZERO link-time CUDA SDK dependency and ZERO .exe binaries!)
 * ============================================================================ */

typedef int CUresult_t;
typedef uint64_t CUdeviceptr_t;
typedef int CUdevice_t;
typedef void *CUstream_t;
typedef void *CUmemoryPool_t;
typedef uint64_t CUmemGenericAllocationHandle_t;

#define AMA10_CUDA_SUCCESS 0
#define AMA10_CU_MEMPOOL_ATTR_RELEASE_THRESHOLD 4
#define AMA10_CU_MEM_ALLOCATION_TYPE_PINNED 1
#define AMA10_CU_MEM_LOCATION_TYPE_DEVICE 1
#define AMA10_CU_MEM_ACCESS_FLAGS_PROT_READWRITE 3
#define AMA10_CU_MEM_ALLOC_GRANULARITY_MINIMUM 0

typedef struct {
    int type;
    int id;
} ama10_cu_mem_location_t;

typedef struct {
    int type;
    int requestedHandleTypes;
    ama10_cu_mem_location_t location;
    void *win32HandleMetaData;
    struct {
        unsigned char compressionType;
        unsigned char gpuDirectRDMACapable;
        unsigned short usage;
        unsigned char reserved[4];
    } allocFlags;
} ama10_cu_mem_alloc_prop_t;

typedef struct {
    ama10_cu_mem_location_t location;
    int flags;
} ama10_cu_mem_access_desc_t;

#ifdef _WIN32
#define CU_CALL __stdcall
#else
#define CU_CALL
#endif

typedef CUresult_t (CU_CALL *fn_cuInit)(unsigned int flags);
typedef CUresult_t (CU_CALL *fn_cuDeviceGet)(CUdevice_t *device, int ordinal);
typedef CUresult_t (CU_CALL *fn_cuDeviceGetDefaultMemPool)(CUmemoryPool_t *pool_out, CUdevice_t dev);
typedef CUresult_t (CU_CALL *fn_cuMemPoolSetAttribute)(CUmemoryPool_t pool, int attr, void *value);
typedef CUresult_t (CU_CALL *fn_cuMemPoolTrimTo)(CUmemoryPool_t pool, size_t min_bytes_to_keep);
typedef CUresult_t (CU_CALL *fn_cuMemAllocAsync)(CUdeviceptr_t *dptr, size_t bytesize, CUstream_t hStream);
typedef CUresult_t (CU_CALL *fn_cuMemFreeAsync)(CUdeviceptr_t dptr, CUstream_t hStream);
typedef CUresult_t (CU_CALL *fn_cuStreamSynchronize)(CUstream_t hStream);
typedef CUresult_t (CU_CALL *fn_cuMemAlloc_v2)(CUdeviceptr_t *dptr, size_t bytesize);
typedef CUresult_t (CU_CALL *fn_cuMemFree_v2)(CUdeviceptr_t dptr);
typedef CUresult_t (CU_CALL *fn_cuMemGetInfo_v2)(size_t *free_b, size_t *total_b);
typedef CUresult_t (CU_CALL *fn_cuMemGetAllocationGranularity)(size_t *gran, const ama10_cu_mem_alloc_prop_t *prop, int option);
typedef CUresult_t (CU_CALL *fn_cuMemAddressReserve)(CUdeviceptr_t *ptr, size_t size, size_t alignment, CUdeviceptr_t addr, uint64_t flags);
typedef CUresult_t (CU_CALL *fn_cuMemAddressFree)(CUdeviceptr_t ptr, size_t size);
typedef CUresult_t (CU_CALL *fn_cuMemCreate)(CUmemGenericAllocationHandle_t *handle, size_t size, const ama10_cu_mem_alloc_prop_t *prop, uint64_t flags);
typedef CUresult_t (CU_CALL *fn_cuMemRelease)(CUmemGenericAllocationHandle_t handle);
typedef CUresult_t (CU_CALL *fn_cuMemMap)(CUdeviceptr_t ptr, size_t size, size_t offset, CUmemGenericAllocationHandle_t handle, uint64_t flags);
typedef CUresult_t (CU_CALL *fn_cuMemUnmap)(CUdeviceptr_t ptr, size_t size);
typedef CUresult_t (CU_CALL *fn_cuMemSetAccess)(CUdeviceptr_t ptr, size_t size, const ama10_cu_mem_access_desc_t *desc, size_t count);

typedef struct {
    int initialized;
    int available;
    int pool_configured;
    uint64_t release_threshold_bytes;
    uint64_t active_bytes;
    uint64_t peak_active_bytes;
    uint64_t alloc_calls;
    uint64_t free_calls;
    uint64_t trim_calls;
    uint64_t vmm_mapped_bytes;
    CUmemoryPool_t default_pool;
    fn_cuInit p_cuInit;
    fn_cuDeviceGet p_cuDeviceGet;
    fn_cuDeviceGetDefaultMemPool p_cuDeviceGetDefaultMemPool;
    fn_cuMemPoolSetAttribute p_cuMemPoolSetAttribute;
    fn_cuMemPoolTrimTo p_cuMemPoolTrimTo;
    fn_cuMemAllocAsync p_cuMemAllocAsync;
    fn_cuMemFreeAsync p_cuMemFreeAsync;
    fn_cuStreamSynchronize p_cuStreamSynchronize;
    fn_cuMemAlloc_v2 p_cuMemAlloc_v2;
    fn_cuMemFree_v2 p_cuMemFree_v2;
    fn_cuMemGetInfo_v2 p_cuMemGetInfo_v2;
    fn_cuMemGetAllocationGranularity p_cuMemGetAllocationGranularity;
    fn_cuMemAddressReserve p_cuMemAddressReserve;
    fn_cuMemAddressFree p_cuMemAddressFree;
    fn_cuMemCreate p_cuMemCreate;
    fn_cuMemRelease p_cuMemRelease;
    fn_cuMemMap p_cuMemMap;
    fn_cuMemUnmap p_cuMemUnmap;
    fn_cuMemSetAccess p_cuMemSetAccess;
} ama10_vram_state_t;

static ama10_vram_state_t g_vram = {0};

#ifdef _WIN32
static volatile LONG g_vram_lock = 0;
static void ama10_lock(void) {
    while (InterlockedCompareExchange(&g_vram_lock, 1, 0) != 0) {
        SwitchToThread();
    }
}
static void ama10_unlock(void) {
    InterlockedExchange(&g_vram_lock, 0);
}
#else
static pthread_mutex_t g_vram_lock = PTHREAD_MUTEX_INITIALIZER;
static void ama10_lock(void) { pthread_mutex_lock(&g_vram_lock); }
static void ama10_unlock(void) { pthread_mutex_unlock(&g_vram_lock); }
#endif

static int ama10_vram_ensure_loaded(int device) {
    if (g_vram.initialized) {
        return g_vram.available;
    }
    g_vram.initialized = 1;
    g_vram.release_threshold_bytes = (uint64_t)128 * 1024 * 1024; /* 128 MB tight pool slack */

#ifdef _WIN32
    HMODULE lib = LoadLibraryA("nvcuda.dll");
    if (!lib) {
        g_vram.available = 0;
        return 0;
    }
    #define LOAD_CU(name) g_vram.p_##name = (fn_##name)(void *)(uintptr_t)GetProcAddress(lib, #name)
#else
    void *lib = dlopen("libcuda.so.1", RTLD_LAZY);
    if (!lib) {
        g_vram.available = 0;
        return 0;
    }
    #define LOAD_CU(name) g_vram.p_##name = (fn_##name)dlsym(lib, #name)
#endif

    LOAD_CU(cuInit);
    LOAD_CU(cuDeviceGet);
    LOAD_CU(cuDeviceGetDefaultMemPool);
    LOAD_CU(cuMemPoolSetAttribute);
    LOAD_CU(cuMemPoolTrimTo);
    LOAD_CU(cuMemAllocAsync);
    LOAD_CU(cuMemFreeAsync);
    LOAD_CU(cuStreamSynchronize);
    LOAD_CU(cuMemAlloc_v2);
    LOAD_CU(cuMemFree_v2);
    LOAD_CU(cuMemGetInfo_v2);
    LOAD_CU(cuMemGetAllocationGranularity);
    LOAD_CU(cuMemAddressReserve);
    LOAD_CU(cuMemAddressFree);
    LOAD_CU(cuMemCreate);
    LOAD_CU(cuMemRelease);
    LOAD_CU(cuMemMap);
    LOAD_CU(cuMemUnmap);
    LOAD_CU(cuMemSetAccess);
    #undef LOAD_CU

    if (!g_vram.p_cuInit || !g_vram.p_cuMemAllocAsync || !g_vram.p_cuMemFreeAsync || !g_vram.p_cuMemGetInfo_v2) {
        g_vram.available = 0;
        return 0;
    }
    g_vram.p_cuInit(0);
    g_vram.available = 1;

    if (g_vram.p_cuDeviceGet && g_vram.p_cuDeviceGetDefaultMemPool && g_vram.p_cuMemPoolSetAttribute) {
        CUdevice_t dev = 0;
        if (g_vram.p_cuDeviceGet(&dev, device >= 0 ? device : 0) == AMA10_CUDA_SUCCESS) {
            CUmemoryPool_t pool = NULL;
            if (g_vram.p_cuDeviceGetDefaultMemPool(&pool, dev) == AMA10_CUDA_SUCCESS && pool) {
                g_vram.default_pool = pool;
                uint64_t thresh = g_vram.release_threshold_bytes;
                g_vram.p_cuMemPoolSetAttribute(pool, AMA10_CU_MEMPOOL_ATTR_RELEASE_THRESHOLD, &thresh);
                g_vram.pool_configured = 1;
            }
        }
    }
    return 1;
}

AMA10_API int ama10_vram_set_release_threshold(int device, uint64_t threshold_bytes) {
    ama10_lock();
    if (!ama10_vram_ensure_loaded(device)) {
        ama10_unlock();
        return -1;
    }
    g_vram.release_threshold_bytes = threshold_bytes;
    int rc = 0;
    if (g_vram.default_pool && g_vram.p_cuMemPoolSetAttribute) {
        uint64_t thresh = threshold_bytes;
        rc = (g_vram.p_cuMemPoolSetAttribute(g_vram.default_pool, AMA10_CU_MEMPOOL_ATTR_RELEASE_THRESHOLD, &thresh) == AMA10_CUDA_SUCCESS) ? 0 : -2;
    }
    ama10_unlock();
    return rc;
}

AMA10_API int ama10_vram_trim(int device, uint64_t min_bytes_to_keep) {
    ama10_lock();
    if (!ama10_vram_ensure_loaded(device)) {
        ama10_unlock();
        return -1;
    }
    int rc = 0;
    if (g_vram.default_pool && g_vram.p_cuMemPoolTrimTo) {
        CUresult_t r = g_vram.p_cuMemPoolTrimTo(g_vram.default_pool, (size_t)min_bytes_to_keep);
        g_vram.trim_calls++;
        rc = (r == AMA10_CUDA_SUCCESS) ? 0 : -2;
    }
    ama10_unlock();
    return rc;
}

/* O(1) open-addressing C11 table tracking allocating stream per live GPU pointer
 * so cross-stream frees synchronize safely while same-stream frees stay 100% async! */
#define AMA10_PTR_MAP_CAP 16384
typedef struct {
    uintptr_t key;   /* 0 = empty, 1 = tombstone */
    CUstream_t stream;
} ama10_ptr_entry_t;

static ama10_ptr_entry_t g_ptr_map[AMA10_PTR_MAP_CAP];

static inline size_t ama10_ptr_hash(uintptr_t p) {
    uint64_t x = (uint64_t)p >> 8;
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    return (size_t)(x & (AMA10_PTR_MAP_CAP - 1));
}

static void ama10_ptr_map_put(uintptr_t ptr, CUstream_t st) {
    if (ptr <= 1) return;
    size_t idx = ama10_ptr_hash(ptr);
    for (size_t i = 0; i < AMA10_PTR_MAP_CAP; ++i) {
        size_t pos = (idx + i) & (AMA10_PTR_MAP_CAP - 1);
        uintptr_t k = g_ptr_map[pos].key;
        if (k == 0 || k == 1 || k == ptr) {
            g_ptr_map[pos].key = ptr;
            g_ptr_map[pos].stream = st;
            return;
        }
    }
}

static int ama10_ptr_map_pop(uintptr_t ptr, CUstream_t *out_st) {
    if (ptr <= 1) return 0;
    size_t idx = ama10_ptr_hash(ptr);
    for (size_t i = 0; i < AMA10_PTR_MAP_CAP; ++i) {
        size_t pos = (idx + i) & (AMA10_PTR_MAP_CAP - 1);
        uintptr_t k = g_ptr_map[pos].key;
        if (k == 0) return 0;
        if (k == ptr) {
            if (out_st) *out_st = g_ptr_map[pos].stream;
            g_ptr_map[pos].key = 1; /* tombstone */
            return 1;
        }
    }
    return 0;
}

/* PyTorch CUDAPluggableAllocator exact C ABI: void* alloc(size_t size, int device, cudaStream_t stream) */
AMA10_API void *ama10_vram_alloc(size_t size, int device, void *stream) {
    if (size == 0) return NULL;
    ama10_lock();
    if (!ama10_vram_ensure_loaded(device)) {
        ama10_unlock();
        return NULL;
    }
    CUmemoryPool_t pool = g_vram.default_pool;
    fn_cuMemAllocAsync fn_alloc = g_vram.p_cuMemAllocAsync;
    fn_cuMemPoolTrimTo fn_trim = g_vram.p_cuMemPoolTrimTo;
    ama10_unlock();

    CUdeviceptr_t dptr = 0;
    CUresult_t rc = fn_alloc(&dptr, size, (CUstream_t)stream);
    if (rc != AMA10_CUDA_SUCCESS && pool && fn_trim) {
        /* Driver-level physical page trim & immediate retry on pressure! */
        fn_trim(pool, 0);
        ama10_lock();
        g_vram.trim_calls++;
        ama10_unlock();
        rc = fn_alloc(&dptr, size, (CUstream_t)stream);
    }
    if (rc != AMA10_CUDA_SUCCESS) {
        return NULL;
    }

    ama10_lock();
    ama10_ptr_map_put((uintptr_t)dptr, (CUstream_t)stream);
    g_vram.alloc_calls++;
    g_vram.active_bytes += (uint64_t)size;
    if (g_vram.active_bytes > g_vram.peak_active_bytes) {
        g_vram.peak_active_bytes = g_vram.active_bytes;
    }
    ama10_unlock();
    return (void *)(uintptr_t)dptr;
}

/* PyTorch CUDAPluggableAllocator exact C ABI: void free(void* ptr, size_t size, int device, cudaStream_t stream) */
AMA10_API void ama10_vram_free(void *ptr, size_t size, int device, void *stream) {
    if (!ptr) return;
    ama10_lock();
    if (!ama10_vram_ensure_loaded(device)) {
        ama10_unlock();
        return;
    }
    fn_cuMemFreeAsync fn_free = g_vram.p_cuMemFreeAsync;
    fn_cuStreamSynchronize fn_sync = g_vram.p_cuStreamSynchronize;
    CUstream_t alloc_stream = NULL;
    int found = ama10_ptr_map_pop((uintptr_t)ptr, &alloc_stream);
    ama10_unlock();

    /* Cross-stream safety: synchronize ONLY when freeing on a different stream than allocated! */
    if (found && alloc_stream != (CUstream_t)stream && fn_sync) {
        fn_sync(alloc_stream);
    }
    fn_free((CUdeviceptr_t)(uintptr_t)ptr, (CUstream_t)stream);

    ama10_lock();
    g_vram.free_calls++;
    if (g_vram.active_bytes >= (uint64_t)size) {
        g_vram.active_bytes -= (uint64_t)size;
    } else {
        g_vram.active_bytes = 0;
    }
    ama10_unlock();
}

/* Live hardware + allocator telemetry in C: out_stats[8] */
AMA10_API int ama10_vram_get_stats(int device, uint64_t *out_stats) {
    if (!out_stats) return -1;
    ama10_lock();
    int ok = ama10_vram_ensure_loaded(device);
    uint64_t active_b = g_vram.active_bytes;
    uint64_t peak_b = g_vram.peak_active_bytes;
    uint64_t n_alloc = g_vram.alloc_calls;
    uint64_t n_free = g_vram.free_calls;
    uint64_t n_trim = g_vram.trim_calls;
    uint64_t vmm_b = g_vram.vmm_mapped_bytes;
    fn_cuMemGetInfo_v2 fn_info = g_vram.p_cuMemGetInfo_v2;
    ama10_unlock();

    size_t hw_free = 0, hw_total = 0;
    if (ok && fn_info) {
        fn_info(&hw_free, &hw_total);
    }
    out_stats[0] = active_b;
    out_stats[1] = peak_b;
    out_stats[2] = (uint64_t)hw_free;
    out_stats[3] = (uint64_t)hw_total;
    out_stats[4] = n_alloc;
    out_stats[5] = n_free;
    out_stats[6] = n_trim;
    out_stats[7] = vmm_b;
    return ok ? 0 : -1;
}

/*
 * 8. Pure C11 CUDA Virtual Memory Stitching (GMLake ASPLOS'24 / vAttention ASPLOS'25)
 * Reserves contiguous virtual address space and maps 2MB-granularity physical pages
 * directly via nvcuda.dll VMM APIs, with exact deterministic physical unmap/release.
 */
AMA10_API uint64_t ama10_vmm_alloc_stitched(
    int device,
    size_t req_bytes,
    uint64_t *out_handle,
    uint64_t *out_aligned_bytes
) {
    if (!out_handle || !out_aligned_bytes || req_bytes == 0) return 0;
    ama10_lock();
    int ok = ama10_vram_ensure_loaded(device);
    ama10_unlock();
    if (!ok || !g_vram.p_cuMemAddressReserve || !g_vram.p_cuMemCreate || !g_vram.p_cuMemMap || !g_vram.p_cuMemSetAccess) {
        return 0;
    }

    ama10_cu_mem_alloc_prop_t prop;
    memset(&prop, 0, sizeof(prop));
    prop.type = AMA10_CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = AMA10_CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = device >= 0 ? device : 0;

    size_t gran = 2 * 1024 * 1024;
    if (g_vram.p_cuMemGetAllocationGranularity) {
        g_vram.p_cuMemGetAllocationGranularity(&gran, &prop, AMA10_CU_MEM_ALLOC_GRANULARITY_MINIMUM);
    }
    if (gran == 0) gran = 2 * 1024 * 1024;
    size_t aligned = ((req_bytes + gran - 1) / gran) * gran;

    CUdeviceptr_t va_ptr = 0;
    if (g_vram.p_cuMemAddressReserve(&va_ptr, aligned, gran, 0, 0) != AMA10_CUDA_SUCCESS) {
        return 0;
    }
    CUmemGenericAllocationHandle_t handle = 0;
    if (g_vram.p_cuMemCreate(&handle, aligned, &prop, 0) != AMA10_CUDA_SUCCESS) {
        g_vram.p_cuMemAddressFree(va_ptr, aligned);
        return 0;
    }
    if (g_vram.p_cuMemMap(va_ptr, aligned, 0, handle, 0) != AMA10_CUDA_SUCCESS) {
        g_vram.p_cuMemRelease(handle);
        g_vram.p_cuMemAddressFree(va_ptr, aligned);
        return 0;
    }
    ama10_cu_mem_access_desc_t acc;
    memset(&acc, 0, sizeof(acc));
    acc.location = prop.location;
    acc.flags = AMA10_CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    if (g_vram.p_cuMemSetAccess(va_ptr, aligned, &acc, 1) != AMA10_CUDA_SUCCESS) {
        g_vram.p_cuMemUnmap(va_ptr, aligned);
        g_vram.p_cuMemRelease(handle);
        g_vram.p_cuMemAddressFree(va_ptr, aligned);
        return 0;
    }

    ama10_lock();
    g_vram.vmm_mapped_bytes += (uint64_t)aligned;
    ama10_unlock();

    *out_handle = (uint64_t)handle;
    *out_aligned_bytes = (uint64_t)aligned;
    return (uint64_t)va_ptr;
}

AMA10_API int ama10_vmm_free_stitched(uint64_t va_ptr, uint64_t aligned_bytes, uint64_t handle) {
    if (!va_ptr || aligned_bytes == 0) return -1;
    if (!g_vram.p_cuMemUnmap || !g_vram.p_cuMemRelease || !g_vram.p_cuMemAddressFree) return -2;

    g_vram.p_cuMemUnmap((CUdeviceptr_t)va_ptr, (size_t)aligned_bytes);
    g_vram.p_cuMemRelease((CUmemGenericAllocationHandle_t)handle);
    g_vram.p_cuMemAddressFree((CUdeviceptr_t)va_ptr, (size_t)aligned_bytes);

    ama10_lock();
    if (g_vram.vmm_mapped_bytes >= aligned_bytes) {
        g_vram.vmm_mapped_bytes -= aligned_bytes;
    } else {
        g_vram.vmm_mapped_bytes = 0;
    }
    ama10_unlock();
    return 0;
}

/*
 * 9. Pure C11 ggml_gallocr-Style Static Tensor Graph Arena Planner
 * Performs topological liveness aliasing so tensors with disjoint [first_op, last_op]
 * lifetimes share exact physical byte offsets inside a single zero-fragmentation arena.
 */
AMA10_API uint64_t ama10_arena_plan_graph(
    int n_tensors,
    const uint64_t *sizes,
    const int32_t *first_op,
    const int32_t *last_op,
    uint64_t align_bytes,
    uint64_t *out_offsets
) {
    if (n_tensors <= 0 || !sizes || !first_op || !last_op || !out_offsets) return 0;
    if (align_bytes == 0) align_bytes = 256;

    uint64_t *placed_end = (uint64_t *)calloc((size_t)n_tensors, sizeof(uint64_t));
    if (!placed_end) return 0;

    uint64_t peak = 0;
    for (int i = 0; i < n_tensors; ++i) {
        uint64_t sz = ((sizes[i] + align_bytes - 1) / align_bytes) * align_bytes;
        /* Greedy lowest-offset placement avoiding all live overlapping intervals [first_op, last_op] */
        uint64_t cand = 0;
        int moved = 1;
        while (moved) {
            moved = 0;
            for (int j = 0; j < i; ++j) {
                /* Check lifetime overlap */
                if (first_op[j] <= last_op[i] && first_op[i] <= last_op[j]) {
                    uint64_t j_start = out_offsets[j];
                    uint64_t j_end = placed_end[j];
                    if (cand < j_end && (cand + sz) > j_start) {
                        cand = j_end;
                        moved = 1;
                    }
                }
            }
        }
        out_offsets[i] = cand;
        placed_end[i] = cand + sz;
        if (placed_end[i] > peak) peak = placed_end[i];
    }

    free(placed_end);
    return peak;
}

/*
 * 10. Pure C11 Host PLE INT8 Gather & Dequantization (zero intermediate Python tensors)
 * table_int8: [vocab_size, row_dim] int8
 * token_ids:  [n_tokens] int64
 * out_f32:    [n_tokens, row_dim] float32
 */
AMA10_API void ama10_ple_int8_gather(
    const int8_t *table_int8,
    const int64_t *token_ids,
    float *out_f32,
    int n_tokens,
    int row_dim,
    int vocab_size,
    float scale
) {
    for (int t = 0; t < n_tokens; ++t) {
        int64_t tid = token_ids[t];
        if (tid < 0) tid = 0;
        if (tid >= (int64_t)vocab_size) tid = (int64_t)(vocab_size - 1);
        const int8_t *src = table_int8 + (size_t)tid * (size_t)row_dim;
        float *dst = out_f32 + (size_t)t * (size_t)row_dim;
        for (int d = 0; d < row_dim; ++d) {
            dst[d] = (float)src[d] * scale;
        }
    }
}

/*
 * 11. Pure C11 Blockwise 8-Bit AdamW Kernel (Dettmers et al., ICLR 2022)
 * Executes per-block (block_size=256) int8 m / sqrt-uint8 v AdamW update in pure C11.
 */
AMA10_API void ama10_adamw_8bit_step_c(
    float *param,
    const float *grad,
    int8_t *q_m,
    float *s_m,
    uint8_t *q_v,
    float *s_v,
    int n_elems,
    int block_size,
    float lr,
    float beta1,
    float beta2,
    float eps,
    float weight_decay,
    int step
) {
    if (n_elems <= 0 || block_size <= 0) return;
    const float bc1 = 1.0f - powf(beta1, (float)step);
    const float bc2_sqrt = sqrtf(1.0f - powf(beta2, (float)step));
    const float step_size = lr / (bc1 > 1e-12f ? bc1 : 1e-12f);
    const float wd_mult = 1.0f - lr * weight_decay;
    const int n_blocks = (n_elems + block_size - 1) / block_size;

    for (int b = 0; b < n_blocks; ++b) {
        const int start = b * block_size;
        int end = start + block_size;
        if (end > n_elems) end = n_elems;

        const float inv127 = s_m[b] / 127.0f;
        const float inv255 = s_v[b] / 255.0f;

        float m_buf[512];
        float v_root_buf[512];
        float max_m = 1e-12f;
        float max_vr = 1e-12f;
        const int len = end - start;

        for (int k = 0; k < len; ++k) {
            const int idx = start + k;
            const float g = grad[idx];
            const float m_old = (float)q_m[idx] * inv127;
            const float vr_old = (float)q_v[idx] * inv255;
            const float v_old = vr_old * vr_old;

            const float m_new = beta1 * m_old + (1.0f - beta1) * g;
            const float v_new = beta2 * v_old + (1.0f - beta2) * g * g;
            const float vr_new = sqrtf(v_new > 0.0f ? v_new : 0.0f);

            const float denom = (vr_new / bc2_sqrt) + eps;
            param[idx] = param[idx] * wd_mult - step_size * (m_new / denom);

            m_buf[k] = m_new;
            v_root_buf[k] = vr_new;
            const float am = fabsf(m_new);
            if (am > max_m) max_m = am;
            if (vr_new > max_vr) max_vr = vr_new;
        }

        s_m[b] = max_m;
        s_v[b] = max_vr;
        const float m_scale = 127.0f / max_m;
        const float v_scale = 255.0f / max_vr;
        for (int k = 0; k < len; ++k) {
            const int idx = start + k;
            float mq = roundf(m_buf[k] * m_scale);
            if (mq > 127.0f) mq = 127.0f;
            if (mq < -127.0f) mq = -127.0f;
            q_m[idx] = (int8_t)mq;

            float vq = roundf(v_root_buf[k] * v_scale);
            if (vq > 255.0f) vq = 255.0f;
            if (vq < 0.0f) vq = 0.0f;
            q_v[idx] = (uint8_t)vq;
        }
    }
}


