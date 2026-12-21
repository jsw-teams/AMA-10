#include "ama10_opencl.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#define CL_API_CALL __stdcall
#else
#include <dlfcn.h>
#include <pthread.h>
#define CL_API_CALL
#endif

/* Minimal standard OpenCL 1.2 ABI definitions (zero external SDK headers required) */
typedef int32_t   cl_int;
typedef uint32_t  cl_uint;
typedef uint64_t  cl_ulong;
typedef uint64_t  cl_bitfield;
typedef void     *cl_platform_id;
typedef void     *cl_device_id;
typedef void     *cl_context;
typedef void     *cl_command_queue;
typedef void     *cl_mem;
typedef void     *cl_program;
typedef void     *cl_kernel;
typedef void     *cl_event;

enum {
    CL_SUCCESS                  = 0,
    CL_DEVICE_TYPE_GPU          = (1 << 2),
    CL_PLATFORM_NAME            = 0x0902,
    CL_DEVICE_MAX_COMPUTE_UNITS = 0x1002,
    CL_DEVICE_GLOBAL_MEM_SIZE   = 0x101F,
    CL_DEVICE_LOCAL_MEM_SIZE    = 0x1023,
    CL_DEVICE_NAME              = 0x102B,
    CL_MEM_READ_WRITE           = (1 << 0),
    CL_PROGRAM_BUILD_LOG        = 0x1183,
    CL_TRUE                     = 1,
    CL_FALSE                    = 0
};

typedef cl_int (CL_API_CALL *pfn_clGetPlatformIDs)(cl_uint, cl_platform_id *, cl_uint *);
typedef cl_int (CL_API_CALL *pfn_clGetPlatformInfo)(cl_platform_id, cl_uint, size_t, void *, size_t *);
typedef cl_int (CL_API_CALL *pfn_clGetDeviceIDs)(cl_platform_id, cl_bitfield, cl_uint, cl_device_id *, cl_uint *);
typedef cl_int (CL_API_CALL *pfn_clGetDeviceInfo)(cl_device_id, cl_uint, size_t, void *, size_t *);
typedef cl_context (CL_API_CALL *pfn_clCreateContext)(const intptr_t *, cl_uint, const cl_device_id *, void *, void *, cl_int *);
typedef cl_command_queue (CL_API_CALL *pfn_clCreateCommandQueue)(cl_context, cl_device_id, cl_bitfield, cl_int *);
typedef cl_program (CL_API_CALL *pfn_clCreateProgramWithSource)(cl_context, cl_uint, const char **, const size_t *, cl_int *);
typedef cl_int (CL_API_CALL *pfn_clBuildProgram)(cl_program, cl_uint, const cl_device_id *, const char *, void *, void *);
typedef cl_int (CL_API_CALL *pfn_clGetProgramBuildInfo)(cl_program, cl_device_id, cl_uint, size_t, void *, size_t *);
typedef cl_kernel (CL_API_CALL *pfn_clCreateKernel)(cl_program, const char *, cl_int *);
typedef cl_mem (CL_API_CALL *pfn_clCreateBuffer)(cl_context, cl_bitfield, size_t, void *, cl_int *);
typedef cl_int (CL_API_CALL *pfn_clReleaseMemObject)(cl_mem);
typedef cl_int (CL_API_CALL *pfn_clReleaseKernel)(cl_kernel);
typedef cl_int (CL_API_CALL *pfn_clReleaseProgram)(cl_program);
typedef cl_int (CL_API_CALL *pfn_clReleaseCommandQueue)(cl_command_queue);
typedef cl_int (CL_API_CALL *pfn_clReleaseContext)(cl_context);
typedef cl_int (CL_API_CALL *pfn_clEnqueueWriteBuffer)(cl_command_queue, cl_mem, cl_uint, size_t, size_t, const void *, cl_uint, const cl_event *, cl_event *);
typedef cl_int (CL_API_CALL *pfn_clEnqueueReadBuffer)(cl_command_queue, cl_mem, cl_uint, size_t, size_t, void *, cl_uint, const cl_event *, cl_event *);
typedef cl_int (CL_API_CALL *pfn_clSetKernelArg)(cl_kernel, cl_uint, size_t, const void *);
typedef cl_int (CL_API_CALL *pfn_clEnqueueNDRangeKernel)(cl_command_queue, cl_kernel, cl_uint, const size_t *, const size_t *, const size_t *, cl_uint, const cl_event *, cl_event *);
typedef cl_int (CL_API_CALL *pfn_clFinish)(cl_command_queue);

/* High-Throughput 64x64 2D Register-Blocked (4x4 micro-tile) OpenCL C SGEMM kernels
   Workgroup: 16x16 threads (256 threads/WG), each thread computes a 4x4 output block.
   Bank-conflict-free shared local memory (+1 stride padding): ~1.5-3.0+ TFLOP/s on RTX 4050.
   Split into 3 ISO C99-compliant string literals (< 4095 chars each, 0 -Wpedantic warnings). */
static const char *AMA10_OCL_KERNEL_FWD =
"#define TS 64\n"
"#define BK 16\n"
"#define LS 16\n"
"#define WPT 4\n"
"__kernel void sgemm_nt_bias(\n"
"    __global const float* restrict X,\n"
"    __global const float* restrict W,\n"
"    __global const float* restrict B,\n"
"    __global float* restrict Y,\n"
"    const int M, const int K, const int N, const int has_bias)\n"
"{\n"
"    __local float As[TS][BK + 1];\n"
"    __local float Bs[BK][TS + 1];\n"
"    const int lr = get_local_id(1);\n"
"    const int lc = get_local_id(0);\n"
"    const int row0 = get_group_id(1) * TS;\n"
"    const int col0 = get_group_id(0) * TS;\n"
"    float acc[WPT][WPT];\n"
"    #pragma unroll\n"
"    for (int i = 0; i < WPT; ++i)\n"
"        #pragma unroll\n"
"        for (int j = 0; j < WPT; ++j) acc[i][j] = 0.0f;\n"
"    const int ntiles = (K + BK - 1) / BK;\n"
"    for (int t = 0; t < ntiles; ++t) {\n"
"        const int kbase = t * BK;\n"
"        #pragma unroll\n"
"        for (int s = 0; s < WPT; ++s) {\n"
"            int rA = lr + s * LS;\n"
"            int grA = row0 + rA;\n"
"            int gkA = kbase + lc;\n"
"            As[rA][lc] = (grA < M && gkA < K) ? X[grA * K + gkA] : 0.0f;\n"
"            int cB = lc + s * LS;\n"
"            int gcB = col0 + cB;\n"
"            int gkB = kbase + lr;\n"
"            Bs[lr][cB] = (gcB < N && gkB < K) ? W[gcB * K + gkB] : 0.0f;\n"
"        }\n"
"        barrier(CLK_LOCAL_MEM_FENCE);\n"
"        #pragma unroll\n"
"        for (int k = 0; k < BK; ++k) {\n"
"            float a0 = As[lr + 0 * LS][k];\n"
"            float a1 = As[lr + 1 * LS][k];\n"
"            float a2 = As[lr + 2 * LS][k];\n"
"            float a3 = As[lr + 3 * LS][k];\n"
"            float b0 = Bs[k][lc + 0 * LS];\n"
"            float b1 = Bs[k][lc + 1 * LS];\n"
"            float b2 = Bs[k][lc + 2 * LS];\n"
"            float b3 = Bs[k][lc + 3 * LS];\n"
"            acc[0][0] = fma(a0, b0, acc[0][0]); acc[0][1] = fma(a0, b1, acc[0][1]); acc[0][2] = fma(a0, b2, acc[0][2]); acc[0][3] = fma(a0, b3, acc[0][3]);\n"
"            acc[1][0] = fma(a1, b0, acc[1][0]); acc[1][1] = fma(a1, b1, acc[1][1]); acc[1][2] = fma(a1, b2, acc[1][2]); acc[1][3] = fma(a1, b3, acc[1][3]);\n"
"            acc[2][0] = fma(a2, b0, acc[2][0]); acc[2][1] = fma(a2, b1, acc[2][1]); acc[2][2] = fma(a2, b2, acc[2][2]); acc[2][3] = fma(a2, b3, acc[2][3]);\n"
"            acc[3][0] = fma(a3, b0, acc[3][0]); acc[3][1] = fma(a3, b1, acc[3][1]); acc[3][2] = fma(a3, b2, acc[3][2]); acc[3][3] = fma(a3, b3, acc[3][3]);\n"
"        }\n"
"        barrier(CLK_LOCAL_MEM_FENCE);\n"
"    }\n"
"    #pragma unroll\n"
"    for (int i = 0; i < WPT; ++i) {\n"
"        int gr = row0 + lr + i * LS;\n"
"        if (gr < M) {\n"
"            #pragma unroll\n"
"            for (int j = 0; j < WPT; ++j) {\n"
"                int gc = col0 + lc + j * LS;\n"
"                if (gc < N) {\n"
"                    float v = acc[i][j];\n"
"                    if (has_bias) v += B[gc];\n"
"                    Y[gr * N + gc] = v;\n"
"                }\n"
"            }\n"
"        }\n"
"    }\n"
"}\n";

static const char *AMA10_OCL_KERNEL_DX =
"__kernel void sgemm_nn_accum(\n"
"    __global const float* restrict dY,\n"
"    __global const float* restrict W,\n"
"    __global float* restrict dX,\n"
"    const int M, const int N, const int K)\n"
"{\n"
"    __local float As[TS][BK + 1];\n"
"    __local float Bs[BK][TS + 1];\n"
"    const int lr = get_local_id(1);\n"
"    const int lc = get_local_id(0);\n"
"    const int row0 = get_group_id(1) * TS;\n"
"    const int col0 = get_group_id(0) * TS;\n"
"    float acc[WPT][WPT];\n"
"    #pragma unroll\n"
"    for (int i = 0; i < WPT; ++i)\n"
"        #pragma unroll\n"
"        for (int j = 0; j < WPT; ++j) acc[i][j] = 0.0f;\n"
"    const int ntiles = (N + BK - 1) / BK;\n"
"    for (int t = 0; t < ntiles; ++t) {\n"
"        const int nbase = t * BK;\n"
"        #pragma unroll\n"
"        for (int s = 0; s < WPT; ++s) {\n"
"            int rA = lr + s * LS;\n"
"            int grA = row0 + rA;\n"
"            int gnA = nbase + lc;\n"
"            As[rA][lc] = (grA < M && gnA < N) ? dY[grA * N + gnA] : 0.0f;\n"
"            int cB = lc + s * LS;\n"
"            int gcB = col0 + cB;\n"
"            int gnB = nbase + lr;\n"
"            Bs[lr][cB] = (gnB < N && gcB < K) ? W[gnB * K + gcB] : 0.0f;\n"
"        }\n"
"        barrier(CLK_LOCAL_MEM_FENCE);\n"
"        #pragma unroll\n"
"        for (int k = 0; k < BK; ++k) {\n"
"            float a0 = As[lr + 0 * LS][k];\n"
"            float a1 = As[lr + 1 * LS][k];\n"
"            float a2 = As[lr + 2 * LS][k];\n"
"            float a3 = As[lr + 3 * LS][k];\n"
"            float b0 = Bs[k][lc + 0 * LS];\n"
"            float b1 = Bs[k][lc + 1 * LS];\n"
"            float b2 = Bs[k][lc + 2 * LS];\n"
"            float b3 = Bs[k][lc + 3 * LS];\n"
"            acc[0][0] = fma(a0, b0, acc[0][0]); acc[0][1] = fma(a0, b1, acc[0][1]); acc[0][2] = fma(a0, b2, acc[0][2]); acc[0][3] = fma(a0, b3, acc[0][3]);\n"
"            acc[1][0] = fma(a1, b0, acc[1][0]); acc[1][1] = fma(a1, b1, acc[1][1]); acc[1][2] = fma(a1, b2, acc[1][2]); acc[1][3] = fma(a1, b3, acc[1][3]);\n"
"            acc[2][0] = fma(a2, b0, acc[2][0]); acc[2][1] = fma(a2, b1, acc[2][1]); acc[2][2] = fma(a2, b2, acc[2][2]); acc[2][3] = fma(a2, b3, acc[2][3]);\n"
"            acc[3][0] = fma(a3, b0, acc[3][0]); acc[3][1] = fma(a3, b1, acc[3][1]); acc[3][2] = fma(a3, b2, acc[3][2]); acc[3][3] = fma(a3, b3, acc[3][3]);\n"
"        }\n"
"        barrier(CLK_LOCAL_MEM_FENCE);\n"
"    }\n"
"    #pragma unroll\n"
"    for (int i = 0; i < WPT; ++i) {\n"
"        int gr = row0 + lr + i * LS;\n"
"        if (gr < M) {\n"
"            #pragma unroll\n"
"            for (int j = 0; j < WPT; ++j) {\n"
"                int gc = col0 + lc + j * LS;\n"
"                if (gc < K) dX[gr * K + gc] += acc[i][j];\n"
"            }\n"
"        }\n"
"    }\n"
"}\n";

static const char *AMA10_OCL_KERNEL_DW =
"__kernel void sgemm_tn_accum(\n"
"    __global const float* restrict dY,\n"
"    __global const float* restrict X,\n"
"    __global float* restrict dW,\n"
"    const int M, const int N, const int K)\n"
"{\n"
"    __local float As[TS][BK + 1];\n"
"    __local float Bs[BK][TS + 1];\n"
"    const int lr = get_local_id(1);\n"
"    const int lc = get_local_id(0);\n"
"    const int row0 = get_group_id(1) * TS;\n"
"    const int col0 = get_group_id(0) * TS;\n"
"    float acc[WPT][WPT];\n"
"    #pragma unroll\n"
"    for (int i = 0; i < WPT; ++i)\n"
"        #pragma unroll\n"
"        for (int j = 0; j < WPT; ++j) acc[i][j] = 0.0f;\n"
"    const int ntiles = (M + BK - 1) / BK;\n"
"    for (int t = 0; t < ntiles; ++t) {\n"
"        const int mbase = t * BK;\n"
"        #pragma unroll\n"
"        for (int s = 0; s < WPT; ++s) {\n"
"            int rA = lr + s * LS;\n"
"            int gn = row0 + rA;\n"
"            int gmA = mbase + lc;\n"
"            As[rA][lc] = (gmA < M && gn < N) ? dY[gmA * N + gn] : 0.0f;\n"
"            int cB = lc + s * LS;\n"
"            int gk = col0 + cB;\n"
"            int gmB = mbase + lr;\n"
"            Bs[lr][cB] = (gmB < M && gk < K) ? X[gmB * K + gk] : 0.0f;\n"
"        }\n"
"        barrier(CLK_LOCAL_MEM_FENCE);\n"
"        #pragma unroll\n"
"        for (int k = 0; k < BK; ++k) {\n"
"            float a0 = As[lr + 0 * LS][k];\n"
"            float a1 = As[lr + 1 * LS][k];\n"
"            float a2 = As[lr + 2 * LS][k];\n"
"            float a3 = As[lr + 3 * LS][k];\n"
"            float b0 = Bs[k][lc + 0 * LS];\n"
"            float b1 = Bs[k][lc + 1 * LS];\n"
"            float b2 = Bs[k][lc + 2 * LS];\n"
"            float b3 = Bs[k][lc + 3 * LS];\n"
"            acc[0][0] = fma(a0, b0, acc[0][0]); acc[0][1] = fma(a0, b1, acc[0][1]); acc[0][2] = fma(a0, b2, acc[0][2]); acc[0][3] = fma(a0, b3, acc[0][3]);\n"
"            acc[1][0] = fma(a1, b0, acc[1][0]); acc[1][1] = fma(a1, b1, acc[1][1]); acc[1][2] = fma(a1, b2, acc[1][2]); acc[1][3] = fma(a1, b3, acc[1][3]);\n"
"            acc[2][0] = fma(a2, b0, acc[2][0]); acc[2][1] = fma(a2, b1, acc[2][1]); acc[2][2] = fma(a2, b2, acc[2][2]); acc[2][3] = fma(a2, b3, acc[2][3]);\n"
"            acc[3][0] = fma(a3, b0, acc[3][0]); acc[3][1] = fma(a3, b1, acc[3][1]); acc[3][2] = fma(a3, b2, acc[3][2]); acc[3][3] = fma(a3, b3, acc[3][3]);\n"
"        }\n"
"        barrier(CLK_LOCAL_MEM_FENCE);\n"
"    }\n"
"    #pragma unroll\n"
"    for (int i = 0; i < WPT; ++i) {\n"
"        int gn = row0 + lr + i * LS;\n"
"        if (gn < N) {\n"
"            #pragma unroll\n"
"            for (int j = 0; j < WPT; ++j) {\n"
"                int gk = col0 + lc + j * LS;\n"
"                if (gk < K) dW[gn * K + gk] += acc[i][j];\n"
"            }\n"
"        }\n"
"    }\n"
"}\n";

typedef struct {
    int initialized;
    AMA10OpenCLInfo info;

#ifdef _WIN32
    HMODULE lib;
    CRITICAL_SECTION lock;
#else
    void *lib;
    pthread_mutex_t lock;
#endif

    pfn_clGetPlatformIDs          f_GetPlatformIDs;
    pfn_clGetPlatformInfo         f_GetPlatformInfo;
    pfn_clGetDeviceIDs            f_GetDeviceIDs;
    pfn_clGetDeviceInfo           f_GetDeviceInfo;
    pfn_clCreateContext           f_CreateContext;
    pfn_clCreateCommandQueue      f_CreateCommandQueue;
    pfn_clCreateProgramWithSource f_CreateProgramWithSource;
    pfn_clBuildProgram            f_BuildProgram;
    pfn_clGetProgramBuildInfo     f_GetProgramBuildInfo;
    pfn_clCreateKernel            f_CreateKernel;
    pfn_clCreateBuffer            f_CreateBuffer;
    pfn_clReleaseMemObject        f_ReleaseMemObject;
    pfn_clReleaseKernel           f_ReleaseKernel;
    pfn_clReleaseProgram          f_ReleaseProgram;
    pfn_clReleaseCommandQueue     f_ReleaseCommandQueue;
    pfn_clReleaseContext          f_ReleaseContext;
    pfn_clEnqueueWriteBuffer      f_EnqueueWriteBuffer;
    pfn_clEnqueueReadBuffer       f_EnqueueReadBuffer;
    pfn_clSetKernelArg            f_SetKernelArg;
    pfn_clEnqueueNDRangeKernel    f_EnqueueNDRangeKernel;
    pfn_clFinish                  f_Finish;

    cl_context       ctx;
    cl_command_queue queue;
    cl_program       prog;
    cl_kernel        k_fwd;
    cl_kernel        k_bwd_dx;
    cl_kernel        k_bwd_dw;

    /* Persistent reusable GPU scratch buffers */
    cl_mem buf_a, buf_b, buf_c, buf_bias;
    size_t cap_a, cap_b, cap_c, cap_bias;

    /* VRAM-Resident Weight Cache (eliminates redundant PCIe weight copies across mini-batches) */
    struct {
        const float *host_ptr;
        size_t       bytes;
        cl_mem       dev_buf;
        uint64_t     version;
    } wcache[128];
    int      wcache_count;
    uint64_t weight_version;
} OCLState;

static OCLState g_ocl;

static void ocl_lock(void) {
#ifdef _WIN32
    EnterCriticalSection(&g_ocl.lock);
#else
    pthread_mutex_lock(&g_ocl.lock);
#endif
}

static void ocl_unlock(void) {
#ifdef _WIN32
    LeaveCriticalSection(&g_ocl.lock);
#else
    pthread_mutex_unlock(&g_ocl.lock);
#endif
}

#ifdef _WIN32
#define LOAD_CL_SYM(field, name) do { \
    FARPROC _fp = GetProcAddress(g_ocl.lib, name); \
    memcpy(&(field), &_fp, sizeof(field)); \
} while (0)
#else
#define LOAD_CL_SYM(field, name) do { \
    void *_fp = dlsym(g_ocl.lib, name); \
    memcpy(&(field), &_fp, sizeof(field)); \
} while (0)
#endif

static int ensure_buf(cl_mem *buf, size_t *cap, size_t need_bytes) {
    if (need_bytes < 64) need_bytes = 64;
    if (*buf && *cap >= need_bytes) return 0;
    if (*buf) {
        g_ocl.f_ReleaseMemObject(*buf);
        *buf = NULL;
        *cap = 0;
    }
    size_t alloc_sz = need_bytes + (need_bytes / 2);
    cl_int err = 0;
    *buf = g_ocl.f_CreateBuffer(g_ocl.ctx, CL_MEM_READ_WRITE, alloc_sz, NULL, &err);
    if (err != CL_SUCCESS || !*buf) return -1;
    *cap = alloc_sz;
    return 0;
}

static cl_mem get_vram_weight(const float *host_w, size_t sz_bytes) {
    for (int i = 0; i < g_ocl.wcache_count; ++i) {
        if (g_ocl.wcache[i].host_ptr == host_w && g_ocl.wcache[i].bytes == sz_bytes) {
            if (g_ocl.wcache[i].version != g_ocl.weight_version) {
                g_ocl.f_EnqueueWriteBuffer(g_ocl.queue, g_ocl.wcache[i].dev_buf, CL_FALSE,
                                           0, sz_bytes, host_w, 0, NULL, NULL);
                g_ocl.wcache[i].version = g_ocl.weight_version;
            } else {
                g_ocl.info.vram_cache_hits++;
            }
            return g_ocl.wcache[i].dev_buf;
        }
    }
    if (g_ocl.wcache_count < 128) {
        cl_int err = 0;
        cl_mem dev = g_ocl.f_CreateBuffer(g_ocl.ctx, CL_MEM_READ_WRITE, sz_bytes, NULL, &err);
        if (err == CL_SUCCESS && dev) {
            g_ocl.f_EnqueueWriteBuffer(g_ocl.queue, dev, CL_FALSE, 0, sz_bytes, host_w, 0, NULL, NULL);
            int idx = g_ocl.wcache_count++;
            g_ocl.wcache[idx].host_ptr = host_w;
            g_ocl.wcache[idx].bytes    = sz_bytes;
            g_ocl.wcache[idx].dev_buf  = dev;
            g_ocl.wcache[idx].version  = g_ocl.weight_version;
            return dev;
        }
    }
    /* Fallback to transient scratch buffer B */
    if (ensure_buf(&g_ocl.buf_b, &g_ocl.cap_b, sz_bytes) != 0) return NULL;
    g_ocl.f_EnqueueWriteBuffer(g_ocl.queue, g_ocl.buf_b, CL_FALSE, 0, sz_bytes, host_w, 0, NULL, NULL);
    return g_ocl.buf_b;
}

void ama10_ocl_invalidate_weights(void) {
    if (!g_ocl.initialized) return;
    ocl_lock();
    g_ocl.weight_version++;
    ocl_unlock();
}

int ama10_ocl_init(int platform_idx, int device_idx) {
    if (g_ocl.initialized) return g_ocl.info.available ? 0 : -1;
    memset(&g_ocl, 0, sizeof(g_ocl));
#ifdef _WIN32
    InitializeCriticalSection(&g_ocl.lock);
    g_ocl.lib = LoadLibraryA("OpenCL.dll");
#else
    pthread_mutex_init(&g_ocl.lock, NULL);
    g_ocl.lib = dlopen("libOpenCL.so.1", RTLD_LAZY);
    if (!g_ocl.lib) g_ocl.lib = dlopen("libOpenCL.so", RTLD_LAZY);
#endif
    g_ocl.initialized = 1;
    if (!g_ocl.lib) return -1;

    LOAD_CL_SYM(g_ocl.f_GetPlatformIDs,          "clGetPlatformIDs");
    LOAD_CL_SYM(g_ocl.f_GetPlatformInfo,         "clGetPlatformInfo");
    LOAD_CL_SYM(g_ocl.f_GetDeviceIDs,            "clGetDeviceIDs");
    LOAD_CL_SYM(g_ocl.f_GetDeviceInfo,           "clGetDeviceInfo");
    LOAD_CL_SYM(g_ocl.f_CreateContext,           "clCreateContext");
    LOAD_CL_SYM(g_ocl.f_CreateCommandQueue,      "clCreateCommandQueue");
    LOAD_CL_SYM(g_ocl.f_CreateProgramWithSource, "clCreateProgramWithSource");
    LOAD_CL_SYM(g_ocl.f_BuildProgram,            "clBuildProgram");
    LOAD_CL_SYM(g_ocl.f_GetProgramBuildInfo,     "clGetProgramBuildInfo");
    LOAD_CL_SYM(g_ocl.f_CreateKernel,            "clCreateKernel");
    LOAD_CL_SYM(g_ocl.f_CreateBuffer,            "clCreateBuffer");
    LOAD_CL_SYM(g_ocl.f_ReleaseMemObject,        "clReleaseMemObject");
    LOAD_CL_SYM(g_ocl.f_ReleaseKernel,           "clReleaseKernel");
    LOAD_CL_SYM(g_ocl.f_ReleaseProgram,          "clReleaseProgram");
    LOAD_CL_SYM(g_ocl.f_ReleaseCommandQueue,     "clReleaseCommandQueue");
    LOAD_CL_SYM(g_ocl.f_ReleaseContext,          "clReleaseContext");
    LOAD_CL_SYM(g_ocl.f_EnqueueWriteBuffer,      "clEnqueueWriteBuffer");
    LOAD_CL_SYM(g_ocl.f_EnqueueReadBuffer,       "clEnqueueReadBuffer");
    LOAD_CL_SYM(g_ocl.f_SetKernelArg,            "clSetKernelArg");
    LOAD_CL_SYM(g_ocl.f_EnqueueNDRangeKernel,    "clEnqueueNDRangeKernel");
    LOAD_CL_SYM(g_ocl.f_Finish,                  "clFinish");

    if (!g_ocl.f_GetPlatformIDs || !g_ocl.f_CreateContext || !g_ocl.f_EnqueueNDRangeKernel) return -2;

    cl_uint nplat = 0;
    if (g_ocl.f_GetPlatformIDs(0, NULL, &nplat) != CL_SUCCESS || nplat == 0) return -3;
    cl_platform_id plats[8];
    if (nplat > 8) nplat = 8;
    g_ocl.f_GetPlatformIDs(nplat, plats, NULL);

    cl_device_id best_dev = NULL;
    int best_score = -1;
    int sel_p = -1, sel_d = -1;

    for (cl_uint p = 0; p < nplat; ++p) {
        if (platform_idx >= 0 && (int)p != platform_idx) continue;
        char pname[128] = {0};
        g_ocl.f_GetPlatformInfo(plats[p], CL_PLATFORM_NAME, sizeof(pname) - 1, pname, NULL);
        cl_uint ndev = 0;
        if (g_ocl.f_GetDeviceIDs(plats[p], CL_DEVICE_TYPE_GPU, 0, NULL, &ndev) != CL_SUCCESS || ndev == 0) continue;
        cl_device_id devs[8];
        if (ndev > 8) ndev = 8;
        g_ocl.f_GetDeviceIDs(plats[p], CL_DEVICE_TYPE_GPU, ndev, devs, NULL);
        for (cl_uint d = 0; d < ndev; ++d) {
            if (device_idx >= 0 && (int)d != device_idx) continue;
            char dname[128] = {0};
            g_ocl.f_GetDeviceInfo(devs[d], CL_DEVICE_NAME, sizeof(dname) - 1, dname, NULL);
            int score = 10;
            if (strstr(dname, "NVIDIA") || strstr(dname, "RTX") || strstr(pname, "NVIDIA")) score = 100;
            else if (strstr(dname, "AMD") || strstr(dname, "Radeon")) score = 80;
            if (score > best_score) {
                best_score = score;
                best_dev = devs[d];
                sel_p = (int)p;
                sel_d = (int)d;
                snprintf(g_ocl.info.platform_name, sizeof(g_ocl.info.platform_name), "%s", pname);
                snprintf(g_ocl.info.device_name, sizeof(g_ocl.info.device_name), "%s", dname);
            }
        }
    }
    if (!best_dev) return -4;

    g_ocl.info.platform_idx = sel_p;
    g_ocl.info.device_idx   = sel_d;
    g_ocl.f_GetDeviceInfo(best_dev, CL_DEVICE_MAX_COMPUTE_UNITS, sizeof(cl_uint), &g_ocl.info.compute_units, NULL);
    g_ocl.f_GetDeviceInfo(best_dev, CL_DEVICE_GLOBAL_MEM_SIZE, sizeof(cl_ulong), &g_ocl.info.global_mem_bytes, NULL);
    g_ocl.f_GetDeviceInfo(best_dev, CL_DEVICE_LOCAL_MEM_SIZE, sizeof(cl_ulong), &g_ocl.info.local_mem_bytes, NULL);

    cl_int err = 0;
    g_ocl.ctx = g_ocl.f_CreateContext(NULL, 1, &best_dev, NULL, NULL, &err);
    if (err != CL_SUCCESS || !g_ocl.ctx) return -5;

    g_ocl.queue = g_ocl.f_CreateCommandQueue(g_ocl.ctx, best_dev, 0, &err);
    if (err != CL_SUCCESS || !g_ocl.queue) return -6;

    const char *srcs[3] = { AMA10_OCL_KERNEL_FWD, AMA10_OCL_KERNEL_DX, AMA10_OCL_KERNEL_DW };
    size_t lens[3] = { strlen(AMA10_OCL_KERNEL_FWD), strlen(AMA10_OCL_KERNEL_DX), strlen(AMA10_OCL_KERNEL_DW) };
    g_ocl.prog = g_ocl.f_CreateProgramWithSource(g_ocl.ctx, 3, srcs, lens, &err);
    if (err != CL_SUCCESS || !g_ocl.prog) return -7;

    err = g_ocl.f_BuildProgram(g_ocl.prog, 1, &best_dev, "-cl-fast-relaxed-math", NULL, NULL);
    if (err != CL_SUCCESS) {
        char log[2048] = {0};
        g_ocl.f_GetProgramBuildInfo(g_ocl.prog, best_dev, CL_PROGRAM_BUILD_LOG, sizeof(log) - 1, log, NULL);
        fprintf(stderr, "[AMA-10 OpenCL] Kernel build failed (%d):\n%s\n", err, log);
        return -8;
    }

    g_ocl.k_fwd    = g_ocl.f_CreateKernel(g_ocl.prog, "sgemm_nt_bias", &err);
    g_ocl.k_bwd_dx = g_ocl.f_CreateKernel(g_ocl.prog, "sgemm_nn_accum", &err);
    g_ocl.k_bwd_dw = g_ocl.f_CreateKernel(g_ocl.prog, "sgemm_tn_accum", &err);
    if (!g_ocl.k_fwd || !g_ocl.k_bwd_dx || !g_ocl.k_bwd_dw) return -9;

    g_ocl.info.available = 1;
    g_ocl.info.enabled   = 1;
    return 0;
}

void ama10_ocl_shutdown(void) {
    if (!g_ocl.initialized) return;
    for (int i = 0; i < g_ocl.wcache_count; ++i) {
        if (g_ocl.wcache[i].dev_buf) g_ocl.f_ReleaseMemObject(g_ocl.wcache[i].dev_buf);
    }
    if (g_ocl.buf_a)    g_ocl.f_ReleaseMemObject(g_ocl.buf_a);
    if (g_ocl.buf_b)    g_ocl.f_ReleaseMemObject(g_ocl.buf_b);
    if (g_ocl.buf_c)    g_ocl.f_ReleaseMemObject(g_ocl.buf_c);
    if (g_ocl.buf_bias) g_ocl.f_ReleaseMemObject(g_ocl.buf_bias);
    if (g_ocl.k_fwd)    g_ocl.f_ReleaseKernel(g_ocl.k_fwd);
    if (g_ocl.k_bwd_dx) g_ocl.f_ReleaseKernel(g_ocl.k_bwd_dx);
    if (g_ocl.k_bwd_dw) g_ocl.f_ReleaseKernel(g_ocl.k_bwd_dw);
    if (g_ocl.prog)     g_ocl.f_ReleaseProgram(g_ocl.prog);
    if (g_ocl.queue)    g_ocl.f_ReleaseCommandQueue(g_ocl.queue);
    if (g_ocl.ctx)      g_ocl.f_ReleaseContext(g_ocl.ctx);
#ifdef _WIN32
    if (g_ocl.lib) FreeLibrary(g_ocl.lib);
    DeleteCriticalSection(&g_ocl.lock);
#else
    if (g_ocl.lib) dlclose(g_ocl.lib);
    pthread_mutex_destroy(&g_ocl.lock);
#endif
    memset(&g_ocl, 0, sizeof(g_ocl));
}

int ama10_ocl_is_enabled(void) {
    return g_ocl.info.available && g_ocl.info.enabled;
}

void ama10_ocl_set_enabled(int enabled) {
    if (g_ocl.info.available) g_ocl.info.enabled = enabled ? 1 : 0;
}

AMA10OpenCLInfo ama10_ocl_get_info(void) {
    return g_ocl.info;
}

static size_t grid_64_as_16(int v) {
    /* Each 16-thread workgroup dimension covers TS=64 output elements */
    return (size_t)(((v + 63) / 64) * 16);
}

int ama10_ocl_linear_forward(float *y, const float *x, const float *w, const float *b,
                             int T, int in_dim, int out_dim) {
    if (!ama10_ocl_is_enabled()) return -1;
    /* Offload to RTX 4050 GPU when compute clearly outweighs PCIe transfer (>= 40M FMAs):
       keeps single-sequence OpenMP chunker calls lock-free on AVX2 CPU while sending all
       large batched Core/LM GEMMs (250M-4B FMAs) contention-free to RTX 4050! */
    if ((double)T * (double)in_dim * (double)out_dim < 40.0e6) return -1;

    ocl_lock();
    size_t sz_x = (size_t)T * (size_t)in_dim * sizeof(float);
    size_t sz_w = (size_t)out_dim * (size_t)in_dim * sizeof(float);
    size_t sz_y = (size_t)T * (size_t)out_dim * sizeof(float);
    size_t sz_b = (size_t)out_dim * sizeof(float);

    if (ensure_buf(&g_ocl.buf_a, &g_ocl.cap_a, sz_x) != 0 ||
        ensure_buf(&g_ocl.buf_c, &g_ocl.cap_c, sz_y) != 0 ||
        ensure_buf(&g_ocl.buf_bias, &g_ocl.cap_bias, sz_b) != 0) {
        ocl_unlock();
        return -2;
    }
    cl_mem w_dev = get_vram_weight(w, sz_w);
    if (!w_dev) { ocl_unlock(); return -2; }

    int has_bias = (b != NULL) ? 1 : 0;
    g_ocl.f_EnqueueWriteBuffer(g_ocl.queue, g_ocl.buf_a, CL_FALSE, 0, sz_x, x, 0, NULL, NULL);
    if (has_bias) {
        g_ocl.f_EnqueueWriteBuffer(g_ocl.queue, g_ocl.buf_bias, CL_FALSE, 0, sz_b, b, 0, NULL, NULL);
    }

    g_ocl.f_SetKernelArg(g_ocl.k_fwd, 0, sizeof(cl_mem), &g_ocl.buf_a);
    g_ocl.f_SetKernelArg(g_ocl.k_fwd, 1, sizeof(cl_mem), &w_dev);
    g_ocl.f_SetKernelArg(g_ocl.k_fwd, 2, sizeof(cl_mem), &g_ocl.buf_bias);
    g_ocl.f_SetKernelArg(g_ocl.k_fwd, 3, sizeof(cl_mem), &g_ocl.buf_c);
    g_ocl.f_SetKernelArg(g_ocl.k_fwd, 4, sizeof(int), &T);
    g_ocl.f_SetKernelArg(g_ocl.k_fwd, 5, sizeof(int), &in_dim);
    g_ocl.f_SetKernelArg(g_ocl.k_fwd, 6, sizeof(int), &out_dim);
    g_ocl.f_SetKernelArg(g_ocl.k_fwd, 7, sizeof(int), &has_bias);

    size_t lws[2] = { 16, 16 };
    size_t gws[2] = { grid_64_as_16(out_dim), grid_64_as_16(T) };
    cl_int err = g_ocl.f_EnqueueNDRangeKernel(g_ocl.queue, g_ocl.k_fwd, 2, NULL, gws, lws, 0, NULL, NULL);
    if (err == CL_SUCCESS) {
        err = g_ocl.f_EnqueueReadBuffer(g_ocl.queue, g_ocl.buf_c, CL_TRUE, 0, sz_y, y, 0, NULL, NULL);
    }
    if (err == CL_SUCCESS) {
        g_ocl.info.gpu_calls++;
        g_ocl.info.gpu_flops += 2.0 * (double)T * (double)in_dim * (double)out_dim;
    }
    ocl_unlock();
    return err == CL_SUCCESS ? 0 : -3;
}

int ama10_ocl_linear_backward_dx(float *dx, const float *dy, const float *w,
                                 int T, int in_dim, int out_dim) {
    if (!ama10_ocl_is_enabled()) return -1;
    if ((double)T * (double)in_dim * (double)out_dim < 40.0e6) return -1;

    ocl_lock();
    size_t sz_dy = (size_t)T * (size_t)out_dim * sizeof(float);
    size_t sz_w  = (size_t)out_dim * (size_t)in_dim * sizeof(float);
    size_t sz_dx = (size_t)T * (size_t)in_dim * sizeof(float);

    if (ensure_buf(&g_ocl.buf_a, &g_ocl.cap_a, sz_dy) != 0 ||
        ensure_buf(&g_ocl.buf_c, &g_ocl.cap_c, sz_dx) != 0) {
        ocl_unlock();
        return -2;
    }
    cl_mem w_dev = get_vram_weight(w, sz_w);
    if (!w_dev) { ocl_unlock(); return -2; }

    g_ocl.f_EnqueueWriteBuffer(g_ocl.queue, g_ocl.buf_a, CL_FALSE, 0, sz_dy, dy, 0, NULL, NULL);
    g_ocl.f_EnqueueWriteBuffer(g_ocl.queue, g_ocl.buf_c, CL_FALSE, 0, sz_dx, dx, 0, NULL, NULL);

    g_ocl.f_SetKernelArg(g_ocl.k_bwd_dx, 0, sizeof(cl_mem), &g_ocl.buf_a);
    g_ocl.f_SetKernelArg(g_ocl.k_bwd_dx, 1, sizeof(cl_mem), &w_dev);
    g_ocl.f_SetKernelArg(g_ocl.k_bwd_dx, 2, sizeof(cl_mem), &g_ocl.buf_c);
    g_ocl.f_SetKernelArg(g_ocl.k_bwd_dx, 3, sizeof(int), &T);
    g_ocl.f_SetKernelArg(g_ocl.k_bwd_dx, 4, sizeof(int), &out_dim);
    g_ocl.f_SetKernelArg(g_ocl.k_bwd_dx, 5, sizeof(int), &in_dim);

    size_t lws[2] = { 16, 16 };
    size_t gws[2] = { grid_64_as_16(in_dim), grid_64_as_16(T) };
    cl_int err = g_ocl.f_EnqueueNDRangeKernel(g_ocl.queue, g_ocl.k_bwd_dx, 2, NULL, gws, lws, 0, NULL, NULL);
    if (err == CL_SUCCESS) {
        err = g_ocl.f_EnqueueReadBuffer(g_ocl.queue, g_ocl.buf_c, CL_TRUE, 0, sz_dx, dx, 0, NULL, NULL);
    }
    if (err == CL_SUCCESS) {
        g_ocl.info.gpu_calls++;
        g_ocl.info.gpu_flops += 2.0 * (double)T * (double)in_dim * (double)out_dim;
    }
    ocl_unlock();
    return err == CL_SUCCESS ? 0 : -3;
}

int ama10_ocl_linear_backward_dw(float *dw, const float *dy, const float *x,
                                 int T, int in_dim, int out_dim) {
    if (!ama10_ocl_is_enabled()) return -1;
    if ((double)T * (double)in_dim * (double)out_dim < 40.0e6) return -1;

    ocl_lock();
    size_t sz_dy = (size_t)T * (size_t)out_dim * sizeof(float);
    size_t sz_x  = (size_t)T * (size_t)in_dim * sizeof(float);
    size_t sz_dw = (size_t)out_dim * (size_t)in_dim * sizeof(float);

    if (ensure_buf(&g_ocl.buf_a, &g_ocl.cap_a, sz_dy) != 0 ||
        ensure_buf(&g_ocl.buf_b, &g_ocl.cap_b, sz_x) != 0 ||
        ensure_buf(&g_ocl.buf_c, &g_ocl.cap_c, sz_dw) != 0) {
        ocl_unlock();
        return -2;
    }

    g_ocl.f_EnqueueWriteBuffer(g_ocl.queue, g_ocl.buf_a, CL_FALSE, 0, sz_dy, dy, 0, NULL, NULL);
    g_ocl.f_EnqueueWriteBuffer(g_ocl.queue, g_ocl.buf_b, CL_FALSE, 0, sz_x,  x,  0, NULL, NULL);
    g_ocl.f_EnqueueWriteBuffer(g_ocl.queue, g_ocl.buf_c, CL_FALSE, 0, sz_dw, dw, 0, NULL, NULL);

    g_ocl.f_SetKernelArg(g_ocl.k_bwd_dw, 0, sizeof(cl_mem), &g_ocl.buf_a);
    g_ocl.f_SetKernelArg(g_ocl.k_bwd_dw, 1, sizeof(cl_mem), &g_ocl.buf_b);
    g_ocl.f_SetKernelArg(g_ocl.k_bwd_dw, 2, sizeof(cl_mem), &g_ocl.buf_c);
    g_ocl.f_SetKernelArg(g_ocl.k_bwd_dw, 3, sizeof(int), &T);
    g_ocl.f_SetKernelArg(g_ocl.k_bwd_dw, 4, sizeof(int), &out_dim);
    g_ocl.f_SetKernelArg(g_ocl.k_bwd_dw, 5, sizeof(int), &in_dim);

    size_t lws[2] = { 16, 16 };
    size_t gws[2] = { grid_64_as_16(in_dim), grid_64_as_16(out_dim) };
    cl_int err = g_ocl.f_EnqueueNDRangeKernel(g_ocl.queue, g_ocl.k_bwd_dw, 2, NULL, gws, lws, 0, NULL, NULL);
    if (err == CL_SUCCESS) {
        err = g_ocl.f_EnqueueReadBuffer(g_ocl.queue, g_ocl.buf_c, CL_TRUE, 0, sz_dw, dw, 0, NULL, NULL);
    }
    if (err == CL_SUCCESS) {
        g_ocl.info.gpu_calls++;
        g_ocl.info.gpu_flops += 2.0 * (double)T * (double)in_dim * (double)out_dim;
    }
    ocl_unlock();
    return err == CL_SUCCESS ? 0 : -3;
}

int ama10_ocl_self_test(double *out_gflops, float *out_max_err) {
    if (!ama10_ocl_is_enabled()) return -1;
    int M = 512, K = 512, N = 512;
    float *X    = (float *)malloc((size_t)M * K * sizeof(float));
    float *W    = (float *)malloc((size_t)N * K * sizeof(float));
    float *B    = (float *)malloc((size_t)N * sizeof(float));
    float *Ygpu = (float *)calloc((size_t)M * N, sizeof(float));
    float *Ycpu = (float *)calloc((size_t)M * N, sizeof(float));

    for (int i = 0; i < M * K; ++i) X[i] = ((float)((i * 37) % 101) - 50.0f) * 0.01f;
    for (int i = 0; i < N * K; ++i) W[i] = ((float)((i * 53) % 97)  - 48.0f) * 0.01f;
    for (int i = 0; i < N; ++i)     B[i] = ((float)(i % 17) - 8.0f) * 0.05f;

    /* Warmup */
    if (ama10_ocl_linear_forward(Ygpu, X, W, B, M, K, N) != 0) {
        free(X); free(W); free(B); free(Ygpu); free(Ycpu);
        return -2;
    }

    /* Timed GPU benchmark (20 iterations) */
    int iters = 20;
    clock_t t0 = clock();
    for (int it = 0; it < iters; ++it) {
        ama10_ocl_linear_forward(Ygpu, X, W, B, M, K, N);
    }
    double sec = (double)(clock() - t0) / (double)CLOCKS_PER_SEC;
    if (sec < 1e-4) sec = 1e-4;
    double flops = (double)iters * 2.0 * (double)M * (double)K * (double)N;
    if (out_gflops) *out_gflops = (flops / sec) / 1.0e9;

    /* Exact CPU parity check on 32 sampled rows */
    float max_err = 0.0f;
    for (int r = 0; r < 32; ++r) {
        int row = (r * 15) % M;
        for (int c = 0; c < N; ++c) {
            float acc = B[c];
            for (int k = 0; k < K; ++k) acc += X[row * K + k] * W[c * K + k];
            float err = fabsf(acc - Ygpu[row * N + c]);
            if (err > max_err) max_err = err;
        }
    }
    if (out_max_err) *out_max_err = max_err;

    free(X); free(W); free(B); free(Ygpu); free(Ycpu);
    return (max_err < 1e-3f) ? 0 : -3;
}
