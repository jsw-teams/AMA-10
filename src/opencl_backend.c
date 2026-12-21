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

/* Tiled 16x16 shared-local-memory OpenCL C SGEMM kernels */
static const char *AMA10_OCL_KERNEL_SRC =
"#define TS 16\n"
/* Y[M, N] = X[M, K] @ W[N, K]^T + bias[N] (has_bias != 0) */
"__kernel void sgemm_nt_bias(\n"
"    __global const float* X,\n"
"    __global const float* W,\n"
"    __global const float* B,\n"
"    __global float* Y,\n"
"    const int M, const int K, const int N, const int has_bias)\n"
"{\n"
"    __local float As[TS][TS];\n"
"    __local float Bs[TS][TS];\n"
"    int row = get_group_id(1) * TS + get_local_id(1);\n"
"    int col = get_group_id(0) * TS + get_local_id(0);\n"
"    int lr  = get_local_id(1);\n"
"    int lc  = get_local_id(0);\n"
"    float acc = 0.0f;\n"
"    int ntiles = (K + TS - 1) / TS;\n"
"    for (int t = 0; t < ntiles; ++t) {\n"
"        int kA = t * TS + lc;\n"
"        int kB = t * TS + lr;\n"
"        As[lr][lc] = (row < M && kA < K) ? X[row * K + kA] : 0.0f;\n"
"        Bs[lr][lc] = (col < N && kB < K) ? W[col * K + kB] : 0.0f;\n"
"        barrier(CLK_LOCAL_MEM_FENCE);\n"
"        for (int k = 0; k < TS; ++k) {\n"
"            acc = fma(As[lr][k], Bs[k][lc], acc);\n"
"        }\n"
"        barrier(CLK_LOCAL_MEM_FENCE);\n"
"    }\n"
"    if (row < M && col < N) {\n"
"        if (has_bias) acc += B[col];\n"
"        Y[row * N + col] = acc;\n"
"    }\n"
"}\n"
/* dX[M, K] += dY[M, N] @ W[N, K] */
"__kernel void sgemm_nn_accum(\n"
"    __global const float* dY,\n"
"    __global const float* W,\n"
"    __global float* dX,\n"
"    const int M, const int N, const int K)\n"
"{\n"
"    __local float As[TS][TS];\n"
"    __local float Bs[TS][TS];\n"
"    int row = get_group_id(1) * TS + get_local_id(1);\n"
"    int col = get_group_id(0) * TS + get_local_id(0);\n"
"    int lr  = get_local_id(1);\n"
"    int lc  = get_local_id(0);\n"
"    float acc = 0.0f;\n"
"    int ntiles = (N + TS - 1) / TS;\n"
"    for (int t = 0; t < ntiles; ++t) {\n"
"        int nA = t * TS + lc;\n"
"        int nB = t * TS + lr;\n"
"        As[lr][lc] = (row < M && nA < N) ? dY[row * N + nA] : 0.0f;\n"
"        Bs[lr][lc] = (nB < N && col < K) ? W[nB * K + col]  : 0.0f;\n"
"        barrier(CLK_LOCAL_MEM_FENCE);\n"
"        for (int k = 0; k < TS; ++k) {\n"
"            acc = fma(As[lr][k], Bs[k][lc], acc);\n"
"        }\n"
"        barrier(CLK_LOCAL_MEM_FENCE);\n"
"    }\n"
"    if (row < M && col < K) {\n"
"        dX[row * K + col] += acc;\n"
"    }\n"
"}\n"
/* dW[N, K] += dY[M, N]^T @ X[M, K] */
"__kernel void sgemm_tn_accum(\n"
"    __global const float* dY,\n"
"    __global const float* X,\n"
"    __global float* dW,\n"
"    const int M, const int N, const int K)\n"
"{\n"
"    __local float As[TS][TS];\n"
"    __local float Bs[TS][TS];\n"
"    int row = get_group_id(1) * TS + get_local_id(1); /* n in [0, N) */\n"
"    int col = get_group_id(0) * TS + get_local_id(0); /* k in [0, K) */\n"
"    int lr  = get_local_id(1);\n"
"    int lc  = get_local_id(0);\n"
"    float acc = 0.0f;\n"
"    int ntiles = (M + TS - 1) / TS;\n"
"    for (int t = 0; t < ntiles; ++t) {\n"
"        int mA = t * TS + lc;\n"
"        int mB = t * TS + lr;\n"
"        As[lr][lc] = (mA < M && row < N) ? dY[mA * N + row] : 0.0f;\n"
"        Bs[lr][lc] = (mB < M && col < K) ? X[mB * K + col]  : 0.0f;\n"
"        barrier(CLK_LOCAL_MEM_FENCE);\n"
"        for (int k = 0; k < TS; ++k) {\n"
"            acc = fma(As[lr][k], Bs[k][lc], acc);\n"
"        }\n"
"        barrier(CLK_LOCAL_MEM_FENCE);\n"
"    }\n"
"    if (row < N && col < K) {\n"
"        dW[row * K + col] += acc;\n"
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

    /* Persistent reusable GPU scratch buffers (avoid per-op clCreateBuffer overhead) */
    cl_mem buf_a, buf_b, buf_c, buf_bias;
    size_t cap_a, cap_b, cap_c, cap_bias;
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

    const char *srcs[1] = { AMA10_OCL_KERNEL_SRC };
    size_t lens[1] = { strlen(AMA10_OCL_KERNEL_SRC) };
    g_ocl.prog = g_ocl.f_CreateProgramWithSource(g_ocl.ctx, 1, srcs, lens, &err);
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

static size_t round_up_16(int v) {
    return (size_t)(((v + 15) / 16) * 16);
}

int ama10_ocl_linear_forward(float *y, const float *x, const float *w, const float *b,
                             int T, int in_dim, int out_dim) {
    if (!ama10_ocl_is_enabled()) return -1;
    /* Offload to RTX 4050 GPU when compute outweighs PCIe transfer (~20M FMAs, e.g. val50m/edge1b) */
    if ((double)T * (double)in_dim * (double)out_dim < 20.0e6) return -1;

    ocl_lock();
    size_t sz_x = (size_t)T * (size_t)in_dim * sizeof(float);
    size_t sz_w = (size_t)out_dim * (size_t)in_dim * sizeof(float);
    size_t sz_y = (size_t)T * (size_t)out_dim * sizeof(float);
    size_t sz_b = (size_t)out_dim * sizeof(float);

    if (ensure_buf(&g_ocl.buf_a, &g_ocl.cap_a, sz_x) != 0 ||
        ensure_buf(&g_ocl.buf_b, &g_ocl.cap_b, sz_w) != 0 ||
        ensure_buf(&g_ocl.buf_c, &g_ocl.cap_c, sz_y) != 0 ||
        ensure_buf(&g_ocl.buf_bias, &g_ocl.cap_bias, sz_b) != 0) {
        ocl_unlock();
        return -2;
    }

    int has_bias = (b != NULL) ? 1 : 0;
    g_ocl.f_EnqueueWriteBuffer(g_ocl.queue, g_ocl.buf_a, CL_FALSE, 0, sz_x, x, 0, NULL, NULL);
    g_ocl.f_EnqueueWriteBuffer(g_ocl.queue, g_ocl.buf_b, CL_FALSE, 0, sz_w, w, 0, NULL, NULL);
    if (has_bias) {
        g_ocl.f_EnqueueWriteBuffer(g_ocl.queue, g_ocl.buf_bias, CL_FALSE, 0, sz_b, b, 0, NULL, NULL);
    }

    g_ocl.f_SetKernelArg(g_ocl.k_fwd, 0, sizeof(cl_mem), &g_ocl.buf_a);
    g_ocl.f_SetKernelArg(g_ocl.k_fwd, 1, sizeof(cl_mem), &g_ocl.buf_b);
    g_ocl.f_SetKernelArg(g_ocl.k_fwd, 2, sizeof(cl_mem), &g_ocl.buf_bias);
    g_ocl.f_SetKernelArg(g_ocl.k_fwd, 3, sizeof(cl_mem), &g_ocl.buf_c);
    g_ocl.f_SetKernelArg(g_ocl.k_fwd, 4, sizeof(int), &T);
    g_ocl.f_SetKernelArg(g_ocl.k_fwd, 5, sizeof(int), &in_dim);
    g_ocl.f_SetKernelArg(g_ocl.k_fwd, 6, sizeof(int), &out_dim);
    g_ocl.f_SetKernelArg(g_ocl.k_fwd, 7, sizeof(int), &has_bias);

    size_t lws[2] = { 16, 16 };
    size_t gws[2] = { round_up_16(out_dim), round_up_16(T) };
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
    if ((double)T * (double)in_dim * (double)out_dim < 20.0e6) return -1;

    ocl_lock();
    size_t sz_dy = (size_t)T * (size_t)out_dim * sizeof(float);
    size_t sz_w  = (size_t)out_dim * (size_t)in_dim * sizeof(float);
    size_t sz_dx = (size_t)T * (size_t)in_dim * sizeof(float);

    if (ensure_buf(&g_ocl.buf_a, &g_ocl.cap_a, sz_dy) != 0 ||
        ensure_buf(&g_ocl.buf_b, &g_ocl.cap_b, sz_w) != 0 ||
        ensure_buf(&g_ocl.buf_c, &g_ocl.cap_c, sz_dx) != 0) {
        ocl_unlock();
        return -2;
    }

    g_ocl.f_EnqueueWriteBuffer(g_ocl.queue, g_ocl.buf_a, CL_FALSE, 0, sz_dy, dy, 0, NULL, NULL);
    g_ocl.f_EnqueueWriteBuffer(g_ocl.queue, g_ocl.buf_b, CL_FALSE, 0, sz_w,  w,  0, NULL, NULL);
    g_ocl.f_EnqueueWriteBuffer(g_ocl.queue, g_ocl.buf_c, CL_FALSE, 0, sz_dx, dx, 0, NULL, NULL);

    g_ocl.f_SetKernelArg(g_ocl.k_bwd_dx, 0, sizeof(cl_mem), &g_ocl.buf_a);
    g_ocl.f_SetKernelArg(g_ocl.k_bwd_dx, 1, sizeof(cl_mem), &g_ocl.buf_b);
    g_ocl.f_SetKernelArg(g_ocl.k_bwd_dx, 2, sizeof(cl_mem), &g_ocl.buf_c);
    g_ocl.f_SetKernelArg(g_ocl.k_bwd_dx, 3, sizeof(int), &T);
    g_ocl.f_SetKernelArg(g_ocl.k_bwd_dx, 4, sizeof(int), &out_dim);
    g_ocl.f_SetKernelArg(g_ocl.k_bwd_dx, 5, sizeof(int), &in_dim);

    size_t lws[2] = { 16, 16 };
    size_t gws[2] = { round_up_16(in_dim), round_up_16(T) };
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
    if ((double)T * (double)in_dim * (double)out_dim < 20.0e6) return -1;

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
    size_t gws[2] = { round_up_16(in_dim), round_up_16(out_dim) };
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
