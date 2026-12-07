/*
 * AMA-10 Pure C11 Dynamic OpenCL 1.2/3.0 Compute Backend Implementation (PART 11)
 * - Zero OpenCL SDK headers needed (dynamically binds OpenCL.dll / libOpenCL.so)
 * - Portable OpenCL C 1.2 kernels (local-memory tree reduction & 4x4 register-blocked
 *   tiled SGEMM -> runs cleanly on NVIDIA RTX 4050 AND Intel Iris Xe without requiring
 *   non-portable vendor extensions!)
 */
#include "ama10_opencl.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#define CL_CALL __stdcall
typedef HMODULE ocl_lib_t;
#else
#include <dlfcn.h>
#define CL_CALL
typedef void *ocl_lib_t;
#endif

typedef int32_t  cl_int;
typedef uint32_t cl_uint;
typedef uint64_t cl_ulong;
typedef uint64_t cl_bitfield;
typedef void    *cl_platform_id;
typedef void    *cl_device_id;
typedef void    *cl_context;
typedef void    *cl_command_queue;
typedef void    *cl_mem;
typedef void    *cl_program;
typedef void    *cl_kernel;
typedef void    *cl_event;

#define CL_SUCCESS 0
#define CL_TRUE 1
#define CL_DEVICE_TYPE_GPU 4ULL
#define CL_DEVICE_TYPE_ALL 0xFFFFFFFFULL
#define CL_MEM_READ_WRITE  1ULL

#define CL_PLATFORM_NAME                0x0902
#define CL_DEVICE_TYPE                  0x1000
#define CL_DEVICE_MAX_COMPUTE_UNITS     0x1002
#define CL_DEVICE_MAX_WORK_GROUP_SIZE   0x1004
#define CL_DEVICE_MAX_CLOCK_FREQUENCY   0x100C
#define CL_DEVICE_GLOBAL_MEM_SIZE       0x101F
#define CL_DEVICE_LOCAL_MEM_SIZE        0x1023
#define CL_DEVICE_NAME                  0x102B
#define CL_DRIVER_VERSION               0x102D
#define CL_DEVICE_VERSION               0x102F
#define CL_DEVICE_EXTENSIONS            0x1030
#define CL_PROGRAM_BUILD_LOG            0x1183

typedef cl_int (CL_CALL *pfn_clGetPlatformIDs)(cl_uint, cl_platform_id *, cl_uint *);
typedef cl_int (CL_CALL *pfn_clGetPlatformInfo)(cl_platform_id, cl_uint, size_t, void *, size_t *);
typedef cl_int (CL_CALL *pfn_clGetDeviceIDs)(cl_platform_id, cl_bitfield, cl_uint, cl_device_id *, cl_uint *);
typedef cl_int (CL_CALL *pfn_clGetDeviceInfo)(cl_device_id, cl_uint, size_t, void *, size_t *);
typedef cl_context (CL_CALL *pfn_clCreateContext)(const intptr_t *, cl_uint, const cl_device_id *, void *, void *, cl_int *);
typedef cl_int (CL_CALL *pfn_clReleaseContext)(cl_context);
typedef cl_command_queue (CL_CALL *pfn_clCreateCommandQueue)(cl_context, cl_device_id, cl_bitfield, cl_int *);
typedef cl_int (CL_CALL *pfn_clReleaseCommandQueue)(cl_command_queue);
typedef cl_mem (CL_CALL *pfn_clCreateBuffer)(cl_context, cl_bitfield, size_t, void *, cl_int *);
typedef cl_int (CL_CALL *pfn_clReleaseMemObject)(cl_mem);
typedef cl_int (CL_CALL *pfn_clEnqueueWriteBuffer)(cl_command_queue, cl_mem, cl_uint, size_t, size_t, const void *, cl_uint, const cl_event *, cl_event *);
typedef cl_int (CL_CALL *pfn_clEnqueueReadBuffer)(cl_command_queue, cl_mem, cl_uint, size_t, size_t, void *, cl_uint, const cl_event *, cl_event *);
typedef cl_int (CL_CALL *pfn_clFinish)(cl_command_queue);
typedef cl_program (CL_CALL *pfn_clCreateProgramWithSource)(cl_context, cl_uint, const char **, const size_t *, cl_int *);
typedef cl_int (CL_CALL *pfn_clBuildProgram)(cl_program, cl_uint, const cl_device_id *, const char *, void *, void *);
typedef cl_int (CL_CALL *pfn_clGetProgramBuildInfo)(cl_program, cl_device_id, cl_uint, size_t, void *, size_t *);
typedef cl_int (CL_CALL *pfn_clReleaseProgram)(cl_program);
typedef cl_kernel (CL_CALL *pfn_clCreateKernel)(cl_program, const char *, cl_int *);
typedef cl_int (CL_CALL *pfn_clReleaseKernel)(cl_kernel);
typedef cl_int (CL_CALL *pfn_clSetKernelArg)(cl_kernel, cl_uint, size_t, const void *);
typedef cl_int (CL_CALL *pfn_clEnqueueNDRangeKernel)(cl_command_queue, cl_kernel, cl_uint, const size_t *, const size_t *, const size_t *, cl_uint, const cl_event *, cl_event *);

static struct {
    ocl_lib_t lib;
    int loaded;
    pfn_clGetPlatformIDs          clGetPlatformIDs;
    pfn_clGetPlatformInfo         clGetPlatformInfo;
    pfn_clGetDeviceIDs            clGetDeviceIDs;
    pfn_clGetDeviceInfo           clGetDeviceInfo;
    pfn_clCreateContext           clCreateContext;
    pfn_clReleaseContext          clReleaseContext;
    pfn_clCreateCommandQueue      clCreateCommandQueue;
    pfn_clReleaseCommandQueue     clReleaseCommandQueue;
    pfn_clCreateBuffer            clCreateBuffer;
    pfn_clReleaseMemObject        clReleaseMemObject;
    pfn_clEnqueueWriteBuffer      clEnqueueWriteBuffer;
    pfn_clEnqueueReadBuffer       clEnqueueReadBuffer;
    pfn_clFinish                  clFinish;
    pfn_clCreateProgramWithSource clCreateProgramWithSource;
    pfn_clBuildProgram            clBuildProgram;
    pfn_clGetProgramBuildInfo     clGetProgramBuildInfo;
    pfn_clReleaseProgram          clReleaseProgram;
    pfn_clCreateKernel            clCreateKernel;
    pfn_clReleaseKernel           clReleaseKernel;
    pfn_clSetKernelArg            clSetKernelArg;
    pfn_clEnqueueNDRangeKernel    clEnqueueNDRangeKernel;
} g_ocl;

static void *ocl_sym(const char *name) {
#ifdef _WIN32
    return (void *)(uintptr_t)GetProcAddress(g_ocl.lib, name);
#else
    return dlsym(g_ocl.lib, name);
#endif
}

static int ensure_ocl_loaded(void) {
    if (g_ocl.loaded) return 0;
#ifdef _WIN32
    g_ocl.lib = LoadLibraryA("OpenCL.dll");
#else
    g_ocl.lib = dlopen("libOpenCL.so.1", RTLD_LAZY);
    if (!g_ocl.lib) g_ocl.lib = dlopen("libOpenCL.so", RTLD_LAZY);
#endif
    if (!g_ocl.lib) return -1;

    #define LOAD_SYM(fn) do { *(void **)(&g_ocl.fn) = ocl_sym(#fn); if (!g_ocl.fn) return -2; } while (0)
    LOAD_SYM(clGetPlatformIDs);
    LOAD_SYM(clGetPlatformInfo);
    LOAD_SYM(clGetDeviceIDs);
    LOAD_SYM(clGetDeviceInfo);
    LOAD_SYM(clCreateContext);
    LOAD_SYM(clReleaseContext);
    LOAD_SYM(clCreateCommandQueue);
    LOAD_SYM(clReleaseCommandQueue);
    LOAD_SYM(clCreateBuffer);
    LOAD_SYM(clReleaseMemObject);
    LOAD_SYM(clEnqueueWriteBuffer);
    LOAD_SYM(clEnqueueReadBuffer);
    LOAD_SYM(clFinish);
    LOAD_SYM(clCreateProgramWithSource);
    LOAD_SYM(clBuildProgram);
    LOAD_SYM(clGetProgramBuildInfo);
    LOAD_SYM(clReleaseProgram);
    LOAD_SYM(clCreateKernel);
    LOAD_SYM(clReleaseKernel);
    LOAD_SYM(clSetKernelArg);
    LOAD_SYM(clEnqueueNDRangeKernel);
    #undef LOAD_SYM

    g_ocl.loaded = 1;
    return 0;
}

static const char *AMA10_OCL_KERNELS_SRC =
"/* Portable OpenCL C 1.2 AMA-10 Core Transformer Operators (RTX 4050 + Intel Iris Xe!) */\n"
"\n"
"__kernel void k_ocl_rmsnorm_fwd(\n"
"    __global const float *x, __global const float *w,\n"
"    __global float *y, __global float *rstd, int BT, int D, float eps\n"
") {\n"
"    __local float s_sum[256];\n"
"    int row = get_group_id(0);\n"
"    int tid = get_local_id(0);\n"
"    int lsz = get_local_size(0);\n"
"    if (row >= BT) return;\n"
"    __global const float *xr = x + (size_t)row * D;\n"
"    __global float *yr = y + (size_t)row * D;\n"
"    float acc = 0.0f;\n"
"    for (int i = tid; i < D; i += lsz) { float v = xr[i]; acc += v * v; }\n"
"    s_sum[tid] = acc;\n"
"    barrier(CLK_LOCAL_MEM_FENCE);\n"
"    for (int s = lsz >> 1; s > 0; s >>= 1) {\n"
"        if (tid < s) s_sum[tid] += s_sum[tid + s];\n"
"        barrier(CLK_LOCAL_MEM_FENCE);\n"
"    }\n"
"    float inv = rsqrt(s_sum[0] / (float)D + eps);\n"
"    if (tid == 0 && rstd) rstd[row] = inv;\n"
"    for (int i = tid; i < D; i += lsz) yr[i] = xr[i] * inv * w[i];\n"
"}\n"
"\n"
"__kernel void k_ocl_silu_mul_fwd(\n"
"    __global const float *g, __global const float *u, __global float *out, int n\n"
") {\n"
"    int i = get_global_id(0);\n"
"    if (i >= n) return;\n"
"    float gv = g[i];\n"
"    float sig = 1.0f / (1.0f + exp(-gv));\n"
"    out[i] = (gv * sig) * u[i];\n"
"}\n"
"\n"
"__kernel void k_ocl_rope_fwd(\n"
"    __global float *q, __global float *k,\n"
"    int B, int T, int Hq, int Hk, int Dh, int is_nope, int pos_offset\n"
") {\n"
"    int idx = get_global_id(0);\n"
"    int half_d = Dh >> 1;\n"
"    int total_q = B * T * Hq * half_d;\n"
"    if (idx < total_q) {\n"
"        int d = idx % half_d;\n"
"        int tmp = idx / half_d;\n"
"        int h = tmp % Hq;\n"
"        tmp /= Hq;\n"
"        int t = tmp % T;\n"
"        int b = tmp / T;\n"
"        float pos = (float)(t + pos_offset);\n"
"        size_t base = (((size_t)b * T + t) * Hq + h) * Dh;\n"
"        if (is_nope) {\n"
"            float scale = 1.0f + 0.1f * log(1.0f + pos / 256.0f);\n"
"            q[base + d] *= scale;\n"
"            q[base + d + half_d] *= scale;\n"
"        } else {\n"
"            float freq = pos * pow(10000.0f, -2.0f * (float)d / (float)Dh);\n"
"            float c = cos(freq), s = sin(freq);\n"
"            float x0 = q[base + d], x1 = q[base + d + half_d];\n"
"            q[base + d] = x0 * c - x1 * s;\n"
"            q[base + d + half_d] = x0 * s + x1 * c;\n"
"        }\n"
"    }\n"
"    int total_k = B * T * Hk * half_d;\n"
"    if (!is_nope && idx < total_k) {\n"
"        int d = idx % half_d;\n"
"        int tmp = idx / half_d;\n"
"        int h = tmp % Hk;\n"
"        tmp /= Hk;\n"
"        int t = tmp % T;\n"
"        int b = tmp / T;\n"
"        float pos = (float)(t + pos_offset);\n"
"        size_t base = (((size_t)b * T + t) * Hk + h) * Dh;\n"
"        float freq = pos * pow(10000.0f, -2.0f * (float)d / (float)Dh);\n"
"        float c = cos(freq), s = sin(freq);\n"
"        float x0 = k[base + d], x1 = k[base + d + half_d];\n"
"        k[base + d] = x0 * c - x1 * s;\n"
"        k[base + d + half_d] = x0 * s + x1 * c;\n"
"    }\n"
"}\n"
"\n"
"/* Register-Blocked 64x64 Tile (16x16 WG x 4x4 per thread) SGEMM: C[M,N] = A[M,K] @ B[N,K]^T */\n"
"#define TS 64\n"
"#define TK 16\n"
"#define WPT 4\n"
"__kernel void k_ocl_sgemm_nt(\n"
"    __global const float *A, __global const float *B, __global float *C,\n"
"    int M, int N, int K\n"
") {\n"
"    __local float As[TS][TK + 1];\n"
"    __local float Bs[TS][TK + 1];\n"
"    int lx = get_local_id(0); /* 0..15 -> N dim */\n"
"    int ly = get_local_id(1); /* 0..15 -> M dim */\n"
"    int g_row0 = get_group_id(1) * TS;\n"
"    int g_col0 = get_group_id(0) * TS;\n"
"    float acc[WPT][WPT];\n"
"    for (int i = 0; i < WPT; ++i)\n"
"        for (int j = 0; j < WPT; ++j) acc[i][j] = 0.0f;\n"
"\n"
"    int tid = ly * 16 + lx; /* 0..255 */\n"
"    for (int k0 = 0; k0 < K; k0 += TK) {\n"
"        /* Coalesced load 64x16 = 1024 floats using 256 threads (4 floats/thread) */\n"
"        for (int p = 0; p < 4; ++p) {\n"
"            int idx = tid + p * 256;\n"
"            int r = idx >> 4; /* 0..63 */\n"
"            int c = idx & 15; /* 0..15 */\n"
"            int gm = g_row0 + r;\n"
"            int gn = g_col0 + r;\n"
"            int gk = k0 + c;\n"
"            As[r][c] = (gm < M && gk < K) ? A[(size_t)gm * K + gk] : 0.0f;\n"
"            Bs[r][c] = (gn < N && gk < K) ? B[(size_t)gn * K + gk] : 0.0f;\n"
"        }\n"
"        barrier(CLK_LOCAL_MEM_FENCE);\n"
"        for (int kk = 0; kk < TK; ++kk) {\n"
"            float av[WPT], bv[WPT];\n"
"            for (int i = 0; i < WPT; ++i) av[i] = As[ly * WPT + i][kk];\n"
"            for (int j = 0; j < WPT; ++j) bv[j] = Bs[lx * WPT + j][kk];\n"
"            for (int i = 0; i < WPT; ++i)\n"
"                for (int j = 0; j < WPT; ++j) acc[i][j] = fma(av[i], bv[j], acc[i][j]);\n"
"        }\n"
"        barrier(CLK_LOCAL_MEM_FENCE);\n"
"    }\n"
"    for (int i = 0; i < WPT; ++i) {\n"
"        int gm = g_row0 + ly * WPT + i;\n"
"        if (gm < M) {\n"
"            for (int j = 0; j < WPT; ++j) {\n"
"                int gn = g_col0 + lx * WPT + j;\n"
"                if (gn < N) C[(size_t)gm * N + gn] = acc[i][j];\n"
"            }\n"
"        }\n"
"    }\n"
"}\n"
"\n"
"/* Dual-Path OpenCL Causal GQA Attention:\n"
" *  - Subgroup path (Intel Iris Xe / AMD, -DAMA10_HAS_SUBGROUPS=1): ZERO-barrier sub_group_reduce_add!\n"
" *  - Portable OpenCL 1.2 fallback (NVIDIA OpenCL): 64-thread 1-query/WG local-memory tree! */\n"
"#ifdef AMA10_HAS_SUBGROUPS\n"
"#pragma OPENCL EXTENSION cl_khr_subgroups : enable\n"
"__kernel void k_ocl_attn_fwd(\n"
"    __global const float *q, __global const float *k, __global const float *v,\n"
"    __global float *out, __global float *lse,\n"
"    int B, int T, int Hq, int Hk, int Dh, int window\n"
") {\n"
"    int t = get_group_id(0);\n"
"    int bh = get_group_id(1);\n"
"    int lane = get_local_id(0); /* 0..15 -> 4 floats/lane = 64 dims, 1 hardware SIMD16 subgroup! */\n"
"    if (t >= T || lane >= 16) return;\n"
"    int h = bh % Hq;\n"
"    int b = bh / Hq;\n"
"    int kv_h = h / (Hq / Hk);\n"
"    float inv_sqrt_d = rsqrt((float)Dh);\n"
"    size_t q_off = (((size_t)b * T + t) * Hq + h) * Dh;\n"
"    float4 qv = vload4(lane, q + q_off) * inv_sqrt_d;\n"
"    float4 acc = (float4)(0.0f);\n"
"    int start_j = (window > 0 && (t - window + 1) > 0) ? (t - window + 1) : 0;\n"
"    float m_max = -1e30f, l_sum = 0.0f;\n"
"    for (int j = start_j; j <= t; ++j) {\n"
"        size_t kv_off = (((size_t)b * T + j) * Hk + kv_h) * Dh;\n"
"        float4 kv = vload4(lane, k + kv_off);\n"
"        float4 vv = vload4(lane, v + kv_off);\n"
"        float p = dot(qv, kv);\n"
"        float score = sub_group_reduce_add(p);\n"
"        float new_max = fmax(m_max, score);\n"
"        float exp_old = exp(m_max - new_max);\n"
"        float exp_cur = exp(score - new_max);\n"
"        acc = fma(acc, (float4)(exp_old), (float4)(exp_cur) * vv);\n"
"        l_sum = fma(l_sum, exp_old, exp_cur);\n"
"        m_max = new_max;\n"
"    }\n"
"    float inv_l = 1.0f / fmax(l_sum, 1e-12f);\n"
"    vstore4(acc * inv_l, lane, out + q_off);\n"
"    if (lane == 0 && lse) lse[bh * T + t] = m_max + log(fmax(l_sum, 1e-12f));\n"
"}\n"
"#else\n"
"__kernel void k_ocl_attn_fwd(\n"
"    __global const float *q, __global const float *k, __global const float *v,\n"
"    __global float *out, __global float *lse,\n"
"    int B, int T, int Hq, int Hk, int Dh, int window\n"
") {\n"
"    __local float s_dot[64];\n"
"    int t = get_group_id(0);\n"
"    int bh = get_group_id(1);\n"
"    int d = get_local_id(0);\n"
"    if (t >= T || d >= Dh) return;\n"
"    int h = bh % Hq;\n"
"    int b = bh / Hq;\n"
"    int kv_h = h / (Hq / Hk);\n"
"    float inv_sqrt_d = rsqrt((float)Dh);\n"
"    size_t q_off = (((size_t)b * T + t) * Hq + h) * Dh;\n"
"    float qv = q[q_off + d] * inv_sqrt_d;\n"
"    int start_j = (window > 0 && (t - window + 1) > 0) ? (t - window + 1) : 0;\n"
"    float m_max = -1e30f, l_sum = 0.0f, acc = 0.0f;\n"
"    for (int j = start_j; j <= t; ++j) {\n"
"        size_t kv_off = (((size_t)b * T + j) * Hk + kv_h) * Dh;\n"
"        s_dot[d] = qv * k[kv_off + d];\n"
"        barrier(CLK_LOCAL_MEM_FENCE);\n"
"        for (int s = 32; s > 0; s >>= 1) {\n"
"            if (d < s) s_dot[d] += s_dot[d + s];\n"
"            barrier(CLK_LOCAL_MEM_FENCE);\n"
"        }\n"
"        float score = s_dot[0];\n"
"        float new_max = fmax(m_max, score);\n"
"        float exp_old = exp(m_max - new_max);\n"
"        float exp_cur = exp(score - new_max);\n"
"        acc = fma(acc, exp_old, exp_cur * v[kv_off + d]);\n"
"        l_sum = fma(l_sum, exp_old, exp_cur);\n"
"        m_max = new_max;\n"
"        barrier(CLK_LOCAL_MEM_FENCE);\n"
"    }\n"
"    float inv_l = 1.0f / fmax(l_sum, 1e-12f);\n"
"    out[q_off + d] = acc * inv_l;\n"
"    if (d == 0 && lse) lse[bh * T + t] = m_max + log(fmax(l_sum, 1e-12f));\n"
"}\n"
"#endif\n"
"\n"
"__kernel void k_ocl_add_residual(__global const float *a, __global const float *b, __global float *out, int n) {\n"
"    int i = get_global_id(0);\n"
"    if (i < n) out[i] = a[i] + b[i];\n"
"}\n"
"\n"
"#ifdef AMA10_HAS_FP16\n"
"#pragma OPENCL EXTENSION cl_khr_fp16 : enable\n"
"__kernel void k_ocl_f32_to_f16(__global const float *src, __global half *dst, int n) {\n"
"    int i = get_global_id(0);\n"
"    if (i < n) dst[i] = (half)src[i];\n"
"}\n"
"/* Vectorized half4 FP16 GEMM (16x16 WG, 4x8 output/thread -> 64x128 tile, packed half4 FMAs on Intel Xe!) */\n"
"#define HTS_M 64\n"
"#define HTS_N 128\n"
"__kernel void k_ocl_hgemm_nt(\n"
"    __global const half *A, __global const half *B, __global float *C,\n"
"    int M, int N, int K\n"
") {\n"
"    __local half As[HTS_M][TK + 2];\n"
"    __local half Bs[TK][HTS_N + 4]; /* transposed B tile so N is contiguous for half4 loads! */\n"
"    int lx = get_local_id(0); /* 0..15 -> 8 cols each = 128 */\n"
"    int ly = get_local_id(1); /* 0..15 -> 4 rows each = 64 */\n"
"    int g_row0 = get_group_id(1) * HTS_M;\n"
"    int g_col0 = get_group_id(0) * HTS_N;\n"
"    half4 acc0[4], acc1[4];\n"
"    float4 facc0[4], facc1[4];\n"
"    for (int i = 0; i < 4; ++i) {\n"
"        facc0[i] = (float4)(0.0f);\n"
"        facc1[i] = (float4)(0.0f);\n"
"    }\n"
"    int tid = ly * 16 + lx;\n"
"    int n0 = lx * 8;\n"
"    for (int k0 = 0; k0 < K; k0 += TK) {\n"
"        for (int p = 0; p < 4; ++p) {\n"
"            int idx = tid + p * 256;\n"
"            int r = idx >> 4;\n"
"            int c = idx & 15;\n"
"            int gm = g_row0 + r;\n"
"            int gk = k0 + c;\n"
"            As[r][c] = (gm < M && gk < K) ? A[(size_t)gm * K + gk] : (half)0.0f;\n"
"        }\n"
"        for (int p = 0; p < 8; ++p) {\n"
"            int idx = tid + p * 256;\n"
"            int r = idx >> 4; /* 0..127 -> N */\n"
"            int c = idx & 15; /* 0..15  -> K */\n"
"            int gn = g_col0 + r;\n"
"            int gk = k0 + c;\n"
"            Bs[c][r] = (gn < N && gk < K) ? B[(size_t)gn * K + gk] : (half)0.0f;\n"
"        }\n"
"        barrier(CLK_LOCAL_MEM_FENCE);\n"
"        for (int i = 0; i < 4; ++i) { acc0[i] = (half4)(0.0f); acc1[i] = (half4)(0.0f); }\n"
"        for (int kk = 0; kk < TK; ++kk) {\n"
"            half4 b0 = vload4(0, &Bs[kk][n0]);\n"
"            half4 b1 = vload4(0, &Bs[kk][n0 + 4]);\n"
"            half a0 = As[ly * 4 + 0][kk];\n"
"            half a1 = As[ly * 4 + 1][kk];\n"
"            half a2 = As[ly * 4 + 2][kk];\n"
"            half a3 = As[ly * 4 + 3][kk];\n"
"            acc0[0] = fma((half4)(a0), b0, acc0[0]); acc1[0] = fma((half4)(a0), b1, acc1[0]);\n"
"            acc0[1] = fma((half4)(a1), b0, acc0[1]); acc1[1] = fma((half4)(a1), b1, acc1[1]);\n"
"            acc0[2] = fma((half4)(a2), b0, acc0[2]); acc1[2] = fma((half4)(a2), b1, acc1[2]);\n"
"            acc0[3] = fma((half4)(a3), b0, acc0[3]); acc1[3] = fma((half4)(a3), b1, acc1[3]);\n"
"        }\n"
"        for (int i = 0; i < 4; ++i) {\n"
"            facc0[i] += convert_float4(acc0[i]);\n"
"            facc1[i] += convert_float4(acc1[i]);\n"
"        }\n"
"        barrier(CLK_LOCAL_MEM_FENCE);\n"
"    }\n"
"    int gn0 = g_col0 + n0;\n"
"    for (int i = 0; i < 4; ++i) {\n"
"        int gm = g_row0 + ly * 4 + i;\n"
"        if (gm < M) {\n"
"            float4 v0 = facc0[i], v1 = facc1[i];\n"
"            if (gn0 + 0 < N) C[(size_t)gm * N + gn0 + 0] = v0.x;\n"
"            if (gn0 + 1 < N) C[(size_t)gm * N + gn0 + 1] = v0.y;\n"
"            if (gn0 + 2 < N) C[(size_t)gm * N + gn0 + 2] = v0.z;\n"
"            if (gn0 + 3 < N) C[(size_t)gm * N + gn0 + 3] = v0.w;\n"
"            if (gn0 + 4 < N) C[(size_t)gm * N + gn0 + 4] = v1.x;\n"
"            if (gn0 + 5 < N) C[(size_t)gm * N + gn0 + 5] = v1.y;\n"
"            if (gn0 + 6 < N) C[(size_t)gm * N + gn0 + 6] = v1.z;\n"
"            if (gn0 + 7 < N) C[(size_t)gm * N + gn0 + 7] = v1.w;\n"
"        }\n"
"    }\n"
"}\n"
"#endif\n";

static void fill_dev_info(cl_platform_id plat, int pi, cl_device_id dev, int di, ama10_ocl_device_info_t *info) {
    memset(info, 0, sizeof(*info));
    info->platform_idx = pi;
    info->device_idx = di;
    g_ocl.clGetPlatformInfo(plat, CL_PLATFORM_NAME, sizeof(info->platform_name) - 1, info->platform_name, NULL);
    g_ocl.clGetDeviceInfo(dev, CL_DEVICE_NAME, sizeof(info->device_name) - 1, info->device_name, NULL);
    g_ocl.clGetDeviceInfo(dev, CL_DEVICE_VERSION, sizeof(info->device_version) - 1, info->device_version, NULL);
    g_ocl.clGetDeviceInfo(dev, CL_DRIVER_VERSION, sizeof(info->driver_version) - 1, info->driver_version, NULL);
    g_ocl.clGetDeviceInfo(dev, CL_DEVICE_MAX_COMPUTE_UNITS, sizeof(info->compute_units), &info->compute_units, NULL);
    g_ocl.clGetDeviceInfo(dev, CL_DEVICE_MAX_CLOCK_FREQUENCY, sizeof(info->max_clock_mhz), &info->max_clock_mhz, NULL);
    g_ocl.clGetDeviceInfo(dev, CL_DEVICE_MAX_WORK_GROUP_SIZE, sizeof(info->max_wg_size), &info->max_wg_size, NULL);
    g_ocl.clGetDeviceInfo(dev, CL_DEVICE_GLOBAL_MEM_SIZE, sizeof(info->global_mem_bytes), &info->global_mem_bytes, NULL);
    g_ocl.clGetDeviceInfo(dev, CL_DEVICE_LOCAL_MEM_SIZE, sizeof(info->local_mem_bytes), &info->local_mem_bytes, NULL);
    cl_bitfield dtype = 0;
    g_ocl.clGetDeviceInfo(dev, CL_DEVICE_TYPE, sizeof(dtype), &dtype, NULL);
    info->is_gpu = (dtype & CL_DEVICE_TYPE_GPU) ? 1 : 0;
    char ext[8192] = {0};
    g_ocl.clGetDeviceInfo(dev, CL_DEVICE_EXTENSIONS, sizeof(ext) - 1, ext, NULL);
    info->has_fp16 = (strstr(ext, "cl_khr_fp16") != NULL);
    info->has_subgroups = (strstr(ext, "cl_khr_subgroups") != NULL || strstr(ext, "cl_intel_subgroups") != NULL);
    info->has_int64_atomics = (strstr(ext, "cl_khr_int64_base_atomics") != NULL);
    info->has_float_atomics = (strstr(ext, "cl_ext_float_atomics") != NULL);
}

int ama10_ocl_list_devices(ama10_ocl_device_info_t *out_devs, int max_devs) {
    if (ensure_ocl_loaded() != 0) return 0;
    cl_uint np = 0;
    if (g_ocl.clGetPlatformIDs(0, NULL, &np) != CL_SUCCESS || np == 0) return 0;
    if (np > 16) np = 16;
    cl_platform_id plats[16];
    g_ocl.clGetPlatformIDs(np, plats, NULL);
    int written = 0;
    for (cl_uint p = 0; p < np && written < max_devs; ++p) {
        cl_uint nd = 0;
        if (g_ocl.clGetDeviceIDs(plats[p], CL_DEVICE_TYPE_ALL, 0, NULL, &nd) != CL_SUCCESS || nd == 0) continue;
        if (nd > 16) nd = 16;
        cl_device_id devs[16];
        g_ocl.clGetDeviceIDs(plats[p], CL_DEVICE_TYPE_ALL, nd, devs, NULL);
        for (cl_uint d = 0; d < nd && written < max_devs; ++d) {
            fill_dev_info(plats[p], (int)p, devs[d], (int)d, &out_devs[written++]);
        }
    }
    return written;
}

int ama10_ocl_init(ama10_ocl_ctx_t *ctx, int platform_idx, int device_idx) {
    if (!ctx) return -1;
    memset(ctx, 0, sizeof(*ctx));
    if (ensure_ocl_loaded() != 0) return -2;

    cl_uint np = 0;
    if (g_ocl.clGetPlatformIDs(0, NULL, &np) != CL_SUCCESS || platform_idx < 0 || (cl_uint)platform_idx >= np) return -3;
    cl_platform_id plats[16];
    if (np > 16) np = 16;
    g_ocl.clGetPlatformIDs(np, plats, NULL);
    cl_platform_id plat = plats[platform_idx];

    cl_uint nd = 0;
    if (g_ocl.clGetDeviceIDs(plat, CL_DEVICE_TYPE_ALL, 0, NULL, &nd) != CL_SUCCESS || device_idx < 0 || (cl_uint)device_idx >= nd) return -4;
    cl_device_id devs[16];
    if (nd > 16) nd = 16;
    g_ocl.clGetDeviceIDs(plat, CL_DEVICE_TYPE_ALL, nd, devs, NULL);
    cl_device_id dev = devs[device_idx];

    ctx->platform = plat;
    ctx->device = dev;
    fill_dev_info(plat, platform_idx, dev, device_idx, &ctx->info);

    cl_int err = 0;
    ctx->context = g_ocl.clCreateContext(NULL, 1, &dev, NULL, NULL, &err);
    if (!ctx->context || err != CL_SUCCESS) return -5;
    ctx->queue = g_ocl.clCreateCommandQueue(ctx->context, dev, 0, &err);
    if (!ctx->queue || err != CL_SUCCESS) { ama10_ocl_destroy(ctx); return -6; }

    const char *src = AMA10_OCL_KERNELS_SRC;
    size_t slen = strlen(src);
    ctx->program = g_ocl.clCreateProgramWithSource(ctx->context, 1, &src, &slen, &err);
    if (!ctx->program || err != CL_SUCCESS) { ama10_ocl_destroy(ctx); return -7; }

    char build_opts[256];
    snprintf(build_opts, sizeof(build_opts), "-cl-mad-enable -cl-fast-relaxed-math%s%s",
             ctx->info.has_subgroups ? " -DAMA10_HAS_SUBGROUPS=1" : "",
             ctx->info.has_fp16 ? " -DAMA10_HAS_FP16=1" : "");
    err = g_ocl.clBuildProgram(ctx->program, 1, &dev, build_opts, NULL, NULL);
    if (err != CL_SUCCESS) {
        size_t log_sz = 0;
        g_ocl.clGetProgramBuildInfo(ctx->program, dev, CL_PROGRAM_BUILD_LOG, 0, NULL, &log_sz);
        if (log_sz > 1) {
            char *log = (char *)malloc(log_sz + 1);
            if (log) {
                g_ocl.clGetProgramBuildInfo(ctx->program, dev, CL_PROGRAM_BUILD_LOG, log_sz, log, NULL);
                log[log_sz] = '\0';
                fprintf(stderr, "[AMA10-OCL] Build log:\n%s\n", log);
                free(log);
            }
        }
        ama10_ocl_destroy(ctx);
        return -8;
    }

    ctx->k_rmsnorm_fwd  = g_ocl.clCreateKernel(ctx->program, "k_ocl_rmsnorm_fwd", &err);
    ctx->k_silu_mul_fwd = g_ocl.clCreateKernel(ctx->program, "k_ocl_silu_mul_fwd", &err);
    ctx->k_rope_fwd     = g_ocl.clCreateKernel(ctx->program, "k_ocl_rope_fwd", &err);
    ctx->k_sgemm_nt     = g_ocl.clCreateKernel(ctx->program, "k_ocl_sgemm_nt", &err);
    ctx->k_attn_fwd     = g_ocl.clCreateKernel(ctx->program, "k_ocl_attn_fwd", &err);
    ctx->k_add_residual = g_ocl.clCreateKernel(ctx->program, "k_ocl_add_residual", &err);
    if (ctx->info.has_fp16) {
        ctx->k_f32_to_f16 = g_ocl.clCreateKernel(ctx->program, "k_ocl_f32_to_f16", &err);
        ctx->k_hgemm_nt   = g_ocl.clCreateKernel(ctx->program, "k_ocl_hgemm_nt", &err);
    }
    if (!ctx->k_rmsnorm_fwd || !ctx->k_silu_mul_fwd || !ctx->k_rope_fwd || !ctx->k_sgemm_nt || !ctx->k_attn_fwd || !ctx->k_add_residual) {
        ama10_ocl_destroy(ctx);
        return -9;
    }
    ctx->initialized = 1;
    return 0;
}

void ama10_ocl_destroy(ama10_ocl_ctx_t *ctx) {
    if (!ctx) return;
    if (ctx->k_rmsnorm_fwd)  g_ocl.clReleaseKernel(ctx->k_rmsnorm_fwd);
    if (ctx->k_silu_mul_fwd) g_ocl.clReleaseKernel(ctx->k_silu_mul_fwd);
    if (ctx->k_rope_fwd)     g_ocl.clReleaseKernel(ctx->k_rope_fwd);
    if (ctx->k_sgemm_nt)     g_ocl.clReleaseKernel(ctx->k_sgemm_nt);
    if (ctx->k_attn_fwd)     g_ocl.clReleaseKernel(ctx->k_attn_fwd);
    if (ctx->k_add_residual) g_ocl.clReleaseKernel(ctx->k_add_residual);
    if (ctx->k_f32_to_f16)   g_ocl.clReleaseKernel(ctx->k_f32_to_f16);
    if (ctx->k_hgemm_nt)     g_ocl.clReleaseKernel(ctx->k_hgemm_nt);
    if (ctx->program)        g_ocl.clReleaseProgram(ctx->program);
    if (ctx->queue)          g_ocl.clReleaseCommandQueue(ctx->queue);
    if (ctx->context)        g_ocl.clReleaseContext(ctx->context);
    memset(ctx, 0, sizeof(*ctx));
}

ama10_cl_mem_t ama10_ocl_alloc(ama10_ocl_ctx_t *ctx, size_t nbytes) {
    cl_int err = 0;
    cl_mem m = g_ocl.clCreateBuffer(ctx->context, CL_MEM_READ_WRITE, nbytes, NULL, &err);
    return (err == CL_SUCCESS) ? m : NULL;
}

void ama10_ocl_free(ama10_cl_mem_t buf) {
    if (buf) g_ocl.clReleaseMemObject(buf);
}

int ama10_ocl_h2d(ama10_ocl_ctx_t *ctx, ama10_cl_mem_t dst, const void *src, size_t nbytes) {
    return (g_ocl.clEnqueueWriteBuffer(ctx->queue, dst, CL_TRUE, 0, nbytes, src, 0, NULL, NULL) == CL_SUCCESS) ? 0 : -1;
}

int ama10_ocl_d2h(ama10_ocl_ctx_t *ctx, void *dst, ama10_cl_mem_t src, size_t nbytes) {
    return (g_ocl.clEnqueueReadBuffer(ctx->queue, src, CL_TRUE, 0, nbytes, dst, 0, NULL, NULL) == CL_SUCCESS) ? 0 : -1;
}

int ama10_ocl_finish(ama10_ocl_ctx_t *ctx) {
    return (g_ocl.clFinish(ctx->queue) == CL_SUCCESS) ? 0 : -1;
}

int ama10_ocl_rmsnorm_fwd(ama10_ocl_ctx_t *ctx, ama10_cl_mem_t x, ama10_cl_mem_t w, ama10_cl_mem_t y, ama10_cl_mem_t rstd, int BT, int D, float eps) {
    cl_kernel k = ctx->k_rmsnorm_fwd;
    g_ocl.clSetKernelArg(k, 0, sizeof(cl_mem), &x);
    g_ocl.clSetKernelArg(k, 1, sizeof(cl_mem), &w);
    g_ocl.clSetKernelArg(k, 2, sizeof(cl_mem), &y);
    g_ocl.clSetKernelArg(k, 3, sizeof(cl_mem), &rstd);
    g_ocl.clSetKernelArg(k, 4, sizeof(int), &BT);
    g_ocl.clSetKernelArg(k, 5, sizeof(int), &D);
    g_ocl.clSetKernelArg(k, 6, sizeof(float), &eps);
    size_t lsz = 256, gsz = (size_t)BT * lsz;
    return (g_ocl.clEnqueueNDRangeKernel(ctx->queue, k, 1, NULL, &gsz, &lsz, 0, NULL, NULL) == CL_SUCCESS) ? 0 : -1;
}

int ama10_ocl_silu_mul_fwd(ama10_ocl_ctx_t *ctx, ama10_cl_mem_t g, ama10_cl_mem_t u, ama10_cl_mem_t out, int n) {
    cl_kernel k = ctx->k_silu_mul_fwd;
    g_ocl.clSetKernelArg(k, 0, sizeof(cl_mem), &g);
    g_ocl.clSetKernelArg(k, 1, sizeof(cl_mem), &u);
    g_ocl.clSetKernelArg(k, 2, sizeof(cl_mem), &out);
    g_ocl.clSetKernelArg(k, 3, sizeof(int), &n);
    size_t lsz = 256, gsz = ((size_t)(n + 255) / 256) * 256;
    return (g_ocl.clEnqueueNDRangeKernel(ctx->queue, k, 1, NULL, &gsz, &lsz, 0, NULL, NULL) == CL_SUCCESS) ? 0 : -1;
}

int ama10_ocl_rope_fwd(ama10_ocl_ctx_t *ctx, ama10_cl_mem_t q, ama10_cl_mem_t k_buf, int B, int T, int Hq, int Hk, int Dh, int is_nope, int pos_offset) {
    cl_kernel k = ctx->k_rope_fwd;
    g_ocl.clSetKernelArg(k, 0, sizeof(cl_mem), &q);
    g_ocl.clSetKernelArg(k, 1, sizeof(cl_mem), &k_buf);
    g_ocl.clSetKernelArg(k, 2, sizeof(int), &B);
    g_ocl.clSetKernelArg(k, 3, sizeof(int), &T);
    g_ocl.clSetKernelArg(k, 4, sizeof(int), &Hq);
    g_ocl.clSetKernelArg(k, 5, sizeof(int), &Hk);
    g_ocl.clSetKernelArg(k, 6, sizeof(int), &Dh);
    g_ocl.clSetKernelArg(k, 7, sizeof(int), &is_nope);
    g_ocl.clSetKernelArg(k, 8, sizeof(int), &pos_offset);
    int nq = B * T * Hq * (Dh >> 1);
    size_t lsz = 256, gsz = ((size_t)(nq + 255) / 256) * 256;
    return (g_ocl.clEnqueueNDRangeKernel(ctx->queue, k, 1, NULL, &gsz, &lsz, 0, NULL, NULL) == CL_SUCCESS) ? 0 : -1;
}

int ama10_ocl_sgemm_nt(ama10_ocl_ctx_t *ctx, ama10_cl_mem_t A, ama10_cl_mem_t B, ama10_cl_mem_t C, int M, int N, int K) {
    cl_kernel k = ctx->k_sgemm_nt;
    g_ocl.clSetKernelArg(k, 0, sizeof(cl_mem), &A);
    g_ocl.clSetKernelArg(k, 1, sizeof(cl_mem), &B);
    g_ocl.clSetKernelArg(k, 2, sizeof(cl_mem), &C);
    g_ocl.clSetKernelArg(k, 3, sizeof(int), &M);
    g_ocl.clSetKernelArg(k, 4, sizeof(int), &N);
    g_ocl.clSetKernelArg(k, 5, sizeof(int), &K);
    size_t lsz[2] = {16, 16};
    size_t gsz[2] = {((size_t)(N + 63) / 64) * 16, ((size_t)(M + 63) / 64) * 16};
    return (g_ocl.clEnqueueNDRangeKernel(ctx->queue, k, 2, NULL, gsz, lsz, 0, NULL, NULL) == CL_SUCCESS) ? 0 : -1;
}

int ama10_ocl_attn_fwd(ama10_ocl_ctx_t *ctx, ama10_cl_mem_t q, ama10_cl_mem_t k_buf, ama10_cl_mem_t v, ama10_cl_mem_t out, ama10_cl_mem_t lse, int B, int T, int Hq, int Hk, int Dh, int window) {
    cl_kernel k = ctx->k_attn_fwd;
    g_ocl.clSetKernelArg(k, 0, sizeof(cl_mem), &q);
    g_ocl.clSetKernelArg(k, 1, sizeof(cl_mem), &k_buf);
    g_ocl.clSetKernelArg(k, 2, sizeof(cl_mem), &v);
    g_ocl.clSetKernelArg(k, 3, sizeof(cl_mem), &out);
    g_ocl.clSetKernelArg(k, 4, sizeof(cl_mem), &lse);
    g_ocl.clSetKernelArg(k, 5, sizeof(int), &B);
    g_ocl.clSetKernelArg(k, 6, sizeof(int), &T);
    g_ocl.clSetKernelArg(k, 7, sizeof(int), &Hq);
    g_ocl.clSetKernelArg(k, 8, sizeof(int), &Hk);
    g_ocl.clSetKernelArg(k, 9, sizeof(int), &Dh);
    g_ocl.clSetKernelArg(k, 10, sizeof(int), &window);
    size_t lsz[2] = {ctx->info.has_subgroups ? 16 : 64, 1};
    size_t gsz[2] = {(size_t)T * lsz[0], (size_t)(B * Hq)};
    return (g_ocl.clEnqueueNDRangeKernel(ctx->queue, k, 2, NULL, gsz, lsz, 0, NULL, NULL) == CL_SUCCESS) ? 0 : -1;
}

int ama10_ocl_add_residual(ama10_ocl_ctx_t *ctx, ama10_cl_mem_t a, ama10_cl_mem_t b, ama10_cl_mem_t out, int n) {
    cl_kernel k = ctx->k_add_residual;
    g_ocl.clSetKernelArg(k, 0, sizeof(cl_mem), &a);
    g_ocl.clSetKernelArg(k, 1, sizeof(cl_mem), &b);
    g_ocl.clSetKernelArg(k, 2, sizeof(cl_mem), &out);
    g_ocl.clSetKernelArg(k, 3, sizeof(int), &n);
    size_t lsz = 256, gsz = ((size_t)(n + 255) / 256) * 256;
    return (g_ocl.clEnqueueNDRangeKernel(ctx->queue, k, 1, NULL, &gsz, &lsz, 0, NULL, NULL) == CL_SUCCESS) ? 0 : -1;
}

int ama10_ocl_f32_to_f16(ama10_ocl_ctx_t *ctx, ama10_cl_mem_t src_f32, ama10_cl_mem_t dst_f16, int n) {
    if (!ctx->k_f32_to_f16) return -1;
    cl_kernel k = ctx->k_f32_to_f16;
    g_ocl.clSetKernelArg(k, 0, sizeof(cl_mem), &src_f32);
    g_ocl.clSetKernelArg(k, 1, sizeof(cl_mem), &dst_f16);
    g_ocl.clSetKernelArg(k, 2, sizeof(int), &n);
    size_t lsz = 256, gsz = ((size_t)(n + 255) / 256) * 256;
    return (g_ocl.clEnqueueNDRangeKernel(ctx->queue, k, 1, NULL, &gsz, &lsz, 0, NULL, NULL) == CL_SUCCESS) ? 0 : -1;
}

int ama10_ocl_hgemm_nt(ama10_ocl_ctx_t *ctx, ama10_cl_mem_t A_f16, ama10_cl_mem_t B_f16, ama10_cl_mem_t C_f32, int M, int N, int K) {
    if (!ctx->k_hgemm_nt) return -1;
    cl_kernel k = ctx->k_hgemm_nt;
    g_ocl.clSetKernelArg(k, 0, sizeof(cl_mem), &A_f16);
    g_ocl.clSetKernelArg(k, 1, sizeof(cl_mem), &B_f16);
    g_ocl.clSetKernelArg(k, 2, sizeof(cl_mem), &C_f32);
    g_ocl.clSetKernelArg(k, 3, sizeof(int), &M);
    g_ocl.clSetKernelArg(k, 4, sizeof(int), &N);
    g_ocl.clSetKernelArg(k, 5, sizeof(int), &K);
    size_t lsz[2] = {16, 16};
    size_t gsz[2] = {((size_t)(N + 127) / 128) * 16, ((size_t)(M + 63) / 64) * 16};
    return (g_ocl.clEnqueueNDRangeKernel(ctx->queue, k, 2, NULL, gsz, lsz, 0, NULL, NULL) == CL_SUCCESS) ? 0 : -1;
}
