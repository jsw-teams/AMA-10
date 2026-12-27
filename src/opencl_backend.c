#include "ama10_opencl.h"
#include "opencl_internal.h"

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

/* High-Throughput 128x128 2D Register-Blocked (8x8 micro-tile) OpenCL C SGEMM kernels
   Workgroup: 16x16 threads (256 threads/WG), each thread computes an 8x8 output block (64 FMAs/step).
   100% coalesced global loads + bank-conflict-free shared local memory (+1 stride padding). */
static const char *AMA10_OCL_KERNEL_FWD =
"#define TS 128\n"
"#define BK 16\n"
"#define LS 16\n"
"#define WPT 8\n"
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
"            int rB = lr + s * LS;\n"
"            int gcB = col0 + rB;\n"
"            int gkB = kbase + lc;\n"
"            Bs[lc][rB] = (gcB < N && gkB < K) ? W[gcB * K + gkB] : 0.0f;\n"
"        }\n"
"        barrier(CLK_LOCAL_MEM_FENCE);\n"
"        #pragma unroll\n"
"        for (int k = 0; k < BK; ++k) {\n"
"            float av[WPT], bv[WPT];\n"
"            #pragma unroll\n"
"            for (int i = 0; i < WPT; ++i) av[i] = As[lr + i * LS][k];\n"
"            #pragma unroll\n"
"            for (int j = 0; j < WPT; ++j) bv[j] = Bs[k][lc + j * LS];\n"
"            #pragma unroll\n"
"            for (int i = 0; i < WPT; ++i)\n"
"                #pragma unroll\n"
"                for (int j = 0; j < WPT; ++j) acc[i][j] = fma(av[i], bv[j], acc[i][j]);\n"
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
"            float av[WPT], bv[WPT];\n"
"            #pragma unroll\n"
"            for (int i = 0; i < WPT; ++i) av[i] = As[lr + i * LS][k];\n"
"            #pragma unroll\n"
"            for (int j = 0; j < WPT; ++j) bv[j] = Bs[k][lc + j * LS];\n"
"            #pragma unroll\n"
"            for (int i = 0; i < WPT; ++i)\n"
"                #pragma unroll\n"
"                for (int j = 0; j < WPT; ++j) acc[i][j] = fma(av[i], bv[j], acc[i][j]);\n"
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
"            int cA = lc + s * LS;\n"
"            int gn = row0 + cA;\n"
"            int gmA = mbase + lr;\n"
"            As[cA][lr] = (gmA < M && gn < N) ? dY[gmA * N + gn] : 0.0f;\n"
"            int cB = lc + s * LS;\n"
"            int gk = col0 + cB;\n"
"            int gmB = mbase + lr;\n"
"            Bs[lr][cB] = (gmB < M && gk < K) ? X[gmB * K + gk] : 0.0f;\n"
"        }\n"
"        barrier(CLK_LOCAL_MEM_FENCE);\n"
"        #pragma unroll\n"
"        for (int k = 0; k < BK; ++k) {\n"
"            float av[WPT], bv[WPT];\n"
"            #pragma unroll\n"
"            for (int i = 0; i < WPT; ++i) av[i] = As[lr + i * LS][k];\n"
"            #pragma unroll\n"
"            for (int j = 0; j < WPT; ++j) bv[j] = Bs[k][lc + j * LS];\n"
"            #pragma unroll\n"
"            for (int i = 0; i < WPT; ++i)\n"
"                #pragma unroll\n"
"                for (int j = 0; j < WPT; ++j) acc[i][j] = fma(av[i], bv[j], acc[i][j]);\n"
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

/* High-Occupancy 64x64 (4x4 micro-tile) SGEMM kernels for 512x512 Attn/MoE/NS GEMMs:
   Launches 4x more workgroups (64 vs 16 on 512x512) to saturate all 20 SMs on RTX 4050! */
static const char *AMA10_OCL_KERNEL_FWD64 =
"#define TS64 64\n"
"#define WPT4 4\n"
"__kernel void sgemm_nt_bias64(\n"
"    __global const float* restrict X,\n"
"    __global const float* restrict W,\n"
"    __global const float* restrict B,\n"
"    __global float* restrict Y,\n"
"    const int M, const int K, const int N, const int has_bias)\n"
"{\n"
"    __local float As[TS64][BK + 1];\n"
"    __local float Bs[BK][TS64 + 1];\n"
"    const int lr = get_local_id(1);\n"
"    const int lc = get_local_id(0);\n"
"    const int row0 = get_group_id(1) * TS64;\n"
"    const int col0 = get_group_id(0) * TS64;\n"
"    float acc[WPT4][WPT4];\n"
"    #pragma unroll\n"
"    for (int i = 0; i < WPT4; ++i)\n"
"        #pragma unroll\n"
"        for (int j = 0; j < WPT4; ++j) acc[i][j] = 0.0f;\n"
"    const int ntiles = (K + BK - 1) / BK;\n"
"    for (int t = 0; t < ntiles; ++t) {\n"
"        const int kbase = t * BK;\n"
"        #pragma unroll\n"
"        for (int s = 0; s < WPT4; ++s) {\n"
"            int rA = lr + s * LS;\n"
"            int grA = row0 + rA;\n"
"            int gkA = kbase + lc;\n"
"            As[rA][lc] = (grA < M && gkA < K) ? X[grA * K + gkA] : 0.0f;\n"
"            int rB = lr + s * LS;\n"
"            int gcB = col0 + rB;\n"
"            int gkB = kbase + lc;\n"
"            Bs[lc][rB] = (gcB < N && gkB < K) ? W[gcB * K + gkB] : 0.0f;\n"
"        }\n"
"        barrier(CLK_LOCAL_MEM_FENCE);\n"
"        #pragma unroll\n"
"        for (int k = 0; k < BK; ++k) {\n"
"            float av[WPT4], bv[WPT4];\n"
"            #pragma unroll\n"
"            for (int i = 0; i < WPT4; ++i) av[i] = As[lr + i * LS][k];\n"
"            #pragma unroll\n"
"            for (int j = 0; j < WPT4; ++j) bv[j] = Bs[k][lc + j * LS];\n"
"            #pragma unroll\n"
"            for (int i = 0; i < WPT4; ++i)\n"
"                #pragma unroll\n"
"                for (int j = 0; j < WPT4; ++j) acc[i][j] = fma(av[i], bv[j], acc[i][j]);\n"
"        }\n"
"        barrier(CLK_LOCAL_MEM_FENCE);\n"
"    }\n"
"    #pragma unroll\n"
"    for (int i = 0; i < WPT4; ++i) {\n"
"        int gr = row0 + lr + i * LS;\n"
"        if (gr < M) {\n"
"            #pragma unroll\n"
"            for (int j = 0; j < WPT4; ++j) {\n"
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
static const char *AMA10_OCL_KERNEL_DX64 =
"__kernel void sgemm_nn_accum64(\n"
"    __global const float* restrict dY,\n"
"    __global const float* restrict W,\n"
"    __global float* restrict dX,\n"
"    const int M, const int N, const int K)\n"
"{\n"
"    __local float As[TS64][BK + 1];\n"
"    __local float Bs[BK][TS64 + 1];\n"
"    const int lr = get_local_id(1);\n"
"    const int lc = get_local_id(0);\n"
"    const int row0 = get_group_id(1) * TS64;\n"
"    const int col0 = get_group_id(0) * TS64;\n"
"    float acc[WPT4][WPT4];\n"
"    #pragma unroll\n"
"    for (int i = 0; i < WPT4; ++i)\n"
"        #pragma unroll\n"
"        for (int j = 0; j < WPT4; ++j) acc[i][j] = 0.0f;\n"
"    const int ntiles = (N + BK - 1) / BK;\n"
"    for (int t = 0; t < ntiles; ++t) {\n"
"        const int nbase = t * BK;\n"
"        #pragma unroll\n"
"        for (int s = 0; s < WPT4; ++s) {\n"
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
"            float av[WPT4], bv[WPT4];\n"
"            #pragma unroll\n"
"            for (int i = 0; i < WPT4; ++i) av[i] = As[lr + i * LS][k];\n"
"            #pragma unroll\n"
"            for (int j = 0; j < WPT4; ++j) bv[j] = Bs[k][lc + j * LS];\n"
"            #pragma unroll\n"
"            for (int i = 0; i < WPT4; ++i)\n"
"                #pragma unroll\n"
"                for (int j = 0; j < WPT4; ++j) acc[i][j] = fma(av[i], bv[j], acc[i][j]);\n"
"        }\n"
"        barrier(CLK_LOCAL_MEM_FENCE);\n"
"    }\n"
"    #pragma unroll\n"
"    for (int i = 0; i < WPT4; ++i) {\n"
"        int gr = row0 + lr + i * LS;\n"
"        if (gr < M) {\n"
"            #pragma unroll\n"
"            for (int j = 0; j < WPT4; ++j) {\n"
"                int gc = col0 + lc + j * LS;\n"
"                if (gc < K) dX[gr * K + gc] += acc[i][j];\n"
"            }\n"
"        }\n"
"    }\n"
"}\n";
static const char *AMA10_OCL_KERNEL_DW64 =
"__kernel void sgemm_tn_accum64(\n"
"    __global const float* restrict dY,\n"
"    __global const float* restrict X,\n"
"    __global float* restrict dW,\n"
"    const int M, const int N, const int K)\n"
"{\n"
"    __local float As[TS64][BK + 1];\n"
"    __local float Bs[BK][TS64 + 1];\n"
"    const int lr = get_local_id(1);\n"
"    const int lc = get_local_id(0);\n"
"    const int row0 = get_group_id(1) * TS64;\n"
"    const int col0 = get_group_id(0) * TS64;\n"
"    float acc[WPT4][WPT4];\n"
"    #pragma unroll\n"
"    for (int i = 0; i < WPT4; ++i)\n"
"        #pragma unroll\n"
"        for (int j = 0; j < WPT4; ++j) acc[i][j] = 0.0f;\n"
"    const int ntiles = (M + BK - 1) / BK;\n"
"    for (int t = 0; t < ntiles; ++t) {\n"
"        const int mbase = t * BK;\n"
"        #pragma unroll\n"
"        for (int s = 0; s < WPT4; ++s) {\n"
"            int cA = lc + s * LS;\n"
"            int gn = row0 + cA;\n"
"            int gmA = mbase + lr;\n"
"            As[cA][lr] = (gmA < M && gn < N) ? dY[gmA * N + gn] : 0.0f;\n"
"            int cB = lc + s * LS;\n"
"            int gk = col0 + cB;\n"
"            int gmB = mbase + lr;\n"
"            Bs[lr][cB] = (gmB < M && gk < K) ? X[gmB * K + gk] : 0.0f;\n"
"        }\n"
"        barrier(CLK_LOCAL_MEM_FENCE);\n"
"        #pragma unroll\n"
"        for (int k = 0; k < BK; ++k) {\n"
"            float av[WPT4], bv[WPT4];\n"
"            #pragma unroll\n"
"            for (int i = 0; i < WPT4; ++i) av[i] = As[lr + i * LS][k];\n"
"            #pragma unroll\n"
"            for (int j = 0; j < WPT4; ++j) bv[j] = Bs[k][lc + j * LS];\n"
"            #pragma unroll\n"
"            for (int i = 0; i < WPT4; ++i)\n"
"                #pragma unroll\n"
"                for (int j = 0; j < WPT4; ++j) acc[i][j] = fma(av[i], bv[j], acc[i][j]);\n"
"        }\n"
"        barrier(CLK_LOCAL_MEM_FENCE);\n"
"    }\n"
"    #pragma unroll\n"
"    for (int i = 0; i < WPT4; ++i) {\n"
"        int gn = row0 + lr + i * LS;\n"
"        if (gn < N) {\n"
"            #pragma unroll\n"
"            for (int j = 0; j < WPT4; ++j) {\n"
"                int gk = col0 + lc + j * LS;\n"
"                if (gk < K) dW[gn * K + gk] += acc[i][j];\n"
"            }\n"
"        }\n"
"    }\n"
"}\n";

/* On-Chip SLM + VRAM-Resident Ragged-Batched Gated DeltaNet Forward & Backward Kernels.
   1 workgroup per (b, h), local_size = hd (<= 64). S_mat / dS_mat live in bank-conflict-free
   local memory [hd * (hd + 1)], while per-step states S_t stay 100% resident in GDDR6 VRAM. */
static const char *AMA10_OCL_KERNEL_GDN_FWD =
"__kernel void gdn_batched_fwd(\n"
"    __global const float* restrict q_norm,\n"
"    __global const float* restrict k_norm,\n"
"    __global const float* restrict v,\n"
"    __global const float* restrict a_sig,\n"
"    __global const float* restrict b_sig,\n"
"    __global float* restrict gdn_u,\n"
"    __global float* restrict mix_out,\n"
"    __global float* restrict states,\n"
"    __global const int* restrict M_list,\n"
"    __global const int* restrict M_offsets,\n"
"    __local float* S_mat,\n"
"    const int H, const int hd, const int save_states)\n"
"{\n"
"    const int wg = get_group_id(0);\n"
"    const int b = wg / H;\n"
"    const int h = wg - b * H;\n"
"    const int i = get_local_id(0);\n"
"    const int stride = hd + 1;\n"
"    const int off = M_offsets[b];\n"
"    const int Mb = M_list[b];\n"
"    __local float kt[64];\n"
"    __local float qt[64];\n"
"    const size_t h2 = (size_t)hd * (size_t)hd;\n"
"    size_t st0 = ((size_t)(off + b) * (size_t)H + (size_t)h) * h2 + (size_t)i * (size_t)hd;\n"
"    for (int j = 0; j < hd; ++j) {\n"
"        S_mat[i * stride + j] = 0.0f;\n"
"        if (save_states) states[st0 + j] = 0.0f;\n"
"    }\n"
"    for (int t = 0; t < Mb; ++t) {\n"
"        const int gt = off + t;\n"
"        const size_t base = ((size_t)gt * (size_t)H + (size_t)h) * (size_t)hd;\n"
"        kt[i] = k_norm[base + i];\n"
"        qt[i] = q_norm[base + i];\n"
"        barrier(CLK_LOCAL_MEM_FENCE);\n"
"        const float alpha = a_sig[gt * H + h];\n"
"        const float beta  = b_sig[gt * H + h];\n"
"        const float v_i   = v[base + i];\n"
"        float u_i = 0.0f;\n"
"        for (int j = 0; j < hd; ++j) {\n"
"            u_i = fma(S_mat[i * stride + j], kt[j], u_i);\n"
"        }\n"
"        gdn_u[base + i] = u_i;\n"
"        const float be_i = beta * (v_i - alpha * u_i);\n"
"        float y_i = 0.0f;\n"
"        if (save_states) {\n"
"            size_t dst = ((size_t)(off + b + t + 1) * (size_t)H + (size_t)h) * h2 + (size_t)i * (size_t)hd;\n"
"            for (int j = 0; j < hd; ++j) {\n"
"                float s = fma(alpha, S_mat[i * stride + j], be_i * kt[j]);\n"
"                S_mat[i * stride + j] = s;\n"
"                states[dst + j] = s;\n"
"                y_i = fma(s, qt[j], y_i);\n"
"            }\n"
"        } else {\n"
"            for (int j = 0; j < hd; ++j) {\n"
"                float s = fma(alpha, S_mat[i * stride + j], be_i * kt[j]);\n"
"                S_mat[i * stride + j] = s;\n"
"                y_i = fma(s, qt[j], y_i);\n"
"            }\n"
"        }\n"
"        mix_out[base + i] = y_i;\n"
"        barrier(CLK_LOCAL_MEM_FENCE);\n"
"    }\n"
"}\n";

static const char *AMA10_OCL_KERNEL_GDN_BWD =
"__kernel void gdn_batched_bwd(\n"
"    __global const float* restrict q_norm,\n"
"    __global const float* restrict k_norm,\n"
"    __global const float* restrict v,\n"
"    __global const float* restrict a_sig,\n"
"    __global const float* restrict b_sig,\n"
"    __global const float* restrict gdn_u,\n"
"    __global const float* restrict dmix_out,\n"
"    __global const float* restrict states,\n"
"    __global float* restrict dq_norm,\n"
"    __global float* restrict dk_norm,\n"
"    __global float* restrict dv,\n"
"    __global float* restrict da_pre,\n"
"    __global float* restrict db_pre,\n"
"    __global const int* restrict M_list,\n"
"    __global const int* restrict M_offsets,\n"
"    __local float* dS_mat,\n"
"    const int H, const int hd)\n"
"{\n"
"    const int wg = get_group_id(0);\n"
"    const int b = wg / H;\n"
"    const int h = wg - b * H;\n"
"    const int i = get_local_id(0);\n"
"    const int stride = hd + 1;\n"
"    const int off = M_offsets[b];\n"
"    const int Mb = M_list[b];\n"
"    __local float qt[64];\n"
"    __local float kt[64];\n"
"    __local float dyt[64];\n"
"    __local float be_vec[64];\n"
"    __local float du_vec[64];\n"
"    __local float red_a[64];\n"
"    __local float red_b[64];\n"
"    const size_t h2 = (size_t)hd * (size_t)hd;\n"
"    for (int j = 0; j < hd; ++j) dS_mat[i * stride + j] = 0.0f;\n"
"    for (int t = Mb - 1; t >= 0; --t) {\n"
"        const int gt = off + t;\n"
"        const size_t base = ((size_t)gt * (size_t)H + (size_t)h) * (size_t)hd;\n"
"        qt[i]  = q_norm[base + i];\n"
"        kt[i]  = k_norm[base + i];\n"
"        dyt[i] = dmix_out[base + i];\n"
"        barrier(CLK_LOCAL_MEM_FENCE);\n"
"        const float alpha = a_sig[gt * H + h];\n"
"        const float beta  = b_sig[gt * H + h];\n"
"        const size_t curr_base = ((size_t)(off + b + t + 1) * (size_t)H + (size_t)h) * h2;\n"
"        const size_t prev_base = ((size_t)(off + b + t)     * (size_t)H + (size_t)h) * h2;\n"
"        float dq_i = 0.0f;\n"
"        for (int r = 0; r < hd; ++r) {\n"
"            dq_i = fma(dyt[r], states[curr_base + (size_t)r * (size_t)hd + i], dq_i);\n"
"        }\n"
"        dq_norm[base + i] = dq_i;\n"
"        const float dy_i = dyt[i];\n"
"        float g_i = 0.0f;\n"
"        float da_i = 0.0f;\n"
"        const size_t prev_row = prev_base + (size_t)i * (size_t)hd;\n"
"        for (int j = 0; j < hd; ++j) {\n"
"            float ds = fma(dy_i, qt[j], dS_mat[i * stride + j]);\n"
"            dS_mat[i * stride + j] = ds;\n"
"            g_i  = fma(ds, kt[j], g_i);\n"
"            da_i = fma(ds, states[prev_row + j], da_i);\n"
"        }\n"
"        const float u_i = gdn_u[base + i];\n"
"        const float e_i = v[base + i] - alpha * u_i;\n"
"        const float de_i = beta * g_i;\n"
"        dv[base + i] = de_i;\n"
"        be_vec[i] = beta * e_i;\n"
"        du_vec[i] = -alpha * de_i;\n"
"        red_a[i]  = da_i - de_i * u_i;\n"
"        red_b[i]  = g_i * e_i;\n"
"        barrier(CLK_LOCAL_MEM_FENCE);\n"
"        if (i == 0) {\n"
"            float d_alpha = 0.0f, d_beta = 0.0f;\n"
"            for (int r = 0; r < hd; ++r) { d_alpha += red_a[r]; d_beta += red_b[r]; }\n"
"            da_pre[gt * H + h] = d_alpha * alpha * (1.0f - alpha);\n"
"            db_pre[gt * H + h] = d_beta  * beta  * (1.0f - beta);\n"
"        }\n"
"        float dk_i = 0.0f;\n"
"        for (int r = 0; r < hd; ++r) {\n"
"            dk_i = fma(be_vec[r], dS_mat[r * stride + i], dk_i);\n"
"            dk_i = fma(du_vec[r], states[prev_base + (size_t)r * (size_t)hd + i], dk_i);\n"
"        }\n"
"        dk_norm[base + i] = dk_i;\n"
"        barrier(CLK_LOCAL_MEM_FENCE);\n"
"        const float du_i = du_vec[i];\n"
"        for (int j = 0; j < hd; ++j) {\n"
"            dS_mat[i * stride + j] = fma(alpha, dS_mat[i * stride + j], du_i * kt[j]);\n"
"        }\n"
"        barrier(CLK_LOCAL_MEM_FENCE);\n"
"    }\n"
"}\n";

static const char *AMA10_OCL_KERNEL_NS =
"__kernel void ns_lincomb(\n"
"    __global float* restrict B,\n"
"    __global const float* restrict A,\n"
"    __global const float* restrict A2,\n"
"    const float b, const float c, const int n)\n"
"{\n"
"    int i = get_global_id(0);\n"
"    if (i < n) B[i] = fma(b, A[i], c * A2[i]);\n"
"}\n"
"__kernel void ns_scale(\n"
"    __global float* restrict Wn,\n"
"    __global const float* restrict W,\n"
"    const float a, const int n)\n"
"{\n"
"    int i = get_global_id(0);\n"
"    if (i < n) Wn[i] = a * W[i];\n"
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

    cl_device_id     dev;
    cl_context       ctx;
    cl_command_queue queue;
    cl_program       prog;
    cl_kernel        k_fwd;
    cl_kernel        k_bwd_dx;
    cl_kernel        k_bwd_dw;
    cl_kernel        k_fwd64;
    cl_kernel        k_bwd_dx64;
    cl_kernel        k_bwd_dw64;
    cl_kernel        k_gdn_fwd;
    cl_kernel        k_gdn_bwd;
    cl_kernel        k_ns_lincomb;
    cl_kernel        k_ns_scale;

    /* Persistent reusable GPU scratch buffers */
    cl_mem buf_a, buf_b, buf_c, buf_d, buf_bias;
    size_t cap_a, cap_b, cap_c, cap_d, cap_bias;

    /* Persistent VRAM scratch buffers for GPU-resident Muon Newton-Schulz */
    cl_mem ns_w, ns_a, ns_a2, ns_b, ns_wn;
    size_t nscap_w, nscap_a, nscap_a2, nscap_b, nscap_wn;

    /* Persistent GDN scratch buffers */
    cl_mem gbuf_q, gbuf_k, gbuf_v, gbuf_a, gbuf_b, gbuf_u, gbuf_y;
    cl_mem gbuf_dq, gbuf_dk, gbuf_dv, gbuf_da, gbuf_db, gbuf_mlist, gbuf_moff;
    size_t gcap_q, gcap_k, gcap_v, gcap_a, gcap_b, gcap_u, gcap_y;
    size_t gcap_dq, gcap_dk, gcap_dv, gcap_da, gcap_db, gcap_mlist, gcap_moff;

    /* VRAM-Resident GDN State Pool (keeps per-layer S_t states 100% in GDDR6 VRAM) */
    struct {
        const void *key;
        cl_mem      dev_buf;
        size_t      cap_bytes;
    } gdn_scache[32];
    int gdn_scache_count;

    /* VRAM-Resident Weight Cache (O(1) open-addressed 4096-slot pointer hash table) */
    struct {
        const float *host_ptr;
        size_t       bytes;
        cl_mem       dev_buf;
        uint64_t     version;
    } wcache[4096];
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
    size_t alloc_sz = need_bytes + (need_bytes / 8);
    cl_int err = 0;
    *buf = g_ocl.f_CreateBuffer(g_ocl.ctx, CL_MEM_READ_WRITE, alloc_sz, NULL, &err);
    if (err != CL_SUCCESS || !*buf) return -1;
    *cap = alloc_sz;
    return 0;
}

static cl_mem get_vram_weight(const float *host_w, size_t sz_bytes) {
    uintptr_t h = ((uintptr_t)host_w >> 4) ^ ((uintptr_t)host_w >> 16);
    uint32_t slot = (uint32_t)((h * 2654435761u) & 4095u);
    for (int probe = 0; probe < 4096; ++probe) {
        uint32_t idx = (slot + (uint32_t)probe) & 4095u;
        if (g_ocl.wcache[idx].host_ptr == NULL) {
            if (g_ocl.wcache_count < 3072) {
                cl_int err = 0;
                cl_mem dev = g_ocl.f_CreateBuffer(g_ocl.ctx, CL_MEM_READ_WRITE, sz_bytes, NULL, &err);
                if (err == CL_SUCCESS && dev) {
                    g_ocl.f_EnqueueWriteBuffer(g_ocl.queue, dev, CL_FALSE, 0, sz_bytes, host_w, 0, NULL, NULL);
                    g_ocl.wcache[idx].host_ptr = host_w;
                    g_ocl.wcache[idx].bytes    = sz_bytes;
                    g_ocl.wcache[idx].dev_buf  = dev;
                    g_ocl.wcache[idx].version  = g_ocl.weight_version;
                    g_ocl.wcache_count++;
                    return dev;
                }
            }
            break;
        }
        if (g_ocl.wcache[idx].host_ptr == host_w && g_ocl.wcache[idx].bytes == sz_bytes) {
            if (g_ocl.wcache[idx].version != g_ocl.weight_version) {
                g_ocl.f_EnqueueWriteBuffer(g_ocl.queue, g_ocl.wcache[idx].dev_buf, CL_FALSE,
                                           0, sz_bytes, host_w, 0, NULL, NULL);
                g_ocl.wcache[idx].version = g_ocl.weight_version;
            } else {
                g_ocl.info.vram_cache_hits++;
            }
            return g_ocl.wcache[idx].dev_buf;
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

    g_ocl.dev = best_dev;
    cl_int err = 0;
    g_ocl.ctx = g_ocl.f_CreateContext(NULL, 1, &best_dev, NULL, NULL, &err);
    if (err != CL_SUCCESS || !g_ocl.ctx) return -5;

    g_ocl.queue = g_ocl.f_CreateCommandQueue(g_ocl.ctx, best_dev, 0, &err);
    if (err != CL_SUCCESS || !g_ocl.queue) return -6;

    const char *srcs[9] = {
        AMA10_OCL_KERNEL_FWD, AMA10_OCL_KERNEL_DX, AMA10_OCL_KERNEL_DW,
        AMA10_OCL_KERNEL_FWD64, AMA10_OCL_KERNEL_DX64, AMA10_OCL_KERNEL_DW64,
        AMA10_OCL_KERNEL_GDN_FWD, AMA10_OCL_KERNEL_GDN_BWD, AMA10_OCL_KERNEL_NS
    };
    size_t lens[9] = {
        strlen(AMA10_OCL_KERNEL_FWD), strlen(AMA10_OCL_KERNEL_DX), strlen(AMA10_OCL_KERNEL_DW),
        strlen(AMA10_OCL_KERNEL_FWD64), strlen(AMA10_OCL_KERNEL_DX64), strlen(AMA10_OCL_KERNEL_DW64),
        strlen(AMA10_OCL_KERNEL_GDN_FWD), strlen(AMA10_OCL_KERNEL_GDN_BWD), strlen(AMA10_OCL_KERNEL_NS)
    };
    g_ocl.prog = g_ocl.f_CreateProgramWithSource(g_ocl.ctx, 9, srcs, lens, &err);
    if (err != CL_SUCCESS || !g_ocl.prog) return -7;

    err = g_ocl.f_BuildProgram(g_ocl.prog, 1, &best_dev, "-cl-fast-relaxed-math", NULL, NULL);
    if (err != CL_SUCCESS) {
        char log[2048] = {0};
        g_ocl.f_GetProgramBuildInfo(g_ocl.prog, best_dev, CL_PROGRAM_BUILD_LOG, sizeof(log) - 1, log, NULL);
        fprintf(stderr, "[AMA-10 OpenCL] Kernel build failed (%d):\n%s\n", err, log);
        return -8;
    }

    g_ocl.k_fwd        = g_ocl.f_CreateKernel(g_ocl.prog, "sgemm_nt_bias",    &err);
    g_ocl.k_bwd_dx     = g_ocl.f_CreateKernel(g_ocl.prog, "sgemm_nn_accum",   &err);
    g_ocl.k_bwd_dw     = g_ocl.f_CreateKernel(g_ocl.prog, "sgemm_tn_accum",   &err);
    g_ocl.k_fwd64      = g_ocl.f_CreateKernel(g_ocl.prog, "sgemm_nt_bias64",  &err);
    g_ocl.k_bwd_dx64   = g_ocl.f_CreateKernel(g_ocl.prog, "sgemm_nn_accum64", &err);
    g_ocl.k_bwd_dw64   = g_ocl.f_CreateKernel(g_ocl.prog, "sgemm_tn_accum64", &err);
    g_ocl.k_gdn_fwd    = g_ocl.f_CreateKernel(g_ocl.prog, "gdn_batched_fwd",  &err);
    g_ocl.k_gdn_bwd    = g_ocl.f_CreateKernel(g_ocl.prog, "gdn_batched_bwd",  &err);
    g_ocl.k_ns_lincomb = g_ocl.f_CreateKernel(g_ocl.prog, "ns_lincomb",       &err);
    g_ocl.k_ns_scale   = g_ocl.f_CreateKernel(g_ocl.prog, "ns_scale",         &err);
    if (!g_ocl.k_fwd || !g_ocl.k_bwd_dx || !g_ocl.k_bwd_dw ||
        !g_ocl.k_fwd64 || !g_ocl.k_bwd_dx64 || !g_ocl.k_bwd_dw64 ||
        !g_ocl.k_gdn_fwd || !g_ocl.k_gdn_bwd || !g_ocl.k_ns_lincomb || !g_ocl.k_ns_scale) return -9;

    g_ocl.info.available = 1;
    g_ocl.info.enabled   = 1;
    return 0;
}

void ama10_ocl_shutdown(void) {
    if (!g_ocl.initialized) return;
    ama10_ocl_core_shutdown();
    for (int i = 0; i < 4096; ++i) {
        if (g_ocl.wcache[i].dev_buf) g_ocl.f_ReleaseMemObject(g_ocl.wcache[i].dev_buf);
    }
    for (int i = 0; i < g_ocl.gdn_scache_count; ++i) {
        if (g_ocl.gdn_scache[i].dev_buf) g_ocl.f_ReleaseMemObject(g_ocl.gdn_scache[i].dev_buf);
    }
    if (g_ocl.buf_a)        g_ocl.f_ReleaseMemObject(g_ocl.buf_a);
    if (g_ocl.buf_b)        g_ocl.f_ReleaseMemObject(g_ocl.buf_b);
    if (g_ocl.buf_c)        g_ocl.f_ReleaseMemObject(g_ocl.buf_c);
    if (g_ocl.buf_d)        g_ocl.f_ReleaseMemObject(g_ocl.buf_d);
    if (g_ocl.buf_bias)     g_ocl.f_ReleaseMemObject(g_ocl.buf_bias);
    if (g_ocl.ns_w)         g_ocl.f_ReleaseMemObject(g_ocl.ns_w);
    if (g_ocl.ns_a)         g_ocl.f_ReleaseMemObject(g_ocl.ns_a);
    if (g_ocl.ns_a2)        g_ocl.f_ReleaseMemObject(g_ocl.ns_a2);
    if (g_ocl.ns_b)         g_ocl.f_ReleaseMemObject(g_ocl.ns_b);
    if (g_ocl.ns_wn)        g_ocl.f_ReleaseMemObject(g_ocl.ns_wn);
    if (g_ocl.gbuf_q)     g_ocl.f_ReleaseMemObject(g_ocl.gbuf_q);
    if (g_ocl.gbuf_k)     g_ocl.f_ReleaseMemObject(g_ocl.gbuf_k);
    if (g_ocl.gbuf_v)     g_ocl.f_ReleaseMemObject(g_ocl.gbuf_v);
    if (g_ocl.gbuf_a)     g_ocl.f_ReleaseMemObject(g_ocl.gbuf_a);
    if (g_ocl.gbuf_b)     g_ocl.f_ReleaseMemObject(g_ocl.gbuf_b);
    if (g_ocl.gbuf_u)     g_ocl.f_ReleaseMemObject(g_ocl.gbuf_u);
    if (g_ocl.gbuf_y)     g_ocl.f_ReleaseMemObject(g_ocl.gbuf_y);
    if (g_ocl.gbuf_dq)    g_ocl.f_ReleaseMemObject(g_ocl.gbuf_dq);
    if (g_ocl.gbuf_dk)    g_ocl.f_ReleaseMemObject(g_ocl.gbuf_dk);
    if (g_ocl.gbuf_dv)    g_ocl.f_ReleaseMemObject(g_ocl.gbuf_dv);
    if (g_ocl.gbuf_da)    g_ocl.f_ReleaseMemObject(g_ocl.gbuf_da);
    if (g_ocl.gbuf_db)    g_ocl.f_ReleaseMemObject(g_ocl.gbuf_db);
    if (g_ocl.gbuf_mlist) g_ocl.f_ReleaseMemObject(g_ocl.gbuf_mlist);
    if (g_ocl.gbuf_moff)  g_ocl.f_ReleaseMemObject(g_ocl.gbuf_moff);
    if (g_ocl.k_fwd)      g_ocl.f_ReleaseKernel(g_ocl.k_fwd);
    if (g_ocl.k_bwd_dx)   g_ocl.f_ReleaseKernel(g_ocl.k_bwd_dx);
    if (g_ocl.k_bwd_dw)   g_ocl.f_ReleaseKernel(g_ocl.k_bwd_dw);
    if (g_ocl.k_fwd64)    g_ocl.f_ReleaseKernel(g_ocl.k_fwd64);
    if (g_ocl.k_bwd_dx64) g_ocl.f_ReleaseKernel(g_ocl.k_bwd_dx64);
    if (g_ocl.k_bwd_dw64) g_ocl.f_ReleaseKernel(g_ocl.k_bwd_dw64);
    if (g_ocl.k_gdn_fwd)    g_ocl.f_ReleaseKernel(g_ocl.k_gdn_fwd);
    if (g_ocl.k_gdn_bwd)    g_ocl.f_ReleaseKernel(g_ocl.k_gdn_bwd);
    if (g_ocl.k_ns_lincomb) g_ocl.f_ReleaseKernel(g_ocl.k_ns_lincomb);
    if (g_ocl.k_ns_scale)   g_ocl.f_ReleaseKernel(g_ocl.k_ns_scale);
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
    /* Each 16-thread workgroup dimension covers TS=128 output elements (WPT=8) */
    return (size_t)(((v + 127) / 128) * 16);
}
static size_t grid_ts64_as_16(int v) {
    /* Each 16-thread workgroup dimension covers TS64=64 output elements (WPT4=4) */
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

int ama10_ocl_linear_backward_both(float *dx, float *dw, const float *dy,
                                   const float *x, const float *w,
                                   int T, int in_dim, int out_dim) {
    if (!ama10_ocl_is_enabled()) return -1;
    if ((double)T * (double)in_dim * (double)out_dim < 40.0e6) return -1;

    ocl_lock();
    size_t sz_dy = (size_t)T * (size_t)out_dim * sizeof(float);
    size_t sz_x  = (size_t)T * (size_t)in_dim * sizeof(float);
    size_t sz_w  = (size_t)out_dim * (size_t)in_dim * sizeof(float);

    if (ensure_buf(&g_ocl.buf_a, &g_ocl.cap_a, sz_dy) != 0 ||
        ensure_buf(&g_ocl.buf_b, &g_ocl.cap_b, sz_x)  != 0 ||
        ensure_buf(&g_ocl.buf_c, &g_ocl.cap_c, sz_x)  != 0 ||
        ensure_buf(&g_ocl.buf_d, &g_ocl.cap_d, sz_w)  != 0) {
        ocl_unlock();
        return -2;
    }
    cl_mem w_dev = get_vram_weight(w, sz_w);
    if (!w_dev) { ocl_unlock(); return -2; }

    /* Single upload of dY, X, dX, dW -> pipelined back-to-back dX + dW kernels! */
    g_ocl.f_EnqueueWriteBuffer(g_ocl.queue, g_ocl.buf_a, CL_FALSE, 0, sz_dy, dy, 0, NULL, NULL);
    g_ocl.f_EnqueueWriteBuffer(g_ocl.queue, g_ocl.buf_b, CL_FALSE, 0, sz_x,  x,  0, NULL, NULL);
    g_ocl.f_EnqueueWriteBuffer(g_ocl.queue, g_ocl.buf_c, CL_FALSE, 0, sz_x,  dx, 0, NULL, NULL);
    g_ocl.f_EnqueueWriteBuffer(g_ocl.queue, g_ocl.buf_d, CL_FALSE, 0, sz_w,  dw, 0, NULL, NULL);

    size_t lws[2] = { 16, 16 };
    size_t gws_dx[2] = { grid_64_as_16(in_dim), grid_64_as_16(T) };
    g_ocl.f_SetKernelArg(g_ocl.k_bwd_dx, 0, sizeof(cl_mem), &g_ocl.buf_a);
    g_ocl.f_SetKernelArg(g_ocl.k_bwd_dx, 1, sizeof(cl_mem), &w_dev);
    g_ocl.f_SetKernelArg(g_ocl.k_bwd_dx, 2, sizeof(cl_mem), &g_ocl.buf_c);
    g_ocl.f_SetKernelArg(g_ocl.k_bwd_dx, 3, sizeof(int), &T);
    g_ocl.f_SetKernelArg(g_ocl.k_bwd_dx, 4, sizeof(int), &out_dim);
    g_ocl.f_SetKernelArg(g_ocl.k_bwd_dx, 5, sizeof(int), &in_dim);
    cl_int err = g_ocl.f_EnqueueNDRangeKernel(g_ocl.queue, g_ocl.k_bwd_dx, 2, NULL, gws_dx, lws, 0, NULL, NULL);

    if (err == CL_SUCCESS) {
        size_t gws_dw[2] = { grid_64_as_16(in_dim), grid_64_as_16(out_dim) };
        g_ocl.f_SetKernelArg(g_ocl.k_bwd_dw, 0, sizeof(cl_mem), &g_ocl.buf_a);
        g_ocl.f_SetKernelArg(g_ocl.k_bwd_dw, 1, sizeof(cl_mem), &g_ocl.buf_b);
        g_ocl.f_SetKernelArg(g_ocl.k_bwd_dw, 2, sizeof(cl_mem), &g_ocl.buf_d);
        g_ocl.f_SetKernelArg(g_ocl.k_bwd_dw, 3, sizeof(int), &T);
        g_ocl.f_SetKernelArg(g_ocl.k_bwd_dw, 4, sizeof(int), &out_dim);
        g_ocl.f_SetKernelArg(g_ocl.k_bwd_dw, 5, sizeof(int), &in_dim);
        err = g_ocl.f_EnqueueNDRangeKernel(g_ocl.queue, g_ocl.k_bwd_dw, 2, NULL, gws_dw, lws, 0, NULL, NULL);
    }
    if (err == CL_SUCCESS) {
        g_ocl.f_EnqueueReadBuffer(g_ocl.queue, g_ocl.buf_c, CL_FALSE, 0, sz_x, dx, 0, NULL, NULL);
        err = g_ocl.f_EnqueueReadBuffer(g_ocl.queue, g_ocl.buf_d, CL_TRUE, 0, sz_w, dw, 0, NULL, NULL);
    }
    if (err == CL_SUCCESS) {
        g_ocl.info.gpu_calls += 2;
        g_ocl.info.gpu_flops += 4.0 * (double)T * (double)in_dim * (double)out_dim;
    }
    ocl_unlock();
    return err == CL_SUCCESS ? 0 : -3;
}

static cl_mem get_vram_gdn_states(const void *key, size_t need_bytes) {
    if (need_bytes < 64) need_bytes = 64;
    for (int i = 0; i < g_ocl.gdn_scache_count; ++i) {
        if (g_ocl.gdn_scache[i].key == key) {
            if (g_ocl.gdn_scache[i].cap_bytes >= need_bytes) {
                g_ocl.info.vram_cache_hits++;
                return g_ocl.gdn_scache[i].dev_buf;
            }
            if (g_ocl.gdn_scache[i].dev_buf) {
                g_ocl.f_ReleaseMemObject(g_ocl.gdn_scache[i].dev_buf);
                g_ocl.gdn_scache[i].dev_buf = NULL;
                g_ocl.gdn_scache[i].cap_bytes = 0;
            }
            size_t alloc_sz = need_bytes + (need_bytes / 4);
            cl_int err = 0;
            cl_mem dev = g_ocl.f_CreateBuffer(g_ocl.ctx, CL_MEM_READ_WRITE, alloc_sz, NULL, &err);
            if (err != CL_SUCCESS || !dev) return NULL;
            g_ocl.gdn_scache[i].dev_buf = dev;
            g_ocl.gdn_scache[i].cap_bytes = alloc_sz;
            return dev;
        }
    }
    if (g_ocl.gdn_scache_count < 32) {
        size_t alloc_sz = need_bytes + (need_bytes / 4);
        cl_int err = 0;
        cl_mem dev = g_ocl.f_CreateBuffer(g_ocl.ctx, CL_MEM_READ_WRITE, alloc_sz, NULL, &err);
        if (err != CL_SUCCESS || !dev) return NULL;
        int idx = g_ocl.gdn_scache_count++;
        g_ocl.gdn_scache[idx].key = key;
        g_ocl.gdn_scache[idx].dev_buf = dev;
        g_ocl.gdn_scache[idx].cap_bytes = alloc_sz;
        return dev;
    }
    return NULL;
}

int ama10_ocl_gdn_batched_forward(const void *state_key,
                                  const float *q_norm, const float *k_norm, const float *v,
                                  const float *a_sig, const float *b_sig,
                                  float *gdn_u, float *mix_out,
                                  const int *M_list, const int *M_offsets,
                                  int B, int M_total, int H, int hd) {
    if (!ama10_ocl_is_enabled() || !g_ocl.k_gdn_fwd || hd <= 0 || hd > 64 || B <= 0 || M_total <= 0) {
        return -1;
    }
    ocl_lock();
    size_t sz_vec   = (size_t)M_total * (size_t)H * (size_t)hd * sizeof(float);
    size_t sz_ab    = (size_t)M_total * (size_t)H * sizeof(float);
    size_t sz_idx   = (size_t)B * sizeof(int);
    size_t sz_state = (size_t)(M_total + B) * (size_t)H * (size_t)hd * (size_t)hd * sizeof(float);

    cl_mem st_dev = get_vram_gdn_states(state_key, sz_state);
    if (!st_dev ||
        ensure_buf(&g_ocl.gbuf_q,     &g_ocl.gcap_q,     sz_vec) != 0 ||
        ensure_buf(&g_ocl.gbuf_k,     &g_ocl.gcap_k,     sz_vec) != 0 ||
        ensure_buf(&g_ocl.gbuf_v,     &g_ocl.gcap_v,     sz_vec) != 0 ||
        ensure_buf(&g_ocl.gbuf_a,     &g_ocl.gcap_a,     sz_ab)  != 0 ||
        ensure_buf(&g_ocl.gbuf_b,     &g_ocl.gcap_b,     sz_ab)  != 0 ||
        ensure_buf(&g_ocl.gbuf_u,     &g_ocl.gcap_u,     sz_vec) != 0 ||
        ensure_buf(&g_ocl.gbuf_y,     &g_ocl.gcap_y,     sz_vec) != 0 ||
        ensure_buf(&g_ocl.gbuf_mlist, &g_ocl.gcap_mlist, sz_idx) != 0 ||
        ensure_buf(&g_ocl.gbuf_moff,  &g_ocl.gcap_moff,  sz_idx) != 0) {
        ocl_unlock();
        return -2;
    }

    g_ocl.f_EnqueueWriteBuffer(g_ocl.queue, g_ocl.gbuf_q,     CL_FALSE, 0, sz_vec, q_norm,    0, NULL, NULL);
    g_ocl.f_EnqueueWriteBuffer(g_ocl.queue, g_ocl.gbuf_k,     CL_FALSE, 0, sz_vec, k_norm,    0, NULL, NULL);
    g_ocl.f_EnqueueWriteBuffer(g_ocl.queue, g_ocl.gbuf_v,     CL_FALSE, 0, sz_vec, v,         0, NULL, NULL);
    g_ocl.f_EnqueueWriteBuffer(g_ocl.queue, g_ocl.gbuf_a,     CL_FALSE, 0, sz_ab,  a_sig,     0, NULL, NULL);
    g_ocl.f_EnqueueWriteBuffer(g_ocl.queue, g_ocl.gbuf_b,     CL_FALSE, 0, sz_ab,  b_sig,     0, NULL, NULL);
    g_ocl.f_EnqueueWriteBuffer(g_ocl.queue, g_ocl.gbuf_mlist, CL_FALSE, 0, sz_idx, M_list,    0, NULL, NULL);
    g_ocl.f_EnqueueWriteBuffer(g_ocl.queue, g_ocl.gbuf_moff,  CL_FALSE, 0, sz_idx, M_offsets, 0, NULL, NULL);

    size_t slm_bytes = (size_t)hd * (size_t)(hd + 1) * sizeof(float);
    g_ocl.f_SetKernelArg(g_ocl.k_gdn_fwd,  0, sizeof(cl_mem), &g_ocl.gbuf_q);
    g_ocl.f_SetKernelArg(g_ocl.k_gdn_fwd,  1, sizeof(cl_mem), &g_ocl.gbuf_k);
    g_ocl.f_SetKernelArg(g_ocl.k_gdn_fwd,  2, sizeof(cl_mem), &g_ocl.gbuf_v);
    g_ocl.f_SetKernelArg(g_ocl.k_gdn_fwd,  3, sizeof(cl_mem), &g_ocl.gbuf_a);
    g_ocl.f_SetKernelArg(g_ocl.k_gdn_fwd,  4, sizeof(cl_mem), &g_ocl.gbuf_b);
    g_ocl.f_SetKernelArg(g_ocl.k_gdn_fwd,  5, sizeof(cl_mem), &g_ocl.gbuf_u);
    g_ocl.f_SetKernelArg(g_ocl.k_gdn_fwd,  6, sizeof(cl_mem), &g_ocl.gbuf_y);
    g_ocl.f_SetKernelArg(g_ocl.k_gdn_fwd,  7, sizeof(cl_mem), &st_dev);
    g_ocl.f_SetKernelArg(g_ocl.k_gdn_fwd,  8, sizeof(cl_mem), &g_ocl.gbuf_mlist);
    g_ocl.f_SetKernelArg(g_ocl.k_gdn_fwd,  9, sizeof(cl_mem), &g_ocl.gbuf_moff);
    int save_states = 1;
    g_ocl.f_SetKernelArg(g_ocl.k_gdn_fwd, 10, slm_bytes,      NULL);
    g_ocl.f_SetKernelArg(g_ocl.k_gdn_fwd, 11, sizeof(int),    &H);
    g_ocl.f_SetKernelArg(g_ocl.k_gdn_fwd, 12, sizeof(int),    &hd);
    g_ocl.f_SetKernelArg(g_ocl.k_gdn_fwd, 13, sizeof(int),    &save_states);

    size_t lws = (size_t)hd;
    size_t gws = (size_t)B * (size_t)H * (size_t)hd;
    cl_int err = g_ocl.f_EnqueueNDRangeKernel(g_ocl.queue, g_ocl.k_gdn_fwd, 1, NULL, &gws, &lws, 0, NULL, NULL);
    if (err == CL_SUCCESS) {
        g_ocl.f_EnqueueReadBuffer(g_ocl.queue, g_ocl.gbuf_u, CL_FALSE, 0, sz_vec, gdn_u,   0, NULL, NULL);
        err = g_ocl.f_EnqueueReadBuffer(g_ocl.queue, g_ocl.gbuf_y, CL_TRUE, 0, sz_vec, mix_out, 0, NULL, NULL);
    }
    if (err == CL_SUCCESS) {
        g_ocl.info.gpu_calls++;
        g_ocl.info.gpu_flops += 6.0 * (double)M_total * (double)H * (double)hd * (double)hd;
    }
    ocl_unlock();
    return err == CL_SUCCESS ? 0 : -3;
}

int ama10_ocl_gdn_batched_backward(const void *state_key,
                                   const float *q_norm, const float *k_norm, const float *v,
                                   const float *a_sig, const float *b_sig,
                                   const float *gdn_u, const float *dmix_out,
                                   float *dq_norm, float *dk_norm, float *dv,
                                   float *da_pre, float *db_pre,
                                   const int *M_list, const int *M_offsets,
                                   int B, int M_total, int H, int hd) {
    if (!ama10_ocl_is_enabled() || !g_ocl.k_gdn_bwd || hd <= 0 || hd > 64 || B <= 0 || M_total <= 0) {
        return -1;
    }
    ocl_lock();
    size_t sz_vec   = (size_t)M_total * (size_t)H * (size_t)hd * sizeof(float);
    size_t sz_ab    = (size_t)M_total * (size_t)H * sizeof(float);
    size_t sz_idx   = (size_t)B * sizeof(int);
    size_t sz_state = (size_t)(M_total + B) * (size_t)H * (size_t)hd * (size_t)hd * sizeof(float);

    cl_mem st_dev = get_vram_gdn_states(state_key, sz_state);
    if (!st_dev ||
        ensure_buf(&g_ocl.gbuf_q,     &g_ocl.gcap_q,     sz_vec) != 0 ||
        ensure_buf(&g_ocl.gbuf_k,     &g_ocl.gcap_k,     sz_vec) != 0 ||
        ensure_buf(&g_ocl.gbuf_v,     &g_ocl.gcap_v,     sz_vec) != 0 ||
        ensure_buf(&g_ocl.gbuf_a,     &g_ocl.gcap_a,     sz_ab)  != 0 ||
        ensure_buf(&g_ocl.gbuf_b,     &g_ocl.gcap_b,     sz_ab)  != 0 ||
        ensure_buf(&g_ocl.gbuf_u,     &g_ocl.gcap_u,     sz_vec) != 0 ||
        ensure_buf(&g_ocl.gbuf_y,     &g_ocl.gcap_y,     sz_vec) != 0 ||
        ensure_buf(&g_ocl.gbuf_dq,    &g_ocl.gcap_dq,    sz_vec) != 0 ||
        ensure_buf(&g_ocl.gbuf_dk,    &g_ocl.gcap_dk,    sz_vec) != 0 ||
        ensure_buf(&g_ocl.gbuf_dv,    &g_ocl.gcap_dv,    sz_vec) != 0 ||
        ensure_buf(&g_ocl.gbuf_da,    &g_ocl.gcap_da,    sz_ab)  != 0 ||
        ensure_buf(&g_ocl.gbuf_db,    &g_ocl.gcap_db,    sz_ab)  != 0 ||
        ensure_buf(&g_ocl.gbuf_mlist, &g_ocl.gcap_mlist, sz_idx) != 0 ||
        ensure_buf(&g_ocl.gbuf_moff,  &g_ocl.gcap_moff,  sz_idx) != 0) {
        ocl_unlock();
        return -2;
    }

    g_ocl.f_EnqueueWriteBuffer(g_ocl.queue, g_ocl.gbuf_q,     CL_FALSE, 0, sz_vec, q_norm,    0, NULL, NULL);
    g_ocl.f_EnqueueWriteBuffer(g_ocl.queue, g_ocl.gbuf_k,     CL_FALSE, 0, sz_vec, k_norm,    0, NULL, NULL);
    g_ocl.f_EnqueueWriteBuffer(g_ocl.queue, g_ocl.gbuf_v,     CL_FALSE, 0, sz_vec, v,         0, NULL, NULL);
    g_ocl.f_EnqueueWriteBuffer(g_ocl.queue, g_ocl.gbuf_a,     CL_FALSE, 0, sz_ab,  a_sig,     0, NULL, NULL);
    g_ocl.f_EnqueueWriteBuffer(g_ocl.queue, g_ocl.gbuf_b,     CL_FALSE, 0, sz_ab,  b_sig,     0, NULL, NULL);
    g_ocl.f_EnqueueWriteBuffer(g_ocl.queue, g_ocl.gbuf_u,     CL_FALSE, 0, sz_vec, gdn_u,     0, NULL, NULL);
    g_ocl.f_EnqueueWriteBuffer(g_ocl.queue, g_ocl.gbuf_y,     CL_FALSE, 0, sz_vec, dmix_out,  0, NULL, NULL);
    g_ocl.f_EnqueueWriteBuffer(g_ocl.queue, g_ocl.gbuf_mlist, CL_FALSE, 0, sz_idx, M_list,    0, NULL, NULL);
    g_ocl.f_EnqueueWriteBuffer(g_ocl.queue, g_ocl.gbuf_moff,  CL_FALSE, 0, sz_idx, M_offsets, 0, NULL, NULL);

    size_t slm_bytes = (size_t)hd * (size_t)(hd + 1) * sizeof(float);
    g_ocl.f_SetKernelArg(g_ocl.k_gdn_bwd,  0, sizeof(cl_mem), &g_ocl.gbuf_q);
    g_ocl.f_SetKernelArg(g_ocl.k_gdn_bwd,  1, sizeof(cl_mem), &g_ocl.gbuf_k);
    g_ocl.f_SetKernelArg(g_ocl.k_gdn_bwd,  2, sizeof(cl_mem), &g_ocl.gbuf_v);
    g_ocl.f_SetKernelArg(g_ocl.k_gdn_bwd,  3, sizeof(cl_mem), &g_ocl.gbuf_a);
    g_ocl.f_SetKernelArg(g_ocl.k_gdn_bwd,  4, sizeof(cl_mem), &g_ocl.gbuf_b);
    g_ocl.f_SetKernelArg(g_ocl.k_gdn_bwd,  5, sizeof(cl_mem), &g_ocl.gbuf_u);
    g_ocl.f_SetKernelArg(g_ocl.k_gdn_bwd,  6, sizeof(cl_mem), &g_ocl.gbuf_y);
    g_ocl.f_SetKernelArg(g_ocl.k_gdn_bwd,  7, sizeof(cl_mem), &st_dev);
    g_ocl.f_SetKernelArg(g_ocl.k_gdn_bwd,  8, sizeof(cl_mem), &g_ocl.gbuf_dq);
    g_ocl.f_SetKernelArg(g_ocl.k_gdn_bwd,  9, sizeof(cl_mem), &g_ocl.gbuf_dk);
    g_ocl.f_SetKernelArg(g_ocl.k_gdn_bwd, 10, sizeof(cl_mem), &g_ocl.gbuf_dv);
    g_ocl.f_SetKernelArg(g_ocl.k_gdn_bwd, 11, sizeof(cl_mem), &g_ocl.gbuf_da);
    g_ocl.f_SetKernelArg(g_ocl.k_gdn_bwd, 12, sizeof(cl_mem), &g_ocl.gbuf_db);
    g_ocl.f_SetKernelArg(g_ocl.k_gdn_bwd, 13, sizeof(cl_mem), &g_ocl.gbuf_mlist);
    g_ocl.f_SetKernelArg(g_ocl.k_gdn_bwd, 14, sizeof(cl_mem), &g_ocl.gbuf_moff);
    g_ocl.f_SetKernelArg(g_ocl.k_gdn_bwd, 15, slm_bytes,      NULL);
    g_ocl.f_SetKernelArg(g_ocl.k_gdn_bwd, 16, sizeof(int),    &H);
    g_ocl.f_SetKernelArg(g_ocl.k_gdn_bwd, 17, sizeof(int),    &hd);

    size_t lws = (size_t)hd;
    size_t gws = (size_t)B * (size_t)H * (size_t)hd;
    cl_int err = g_ocl.f_EnqueueNDRangeKernel(g_ocl.queue, g_ocl.k_gdn_bwd, 1, NULL, &gws, &lws, 0, NULL, NULL);
    if (err == CL_SUCCESS) {
        g_ocl.f_EnqueueReadBuffer(g_ocl.queue, g_ocl.gbuf_dq, CL_FALSE, 0, sz_vec, dq_norm, 0, NULL, NULL);
        g_ocl.f_EnqueueReadBuffer(g_ocl.queue, g_ocl.gbuf_dk, CL_FALSE, 0, sz_vec, dk_norm, 0, NULL, NULL);
        g_ocl.f_EnqueueReadBuffer(g_ocl.queue, g_ocl.gbuf_dv, CL_FALSE, 0, sz_vec, dv,      0, NULL, NULL);
        g_ocl.f_EnqueueReadBuffer(g_ocl.queue, g_ocl.gbuf_da, CL_FALSE, 0, sz_ab,  da_pre,  0, NULL, NULL);
        err = g_ocl.f_EnqueueReadBuffer(g_ocl.queue, g_ocl.gbuf_db, CL_TRUE, 0, sz_ab, db_pre, 0, NULL, NULL);
    }
    if (err == CL_SUCCESS) {
        g_ocl.info.gpu_calls++;
        g_ocl.info.gpu_flops += 14.0 * (double)M_total * (double)H * (double)hd * (double)hd;
    }
    ocl_unlock();
    return err == CL_SUCCESS ? 0 : -3;
}

int ama10_ocl_newton_schulz_5(float *W, int R, int C, int steps) {
    if (!ama10_ocl_is_enabled() || !g_ocl.k_ns_lincomb || !g_ocl.k_ns_scale) return -1;
    if (R <= 0 || C <= 0 || steps <= 0 || (size_t)R * (size_t)C < 32768) return -1;

    ocl_lock();
    size_t sz_w = (size_t)R * (size_t)C * sizeof(float);
    size_t sz_a = (size_t)R * (size_t)R * sizeof(float);

    if (ensure_buf(&g_ocl.ns_w,     &g_ocl.nscap_w,  sz_w) != 0 ||
        ensure_buf(&g_ocl.ns_wn,    &g_ocl.nscap_wn, sz_w) != 0 ||
        ensure_buf(&g_ocl.ns_a,     &g_ocl.nscap_a,  sz_a) != 0 ||
        ensure_buf(&g_ocl.ns_a2,    &g_ocl.nscap_a2, sz_a) != 0 ||
        ensure_buf(&g_ocl.ns_b,     &g_ocl.nscap_b,  sz_a) != 0 ||
        ensure_buf(&g_ocl.buf_bias, &g_ocl.cap_bias, 64)   != 0) {
        ocl_unlock();
        return -2;
    }

    cl_int err = g_ocl.f_EnqueueWriteBuffer(g_ocl.queue, g_ocl.ns_w, CL_FALSE, 0, sz_w, W, 0, NULL, NULL);
    const float a_c =  3.4445f;
    const float b_c = -4.7750f;
    const float c_c =  2.0315f;
    const int no_bias = 0;
    const int n_rr = R * R;
    const int n_rc = R * C;

    size_t lws2[2]   = { 16, 16 };
    int use64_rr = (((R + 127) / 128) * ((R + 127) / 128) < 32);
    int use64_rc = (((R + 127) / 128) * ((C + 127) / 128) < 32);
    cl_kernel kf_rr = use64_rr ? g_ocl.k_fwd64    : g_ocl.k_fwd;
    cl_kernel kd_rc = use64_rc ? g_ocl.k_bwd_dx64 : g_ocl.k_bwd_dx;
    size_t gws_rr[2] = { use64_rr ? grid_ts64_as_16(R) : grid_64_as_16(R),
                         use64_rr ? grid_ts64_as_16(R) : grid_64_as_16(R) };
    size_t gws_rc[2] = { use64_rc ? grid_ts64_as_16(C) : grid_64_as_16(C),
                         use64_rc ? grid_ts64_as_16(R) : grid_64_as_16(R) };
    size_t lws1      = 256;
    size_t gws1_rr   = (size_t)(((n_rr + 255) / 256) * 256);
    size_t gws1_rc   = (size_t)(((n_rc + 255) / 256) * 256);

    cl_mem cur_w  = g_ocl.ns_w;
    cl_mem next_w = g_ocl.ns_wn;

    for (int s = 0; s < steps && err == CL_SUCCESS; ++s) {
        /* 1. A[R, R] = W[R, C] @ W[R, C]^T */
        g_ocl.f_SetKernelArg(kf_rr, 0, sizeof(cl_mem), &cur_w);
        g_ocl.f_SetKernelArg(kf_rr, 1, sizeof(cl_mem), &cur_w);
        g_ocl.f_SetKernelArg(kf_rr, 2, sizeof(cl_mem), &g_ocl.buf_bias);
        g_ocl.f_SetKernelArg(kf_rr, 3, sizeof(cl_mem), &g_ocl.ns_a);
        g_ocl.f_SetKernelArg(kf_rr, 4, sizeof(int), &R);
        g_ocl.f_SetKernelArg(kf_rr, 5, sizeof(int), &C);
        g_ocl.f_SetKernelArg(kf_rr, 6, sizeof(int), &R);
        g_ocl.f_SetKernelArg(kf_rr, 7, sizeof(int), &no_bias);
        err = g_ocl.f_EnqueueNDRangeKernel(g_ocl.queue, kf_rr, 2, NULL, gws_rr, lws2, 0, NULL, NULL);
        if (err != CL_SUCCESS) break;

        /* 2. A2[R, R] = A[R, R] @ A[R, R]^T (A is symmetric) */
        g_ocl.f_SetKernelArg(kf_rr, 0, sizeof(cl_mem), &g_ocl.ns_a);
        g_ocl.f_SetKernelArg(kf_rr, 1, sizeof(cl_mem), &g_ocl.ns_a);
        g_ocl.f_SetKernelArg(kf_rr, 2, sizeof(cl_mem), &g_ocl.buf_bias);
        g_ocl.f_SetKernelArg(kf_rr, 3, sizeof(cl_mem), &g_ocl.ns_a2);
        g_ocl.f_SetKernelArg(kf_rr, 4, sizeof(int), &R);
        g_ocl.f_SetKernelArg(kf_rr, 5, sizeof(int), &R);
        g_ocl.f_SetKernelArg(kf_rr, 6, sizeof(int), &R);
        g_ocl.f_SetKernelArg(kf_rr, 7, sizeof(int), &no_bias);
        err = g_ocl.f_EnqueueNDRangeKernel(g_ocl.queue, kf_rr, 2, NULL, gws_rr, lws2, 0, NULL, NULL);
        if (err != CL_SUCCESS) break;

        /* 3. B = b * A + c * A2 */
        g_ocl.f_SetKernelArg(g_ocl.k_ns_lincomb, 0, sizeof(cl_mem), &g_ocl.ns_b);
        g_ocl.f_SetKernelArg(g_ocl.k_ns_lincomb, 1, sizeof(cl_mem), &g_ocl.ns_a);
        g_ocl.f_SetKernelArg(g_ocl.k_ns_lincomb, 2, sizeof(cl_mem), &g_ocl.ns_a2);
        g_ocl.f_SetKernelArg(g_ocl.k_ns_lincomb, 3, sizeof(float),  &b_c);
        g_ocl.f_SetKernelArg(g_ocl.k_ns_lincomb, 4, sizeof(float),  &c_c);
        g_ocl.f_SetKernelArg(g_ocl.k_ns_lincomb, 5, sizeof(int),    &n_rr);
        err = g_ocl.f_EnqueueNDRangeKernel(g_ocl.queue, g_ocl.k_ns_lincomb, 1, NULL, &gws1_rr, &lws1, 0, NULL, NULL);
        if (err != CL_SUCCESS) break;

        /* 4. Wn = a * W */
        g_ocl.f_SetKernelArg(g_ocl.k_ns_scale, 0, sizeof(cl_mem), &next_w);
        g_ocl.f_SetKernelArg(g_ocl.k_ns_scale, 1, sizeof(cl_mem), &cur_w);
        g_ocl.f_SetKernelArg(g_ocl.k_ns_scale, 2, sizeof(float),  &a_c);
        g_ocl.f_SetKernelArg(g_ocl.k_ns_scale, 3, sizeof(int),    &n_rc);
        err = g_ocl.f_EnqueueNDRangeKernel(g_ocl.queue, g_ocl.k_ns_scale, 1, NULL, &gws1_rc, &lws1, 0, NULL, NULL);
        if (err != CL_SUCCESS) break;

        /* 5. Wn += B[R, R] @ W[R, C] */
        g_ocl.f_SetKernelArg(kd_rc, 0, sizeof(cl_mem), &g_ocl.ns_b);
        g_ocl.f_SetKernelArg(kd_rc, 1, sizeof(cl_mem), &cur_w);
        g_ocl.f_SetKernelArg(kd_rc, 2, sizeof(cl_mem), &next_w);
        g_ocl.f_SetKernelArg(kd_rc, 3, sizeof(int), &R);
        g_ocl.f_SetKernelArg(kd_rc, 4, sizeof(int), &R);
        g_ocl.f_SetKernelArg(kd_rc, 5, sizeof(int), &C);
        err = g_ocl.f_EnqueueNDRangeKernel(g_ocl.queue, kd_rc, 2, NULL, gws_rc, lws2, 0, NULL, NULL);
        if (err != CL_SUCCESS) break;

        cl_mem tmp = cur_w; cur_w = next_w; next_w = tmp;
    }

    if (err == CL_SUCCESS) {
        err = g_ocl.f_EnqueueReadBuffer(g_ocl.queue, cur_w, CL_TRUE, 0, sz_w, W, 0, NULL, NULL);
    }
    if (err == CL_SUCCESS) {
        g_ocl.info.gpu_calls += (uint64_t)steps * 3ULL;
        g_ocl.info.gpu_flops += (double)steps * (4.0 * (double)R * (double)R * (double)C + 2.0 * (double)R * (double)R * (double)R);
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

/* ---------------- Internal Hooks for VRAM-Resident opencl_core.c ---------------- */

int ama10_ocl_get_handle(AMA10OCLHandle *out) {
    if (!ama10_ocl_is_enabled() || !out) return -1;
    if (ensure_buf(&g_ocl.buf_bias, &g_ocl.cap_bias, 64) != 0) return -2;
    out->dev                       = g_ocl.dev;
    out->ctx                       = g_ocl.ctx;
    out->queue                     = g_ocl.queue;
    out->k_fwd                     = g_ocl.k_fwd;
    out->k_bwd_dx                  = g_ocl.k_bwd_dx;
    out->k_bwd_dw                  = g_ocl.k_bwd_dw;
    out->k_fwd64                   = g_ocl.k_fwd64;
    out->k_bwd_dx64                = g_ocl.k_bwd_dx64;
    out->k_bwd_dw64                = g_ocl.k_bwd_dw64;
    out->k_gdn_fwd                 = g_ocl.k_gdn_fwd;
    out->k_gdn_bwd                 = g_ocl.k_gdn_bwd;
    out->dummy_bias                = g_ocl.buf_bias;
    out->f_CreateProgramWithSource = g_ocl.f_CreateProgramWithSource;
    out->f_BuildProgram            = g_ocl.f_BuildProgram;
    out->f_GetProgramBuildInfo     = g_ocl.f_GetProgramBuildInfo;
    out->f_CreateKernel            = g_ocl.f_CreateKernel;
    out->f_CreateBuffer            = g_ocl.f_CreateBuffer;
    out->f_ReleaseMemObject        = g_ocl.f_ReleaseMemObject;
    out->f_ReleaseKernel           = g_ocl.f_ReleaseKernel;
    out->f_ReleaseProgram          = g_ocl.f_ReleaseProgram;
    out->f_EnqueueWriteBuffer      = g_ocl.f_EnqueueWriteBuffer;
    out->f_EnqueueReadBuffer       = g_ocl.f_EnqueueReadBuffer;
    out->f_SetKernelArg            = g_ocl.f_SetKernelArg;
    out->f_EnqueueNDRangeKernel    = g_ocl.f_EnqueueNDRangeKernel;
    out->f_Finish                  = g_ocl.f_Finish;
    return 0;
}

void ama10_ocl_lock_raw(void)   { ocl_lock(); }
void ama10_ocl_unlock_raw(void) { ocl_unlock(); }

int ama10_ocl_ensure_buf_raw(ama10_cl_mem *buf, size_t *cap, size_t need_bytes) {
    return ensure_buf(buf, cap, need_bytes);
}

ama10_cl_mem ama10_ocl_get_weight_raw(const float *host_w, size_t sz_bytes) {
    return get_vram_weight(host_w, sz_bytes);
}

ama10_cl_mem ama10_ocl_get_gdn_states_raw(const void *key, size_t need_bytes) {
    return get_vram_gdn_states(key, need_bytes);
}

void ama10_ocl_add_stats_raw(uint64_t calls, double flops) {
    g_ocl.info.gpu_calls += calls;
    g_ocl.info.gpu_flops += flops;
}
