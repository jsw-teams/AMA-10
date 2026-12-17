/*
 * AMA-10 100% Pure C11 Unified OpenCL 1.2/3.0 Compute Runtime
 * - Dynamic OpenCL.dll / libOpenCL.so loader (ZERO SDK headers, ZERO CUDA!)
 * - Empirical Hardware Probing: compiles, runs & accuracy-verifies SM89 inline PTX BF16 MMA
 *   (mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32), PTX warp shuffle, INT8 DP4A,
 *   FP16 half4, subgroups, cooperative matrix & device memory bandwidth (Roofline calibration!)
 * - Automatic On-Disk OpenCL Program Binary Cache (runs/ocl_cache/<hash>.clbin)
 */
#include "ama10_opencl.h"
#include "ama10_runtime.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdatomic.h>
#include <string.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <psapi.h>
#include <direct.h>
#define CL_CALL __stdcall
#define OCL_MKDIR(p) _mkdir(p)
typedef HMODULE ocl_lib_t;
#else
#include <dlfcn.h>
#include <sys/stat.h>
#define CL_CALL
#define OCL_MKDIR(p) mkdir(p, 0755)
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
#define CL_FALSE 0
#define CL_TRUE  1
#define CL_DEVICE_TYPE_CPU 2ULL
#define CL_DEVICE_TYPE_GPU 4ULL
#define CL_DEVICE_TYPE_ALL 0xFFFFFFFFULL
#define CL_MEM_READ_WRITE     1ULL
#define CL_MEM_ALLOC_HOST_PTR 16ULL
#define CL_MEM_SIZE                      0x1102
#define CL_MAP_READ           1ULL
#define CL_MAP_WRITE          2ULL

#define CL_PLATFORM_NAME                  0x0902
#define CL_DEVICE_TYPE                    0x1000
#define CL_DEVICE_MAX_COMPUTE_UNITS       0x1002
#define CL_DEVICE_MAX_WORK_GROUP_SIZE     0x1004
#define CL_DEVICE_PREFERRED_VECTOR_FLOAT  0x100A
#define CL_DEVICE_MAX_CLOCK_FREQUENCY     0x100C
#define CL_DEVICE_MAX_MEM_ALLOC_SIZE      0x1010
#define CL_DEVICE_MEM_BASE_ADDR_ALIGN     0x1019
#define CL_DEVICE_GLOBAL_MEM_SIZE         0x101F
#define CL_DEVICE_LOCAL_MEM_SIZE          0x1023
#define CL_DEVICE_NAME                    0x102B
#define CL_DRIVER_VERSION                 0x102D
#define CL_DEVICE_VERSION                 0x102F
#define CL_DEVICE_EXTENSIONS              0x1030
#define CL_DEVICE_HOST_UNIFIED_MEMORY     0x1035
#define CL_EVENT_COMMAND_EXECUTION_STATUS 0x11D3
#define CL_COMPLETE                       0
#define CL_PROGRAM_BINARY_SIZES           0x1165
#define CL_PROGRAM_BINARIES               0x1166
#define CL_PROGRAM_BUILD_LOG              0x1183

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
typedef cl_int (CL_CALL *pfn_clGetMemObjectInfo)(cl_mem, cl_uint, size_t, void *, size_t *);
typedef cl_int (CL_CALL *pfn_clEnqueueWriteBuffer)(cl_command_queue, cl_mem, cl_uint, size_t, size_t, const void *, cl_uint, const cl_event *, cl_event *);
typedef cl_int (CL_CALL *pfn_clEnqueueReadBuffer)(cl_command_queue, cl_mem, cl_uint, size_t, size_t, void *, cl_uint, const cl_event *, cl_event *);
typedef cl_int (CL_CALL *pfn_clEnqueueCopyBuffer)(cl_command_queue, cl_mem, cl_mem, size_t, size_t, size_t, cl_uint, const cl_event *, cl_event *);
typedef cl_int (CL_CALL *pfn_clEnqueueFillBuffer)(cl_command_queue, cl_mem, const void *, size_t, size_t, size_t, cl_uint, const cl_event *, cl_event *);
typedef void * (CL_CALL *pfn_clEnqueueMapBuffer)(cl_command_queue, cl_mem, cl_uint, cl_bitfield, size_t, size_t, cl_uint, const cl_event *, cl_event *, cl_int *);
typedef cl_int (CL_CALL *pfn_clEnqueueUnmapMemObject)(cl_command_queue, cl_mem, void *, cl_uint, const cl_event *, cl_event *);
typedef cl_int (CL_CALL *pfn_clFlush)(cl_command_queue);
typedef cl_int (CL_CALL *pfn_clFinish)(cl_command_queue);
typedef cl_program (CL_CALL *pfn_clCreateProgramWithSource)(cl_context, cl_uint, const char **, const size_t *, cl_int *);
typedef cl_program (CL_CALL *pfn_clCreateProgramWithBinary)(cl_context, cl_uint, const cl_device_id *, const size_t *, const unsigned char **, cl_int *, cl_int *);
typedef cl_int (CL_CALL *pfn_clGetProgramInfo)(cl_program, cl_uint, size_t, void *, size_t *);
typedef cl_int (CL_CALL *pfn_clBuildProgram)(cl_program, cl_uint, const cl_device_id *, const char *, void *, void *);
typedef cl_int (CL_CALL *pfn_clGetProgramBuildInfo)(cl_program, cl_device_id, cl_uint, size_t, void *, size_t *);
typedef cl_int (CL_CALL *pfn_clReleaseProgram)(cl_program);
typedef cl_kernel (CL_CALL *pfn_clCreateKernel)(cl_program, const char *, cl_int *);
typedef cl_int (CL_CALL *pfn_clReleaseKernel)(cl_kernel);
typedef cl_int (CL_CALL *pfn_clSetKernelArg)(cl_kernel, cl_uint, size_t, const void *);
typedef cl_int (CL_CALL *pfn_clEnqueueNDRangeKernel)(cl_command_queue, cl_kernel, cl_uint, const size_t *, const size_t *, const size_t *, cl_uint, const cl_event *, cl_event *);
typedef cl_int (CL_CALL *pfn_clEnqueueMarkerWithWaitList)(cl_command_queue, cl_uint, const cl_event *, cl_event *);
typedef cl_int (CL_CALL *pfn_clEnqueueBarrierWithWaitList)(cl_command_queue, cl_uint, const cl_event *, cl_event *);
typedef cl_int (CL_CALL *pfn_clWaitForEvents)(cl_uint, const cl_event *);
typedef cl_int (CL_CALL *pfn_clGetEventInfo)(cl_event, cl_uint, size_t, void *, size_t *);
typedef cl_int (CL_CALL *pfn_clReleaseEvent)(cl_event);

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
    pfn_clGetMemObjectInfo        clGetMemObjectInfo;
    pfn_clEnqueueWriteBuffer      clEnqueueWriteBuffer;
    pfn_clEnqueueReadBuffer       clEnqueueReadBuffer;
    pfn_clEnqueueCopyBuffer       clEnqueueCopyBuffer;
    pfn_clEnqueueFillBuffer       clEnqueueFillBuffer;
    pfn_clEnqueueMapBuffer        clEnqueueMapBuffer;
    pfn_clEnqueueUnmapMemObject   clEnqueueUnmapMemObject;
    pfn_clFlush                   clFlush;
    pfn_clFinish                  clFinish;
    pfn_clCreateProgramWithSource clCreateProgramWithSource;
    pfn_clCreateProgramWithBinary clCreateProgramWithBinary;
    pfn_clGetProgramInfo          clGetProgramInfo;
    pfn_clBuildProgram            clBuildProgram;
    pfn_clGetProgramBuildInfo     clGetProgramBuildInfo;
    pfn_clReleaseProgram          clReleaseProgram;
    pfn_clCreateKernel            clCreateKernel;
    pfn_clReleaseKernel           clReleaseKernel;
    pfn_clSetKernelArg            clSetKernelArg;
    pfn_clEnqueueNDRangeKernel    clEnqueueNDRangeKernel;
    pfn_clEnqueueMarkerWithWaitList  clEnqueueMarkerWithWaitList;
    pfn_clEnqueueBarrierWithWaitList clEnqueueBarrierWithWaitList;
    pfn_clWaitForEvents                clWaitForEvents;
    pfn_clGetEventInfo                 clGetEventInfo;
    pfn_clReleaseEvent               clReleaseEvent;
} g_cl;

static uint64_t g_next_ctx_identity = 1;
static atomic_flag g_ctx_identity_lock = ATOMIC_FLAG_INIT;

static void *ocl_sym(const char *name) {
#ifdef _WIN32
    return (void *)GetProcAddress(g_cl.lib, name);
#else
    return dlsym(g_cl.lib, name);
#endif
}

static int ocl_load_runtime(void) {
    if (g_cl.loaded) return 0;
#ifdef _WIN32
    g_cl.lib = LoadLibraryA("OpenCL.dll");
#else
    g_cl.lib = dlopen("libOpenCL.so.1", RTLD_LAZY);
    if (!g_cl.lib) g_cl.lib = dlopen("libOpenCL.so", RTLD_LAZY);
#endif
    if (!g_cl.lib) return -1;

#define LOAD_SYM(fn) g_cl.fn = (pfn_##fn)ocl_sym(#fn); if (!g_cl.fn) return -2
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
    LOAD_SYM(clEnqueueCopyBuffer);
    LOAD_SYM(clEnqueueMapBuffer);
    LOAD_SYM(clEnqueueUnmapMemObject);
    LOAD_SYM(clFlush);
    LOAD_SYM(clFinish);
    LOAD_SYM(clCreateProgramWithSource);
    LOAD_SYM(clCreateProgramWithBinary);
    LOAD_SYM(clGetProgramInfo);
    LOAD_SYM(clBuildProgram);
    LOAD_SYM(clGetProgramBuildInfo);
    LOAD_SYM(clReleaseProgram);
    LOAD_SYM(clCreateKernel);
    LOAD_SYM(clReleaseKernel);
    LOAD_SYM(clSetKernelArg);
    LOAD_SYM(clEnqueueNDRangeKernel);
#undef LOAD_SYM
    g_cl.clEnqueueFillBuffer = (pfn_clEnqueueFillBuffer)ocl_sym("clEnqueueFillBuffer");
    g_cl.clGetMemObjectInfo = (pfn_clGetMemObjectInfo)ocl_sym("clGetMemObjectInfo");
    g_cl.clEnqueueMarkerWithWaitList  = (pfn_clEnqueueMarkerWithWaitList)ocl_sym("clEnqueueMarkerWithWaitList");
    g_cl.clEnqueueBarrierWithWaitList = (pfn_clEnqueueBarrierWithWaitList)ocl_sym("clEnqueueBarrierWithWaitList");
    g_cl.clWaitForEvents                 = (pfn_clWaitForEvents)ocl_sym("clWaitForEvents");
    g_cl.clGetEventInfo                  = (pfn_clGetEventInfo)ocl_sym("clGetEventInfo");
    g_cl.clReleaseEvent               = (pfn_clReleaseEvent)ocl_sym("clReleaseEvent");
    g_cl.loaded = 1;
    return 0;
}

static uint64_t ocl_fnv1a(const void *data, size_t n, uint64_t seed) {
    const uint8_t *p = (const uint8_t *)data;
    uint64_t h = seed ? seed : 14695981039346656037ULL;
    for (size_t i = 0; i < n; ++i) { h ^= (uint64_t)p[i]; h *= 1099511628211ULL; }
    return h;
}

static void ocl_query_device_info(cl_platform_id plat, cl_device_id dev, int pidx, int didx, ama10_ocl_device_info_t *info) {
    memset(info, 0, sizeof(*info));
    info->platform_idx = pidx;
    info->device_idx   = didx;
    g_cl.clGetPlatformInfo(plat, CL_PLATFORM_NAME, sizeof(info->platform_name) - 1, info->platform_name, NULL);
    g_cl.clGetDeviceInfo(dev, CL_DEVICE_NAME, sizeof(info->device_name) - 1, info->device_name, NULL);
    g_cl.clGetDeviceInfo(dev, CL_DEVICE_VERSION, sizeof(info->device_version) - 1, info->device_version, NULL);
    g_cl.clGetDeviceInfo(dev, CL_DRIVER_VERSION, sizeof(info->driver_version) - 1, info->driver_version, NULL);

    cl_bitfield dtype = 0;
    cl_uint unified = 0;
    g_cl.clGetDeviceInfo(dev, CL_DEVICE_TYPE, sizeof(dtype), &dtype, NULL);
    g_cl.clGetDeviceInfo(dev, CL_DEVICE_MAX_COMPUTE_UNITS, sizeof(info->compute_units), &info->compute_units, NULL);
    g_cl.clGetDeviceInfo(dev, CL_DEVICE_MAX_CLOCK_FREQUENCY, sizeof(info->max_clock_mhz), &info->max_clock_mhz, NULL);
    g_cl.clGetDeviceInfo(dev, CL_DEVICE_PREFERRED_VECTOR_FLOAT, sizeof(info->pref_vec_float), &info->pref_vec_float, NULL);
    g_cl.clGetDeviceInfo(dev, CL_DEVICE_MEM_BASE_ADDR_ALIGN, sizeof(info->mem_align_bytes), &info->mem_align_bytes, NULL);
    g_cl.clGetDeviceInfo(dev, CL_DEVICE_MAX_WORK_GROUP_SIZE, sizeof(info->max_wg_size), &info->max_wg_size, NULL);
    g_cl.clGetDeviceInfo(dev, CL_DEVICE_GLOBAL_MEM_SIZE, sizeof(info->global_mem_bytes), &info->global_mem_bytes, NULL);
    g_cl.clGetDeviceInfo(dev, CL_DEVICE_MAX_MEM_ALLOC_SIZE, sizeof(info->max_mem_alloc_bytes), &info->max_mem_alloc_bytes, NULL);
    g_cl.clGetDeviceInfo(dev, CL_DEVICE_LOCAL_MEM_SIZE, sizeof(info->local_mem_bytes), &info->local_mem_bytes, NULL);
    g_cl.clGetDeviceInfo(dev, CL_DEVICE_HOST_UNIFIED_MEMORY, sizeof(unified), &unified, NULL);

    info->is_gpu = (dtype & CL_DEVICE_TYPE_GPU) ? 1 : 0;
    info->is_cpu = (dtype & CL_DEVICE_TYPE_CPU) ? 1 : 0;
    info->is_unified_mem = unified ? 1 : 0;

    char exts[8192];
    memset(exts, 0, sizeof(exts));
    g_cl.clGetDeviceInfo(dev, CL_DEVICE_EXTENSIONS, sizeof(exts) - 1, exts, NULL);
    info->has_fp16            = (strstr(exts, "cl_khr_fp16") != NULL) ? 1 : 0;
    info->has_subgroups       = (strstr(exts, "cl_khr_subgroups") != NULL || strstr(exts, "cl_intel_subgroups") != NULL) ? 1 : 0;
    info->has_int64_atomics   = (strstr(exts, "cl_khr_int64_base_atomics") != NULL) ? 1 : 0;
    info->has_float_atomics   = (strstr(exts, "cl_ext_float_atomics") != NULL) ? 1 : 0;
    info->has_coop_matrix_ext = (strstr(exts, "cooperative_matrix") != NULL || strstr(exts, "subgroup_matrix_multiply") != NULL) ? 1 : 0;

    info->gemm_tile_m   = (info->max_wg_size >= 256 && info->local_mem_bytes >= 16384) ? 64 : 32;
    info->gemm_tile_n   = info->gemm_tile_m;
    info->gemm_tile_k   = 16;
    info->default_wg_1d = (info->max_wg_size >= 256) ? 256 : ((info->max_wg_size >= 128) ? 128 : 64);
}

/* ==================== EMPIRICAL HARDWARE CAPABILITY PROBES (NEVER TRUST STRINGS ALONE!) ==================== */
static const char *PROBE_PTX_BF16_MMA_SRC =
"__kernel void k_probe_mma(__global const ushort *A, __global const ushort *B, __global float *D) {\n"
"    int lane = get_local_id(0) & 31;\n"
"    int g = lane >> 2, t = lane & 3;\n"
"    uint a0 = ((uint)A[g*16 + 2*t + 1] << 16) | (uint)A[g*16 + 2*t];\n"
"    uint a1 = ((uint)A[(g+8)*16 + 2*t + 1] << 16) | (uint)A[(g+8)*16 + 2*t];\n"
"    uint a2 = ((uint)A[g*16 + 2*t + 9] << 16) | (uint)A[g*16 + 2*t + 8];\n"
"    uint a3 = ((uint)A[(g+8)*16 + 2*t + 9] << 16) | (uint)A[(g+8)*16 + 2*t + 8];\n"
"    uint b0 = ((uint)B[g*16 + 2*t + 1] << 16) | (uint)B[g*16 + 2*t];\n"
"    uint b1 = ((uint)B[g*16 + 2*t + 9] << 16) | (uint)B[g*16 + 2*t + 8];\n"
"    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;\n"
"    asm volatile(\n"
"        \"mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 \"\n"
"        \"{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\"\n"
"        : \"+f\"(d0), \"+f\"(d1), \"+f\"(d2), \"+f\"(d3)\n"
"        : \"r\"(a0), \"r\"(a1), \"r\"(a2), \"r\"(a3), \"r\"(b0), \"r\"(b1)\n"
"    );\n"
"    D[g*8 + 2*t] = d0; D[g*8 + 2*t + 1] = d1;\n"
"    D[(g+8)*8 + 2*t] = d2; D[(g+8)*8 + 2*t + 1] = d3;\n"
"}\n";

static const char *PROBE_PTX_SHFL_SRC =
"__kernel void k_probe_shfl(__global float *out) {\n"
"    int lane = get_local_id(0) & 31;\n"
"    float v = (float)(lane + 1), r;\n"
"    asm volatile(\"shfl.sync.bfly.b32 %0, %1, 16, 0x1f, 0xffffffff;\" : \"=f\"(r) : \"f\"(v)); v += r;\n"
"    asm volatile(\"shfl.sync.bfly.b32 %0, %1, 8,  0x1f, 0xffffffff;\" : \"=f\"(r) : \"f\"(v)); v += r;\n"
"    asm volatile(\"shfl.sync.bfly.b32 %0, %1, 4,  0x1f, 0xffffffff;\" : \"=f\"(r) : \"f\"(v)); v += r;\n"
"    asm volatile(\"shfl.sync.bfly.b32 %0, %1, 2,  0x1f, 0xffffffff;\" : \"=f\"(r) : \"f\"(v)); v += r;\n"
"    asm volatile(\"shfl.sync.bfly.b32 %0, %1, 1,  0x1f, 0xffffffff;\" : \"=f\"(r) : \"f\"(v)); v += r;\n"
"    if (lane == 0) out[0] = v;\n"
"}\n";

static const char *PROBE_PTX_DP4A_SRC =
"__kernel void k_probe_dp4a(__global int *out) {\n"
"    int a = 0x04030201, b = 0x01020304, c = 10, d = 0;\n"
"    asm volatile(\"dp4a.s32.s32 %0, %1, %2, %3;\" : \"=r\"(d) : \"r\"(a), \"r\"(b), \"r\"(c));\n"
"    if (get_global_id(0) == 0) out[0] = d;\n"
"}\n";

static const char *PROBE_PTX_F32_ATOM_SRC =
"__kernel void k_probe_f32_atom(__global float *out) {\n"
"    float v = 1.5f;\n"
"    asm volatile(\"red.global.add.f32 [%0], %1;\" :: \"l\"(out), \"f\"(v) : \"memory\");\n"
"}\n";

/* Empirical SM80/SM89 ldmatrix.sync.aligned.m8n8.x4 (.trans) probe:
 * Tests BOTH non-transposed (row-major 16x16 BF16) AND hardware-transposed (.trans) loads
 * against exact expected warp lane registers! */
static const char *PROBE_PTX_LDMATRIX_SRC =
"__kernel void k_probe_ldmatrix(__global const uint4 *in_u4, __global uint *out_nt, __global uint *out_tr) {\n"
"    __local uint4 smem[16][2];\n"
"    int lane = get_local_id(0) & 31;\n"
"    smem[lane >> 1][lane & 1] = in_u4[lane];\n"
"    barrier(CLK_LOCAL_MEM_FENCE);\n"
"    int r = lane & 15, c = (lane >> 4);\n"
"    __local const uint4 *p = &smem[r][c];\n"
"    uint r0 = 0, r1 = 0, r2 = 0, r3 = 0;\n"
"    asm volatile(\"ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\"\n"
"                 : \"=r\"(r0), \"=r\"(r1), \"=r\"(r2), \"=r\"(r3) : \"l\"(p));\n"
"    out_nt[lane * 4 + 0] = r0; out_nt[lane * 4 + 1] = r1;\n"
"    out_nt[lane * 4 + 2] = r2; out_nt[lane * 4 + 3] = r3;\n"
"    uint t0 = 0, t1 = 0, t2 = 0, t3 = 0;\n"
"    asm volatile(\"ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\"\n"
"                 : \"=r\"(t0), \"=r\"(t1), \"=r\"(t2), \"=r\"(t3) : \"l\"(p));\n"
"    out_tr[lane * 4 + 0] = t0; out_tr[lane * 4 + 1] = t1;\n"
"    out_tr[lane * 4 + 2] = t2; out_tr[lane * 4 + 3] = t3;\n"
"}\n";

/* Empirical SM80/SM89 cp.async.cg.shared.global 16B async copy probe */
static const char *PROBE_PTX_CP_ASYNC_SRC =
"__kernel void k_probe_cp_async(__global const uint4 *src, __global uint4 *dst) {\n"
"    __local uint4 smem[32];\n"
"    int lane = get_local_id(0) & 31;\n"
"    __local uint4 *dp = &smem[lane];\n"
"    __global const uint4 *sp = &src[lane];\n"
"    asm volatile(\"cp.async.cg.shared.global [%0], [%1], 16;\" :: \"l\"(dp), \"l\"(sp) : \"memory\");\n"
"    asm volatile(\"cp.async.commit_group;\" ::: \"memory\");\n"
"    asm volatile(\"cp.async.wait_group 0;\" ::: \"memory\");\n"
"    barrier(CLK_LOCAL_MEM_FENCE);\n"
"    dst[lane] = smem[lane];\n"
"}\n";

static const char *PROBE_FP16_SRC =
"#pragma OPENCL EXTENSION cl_khr_fp16 : enable\n"
"__kernel void k_probe_fp16(__global float *out) {\n"
"    half4 a = (half4)(1.5h, 2.0h, 3.0h, 4.0h), b = (half4)(2.0h, 3.0h, 4.0h, 5.0h);\n"
"    half4 c = fma(a, b, (half4)(0.5h));\n"
"    if (get_global_id(0) == 0) out[0] = (float)(c.x + c.y + c.z + c.w);\n"
"}\n";

static const char *PROBE_SG_SRC =
"#pragma OPENCL EXTENSION cl_khr_subgroups : enable\n"
"__kernel void k_probe_sg(__global float *out) {\n"
"    float s = sub_group_reduce_add(1.0f);\n"
"    if (get_global_id(0) == 0) out[0] = s;\n"
"}\n";

static const char *PROBE_BW_SRC =
"__kernel void k_probe_bw(__global const float4 *src, __global float4 *dst, int n4) {\n"
"    int i = get_global_id(0); if (i < n4) dst[i] = src[i] * 1.0001f + 0.0001f;\n"
"}\n";

static uint16_t probe_f32_to_bf16(float f) {
    uint32_t u = 0; memcpy(&u, &f, 4); u += 0x7FFFu + ((u >> 16) & 1u); return (uint16_t)(u >> 16);
}
static float probe_bf16_to_f32(uint16_t h) {
    uint32_t u = ((uint32_t)h) << 16; float f = 0.0f; memcpy(&f, &u, 4); return f;
}

static int device_has_extension(ama10_ocl_ctx_t *ctx, const char *wanted) {
    if (!ctx || !ctx->device || !wanted || !wanted[0]) return 0;
    size_t bytes = 0;
    if (g_cl.clGetDeviceInfo((cl_device_id)ctx->device, CL_DEVICE_EXTENSIONS, 0, NULL, &bytes) != CL_SUCCESS || bytes == 0)
        return 0;
    char *extensions = (char *)calloc(bytes + 1, 1);
    if (!extensions) return 0;
    int found = 0;
    if (g_cl.clGetDeviceInfo((cl_device_id)ctx->device, CL_DEVICE_EXTENSIONS, bytes, extensions, NULL) == CL_SUCCESS) {
        size_t n = strlen(wanted);
        const char *p = extensions;
        while ((p = strstr(p, wanted)) != NULL) {
            if ((p == extensions || p[-1] == ' ') && (p[n] == ' ' || p[n] == '\0')) { found = 1; break; }
            p += n;
        }
    }
    free(extensions);
    return found;
}

void ama10_ocl_probe_capabilities(ama10_ocl_ctx_t *ctx) {
    if (!ctx || !ctx->initialized) return;
    ama10_ocl_device_info_t *inf = &ctx->info;
    ama10_cl_program_t prg = NULL;
    ama10_cl_kernel_t krn = NULL;

    /* 1. Empirical SM89 Inline PTX BF16 Tensor Core MMA Probe + Exact CPU Reference Verification */
    if (ama10_ocl_build_program_quiet(ctx, PROBE_PTX_BF16_MMA_SRC, NULL, &prg) == 0) {
        if (ama10_ocl_create_kernel(prg, "k_probe_mma", &krn) == 0) {
            uint16_t hA[16 * 16], hB[8 * 16];
            float hD[16 * 8], refD[16 * 8];
            for (int r = 0; r < 16; ++r)
                for (int k = 0; k < 16; ++k)
                    hA[r * 16 + k] = probe_f32_to_bf16(((float)((r * 7 + k * 3) % 11) - 5.0f) * 0.25f);
            for (int n = 0; n < 8; ++n)
                for (int k = 0; k < 16; ++k)
                    hB[n * 16 + k] = probe_f32_to_bf16(((float)((n * 5 + k * 2) % 9) - 4.0f) * 0.25f);
            for (int r = 0; r < 16; ++r)
                for (int n = 0; n < 8; ++n) {
                    float s = 0.0f;
                    for (int k = 0; k < 16; ++k)
                        s += probe_bf16_to_f32(hA[r * 16 + k]) * probe_bf16_to_f32(hB[n * 16 + k]);
                    refD[r * 8 + n] = s;
                }
            ama10_cl_mem_t dA = ama10_ocl_alloc(ctx, sizeof(hA));
            ama10_cl_mem_t dB = ama10_ocl_alloc(ctx, sizeof(hB));
            ama10_cl_mem_t dD = ama10_ocl_alloc(ctx, sizeof(hD));
            ama10_ocl_h2d(ctx, dA, 0, hA, sizeof(hA));
            ama10_ocl_h2d(ctx, dB, 0, hB, sizeof(hB));
            ama10_ocl_set_arg(krn, 0, sizeof(dA), &dA);
            ama10_ocl_set_arg(krn, 1, sizeof(dB), &dB);
            ama10_ocl_set_arg(krn, 2, sizeof(dD), &dD);
            if (ama10_ocl_launch_1d(ctx, krn, 32, 32) == 0 && ama10_ocl_d2h(ctx, hD, dD, 0, sizeof(hD)) == 0) {
                double max_err = 0.0;
                for (int i = 0; i < 128; ++i) {
                    double e = fabs((double)hD[i] - (double)refD[i]);
                    if (e > max_err) max_err = e;
                }
                inf->probe_mma_err = max_err;
                if (max_err < 1e-3) inf->verified_ptx_bf16_mma = 1;
            }
            ama10_ocl_free(ctx, &dA, sizeof(hA));
            ama10_ocl_free(ctx, &dB, sizeof(hB));
            ama10_ocl_free(ctx, &dD, sizeof(hD));
            ama10_ocl_release_kernel(krn);
        }
        ama10_ocl_release_program(prg);
    }

    /* 2. Empirical PTX Warp-Shuffle Probe (sum 1..32 == 528.0) */
    prg = NULL; krn = NULL;
    if (ama10_ocl_build_program_quiet(ctx, PROBE_PTX_SHFL_SRC, NULL, &prg) == 0) {
        if (ama10_ocl_create_kernel(prg, "k_probe_shfl", &krn) == 0) {
            ama10_cl_mem_t dO = ama10_ocl_alloc(ctx, sizeof(float));
            float hv = 0.0f;
            ama10_ocl_set_arg(krn, 0, sizeof(dO), &dO);
            if (ama10_ocl_launch_1d(ctx, krn, 32, 32) == 0 && ama10_ocl_d2h(ctx, &hv, dO, 0, sizeof(float)) == 0) {
                if (fabsf(hv - 528.0f) < 1e-3f) inf->verified_ptx_shfl = 1;
            }
            ama10_ocl_free(ctx, &dO, sizeof(float));
            ama10_ocl_release_kernel(krn);
        }
        ama10_ocl_release_program(prg);
    }

    /* 3. Empirical PTX INT8 DP4A Probe (1*4 + 2*3 + 3*2 + 4*1 + 10 == 30) */
    prg = NULL; krn = NULL;
    if (ama10_ocl_build_program_quiet(ctx, PROBE_PTX_DP4A_SRC, NULL, &prg) == 0) {
        if (ama10_ocl_create_kernel(prg, "k_probe_dp4a", &krn) == 0) {
            ama10_cl_mem_t dO = ama10_ocl_alloc(ctx, sizeof(int));
            int hv = 0;
            ama10_ocl_set_arg(krn, 0, sizeof(dO), &dO);
            if (ama10_ocl_launch_1d(ctx, krn, 32, 32) == 0 && ama10_ocl_d2h(ctx, &hv, dO, 0, sizeof(int)) == 0) {
                if (hv == 30) inf->verified_ptx_dp4a = 1;
            }
            ama10_ocl_free(ctx, &dO, sizeof(int));
            ama10_ocl_release_kernel(krn);
        }
        ama10_ocl_release_program(prg);
    }

    /* 3b. Empirical PTX Hardware FP32 Atomic Add Probe (64 threads * 1.5f == 96.0f) */
    prg = NULL; krn = NULL;
    if (ama10_ocl_build_program_quiet(ctx, PROBE_PTX_F32_ATOM_SRC, NULL, &prg) == 0) {
        if (ama10_ocl_create_kernel(prg, "k_probe_f32_atom", &krn) == 0) {
            ama10_cl_mem_t dO = ama10_ocl_alloc(ctx, sizeof(float));
            ama10_ocl_zero(ctx, dO, 0, sizeof(float));
            float hv = 0.0f;
            ama10_ocl_set_arg(krn, 0, sizeof(dO), &dO);
            if (ama10_ocl_launch_1d(ctx, krn, 64, 64) == 0 && ama10_ocl_d2h(ctx, &hv, dO, 0, sizeof(float)) == 0) {
                if (fabsf(hv - 96.0f) < 1e-3f) inf->verified_ptx_f32_atom = 1;
            }
            ama10_ocl_free(ctx, &dO, sizeof(float));
            ama10_ocl_release_kernel(krn);
        }
        ama10_ocl_release_program(prg);
    }

    /* 3c. Empirical PTX ldmatrix.sync.aligned.m8n8.x4 (.trans) Probe */
    prg = NULL; krn = NULL;
    if (ama10_ocl_build_program_quiet(ctx, PROBE_PTX_LDMATRIX_SRC, NULL, &prg) == 0) {
        if (ama10_ocl_create_kernel(prg, "k_probe_ldmatrix", &krn) == 0) {
            uint16_t mat[16][16];
            uint32_t hIn[128], hNT[128], hTR[128];
            for (int r = 0; r < 16; ++r)
                for (int c = 0; c < 16; ++c)
                    mat[r][c] = (uint16_t)(r * 16 + c + 1);
            memcpy(hIn, mat, sizeof(hIn));
            ama10_cl_mem_t dIn = ama10_ocl_alloc(ctx, sizeof(hIn));
            ama10_cl_mem_t dNT = ama10_ocl_alloc(ctx, sizeof(hNT));
            ama10_cl_mem_t dTR = ama10_ocl_alloc(ctx, sizeof(hTR));
            ama10_ocl_h2d(ctx, dIn, 0, hIn, sizeof(hIn));
            ama10_ocl_set_arg(krn, 0, sizeof(dIn), &dIn);
            ama10_ocl_set_arg(krn, 1, sizeof(dNT), &dNT);
            ama10_ocl_set_arg(krn, 2, sizeof(dTR), &dTR);
            int r_ld = ama10_ocl_launch_1d(ctx, krn, 32, 32);
            int r_nt = (r_ld == 0) ? ama10_ocl_d2h(ctx, hNT, dNT, 0, sizeof(hNT)) : -1;
            int r_tr = (r_nt == 0) ? ama10_ocl_d2h(ctx, hTR, dTR, 0, sizeof(hTR)) : -1;
            if (r_tr == 0) {
                int ok = 1;
                for (int lane = 0; lane < 32; ++lane) {
                    int g = lane >> 2, t = lane & 3;
                    uint32_t e0 = ((uint32_t)mat[g][2*t+1] << 16) | mat[g][2*t];
                    uint32_t e1 = ((uint32_t)mat[g+8][2*t+1] << 16) | mat[g+8][2*t];
                    uint32_t e2 = ((uint32_t)mat[g][2*t+9] << 16) | mat[g][2*t+8];
                    uint32_t e3 = ((uint32_t)mat[g+8][2*t+9] << 16) | mat[g+8][2*t+8];
                    if (hNT[lane*4+0] != e0 || hNT[lane*4+1] != e1 || hNT[lane*4+2] != e2 || hNT[lane*4+3] != e3) ok = 0;
                    uint32_t t0 = ((uint32_t)mat[2*t+1][g] << 16) | mat[2*t][g];
                    uint32_t t1 = ((uint32_t)mat[2*t+9][g] << 16) | mat[2*t+8][g];
                    uint32_t t2 = ((uint32_t)mat[2*t+1][g+8] << 16) | mat[2*t][g+8];
                    uint32_t t3 = ((uint32_t)mat[2*t+9][g+8] << 16) | mat[2*t+8][g+8];
                    if (hTR[lane*4+0] != t0 || hTR[lane*4+1] != t1 || hTR[lane*4+2] != t2 || hTR[lane*4+3] != t3) ok = 0;
                }
                if (ok) inf->verified_ptx_ldmatrix = 1;
            } else {
                fprintf(stderr, "[PROBE] ldmatrix exec failed: ld=%d nt=%d tr=%d\n", r_ld, r_nt, r_tr);
            }
            ama10_ocl_free(ctx, &dIn, sizeof(hIn));
            ama10_ocl_free(ctx, &dNT, sizeof(hNT));
            ama10_ocl_free(ctx, &dTR, sizeof(hTR));
            ama10_ocl_release_kernel(krn);
        }
        ama10_ocl_release_program(prg);
    }

    /* 3d. Empirical PTX cp.async.cg.shared.global 16B Async Copy Probe */
    prg = NULL; krn = NULL;
    if (ama10_ocl_build_program_quiet(ctx, PROBE_PTX_CP_ASYNC_SRC, NULL, &prg) == 0) {
        if (ama10_ocl_create_kernel(prg, "k_probe_cp_async", &krn) == 0) {
            uint32_t hS[128], hD[128];
            for (int i = 0; i < 128; ++i) { hS[i] = 0xA5000000u ^ (uint32_t)(i * 2654435761u); hD[i] = 0; }
            ama10_cl_mem_t dS = ama10_ocl_alloc(ctx, sizeof(hS));
            ama10_cl_mem_t dD = ama10_ocl_alloc(ctx, sizeof(hD));
            ama10_ocl_h2d(ctx, dS, 0, hS, sizeof(hS));
            ama10_ocl_set_arg(krn, 0, sizeof(dS), &dS);
            ama10_ocl_set_arg(krn, 1, sizeof(dD), &dD);
            int r_cp = ama10_ocl_launch_1d(ctx, krn, 32, 32);
            int r_rd = (r_cp == 0) ? ama10_ocl_d2h(ctx, hD, dD, 0, sizeof(hD)) : -1;
            if (r_rd == 0) {
                int ok = 1;
                for (int i = 0; i < 128; ++i) if (hD[i] != hS[i]) ok = 0;
                if (ok) inf->verified_ptx_cp_async = 1;
            } else {
                fprintf(stderr, "[PROBE] cp_async exec failed: cp=%d rd=%d\n", r_cp, r_rd);
            }
            ama10_ocl_free(ctx, &dS, sizeof(hS));
            ama10_ocl_free(ctx, &dD, sizeof(hD));
            ama10_ocl_release_kernel(krn);
        }
        ama10_ocl_release_program(prg);
    }

    /* 4. Empirical FP16 half4 Probe (1.5*2+0.5 + 2*3+0.5 + 3*4+0.5 + 4*5+0.5 == 43.0) */
    prg = NULL; krn = NULL;
    if (device_has_extension(ctx, "cl_khr_fp16") && ama10_ocl_build_program_quiet(ctx, PROBE_FP16_SRC, NULL, &prg) == 0) {
        if (ama10_ocl_create_kernel(prg, "k_probe_fp16", &krn) == 0) {
            ama10_cl_mem_t dO = ama10_ocl_alloc(ctx, sizeof(float));
            float hv = 0.0f;
            ama10_ocl_set_arg(krn, 0, sizeof(dO), &dO);
            if (ama10_ocl_launch_1d(ctx, krn, 1, 1) == 0 && ama10_ocl_d2h(ctx, &hv, dO, 0, sizeof(float)) == 0) {
                if (fabsf(hv - 43.0f) < 0.1f) inf->verified_fp16 = 1;
            }
            ama10_ocl_free(ctx, &dO, sizeof(float));
            ama10_ocl_release_kernel(krn);
        }
        ama10_ocl_release_program(prg);
    }

    /* 5. Empirical cl_khr_subgroups Probe */
    prg = NULL; krn = NULL;
    if (device_has_extension(ctx, "cl_khr_subgroups") && ama10_ocl_build_program_quiet(ctx, PROBE_SG_SRC, NULL, &prg) == 0) {
        if (ama10_ocl_create_kernel(prg, "k_probe_sg", &krn) == 0) {
            ama10_cl_mem_t dO = ama10_ocl_alloc(ctx, sizeof(float));
            float hv = 0.0f;
            ama10_ocl_set_arg(krn, 0, sizeof(dO), &dO);
            if (ama10_ocl_launch_1d(ctx, krn, 64, 64) == 0 && ama10_ocl_d2h(ctx, &hv, dO, 0, sizeof(float)) == 0) {
                if (hv >= 8.0f && hv <= 64.0f) inf->verified_subgroups = 1;
            }
            ama10_ocl_free(ctx, &dO, sizeof(float));
            ama10_ocl_release_kernel(krn);
        }
        ama10_ocl_release_program(prg);
    }

    /* 6. Roofline Memory Bandwidth Calibration (32 MB streaming float4 copy) */
    prg = NULL; krn = NULL;
    if (ama10_ocl_build_program_quiet(ctx, PROBE_BW_SRC, NULL, &prg) == 0) {
        if (ama10_ocl_create_kernel(prg, "k_probe_bw", &krn) == 0) {
            int n4 = 2 * 1024 * 1024; /* 32 MB src + 32 MB dst = 64 MB traffic/pass */
            size_t nb = (size_t)n4 * 16ULL;
            ama10_cl_mem_t dS = ama10_ocl_alloc(ctx, nb);
            ama10_cl_mem_t dD = ama10_ocl_alloc(ctx, nb);
            if (dS && dD) {
                ama10_ocl_zero(ctx, dS, 0, nb);
                ama10_ocl_set_arg(krn, 0, sizeof(dS), &dS);
                ama10_ocl_set_arg(krn, 1, sizeof(dD), &dD);
                ama10_ocl_set_arg(krn, 2, sizeof(n4), &n4);
                ama10_ocl_launch_1d(ctx, krn, (size_t)n4, 256);
                ama10_ocl_finish(ctx);
                double t0 = ama10_time_ms();
                for (int it = 0; it < 6; ++it) ama10_ocl_launch_1d(ctx, krn, (size_t)n4, 256);
                ama10_ocl_finish(ctx);
                double dt_s = (ama10_time_ms() - t0) / 1000.0;
                if (dt_s > 1e-6) inf->probe_bw_gbs = (6.0 * 2.0 * (double)nb) / (dt_s * 1e9);
            }
            ama10_ocl_free(ctx, &dS, nb);
            ama10_ocl_free(ctx, &dD, nb);
            ama10_ocl_release_kernel(krn);
        }
        ama10_ocl_release_program(prg);
    }
}

int ama10_ocl_list_devices(ama10_ocl_device_info_t *out_devs, int max_devs) {
    if (ocl_load_runtime() != 0) return -1;
    cl_uint nplat = 0;
    if (g_cl.clGetPlatformIDs(0, NULL, &nplat) != CL_SUCCESS || nplat == 0) return 0;
    cl_platform_id plats[16];
    if (nplat > 16) nplat = 16;
    g_cl.clGetPlatformIDs(nplat, plats, NULL);
    int total = 0;
    for (cl_uint p = 0; p < nplat && total < max_devs; ++p) {
        cl_uint ndev = 0;
        if (g_cl.clGetDeviceIDs(plats[p], CL_DEVICE_TYPE_ALL, 0, NULL, &ndev) != CL_SUCCESS || ndev == 0) continue;
        cl_device_id devs[16];
        if (ndev > 16) ndev = 16;
        g_cl.clGetDeviceIDs(plats[p], CL_DEVICE_TYPE_ALL, ndev, devs, NULL);
        for (cl_uint d = 0; d < ndev && total < max_devs; ++d) {
            ocl_query_device_info(plats[p], devs[d], (int)p, (int)d, &out_devs[total]);
            total++;
        }
    }
    return total;
}

int ama10_ocl_init(ama10_ocl_ctx_t *ctx, int platform_idx, int device_idx) {
    if (!ctx) return -1;
    memset(ctx, 0, sizeof(*ctx));
    if (ocl_load_runtime() != 0) return -1;

    cl_uint nplat = 0;
    if (g_cl.clGetPlatformIDs(0, NULL, &nplat) != CL_SUCCESS || nplat == 0) return -2;
    cl_platform_id plats[16];
    if (nplat > 16) nplat = 16;
    g_cl.clGetPlatformIDs(nplat, plats, NULL);

    cl_platform_id sel_p = NULL;
    cl_device_id   sel_d = NULL;
    int sel_pi = -1, sel_di = -1;

    if (platform_idx >= 0 && device_idx >= 0) {
        if ((cl_uint)platform_idx >= nplat) return -3;
        cl_uint ndev = 0;
        if (g_cl.clGetDeviceIDs(plats[platform_idx], CL_DEVICE_TYPE_ALL, 0, NULL, &ndev) != CL_SUCCESS || (cl_uint)device_idx >= ndev) return -4;
        cl_device_id devs[16];
        if (ndev > 16) ndev = 16;
        g_cl.clGetDeviceIDs(plats[platform_idx], CL_DEVICE_TYPE_ALL, ndev, devs, NULL);
        sel_p = plats[platform_idx]; sel_d = devs[device_idx];
        sel_pi = platform_idx; sel_di = device_idx;
    } else {
        double best_score = -1.0;
        for (cl_uint p = 0; p < nplat; ++p) {
            cl_uint ndev = 0;
            if (g_cl.clGetDeviceIDs(plats[p], CL_DEVICE_TYPE_ALL, 0, NULL, &ndev) != CL_SUCCESS || ndev == 0) continue;
            cl_device_id devs[16];
            if (ndev > 16) ndev = 16;
            g_cl.clGetDeviceIDs(plats[p], CL_DEVICE_TYPE_ALL, ndev, devs, NULL);
            for (cl_uint d = 0; d < ndev; ++d) {
                ama10_ocl_device_info_t inf;
                ocl_query_device_info(plats[p], devs[d], (int)p, (int)d, &inf);
                double score = (inf.is_gpu ? (inf.is_unified_mem ? 500.0 : 5000.0) : 100.0)
                             + (double)inf.compute_units * 2.0
                             + (double)(inf.global_mem_bytes / (1024ULL * 1024ULL * 256ULL));
                if (score > best_score) {
                    best_score = score; sel_p = plats[p]; sel_d = devs[d];
                    sel_pi = (int)p; sel_di = (int)d;
                }
            }
        }
    }
    if (!sel_p || !sel_d) return -5;

    ocl_query_device_info(sel_p, sel_d, sel_pi, sel_di, &ctx->info);
    cl_int err = 0;
    cl_context clc = g_cl.clCreateContext(NULL, 1, &sel_d, NULL, NULL, &err);
    if (!clc || err != CL_SUCCESS) return -6;
    cl_command_queue q0 = g_cl.clCreateCommandQueue(clc, sel_d, 0, &err);
    if (!q0 || err != CL_SUCCESS) { g_cl.clReleaseContext(clc); return -7; }
    cl_command_queue q1 = g_cl.clCreateCommandQueue(clc, sel_d, 0, &err);
    if (!q1 || err != CL_SUCCESS) q1 = q0;

    while (atomic_flag_test_and_set_explicit(&g_ctx_identity_lock, memory_order_acquire)) { }
    uint64_t ctx_identity = g_next_ctx_identity;
    if (g_next_ctx_identity != UINT64_MAX) ++g_next_ctx_identity;
    else g_next_ctx_identity = 0;
    atomic_flag_clear_explicit(&g_ctx_identity_lock, memory_order_release);
    if (ctx_identity == 0) {
        if (q1 != q0) g_cl.clReleaseCommandQueue(q1);
        g_cl.clReleaseCommandQueue(q0);
        g_cl.clReleaseContext(clc);
        return -8;
    }

    ctx->platform = sel_p;
    ctx->device   = sel_d;
    ctx->context  = clc;
    ctx->queue    = q0;
    ctx->xfer_queue = q1;
    ctx->identity = ctx_identity;
    ctx->initialized = 1;

    ama10_ocl_probe_capabilities(ctx);
    return 0;
}

void ama10_ocl_destroy(ama10_ocl_ctx_t *ctx) {
    if (!ctx || !ctx->initialized) return;
    if (ctx->queue) g_cl.clFinish((cl_command_queue)ctx->queue);
    if (ctx->xfer_queue && ctx->xfer_queue != ctx->queue) {
        g_cl.clFinish((cl_command_queue)ctx->xfer_queue);
        g_cl.clReleaseCommandQueue((cl_command_queue)ctx->xfer_queue);
    }
    if (ctx->queue) g_cl.clReleaseCommandQueue((cl_command_queue)ctx->queue);
    if (ctx->context) g_cl.clReleaseContext((cl_context)ctx->context);
    memset(ctx, 0, sizeof(*ctx));
}

static int build_program_impl(ama10_ocl_ctx_t *ctx, const char *src, const char *extra_opts, int use_cache, int quiet, ama10_cl_program_t *out_prog) {
    if (!ctx || !ctx->initialized || !src || !out_prog) return -1;
    cl_device_id dev = (cl_device_id)ctx->device;
    const char *opts = extra_opts ? extra_opts : "";

    char cache_path[256];
    cache_path[0] = '\0';
    if (use_cache) {
        uint64_t h = ocl_fnv1a(src, strlen(src), 14695981039346656037ULL);
        h = ocl_fnv1a(opts, strlen(opts), h);
        h = ocl_fnv1a(ctx->info.device_name, strlen(ctx->info.device_name), h);
        h = ocl_fnv1a(ctx->info.driver_version, strlen(ctx->info.driver_version), h);
        snprintf(cache_path, sizeof(cache_path), "runs/ocl_cache/prog_%016llx.clbin", (unsigned long long)h);
        FILE *fp = fopen(cache_path, "rb");
        if (fp) {
            fseek(fp, 0, SEEK_END);
            long bsz = ftell(fp);
            fseek(fp, 0, SEEK_SET);
            if (bsz > 16 && bsz < 64L * 1024L * 1024L) {
                unsigned char *bin = (unsigned char *)malloc((size_t)bsz);
                if (bin && fread(bin, 1, (size_t)bsz, fp) == (size_t)bsz) {
                    size_t len = (size_t)bsz;
                    const unsigned char *bptr = bin;
                    cl_int bstat = 0, err = 0;
                    cl_program prog = g_cl.clCreateProgramWithBinary((cl_context)ctx->context, 1, &dev, &len, &bptr, &bstat, &err);
                    if (prog && err == CL_SUCCESS && bstat == CL_SUCCESS) {
                        if (g_cl.clBuildProgram(prog, 1, &dev, opts, NULL, NULL) == CL_SUCCESS) {
                            free(bin); fclose(fp);
                            *out_prog = prog;
                            return 0;
                        }
                        g_cl.clReleaseProgram(prog);
                    }
                }
                free(bin);
            }
            fclose(fp);
        }
    }

    cl_int err = 0;
    size_t slen = strlen(src);
    cl_program prog = g_cl.clCreateProgramWithSource((cl_context)ctx->context, 1, &src, &slen, &err);
    if (!prog || err != CL_SUCCESS) return -2;
    err = g_cl.clBuildProgram(prog, 1, &dev, opts, NULL, NULL);
    if (err != CL_SUCCESS) {
        if (!quiet) {
            size_t log_sz = 0;
            g_cl.clGetProgramBuildInfo(prog, dev, CL_PROGRAM_BUILD_LOG, 0, NULL, &log_sz);
            if (log_sz > 1) {
                char *log = (char *)calloc(log_sz + 1, 1);
                if (log) {
                    g_cl.clGetProgramBuildInfo(prog, dev, CL_PROGRAM_BUILD_LOG, log_sz, log, NULL);
                    fprintf(stderr, "[AMA10-OCL] Build failed (%d):\n%s\n", (int)err, log);
                    free(log);
                }
            }
        }
        g_cl.clReleaseProgram(prog);
        return -3;
    }

    if (use_cache && cache_path[0]) {
        size_t bsz = 0;
        if (g_cl.clGetProgramInfo(prog, CL_PROGRAM_BINARY_SIZES, sizeof(bsz), &bsz, NULL) == CL_SUCCESS && bsz > 16) {
            unsigned char *bin = (unsigned char *)malloc(bsz);
            if (bin) {
                unsigned char *ptrs[1] = {bin};
                if (g_cl.clGetProgramInfo(prog, CL_PROGRAM_BINARIES, sizeof(ptrs), ptrs, NULL) == CL_SUCCESS) {
                    OCL_MKDIR("runs"); OCL_MKDIR("runs/ocl_cache");
                    FILE *fp = fopen(cache_path, "wb");
                    if (fp) { fwrite(bin, 1, bsz, fp); fclose(fp); }
                }
                free(bin);
            }
        }
    }

    *out_prog = prog;
    return 0;
}

int ama10_ocl_build_program(ama10_ocl_ctx_t *ctx, const char *src, const char *extra_opts, ama10_cl_program_t *out_prog) {
    return build_program_impl(ctx, src, extra_opts, 1, 0, out_prog);
}
int ama10_ocl_build_program_quiet(ama10_ocl_ctx_t *ctx, const char *src, const char *extra_opts, ama10_cl_program_t *out_prog) {
    return build_program_impl(ctx, src, extra_opts, 0, 1, out_prog);
}
void ama10_ocl_release_program(ama10_cl_program_t prog) {
    if (prog && g_cl.clReleaseProgram) g_cl.clReleaseProgram((cl_program)prog);
}
int ama10_ocl_create_kernel(ama10_cl_program_t prog, const char *name, ama10_cl_kernel_t *out_k) {
    cl_int err = 0;
    cl_kernel k = g_cl.clCreateKernel((cl_program)prog, name, &err);
    if (!k || err != CL_SUCCESS) return -1;
    *out_k = k;
    return 0;
}
void ama10_ocl_release_kernel(ama10_cl_kernel_t k) {
    if (k && g_cl.clReleaseKernel) g_cl.clReleaseKernel((cl_kernel)k);
}
int ama10_ocl_set_arg(ama10_cl_kernel_t k, uint32_t idx, size_t sz, const void *val) {
    return g_cl.clSetKernelArg((cl_kernel)k, idx, sz, val) == CL_SUCCESS ? 0 : -1;
}
int ama10_ocl_launch_1d(ama10_ocl_ctx_t *ctx, ama10_cl_kernel_t k, size_t global_x, size_t local_x) {
    if (global_x == 0) return 0;
    size_t lsz = local_x;
    if (lsz > ctx->info.max_wg_size) lsz = ctx->info.max_wg_size;
    if (lsz == 0) lsz = 64;
    size_t gsz = ((global_x + lsz - 1) / lsz) * lsz;
    return g_cl.clEnqueueNDRangeKernel((cl_command_queue)ctx->queue, (cl_kernel)k, 1, NULL, &gsz, &lsz, 0, NULL, NULL) == CL_SUCCESS ? 0 : -1;
}
int ama10_ocl_launch_2d(ama10_ocl_ctx_t *ctx, ama10_cl_kernel_t k, size_t gx, size_t gy, size_t lx, size_t ly) {
    if (gx == 0 || gy == 0) return 0;
    size_t lsz[2] = {lx, ly};
    size_t gsz[2] = {((gx + lx - 1) / lx) * lx, ((gy + ly - 1) / ly) * ly};
    return g_cl.clEnqueueNDRangeKernel((cl_command_queue)ctx->queue, (cl_kernel)k, 2, NULL, gsz, lsz, 0, NULL, NULL) == CL_SUCCESS ? 0 : -1;
}

ama10_cl_mem_t ama10_ocl_alloc(ama10_ocl_ctx_t *ctx, size_t nbytes) {
    if (!ctx || !ctx->initialized) return NULL;
    if (nbytes == 0) nbytes = 16;
    cl_int err = 0;
    cl_mem m = g_cl.clCreateBuffer((cl_context)ctx->context, CL_MEM_READ_WRITE, nbytes, NULL, &err);
    if (!m || err != CL_SUCCESS) return NULL;
    ctx->live_bytes += (uint64_t)nbytes;
    if (ctx->live_bytes > ctx->peak_bytes) ctx->peak_bytes = ctx->live_bytes;
    ctx->alloc_count++;
    return m;
}
ama10_cl_mem_t ama10_ocl_alloc_host_mapped(ama10_ocl_ctx_t *ctx, size_t nbytes) {
    if (!ctx || !ctx->initialized) return NULL;
    if (nbytes == 0) nbytes = 16;
    cl_int err = 0;
    cl_mem m = g_cl.clCreateBuffer((cl_context)ctx->context, CL_MEM_READ_WRITE | CL_MEM_ALLOC_HOST_PTR, nbytes, NULL, &err);
    if (!m || err != CL_SUCCESS) return NULL;
    ctx->alloc_count++;
    return m;
}
void ama10_ocl_free(ama10_ocl_ctx_t *ctx, ama10_cl_mem_t *buf_ptr, size_t nbytes) {
    if (!buf_ptr || !*buf_ptr) return;
    g_cl.clReleaseMemObject((cl_mem)*buf_ptr);
    *buf_ptr = NULL;
    if (ctx) {
        if (ctx->live_bytes >= (uint64_t)nbytes) ctx->live_bytes -= (uint64_t)nbytes;
        else ctx->live_bytes = 0;
    }
}

int ama10_ocl_mem_size(ama10_ocl_ctx_t *ctx, ama10_cl_mem_t mem, size_t *out_size,
                       int *out_cl_status) {
    if (out_size) *out_size = 0;
    if (out_cl_status) *out_cl_status = INT32_MIN;
    if (!ctx || !ctx->initialized || !mem || !out_size || !g_cl.clGetMemObjectInfo) return -1;
    size_t actual_size = 0;
    cl_int rc = g_cl.clGetMemObjectInfo((cl_mem)mem, CL_MEM_SIZE,
                                        sizeof(actual_size), &actual_size, NULL);
    if (out_cl_status) *out_cl_status = (int)rc;
    if (rc != CL_SUCCESS || actual_size == 0) return -1;
    *out_size = actual_size;
    return 0;
}

int ama10_ocl_h2d(ama10_ocl_ctx_t *ctx, ama10_cl_mem_t dst, size_t dst_off, const void *src, size_t nbytes) {
    if (nbytes == 0) return 0;
    return g_cl.clEnqueueWriteBuffer((cl_command_queue)ctx->queue, (cl_mem)dst, CL_TRUE, dst_off, nbytes, src, 0, NULL, NULL) == CL_SUCCESS ? 0 : -1;
}
int ama10_ocl_d2h(ama10_ocl_ctx_t *ctx, void *dst, ama10_cl_mem_t src, size_t src_off, size_t nbytes) {
    if (nbytes == 0) return 0;
    return g_cl.clEnqueueReadBuffer((cl_command_queue)ctx->queue, (cl_mem)src, CL_TRUE, src_off, nbytes, dst, 0, NULL, NULL) == CL_SUCCESS ? 0 : -1;
}
int ama10_ocl_h2d_noblock(ama10_ocl_ctx_t *ctx, ama10_cl_mem_t dst, size_t dst_off, const void *src, size_t nbytes) {
    if (nbytes == 0) return 0;
    return g_cl.clEnqueueWriteBuffer((cl_command_queue)ctx->queue, (cl_mem)dst, CL_FALSE, dst_off, nbytes, src, 0, NULL, NULL) == CL_SUCCESS ? 0 : -1;
}
int ama10_ocl_h2d_compute_event(ama10_ocl_ctx_t *ctx, ama10_cl_mem_t dst, size_t dst_off,
                                const void *src, size_t nbytes, ama10_cl_event_t *out_ev,
                                int *out_cl_status) {
    if (out_cl_status) *out_cl_status = INT32_MIN;
    if (!ctx || !ctx->initialized || !dst || (!src && nbytes > 0) || !out_ev) return -1;
    *out_ev = NULL;
    if (nbytes == 0) return 0;
    cl_event ev = NULL;
    cl_int rc = g_cl.clEnqueueWriteBuffer((cl_command_queue)ctx->queue, (cl_mem)dst,
                                          CL_FALSE, dst_off, nbytes, src, 0, NULL, &ev);
    if (out_cl_status) *out_cl_status = (int)rc;
    *out_ev = (ama10_cl_event_t)ev;
    return (rc == CL_SUCCESS && ev != NULL) ? 0 : -1;
}
int ama10_ocl_h2d_compute_status(ama10_ocl_ctx_t *ctx, ama10_cl_mem_t dst, size_t dst_off,
                                 const void *src, size_t nbytes, int *out_cl_status) {
    if (out_cl_status) *out_cl_status = INT32_MIN;
    if (!ctx || !ctx->initialized || !dst || (!src && nbytes > 0)) return -1;
    if (nbytes == 0) { if (out_cl_status) *out_cl_status = CL_SUCCESS; return 0; }
    cl_int rc = g_cl.clEnqueueWriteBuffer((cl_command_queue)ctx->queue, (cl_mem)dst,
                                          CL_FALSE, dst_off, nbytes, src, 0, NULL, NULL);
    if (out_cl_status) *out_cl_status = (int)rc;
    return rc == CL_SUCCESS ? 0 : -1;
}
int ama10_ocl_d2h_noblock(ama10_ocl_ctx_t *ctx, void *dst, ama10_cl_mem_t src, size_t src_off, size_t nbytes) {
    if (nbytes == 0) return 0;
    return g_cl.clEnqueueReadBuffer((cl_command_queue)ctx->queue, (cl_mem)src, CL_FALSE, src_off, nbytes, dst, 0, NULL, NULL) == CL_SUCCESS ? 0 : -1;
}
int ama10_ocl_h2d_async(ama10_ocl_ctx_t *ctx, ama10_cl_mem_t dst, size_t dst_off, const void *src, size_t nbytes) {
    if (nbytes == 0) return 0;
    return g_cl.clEnqueueWriteBuffer((cl_command_queue)ctx->xfer_queue, (cl_mem)dst, CL_FALSE, dst_off, nbytes, src, 0, NULL, NULL) == CL_SUCCESS ? 0 : -1;
}
int ama10_ocl_d2h_async(ama10_ocl_ctx_t *ctx, void *dst, ama10_cl_mem_t src, size_t src_off, size_t nbytes) {
    if (nbytes == 0) return 0;
    return g_cl.clEnqueueReadBuffer((cl_command_queue)ctx->xfer_queue, (cl_mem)src, CL_FALSE, src_off, nbytes, dst, 0, NULL, NULL) == CL_SUCCESS ? 0 : -1;
}
int ama10_ocl_h2d_xfer_ev(ama10_ocl_ctx_t *ctx, ama10_cl_mem_t dst, size_t dst_off, const void *src, size_t nbytes, ama10_cl_event_t wait_ev, ama10_cl_event_t *out_ev) {
    if (nbytes == 0) { if (out_ev) *out_ev = NULL; return 0; }
    cl_event we = (cl_event)wait_ev, oe = NULL;
    cl_int rc = g_cl.clEnqueueWriteBuffer((cl_command_queue)ctx->xfer_queue, (cl_mem)dst, CL_FALSE, dst_off, nbytes, src, we ? 1 : 0, we ? &we : NULL, out_ev ? &oe : NULL);
    if (out_ev) *out_ev = oe;
    return rc == CL_SUCCESS ? 0 : -1;
}
int ama10_ocl_d2h_xfer_ev(ama10_ocl_ctx_t *ctx, void *dst, ama10_cl_mem_t src, size_t src_off, size_t nbytes, ama10_cl_event_t wait_ev, ama10_cl_event_t *out_ev) {
    if (nbytes == 0) { if (out_ev) *out_ev = NULL; return 0; }
    cl_event we = (cl_event)wait_ev, oe = NULL;
    cl_int rc = g_cl.clEnqueueReadBuffer((cl_command_queue)ctx->xfer_queue, (cl_mem)src, CL_FALSE, src_off, nbytes, dst, we ? 1 : 0, we ? &we : NULL, out_ev ? &oe : NULL);
    if (out_ev) *out_ev = oe;
    return rc == CL_SUCCESS ? 0 : -1;
}
int ama10_ocl_marker_compute(ama10_ocl_ctx_t *ctx, ama10_cl_event_t *out_ev) {
    if (!out_ev) return 0;
    *out_ev = NULL;
    if (!g_cl.clEnqueueMarkerWithWaitList) return -1;
    cl_event oe = NULL;
    cl_int rc = g_cl.clEnqueueMarkerWithWaitList((cl_command_queue)ctx->queue, 0, NULL, &oe);
    *out_ev = oe;
    return rc == CL_SUCCESS ? 0 : -1;
}
int ama10_ocl_wait_compute(ama10_ocl_ctx_t *ctx, ama10_cl_event_t wait_ev) {
    if (!wait_ev) return 0;
    if (!g_cl.clEnqueueBarrierWithWaitList) { g_cl.clFinish((cl_command_queue)ctx->xfer_queue); return 0; }
    cl_event we = (cl_event)wait_ev;
    return g_cl.clEnqueueBarrierWithWaitList((cl_command_queue)ctx->queue, 1, &we, NULL) == CL_SUCCESS ? 0 : -1;
}
void ama10_ocl_release_event(ama10_cl_event_t ev) {
    if (ev && g_cl.clReleaseEvent) g_cl.clReleaseEvent((cl_event)ev);
}
int ama10_ocl_event_wait_status(ama10_ocl_ctx_t *ctx, ama10_cl_event_t ev,
                                int *out_exec_status, int *out_wait_status, int *out_info_status) {
    if (out_exec_status) *out_exec_status = INT32_MIN;
    if (out_wait_status) *out_wait_status = INT32_MIN;
    if (out_info_status) *out_info_status = INT32_MIN;
    if (!ctx || !ctx->initialized || !ev || !out_exec_status ||
        !g_cl.clWaitForEvents || !g_cl.clGetEventInfo) return -1;
    cl_event cev = (cl_event)ev;
    cl_int wait_rc = g_cl.clWaitForEvents(1, &cev);
    cl_int exec_status = 1;
    cl_int info_rc = g_cl.clGetEventInfo(cev, CL_EVENT_COMMAND_EXECUTION_STATUS,
                                         sizeof(exec_status), &exec_status, NULL);
    *out_exec_status = (int)exec_status;
    if (out_wait_status) *out_wait_status = (int)wait_rc;
    if (out_info_status) *out_info_status = (int)info_rc;
    if (wait_rc != CL_SUCCESS) return -2;
    if (info_rc != CL_SUCCESS) return -3;
    return (exec_status == CL_COMPLETE) ? 0 : -4;
}
int ama10_ocl_flush_xfer(ama10_ocl_ctx_t *ctx) {
    return g_cl.clFlush((cl_command_queue)ctx->xfer_queue) == CL_SUCCESS ? 0 : -1;
}
int ama10_ocl_copy_d2d(ama10_ocl_ctx_t *ctx, ama10_cl_mem_t dst, size_t dst_off, ama10_cl_mem_t src, size_t src_off, size_t nbytes) {
    if (nbytes == 0) return 0;
    return g_cl.clEnqueueCopyBuffer((cl_command_queue)ctx->queue, (cl_mem)src, (cl_mem)dst, src_off, dst_off, nbytes, 0, NULL, NULL) == CL_SUCCESS ? 0 : -1;
}
int ama10_ocl_zero(ama10_ocl_ctx_t *ctx, ama10_cl_mem_t dst, size_t dst_off, size_t nbytes) {
    if (nbytes == 0) return 0;
    if (g_cl.clEnqueueFillBuffer) {
        uint8_t z = 0;
        if (g_cl.clEnqueueFillBuffer((cl_command_queue)ctx->queue, (cl_mem)dst, &z, 1, dst_off, nbytes, 0, NULL, NULL) == CL_SUCCESS)
            return 0;
    }
    uint8_t *zb = (uint8_t *)calloc(1, nbytes);
    if (!zb) return -1;
    int rc = ama10_ocl_h2d(ctx, dst, dst_off, zb, nbytes);
    free(zb);
    return rc;
}
void *ama10_ocl_map_rw(ama10_ocl_ctx_t *ctx, ama10_cl_mem_t buf, size_t nbytes) {
    cl_int err = 0;
    void *p = g_cl.clEnqueueMapBuffer((cl_command_queue)ctx->queue, (cl_mem)buf, CL_TRUE, CL_MAP_READ | CL_MAP_WRITE, 0, nbytes, 0, NULL, NULL, &err);
    return (err == CL_SUCCESS) ? p : NULL;
}
int ama10_ocl_unmap(ama10_ocl_ctx_t *ctx, ama10_cl_mem_t buf, void *mapped_ptr) {
    return g_cl.clEnqueueUnmapMemObject((cl_command_queue)ctx->queue, (cl_mem)buf, mapped_ptr, 0, NULL, NULL) == CL_SUCCESS ? 0 : -1;
}
int ama10_ocl_flush(ama10_ocl_ctx_t *ctx) {
    return g_cl.clFlush((cl_command_queue)ctx->queue) == CL_SUCCESS ? 0 : -1;
}
int ama10_ocl_flush_status(ama10_ocl_ctx_t *ctx, int *out_cl_status) {
    if (out_cl_status) *out_cl_status = INT32_MIN;
    if (!ctx || !ctx->initialized || !ctx->queue) return -1;
    cl_int rc = g_cl.clFlush((cl_command_queue)ctx->queue);
    if (out_cl_status) *out_cl_status = (int)rc;
    return rc == CL_SUCCESS ? 0 : -1;
}
int ama10_ocl_finish(ama10_ocl_ctx_t *ctx) {
    return g_cl.clFinish((cl_command_queue)ctx->queue) == CL_SUCCESS ? 0 : -1;
}
int ama10_ocl_finish_status(ama10_ocl_ctx_t *ctx, int *out_cl_status) {
    if (out_cl_status) *out_cl_status = INT32_MIN;
    if (!ctx || !ctx->initialized || !ctx->queue) return -1;
    cl_int rc = g_cl.clFinish((cl_command_queue)ctx->queue);
    if (out_cl_status) *out_cl_status = (int)rc;
    return rc == CL_SUCCESS ? 0 : -1;
}
int ama10_ocl_finish_xfer(ama10_ocl_ctx_t *ctx) {
    return g_cl.clFinish((cl_command_queue)ctx->xfer_queue) == CL_SUCCESS ? 0 : -1;
}

double ama10_ocl_process_ram_mb(void) {
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS pmc;
    if (GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc)))
        return (double)pmc.WorkingSetSize / 1048576.0;
#endif
    return 0.0;
}
double ama10_ocl_system_free_ram_mb(void) {
#ifdef _WIN32
    MEMORYSTATUSEX st; st.dwLength = sizeof(st);
    if (GlobalMemoryStatusEx(&st)) return (double)st.ullAvailPhys / 1048576.0;
#endif
    return 4096.0;
}
uint64_t ama10_ocl_process_disk_write_bytes(void) {
#ifdef _WIN32
    IO_COUNTERS io;
    if (GetProcessIoCounters(GetCurrentProcess(), &io)) return (uint64_t)io.WriteTransferCount;
#endif
    return 0ULL;
}
