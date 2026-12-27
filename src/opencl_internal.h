#ifndef AMA10_OPENCL_INTERNAL_H
#define AMA10_OPENCL_INTERNAL_H

#include "ama10_opencl.h"
#include "ama10_core.h"

#ifdef _WIN32
#define AMA10_CL_API_CALL __stdcall
#else
#define AMA10_CL_API_CALL
#endif

typedef int32_t   ama10_cl_int;
typedef uint32_t  ama10_cl_uint;
typedef uint64_t  ama10_cl_ulong;
typedef uint64_t  ama10_cl_bitfield;
typedef void     *ama10_cl_platform_id;
typedef void     *ama10_cl_device_id;
typedef void     *ama10_cl_context;
typedef void     *ama10_cl_command_queue;
typedef void     *ama10_cl_mem;
typedef void     *ama10_cl_program;
typedef void     *ama10_cl_kernel;
typedef void     *ama10_cl_event;

enum {
    AMA10_CL_SUCCESS            = 0,
    AMA10_CL_MEM_READ_WRITE     = (1 << 0),
    AMA10_CL_PROGRAM_BUILD_LOG  = 0x1183,
    AMA10_CL_TRUE               = 1,
    AMA10_CL_FALSE              = 0
};

typedef ama10_cl_program (AMA10_CL_API_CALL *ama10_pfn_CreateProgramWithSource)(ama10_cl_context, ama10_cl_uint, const char **, const size_t *, ama10_cl_int *);
typedef ama10_cl_int     (AMA10_CL_API_CALL *ama10_pfn_BuildProgram)(ama10_cl_program, ama10_cl_uint, const ama10_cl_device_id *, const char *, void *, void *);
typedef ama10_cl_int     (AMA10_CL_API_CALL *ama10_pfn_GetProgramBuildInfo)(ama10_cl_program, ama10_cl_device_id, ama10_cl_uint, size_t, void *, size_t *);
typedef ama10_cl_kernel  (AMA10_CL_API_CALL *ama10_pfn_CreateKernel)(ama10_cl_program, const char *, ama10_cl_int *);
typedef ama10_cl_mem     (AMA10_CL_API_CALL *ama10_pfn_CreateBuffer)(ama10_cl_context, ama10_cl_bitfield, size_t, void *, ama10_cl_int *);
typedef ama10_cl_int     (AMA10_CL_API_CALL *ama10_pfn_ReleaseMemObject)(ama10_cl_mem);
typedef ama10_cl_int     (AMA10_CL_API_CALL *ama10_pfn_ReleaseKernel)(ama10_cl_kernel);
typedef ama10_cl_int     (AMA10_CL_API_CALL *ama10_pfn_ReleaseProgram)(ama10_cl_program);
typedef ama10_cl_int     (AMA10_CL_API_CALL *ama10_pfn_EnqueueWriteBuffer)(ama10_cl_command_queue, ama10_cl_mem, ama10_cl_uint, size_t, size_t, const void *, ama10_cl_uint, const ama10_cl_event *, ama10_cl_event *);
typedef ama10_cl_int     (AMA10_CL_API_CALL *ama10_pfn_EnqueueReadBuffer)(ama10_cl_command_queue, ama10_cl_mem, ama10_cl_uint, size_t, size_t, void *, ama10_cl_uint, const ama10_cl_event *, ama10_cl_event *);
typedef ama10_cl_int     (AMA10_CL_API_CALL *ama10_pfn_SetKernelArg)(ama10_cl_kernel, ama10_cl_uint, size_t, const void *);
typedef ama10_cl_int     (AMA10_CL_API_CALL *ama10_pfn_EnqueueNDRangeKernel)(ama10_cl_command_queue, ama10_cl_kernel, ama10_cl_uint, const size_t *, const size_t *, const size_t *, ama10_cl_uint, const ama10_cl_event *, ama10_cl_event *);
typedef ama10_cl_int     (AMA10_CL_API_CALL *ama10_pfn_Finish)(ama10_cl_command_queue);

typedef struct {
    ama10_cl_device_id                dev;
    ama10_cl_context                  ctx;
    ama10_cl_command_queue            queue;
    ama10_cl_kernel                   k_fwd;
    ama10_cl_kernel                   k_bwd_dx;
    ama10_cl_kernel                   k_bwd_dw;
    ama10_cl_kernel                   k_fwd64;
    ama10_cl_kernel                   k_bwd_dx64;
    ama10_cl_kernel                   k_bwd_dw64;
    ama10_cl_kernel                   k_gdn_fwd;
    ama10_cl_kernel                   k_gdn_bwd;
    ama10_cl_mem                      dummy_bias;
    ama10_pfn_CreateProgramWithSource f_CreateProgramWithSource;
    ama10_pfn_BuildProgram            f_BuildProgram;
    ama10_pfn_GetProgramBuildInfo     f_GetProgramBuildInfo;
    ama10_pfn_CreateKernel            f_CreateKernel;
    ama10_pfn_CreateBuffer            f_CreateBuffer;
    ama10_pfn_ReleaseMemObject        f_ReleaseMemObject;
    ama10_pfn_ReleaseKernel           f_ReleaseKernel;
    ama10_pfn_ReleaseProgram          f_ReleaseProgram;
    ama10_pfn_EnqueueWriteBuffer      f_EnqueueWriteBuffer;
    ama10_pfn_EnqueueReadBuffer       f_EnqueueReadBuffer;
    ama10_pfn_SetKernelArg            f_SetKernelArg;
    ama10_pfn_EnqueueNDRangeKernel    f_EnqueueNDRangeKernel;
    ama10_pfn_Finish                  f_Finish;
} AMA10OCLHandle;

/* Internal hooks provided by opencl_backend.c */
int           ama10_ocl_get_handle(AMA10OCLHandle *out);
void          ama10_ocl_lock_raw(void);
void          ama10_ocl_unlock_raw(void);
int           ama10_ocl_ensure_buf_raw(ama10_cl_mem *buf, size_t *cap, size_t need_bytes);
ama10_cl_mem  ama10_ocl_get_weight_raw(const float *host_w, size_t sz_bytes);
ama10_cl_mem  ama10_ocl_get_gdn_states_raw(const void *key, size_t need_bytes);
void          ama10_ocl_add_stats_raw(uint64_t calls, double flops);

/* Provided by opencl_core.c, called on ama10_ocl_shutdown() */
void          ama10_ocl_core_shutdown(void);

/* Full VRAM-Resident Core Forward & Backward (called by core.c) */
int ama10_ocl_core_forward_batched(const AMA10Core *core, AMA10CoreCache *cache,
                                   const float *z_in, float *z_out,
                                   const int *M_list, const int *M_offsets, int B,
                                   int M_total, int recurrent_steps);

int ama10_ocl_core_backward_batched(const AMA10Core *core, const AMA10CoreCache *cache,
                                    const float *z_in, const float *dz_out, float *dz_in,
                                    const int *M_list, const int *M_offsets, int B,
                                    int M_total);

#endif /* AMA10_OPENCL_INTERNAL_H */
