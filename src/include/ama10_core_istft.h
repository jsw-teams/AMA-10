#ifndef AMA10_CORE_ISTFT_H
#define AMA10_CORE_ISTFT_H

#include <stddef.h>
#include <stdint.h>

#include "ama10_opencl.h"

#ifdef __cplusplus
extern "C" {
#endif

#define AMA10_CORE_ISTFT_FFT_SIZE 512u
#define AMA10_CORE_ISTFT_HOP_SIZE 200u
#define AMA10_CORE_ISTFT_BINS 257u
#define AMA10_CORE_ISTFT_FEATURES 771u
#define AMA10_CORE_ISTFT_MAX_FRAMES 4096u

typedef struct {
    ama10_ocl_ctx_t *ctx;
    ama10_cl_program_t program;
    ama10_cl_kernel_t prepare;
    ama10_cl_kernel_t fft_stage;
    ama10_cl_kernel_t make_window;
    ama10_cl_kernel_t overlap_add;
    ama10_cl_mem_t fft_ping;
    ama10_cl_mem_t fft_pong;
    ama10_cl_mem_t hann_window;
    ama10_cl_mem_t status;
    size_t capacity_frames;
    size_t local_size;
    int initialized;
} ama10_core_istft_t;

int ama10_core_istft_init(ama10_core_istft_t *istft,
                          ama10_ocl_ctx_t *ctx);
void ama10_core_istft_destroy(ama10_core_istft_t *istft);

/* Inverse STFT on the selected OpenCL device. `features` is FP32 [frames,771]
 * laid out as log-magnitude[257], cos-phase[257], sin-phase[257]. `pcm` is an
 * FP32 device buffer with at least ((frames-1)*200+512) samples. It receives
 * symmetric-Hann (denominator 511) overlap-add PCM, normalized by accumulated
 * Hann square; samples with accumulated weight <=1e-4 are zeroed.
 * The function validates device inputs/outputs and returns the exact sample
 * count. No signal processing or host-side feature staging occurs here.
 * Returns -1 for bad dimensions, -2 for allocation/build, -3 for alias/size,
 * -4 for OpenCL execution/transfer failure, and -5 for non-finite device data
 * or output. */
int ama10_core_istft_compute(ama10_core_istft_t *istft,
                             ama10_cl_mem_t features,
                             uint32_t frames,
                             ama10_cl_mem_t pcm,
                             size_t *out_sample_count);

/* Explicit device-to-host PCM readback for WAV serialization. */
int ama10_core_istft_read_pcm(ama10_ocl_ctx_t *ctx,
                              ama10_cl_mem_t pcm,
                              size_t sample_count,
                              float *host_pcm,
                              size_t host_capacity);

/* Independent double-precision radix-2 IFFT + Hann OLA oracle and a fixed
 * small OpenCL comparison. The report is maximum absolute PCM sample error. */
int ama10_core_istft_opencl_self_test(ama10_ocl_ctx_t *ctx,
                                      double *out_max_abs_error,
                                      double *out_boundary_max_abs_error);

#ifdef __cplusplus
}
#endif

#endif /* AMA10_CORE_ISTFT_H */
