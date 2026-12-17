#include "ama10_core_istft.h"
#include "ama10_core.h"

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define AISTFT_N AMA10_CORE_ISTFT_FFT_SIZE
#define AISTFT_H AMA10_CORE_ISTFT_HOP_SIZE
#define AISTFT_F AMA10_CORE_ISTFT_FEATURES
#define AISTFT_B AMA10_CORE_ISTFT_BINS
#define AISTFT_BINS AMA10_CORE_ISTFT_BINS
#define AISTFT_TAU 6.283185307179586476925286766559
#define AISTFT_NOLA_FLOOR 1.0e-4

_Static_assert(AMA10_CORE_ISTFT_FEATURES == AMA10_CORE_AUDIO_SPECTRUM_WIDTH,
               "iSTFT features must match the CORE audio spectrum schema");

static const char aistft_opencl_source[] =
"inline uint aistft_reverse9(uint x){uint r=0u;for(uint i=0u;i<9u;i++){r=(r<<1)|(x&1u);x>>=1;}return r;}\n"
"__kernel void aistft_prepare(__global const float*f,__global float2*dst,__global uint*status,uint frames){size_t ix=get_global_id(0),count=(size_t)frames*512u;if(ix>=count)return;uint frame=(uint)(ix/512u),index=(uint)(ix%512u),k=aistft_reverse9(index),bin=(k<=256u)?k:512u-k;size_t base=(size_t)frame*771u;float lm=f[base+bin],c=f[base+257u+bin],s=f[base+514u+bin];uint bad=(!isfinite(lm)||!isfinite(c)||!isfinite(s));if(bad){dst[ix]=(float2)(0.0f,0.0f);status[ix]=1u;return;}float m=fmax(fabs(c),fabs(s));if(m>0.0f){float cn=c/m,sn=s/m,norm=sqrt(cn*cn+sn*sn);c=cn/norm;s=sn/norm;}else{c=1.0f;s=0.0f;}float mag=exp(lm);if(!isfinite(mag)){dst[ix]=(float2)(0.0f,0.0f);status[ix]=1u;return;}float scale=mag*(1.0f/512.0f);float re=scale*c,im=scale*s;if(k>256u)im=-im;if(k==0u||k==256u)im=0.0f;if(!isfinite(re)||!isfinite(im)){dst[ix]=(float2)(0.0f,0.0f);status[ix]=1u;return;}dst[ix]=(float2)(re,im);status[ix]=0u;}\n"
"__kernel void aistft_fft_stage(__global const float2*src,__global float2*dst,uint stage){uint frame=(uint)get_group_id(0),lane=(uint)get_local_id(0),width=(uint)get_local_size(0),half_stage=stage>>1;for(uint b=lane;b<256u;b+=width){uint group=b/half_stage,j=b%half_stage,base=frame*512u+group*stage+j;float2 u=src[base],v0=src[base+half_stage];float angle=6.2831853071795864769f*(float)j/(float)stage;float cs=cos(angle),sn=sin(angle);float2 v=(float2)(cs*v0.x-sn*v0.y,sn*v0.x+cs*v0.y);dst[base]=u+v;dst[base+half_stage]=u-v;}}\n"
"__kernel void aistft_make_window(__global float*w){uint n=(uint)get_global_id(0);if(n<512u)w[n]=0.5f-0.5f*cos(6.2831853071795864769f*(float)n/511.0f);}\n"
"__kernel void aistft_overlap_add(__global const float2*fft,__global const float*w,__global float*pcm,__global uint*status,uint frames,uint samples,uint status_base){size_t sample=get_global_id(0);if(sample>=samples)return;uint hi=(uint)(sample/200u);if(hi>=frames)hi=frames-1u;uint lo=sample>=511u?(uint)((sample-511u+199u)/200u):0u;float sum=0.0f,weight=0.0f;for(uint frame=lo;frame<=hi;frame++){uint n=(uint)sample-frame*200u;float win=w[n];float value=fft[(size_t)frame*512u+n].x;sum+=value*win;weight+=win*win;}float out=weight>1.0e-4f?sum/weight:0.0f;if(!isfinite(out)){pcm[sample]=0.0f;status[(size_t)status_base+sample]=1u;}else{pcm[sample]=out;status[(size_t)status_base+sample]=0u;}}\n";

typedef struct {
    double re;
    double im;
} aistft_complex_t;

static int aistft_mul_size(size_t a, size_t b, size_t *out) {
    if (!out || (b && a > SIZE_MAX / b)) return -1;
    *out = a * b;
    return 0;
}

static size_t aistft_sample_count(size_t frames) {
    if (!frames || frames - 1u > (SIZE_MAX - (size_t)AISTFT_N) /
                                      (size_t)AISTFT_H)
        return 0u;
    return (frames - 1u) * (size_t)AISTFT_H + (size_t)AISTFT_N;
}

static size_t aistft_round_up(size_t n, size_t multiple) {
    if (!multiple || n > SIZE_MAX - (multiple - 1u)) return 0u;
    return ((n + multiple - 1u) / multiple) * multiple;
}

static int aistft_local_size(ama10_ocl_ctx_t *ctx, size_t *out_local) {
    size_t local;
    if (!ctx || !out_local || !ctx->info.max_wg_size) return -1;
    local = ctx->info.max_wg_size < 256u ? ctx->info.max_wg_size : 256u;
    while (local && (local & (local - 1u)) != 0u) local &= local - 1u;
    if (!local) return -1;
    *out_local = local;
    return 0;
}

static int aistft_set_mem(ama10_cl_kernel_t kernel, uint32_t index,
                          ama10_cl_mem_t memory) {
    return ama10_ocl_set_arg(kernel, index, sizeof(memory), &memory);
}

static int aistft_set_u32(ama10_cl_kernel_t kernel, uint32_t index,
                          uint32_t value) {
    return ama10_ocl_set_arg(kernel, index, sizeof(value), &value);
}

static void aistft_free_one(ama10_core_istft_t *istft,
                            ama10_cl_mem_t *memory, size_t bytes) {
    if (istft && istft->ctx && istft->ctx->initialized && memory && *memory)
        ama10_ocl_free(istft->ctx, memory, bytes);
}

static void aistft_release_work(ama10_core_istft_t *istft) {
    size_t spectrum_count, spectrum_bytes, sample_count, status_count;
    size_t status_bytes;
    if (!istft) return;
    if (istft->capacity_frames &&
        aistft_mul_size(istft->capacity_frames, (size_t)AISTFT_N,
                        &spectrum_count) == 0 &&
        aistft_mul_size(spectrum_count, 2u * sizeof(float),
                        &spectrum_bytes) == 0 &&
        (sample_count = aistft_sample_count(istft->capacity_frames)) != 0u &&
        spectrum_count <= SIZE_MAX - sample_count) {
        status_count = spectrum_count + sample_count;
        if (aistft_mul_size(status_count, sizeof(uint32_t),
                            &status_bytes) == 0) {
            aistft_free_one(istft, &istft->fft_ping, spectrum_bytes);
            aistft_free_one(istft, &istft->fft_pong, spectrum_bytes);
            aistft_free_one(istft, &istft->status, status_bytes);
        }
    }
    istft->capacity_frames = 0u;
}

static int aistft_reserve(ama10_core_istft_t *istft, size_t frames) {
    ama10_cl_mem_t ping = NULL, pong = NULL, status = NULL;
    size_t spectrum_count, spectrum_bytes, sample_count, status_count;
    size_t status_bytes, max_alloc;
    if (!istft || !istft->initialized || !frames ||
        frames > AMA10_CORE_ISTFT_MAX_FRAMES) return -1;
    if (istft->capacity_frames >= frames) return 0;
    sample_count = aistft_sample_count(frames);
    if (!sample_count ||
        aistft_mul_size(frames, (size_t)AISTFT_N, &spectrum_count) != 0 ||
        aistft_mul_size(spectrum_count, 2u * sizeof(float),
                        &spectrum_bytes) != 0 ||
        spectrum_count > SIZE_MAX - sample_count ||
        aistft_mul_size(spectrum_count + sample_count, sizeof(uint32_t),
                        &status_bytes) != 0) return -1;
    status_count = spectrum_count + sample_count;
    (void)status_count;
    max_alloc = istft->ctx->info.max_mem_alloc_bytes > (uint64_t)SIZE_MAX ?
                SIZE_MAX : (size_t)istft->ctx->info.max_mem_alloc_bytes;
    if (spectrum_bytes > max_alloc || status_bytes > max_alloc) return -2;
    ping = ama10_ocl_alloc(istft->ctx, spectrum_bytes);
    pong = ama10_ocl_alloc(istft->ctx, spectrum_bytes);
    status = ama10_ocl_alloc(istft->ctx, status_bytes);
    if (!ping || !pong || !status) {
        aistft_free_one(istft, &ping, spectrum_bytes);
        aistft_free_one(istft, &pong, spectrum_bytes);
        aistft_free_one(istft, &status, status_bytes);
        return -3;
    }
    aistft_release_work(istft);
    istft->fft_ping = ping;
    istft->fft_pong = pong;
    istft->status = status;
    istft->capacity_frames = frames;
    return 0;
}

int ama10_core_istft_init(ama10_core_istft_t *istft,
                          ama10_ocl_ctx_t *ctx) {
    if (!istft || !ctx || !ctx->initialized) return -1;
    memset(istft, 0, sizeof(*istft));
    istft->ctx = ctx;
    if (aistft_local_size(ctx, &istft->local_size) != 0 ||
        ama10_ocl_build_program(ctx, aistft_opencl_source, NULL,
                                &istft->program) != 0 ||
        ama10_ocl_create_kernel(istft->program, "aistft_prepare",
                                &istft->prepare) != 0 ||
        ama10_ocl_create_kernel(istft->program, "aistft_fft_stage",
                                &istft->fft_stage) != 0 ||
        ama10_ocl_create_kernel(istft->program, "aistft_make_window",
                                &istft->make_window) != 0 ||
        ama10_ocl_create_kernel(istft->program, "aistft_overlap_add",
                                &istft->overlap_add) != 0) {
        ama10_core_istft_destroy(istft);
        return -2;
    }
    istft->hann_window = ama10_ocl_alloc(ctx,
        (size_t)AISTFT_N * sizeof(float));
    if (!istft->hann_window) {
        ama10_core_istft_destroy(istft);
        return -2;
    }
    istft->initialized = 1;
    return 0;
}

void ama10_core_istft_destroy(ama10_core_istft_t *istft) {
    if (!istft) return;
    aistft_release_work(istft);
    if (istft->ctx && istft->ctx->initialized) {
        aistft_free_one(istft, &istft->hann_window,
                        (size_t)AISTFT_N * sizeof(float));
        if (istft->prepare) ama10_ocl_release_kernel(istft->prepare);
        if (istft->fft_stage) ama10_ocl_release_kernel(istft->fft_stage);
        if (istft->make_window) ama10_ocl_release_kernel(istft->make_window);
        if (istft->overlap_add)
            ama10_ocl_release_kernel(istft->overlap_add);
        if (istft->program) ama10_ocl_release_program(istft->program);
    }
    memset(istft, 0, sizeof(*istft));
}

static int aistft_mem_ok(ama10_ocl_ctx_t *ctx, ama10_cl_mem_t memory,
                         size_t bytes) {
    size_t actual = 0u;
    int status = 0;
    return memory && ama10_ocl_mem_size(ctx, memory, &actual, &status) == 0 &&
           status == 0 && actual >= bytes;
}

static int aistft_external(ama10_core_istft_t *istft,
                           ama10_cl_mem_t memory, size_t bytes) {
    const ama10_cl_mem_t internal[] = {
        istft->fft_ping, istft->fft_pong, istft->hann_window, istft->status
    };
    if (!aistft_mem_ok(istft->ctx, memory, bytes)) return 0;
    for (size_t i = 0u; i < sizeof(internal) / sizeof(internal[0]); ++i)
        if (memory == internal[i]) return 0;
    return 1;
}

int ama10_core_istft_compute(ama10_core_istft_t *istft,
                             ama10_cl_mem_t features,
                             uint32_t frames,
                             ama10_cl_mem_t pcm,
                             size_t *out_sample_count) {
    size_t feature_count, feature_bytes, sample_count, pcm_bytes;
    size_t spectrum_count, work_global, output_global, status_count;
    size_t status_bytes;
    uint32_t frames_arg = frames, status_base;
    ama10_cl_mem_t src, dst;
    uint32_t *host_status = NULL;
    int reserve_status;
    int result = -4;
    if (!istft || !istft->initialized || !istft->ctx ||
        !istft->ctx->initialized || !features || !pcm || !out_sample_count ||
        frames == 0u || frames > AMA10_CORE_ISTFT_MAX_FRAMES)
        return -1;
    sample_count = aistft_sample_count((size_t)frames);
    if (!sample_count ||
        aistft_mul_size((size_t)frames, (size_t)AISTFT_F,
                        &feature_count) != 0 ||
        aistft_mul_size(feature_count, sizeof(float), &feature_bytes) != 0 ||
        aistft_mul_size(sample_count, sizeof(float), &pcm_bytes) != 0 ||
        aistft_mul_size((size_t)frames, (size_t)AISTFT_N,
                        &spectrum_count) != 0 ||
        spectrum_count > UINT32_MAX) return -1;
    if (features == pcm) return -3;
    if (!aistft_mem_ok(istft->ctx, features, feature_bytes) ||
        !aistft_mem_ok(istft->ctx, pcm, pcm_bytes)) return -3;
    reserve_status = aistft_reserve(istft, (size_t)frames);
    if (reserve_status != 0) return -2;
    if (!aistft_external(istft, features, feature_bytes) ||
        !aistft_external(istft, pcm, pcm_bytes)) return -3;
    if (spectrum_count > SIZE_MAX - sample_count) return -1;
    status_count = spectrum_count + sample_count;
    if (aistft_mul_size(status_count, sizeof(uint32_t), &status_bytes) != 0)
        return -1;
    host_status = (uint32_t *)malloc(status_bytes);
    if (!host_status) return -2;
    status_base = (uint32_t)spectrum_count;
    work_global = aistft_round_up(spectrum_count, istft->local_size);
    output_global = aistft_round_up(sample_count, istft->local_size);
    if (!work_global || !output_global ||
        (size_t)frames > SIZE_MAX / istft->local_size) goto cleanup;

    if (aistft_set_mem(istft->prepare, 0u, features) != 0 ||
        aistft_set_mem(istft->prepare, 1u, istft->fft_ping) != 0 ||
        aistft_set_mem(istft->prepare, 2u, istft->status) != 0 ||
        aistft_set_u32(istft->prepare, 3u, frames_arg) != 0 ||
        ama10_ocl_launch_1d(istft->ctx, istft->prepare, work_global,
                            istft->local_size) != 0)
        goto cleanup;
    if (aistft_set_mem(istft->make_window, 0u, istft->hann_window) != 0 ||
        ama10_ocl_launch_1d(istft->ctx, istft->make_window,
                            (size_t)AISTFT_N, istft->local_size < AISTFT_N ?
                            istft->local_size : AISTFT_N) != 0)
        goto cleanup;

    src = istft->fft_ping;
    dst = istft->fft_pong;
    for (uint32_t stage = 2u; stage <= AISTFT_N; stage <<= 1u) {
        if (aistft_set_mem(istft->fft_stage, 0u, src) != 0 ||
            aistft_set_mem(istft->fft_stage, 1u, dst) != 0 ||
            aistft_set_u32(istft->fft_stage, 2u, stage) != 0 ||
            ama10_ocl_launch_1d(istft->ctx, istft->fft_stage,
                                (size_t)frames * istft->local_size,
                                istft->local_size) != 0)
            goto cleanup;
        {
            ama10_cl_mem_t swap = src;
            src = dst;
            dst = swap;
        }
    }

    if (aistft_set_mem(istft->overlap_add, 0u, src) != 0 ||
        aistft_set_mem(istft->overlap_add, 1u, istft->hann_window) != 0 ||
        aistft_set_mem(istft->overlap_add, 2u, pcm) != 0 ||
        aistft_set_mem(istft->overlap_add, 3u, istft->status) != 0 ||
        aistft_set_u32(istft->overlap_add, 4u, frames_arg) != 0 ||
        sample_count > UINT32_MAX ||
        aistft_set_u32(istft->overlap_add, 5u, (uint32_t)sample_count) != 0 ||
        aistft_set_u32(istft->overlap_add, 6u, status_base) != 0 ||
        ama10_ocl_launch_1d(istft->ctx, istft->overlap_add, output_global,
                            istft->local_size) != 0 ||
        ama10_ocl_finish(istft->ctx) != 0 ||
        ama10_ocl_d2h(istft->ctx, host_status, istft->status, 0u,
                      status_bytes) != 0 ||
        ama10_ocl_finish(istft->ctx) != 0)
        goto cleanup;
    for (size_t i = 0u; i < status_count; ++i) {
        if (host_status[i]) {
            result = -5;
            goto cleanup;
        }
    }
    *out_sample_count = sample_count;
    result = 0;

cleanup:
    free(host_status);
    return result;
}

int ama10_core_istft_read_pcm(ama10_ocl_ctx_t *ctx,
                              ama10_cl_mem_t pcm,
                              size_t sample_count,
                              float *host_pcm,
                              size_t host_capacity) {
    size_t bytes;
    if (!ctx || !ctx->initialized || !pcm || !host_pcm || !sample_count ||
        sample_count > host_capacity ||
        aistft_mul_size(sample_count, sizeof(float), &bytes) != 0 ||
        !aistft_mem_ok(ctx, pcm, bytes)) return -1;
    if (ama10_ocl_finish(ctx) != 0 ||
        ama10_ocl_d2h(ctx, host_pcm, pcm, 0u, bytes) != 0 ||
        ama10_ocl_finish(ctx) != 0) return -2;
    for (size_t i = 0u; i < sample_count; ++i)
        if (!isfinite((double)host_pcm[i])) return -3;
    return 0;
}

static uint32_t aistft_reverse9(uint32_t value) {
    uint32_t reversed = 0u;
    for (uint32_t i = 0u; i < 9u; ++i) {
        reversed = (reversed << 1u) | (value & 1u);
        value >>= 1u;
    }
    return reversed;
}

static int aistft_double_reference(const float *features, size_t frames,
                                   double *pcm, size_t samples) {
    aistft_complex_t *fft = NULL;
    size_t expected = aistft_sample_count(frames);
    if (!features || !pcm || !frames || expected != samples ||
        frames > AMA10_CORE_ISTFT_MAX_FRAMES) return -1;
    fft = (aistft_complex_t *)malloc((size_t)AISTFT_N * sizeof(*fft));
    if (!fft) return -2;
    for (size_t frame = 0u; frame < frames; ++frame) {
        const size_t base = frame * (size_t)AISTFT_F;
        for (size_t i = 0u; i < (size_t)AISTFT_N; ++i) {
            const size_t k = (size_t)aistft_reverse9((uint32_t)i);
            const size_t bin = k <= 256u ? k : (size_t)AISTFT_N - k;
            const double lm = (double)features[base + bin];
            double c = (double)features[base + (size_t)AISTFT_BINS + bin];
            double s = (double)features[base + 2u * (size_t)AISTFT_BINS + bin];
            double scale, norm;
            if (!isfinite(lm) || !isfinite(c) || !isfinite(s)) {
                free(fft);
                return -3;
            }
            norm = hypot(c, s);
            if (norm > 0.0) { c /= norm; s /= norm; }
            else { c = 1.0; s = 0.0; }
            scale = exp(lm) / (double)AISTFT_N;
            if (!isfinite(scale)) { free(fft); return -3; }
            if (k > 256u) s = -s;
            if (k == 0u || k == 256u) s = 0.0;
            fft[i].re = scale * c;
            fft[i].im = scale * s;
        }
        for (size_t stage = 2u; stage <= (size_t)AISTFT_N; stage <<= 1u) {
            const size_t half = stage >> 1u;
            for (size_t group = 0u; group < (size_t)AISTFT_N; group += stage) {
                for (size_t j = 0u; j < half; ++j) {
                    const size_t a = group + j;
                    const size_t b = a + half;
                    const double angle = AISTFT_TAU * (double)j /
                                         (double)stage;
                    const double cs = cos(angle), sn = sin(angle);
                    const aistft_complex_t u = fft[a];
                    const aistft_complex_t v = fft[b];
                    const aistft_complex_t twiddled = {
                        cs * v.re - sn * v.im,
                        sn * v.re + cs * v.im
                    };
                    fft[a].re = u.re + twiddled.re;
                    fft[a].im = u.im + twiddled.im;
                    fft[b].re = u.re - twiddled.re;
                    fft[b].im = u.im - twiddled.im;
                }
            }
        }
        for (size_t n = 0u; n < (size_t)AISTFT_N; ++n) {
            const double window = 0.5 -
                0.5 * cos(AISTFT_TAU * (double)n /
                          (double)(AISTFT_N - 1u));
            const size_t sample = frame * (size_t)AISTFT_H + n;
            pcm[sample] += fft[n].re * window;
        }
    }
    for (size_t sample = 0u; sample < samples; ++sample) {
        size_t lo = sample >= (size_t)AISTFT_N - 1u ?
            (sample - ((size_t)AISTFT_N - 1u) + (size_t)AISTFT_H - 1u) /
                (size_t)AISTFT_H : 0u;
        size_t hi = sample / (size_t)AISTFT_H;
        double weight = 0.0;
        if (hi >= frames) hi = frames - 1u;
        for (size_t frame = lo; frame <= hi; ++frame) {
            const size_t n = sample - frame * (size_t)AISTFT_H;
            const double window = 0.5 -
                0.5 * cos(AISTFT_TAU * (double)n /
                          (double)(AISTFT_N - 1u));
            weight += window * window;
        }
        pcm[sample] = weight > AISTFT_NOLA_FLOOR ? pcm[sample] / weight : 0.0;
        if (!isfinite(pcm[sample])) { free(fft); return -3; }
    }
    free(fft);
    return 0;
}

int ama10_core_istft_opencl_self_test(ama10_ocl_ctx_t *ctx,
                                      double *out_max_abs_error,
                                      double *out_boundary_max_abs_error) {
    const uint32_t frames = 9u;
    const size_t feature_count = (size_t)frames * (size_t)AISTFT_F;
    const size_t feature_bytes = feature_count * sizeof(float);
    const size_t samples = aistft_sample_count((size_t)frames);
    const size_t pcm_bytes = samples * sizeof(float);
    float *features = NULL, *actual = NULL;
    double *expected = NULL;
    ama10_cl_mem_t d_features = NULL, d_pcm = NULL;
    ama10_core_istft_t istft;
    uint32_t seed = UINT32_C(0x8c13a5b7);
    double maximum = 0.0;
    double boundary_maximum = 0.0;
    int accuracy_ok;
    size_t produced = 0u;
    int status;
    if (!ctx || !ctx->initialized || !out_max_abs_error ||
        !out_boundary_max_abs_error) return -1;
    memset(&istft, 0, sizeof(istft));
    features = (float *)malloc(feature_bytes);
    actual = (float *)malloc(pcm_bytes);
    expected = (double *)calloc(samples, sizeof(double));
    d_features = ama10_ocl_alloc(ctx, feature_bytes);
    d_pcm = ama10_ocl_alloc(ctx, pcm_bytes);
    if (!features || !actual || !expected || !d_features || !d_pcm) {
        status = -2;
        goto cleanup;
    }
    for (size_t t = 0u; t < (size_t)frames; ++t) {
        const size_t base = t * (size_t)AISTFT_F;
        for (size_t k = 0u; k < (size_t)AISTFT_B; ++k) {
            const double phase = 0.13 * (double)t + 0.017 * (double)k;
            seed ^= seed << 13u; seed ^= seed >> 17u; seed ^= seed << 5u;
            features[base + k] = (float)(-1.4 + 0.3 * sin(0.11 * (double)k) +
                                         0.04 * (double)(seed & 255u) / 255.0);
            features[base + (size_t)AISTFT_BINS + k] = (float)cos(phase);
            features[base + 2u * (size_t)AISTFT_BINS + k] = (float)sin(phase);
        }
    }
    status = aistft_double_reference(features, (size_t)frames, expected,
                                     samples);
    if (status != 0 || ama10_ocl_h2d(ctx, d_features, 0u, features,
                                     feature_bytes) != 0) {
        status = -3;
        goto cleanup;
    }
    status = ama10_core_istft_init(&istft, ctx);
    if (status != 0) { status = -4; goto cleanup; }
    status = ama10_core_istft_compute(&istft, d_features, frames, d_pcm,
                                      &produced);
    if (status != 0 || produced != samples ||
        ama10_core_istft_read_pcm(ctx, d_pcm, samples, actual, samples) != 0) {
        status = -5;
        goto cleanup;
    }
    for (size_t i = 0u; i < samples; ++i) {
        const double error = fabs((double)actual[i] - expected[i]);
        if (error > maximum) maximum = error;
        if ((i < (size_t)AISTFT_N || i + (size_t)AISTFT_N >= samples) &&
            error > boundary_maximum)
            boundary_maximum = error;
    }
    *out_max_abs_error = maximum;
    *out_boundary_max_abs_error = boundary_maximum;
    accuracy_ok = isfinite(maximum) && maximum <= 2.0e-4;
    if (ama10_core_istft_compute(&istft, d_features, frames, d_features,
                                 &produced) != -3) {
        status = -7;
        goto cleanup;
    }
    features[0] = NAN;
    if (ama10_ocl_h2d(ctx, d_features, 0u, features, feature_bytes) != 0 ||
        ama10_core_istft_compute(&istft, d_features, frames, d_pcm,
                                 &produced) != -5) {
        status = -8;
        goto cleanup;
    }
    if (!accuracy_ok) {
        status = -6;
        goto cleanup;
    }
    status = 0;

cleanup:
    ama10_core_istft_destroy(&istft);
    if (d_features) ama10_ocl_free(ctx, &d_features, feature_bytes);
    if (d_pcm) ama10_ocl_free(ctx, &d_pcm, pcm_bytes);
    free(features);
    free(actual);
    free(expected);
    return status;
}
