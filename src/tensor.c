#include "ama10_tensor.h"
#include "ama10_opencl.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef AMA10_USE_OPENMP
#include <omp.h>
#endif

#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#define AMA10_HAS_AVX2 1
#else
#define AMA10_HAS_AVX2 0
#endif

static inline float ama10_dot_f32(const float *a, const float *b, int n) {
#if AMA10_HAS_AVX2
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    int i = 0;
    for (; i + 15 < n; i += 16) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i),     _mm256_loadu_ps(b + i),     acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), acc1);
    }
    acc0 = _mm256_add_ps(acc0, acc1);
    for (; i + 7 < n; i += 8) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
    }
    __m128 lo = _mm256_castps256_ps128(acc0);
    __m128 hi = _mm256_extractf128_ps(acc0, 1);
    __m128 sum = _mm_add_ps(lo, hi);
    sum = _mm_hadd_ps(sum, sum);
    sum = _mm_hadd_ps(sum, sum);
    float res = _mm_cvtss_f32(sum);
    for (; i < n; ++i) res += a[i] * b[i];
    return res;
#else
    float res = 0.0f;
    for (int i = 0; i < n; ++i) res += a[i] * b[i];
    return res;
#endif
}

static inline void ama10_axpy_f32(float *y, const float *x, float alpha, int n) {
#if AMA10_HAS_AVX2
    __m256 va = _mm256_set1_ps(alpha);
    int i = 0;
    for (; i + 7 < n; i += 8) {
        __m256 vy = _mm256_loadu_ps(y + i);
        __m256 vx = _mm256_loadu_ps(x + i);
        _mm256_storeu_ps(y + i, _mm256_fmadd_ps(va, vx, vy));
    }
    for (; i < n; ++i) y[i] += alpha * x[i];
#else
    for (int i = 0; i < n; ++i) y[i] += alpha * x[i];
#endif
}

/* ---------------- Deterministic PRNG (SplitMix64 + Xoshiro256**) ---------------- */

static uint64_t splitmix64(uint64_t *x) {
    uint64_t z = (*x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static inline uint64_t rotl64(uint64_t x, int k) {
    return (x << k) | (x >> (64 - k));
}

void ama10_rng_seed(AMA10Rng *rng, uint64_t seed) {
    uint64_t x = seed ? seed : 0x123456789abcdef0ULL;
    for (int i = 0; i < 4; ++i) {
        rng->s[i] = splitmix64(&x);
    }
}

uint64_t ama10_rng_u64(AMA10Rng *rng) {
    const uint64_t result = rotl64(rng->s[1] * 5ULL, 7) * 9ULL;
    const uint64_t t = rng->s[1] << 17;
    rng->s[2] ^= rng->s[0];
    rng->s[3] ^= rng->s[1];
    rng->s[1] ^= rng->s[2];
    rng->s[0] ^= rng->s[3];
    rng->s[2] ^= t;
    rng->s[3] = rotl64(rng->s[3], 45);
    return result;
}

float ama10_rng_uniform(AMA10Rng *rng) {
    return (float)((ama10_rng_u64(rng) >> 40) * (1.0 / 16777216.0));
}

float ama10_rng_normal(AMA10Rng *rng) {
    float u1 = ama10_rng_uniform(rng);
    float u2 = ama10_rng_uniform(rng);
    if (u1 < 1e-7f) u1 = 1e-7f;
    return sqrtf(-2.0f * logf(u1)) * cosf(6.283185307179586f * u2);
}

/* ---------------- Memory Helpers ---------------- */

float *ama10_alloc_f32(size_t n) {
    size_t sz = (n == 0 ? 1 : n) * sizeof(float);
    float *p = (float *)calloc(1, sz);
    if (!p) {
        fprintf(stderr, "[AMA-10] Out of memory allocating %zu bytes\n", sz);
        exit(1);
    }
    return p;
}

void ama10_free(void *ptr) {
    free(ptr);
}

void ama10_zero_f32(float *x, size_t n) {
    if (x && n > 0) memset(x, 0, n * sizeof(float));
}

/* ---------------- Parameter Registry ---------------- */

void ama10_param_list_init(AMA10ParamList *list) {
    list->items = NULL;
    list->count = 0;
    list->capacity = 0;
    list->total_numel = 0;
}

void ama10_param_list_free(AMA10ParamList *list) {
    for (size_t i = 0; i < list->count; ++i) {
        free(list->items[i].data);
        free(list->items[i].grad);
    }
    free(list->items);
    list->items = NULL;
    list->count = 0;
    list->capacity = 0;
    list->total_numel = 0;
}

float *ama10_param_register(AMA10ParamList *list, int rows, int cols,
                            int is_matrix_2d, const char *name,
                            AMA10Rng *rng, float init_std, int init_ones) {
    if (list->count == list->capacity) {
        size_t new_cap = list->capacity == 0 ? 64 : list->capacity * 2;
        AMA10Param *ni = (AMA10Param *)realloc(list->items, new_cap * sizeof(AMA10Param));
        if (!ni) {
            fprintf(stderr, "[AMA-10] Out of memory expanding param list\n");
            exit(1);
        }
        list->items = ni;
        list->capacity = new_cap;
    }
    size_t numel = (size_t)rows * (size_t)cols;
    float *data = ama10_alloc_f32(numel);
    float *grad = ama10_alloc_f32(numel);

    if (init_ones) {
        for (size_t i = 0; i < numel; ++i) data[i] = 1.0f;
    } else if (init_std > 0.0f && rng != NULL) {
        for (size_t i = 0; i < numel; ++i) data[i] = ama10_rng_normal(rng) * init_std;
    }

    AMA10Param *p = &list->items[list->count++];
    p->data = data;
    p->grad = grad;
    p->rows = rows;
    p->cols = cols;
    p->numel = numel;
    p->is_matrix_2d = (is_matrix_2d && rows >= 2 && cols >= 2) ? 1 : 0;
    p->name = name;
    list->total_numel += numel;
    return data;
}

void ama10_param_zero_grad(AMA10ParamList *list) {
    int n = (int)list->count;
    int i;
#ifdef AMA10_USE_OPENMP
    #pragma omp parallel for schedule(dynamic) if(list->total_numel > 262144)
#endif
    for (i = 0; i < n; ++i) {
        ama10_zero_f32(list->items[i].grad, list->items[i].numel);
    }
}

float ama10_param_clip_grad_norm(AMA10ParamList *list, float max_norm) {
    double sum_sq = 0.0;
    for (size_t i = 0; i < list->count; ++i) {
        const float *g = list->items[i].grad;
        size_t n = list->items[i].numel;
        for (size_t j = 0; j < n; ++j) {
            sum_sq += (double)g[j] * (double)g[j];
        }
    }
    float norm = (float)sqrt(sum_sq);
    if (max_norm > 0.0f && norm > max_norm) {
        float scale = max_norm / (norm + 1e-6f);
        for (size_t i = 0; i < list->count; ++i) {
            float *g = list->items[i].grad;
            size_t n = list->items[i].numel;
            for (size_t j = 0; j < n; ++j) {
                g[j] *= scale;
            }
        }
    }
    return norm;
}

/* ---------------- Fast Walsh-Hadamard Transform (QuEST) ---------------- */

static int is_power_of_two(int n) {
    return n > 0 && (n & (n - 1)) == 0;
}

void ama10_fwht_inplace(float *x, int n) {
    if (!is_power_of_two(n) || n <= 1) return;
    for (int len = 1; len < n; len <<= 1) {
        for (int i = 0; i < n; i += (len << 1)) {
            for (int j = 0; j < len; ++j) {
                float u = x[i + j];
                float v = x[i + j + len];
                x[i + j]       = u + v;
                x[i + j + len] = u - v;
            }
        }
    }
    float inv_sqrt_n = 1.0f / sqrtf((float)n);
    for (int i = 0; i < n; ++i) x[i] *= inv_sqrt_n;
}

/* ---------------- BitNet b1.58 Native Ternary Quantization ---------------- */

float ama10_quant_ternary_weight(const float *w, float *w_q, size_t n) {
    double abs_sum = 0.0;
    for (size_t i = 0; i < n; ++i) abs_sum += fabs((double)w[i]);
    float scale = (float)(abs_sum / (double)(n > 0 ? n : 1));
    if (scale < 1e-8f) {
        ama10_zero_f32(w_q, n);
        return 0.0f;
    }
    float inv_scale = 1.0f / scale;
    for (size_t i = 0; i < n; ++i) {
        float v = w[i] * inv_scale;
        float q = (v > 0.5f) ? 1.0f : ((v < -0.5f) ? -1.0f : 0.0f);
        w_q[i] = q * scale;
    }
    return scale;
}

size_t ama10_pack_ternary_2bit(const float *w, size_t n, uint8_t *out_bytes, float *out_scale) {
    double abs_sum = 0.0;
    for (size_t i = 0; i < n; ++i) abs_sum += fabs((double)w[i]);
    float scale = (float)(abs_sum / (double)(n > 0 ? n : 1));
    if (out_scale) *out_scale = scale;

    size_t n_bytes = (n + 3) / 4;
    memset(out_bytes, 0, n_bytes);
    if (scale < 1e-8f) return n_bytes;

    float inv_scale = 1.0f / scale;
    for (size_t i = 0; i < n; ++i) {
        float v = w[i] * inv_scale;
        /* Encoding: 0 -> 0, 1 -> +1, 2 -> -1 */
        uint8_t code = (v > 0.5f) ? 1U : ((v < -0.5f) ? 2U : 0U);
        out_bytes[i >> 2] |= (uint8_t)(code << ((i & 3U) * 2U));
    }
    return n_bytes;
}

void ama10_unpack_ternary_2bit(const uint8_t *in_bytes, size_t n, float scale, float *out_w) {
    for (size_t i = 0; i < n; ++i) {
        uint8_t code = (uint8_t)((in_bytes[i >> 2] >> ((i & 3U) * 2U)) & 3U);
        float q = (code == 1U) ? 1.0f : ((code == 2U) ? -1.0f : 0.0f);
        out_w[i] = q * scale;
    }
}

/* ---------------- Linear Forward & Backward (FP32 / QAT b1.58 / QuEST FWHT) ---------------- */

#if AMA10_HAS_AVX2
static inline float hsum256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 sum = _mm_add_ps(lo, hi);
    sum = _mm_hadd_ps(sum, sum);
    sum = _mm_hadd_ps(sum, sum);
    return _mm_cvtss_f32(sum);
}

/* 4x4 Register-Blocked AVX2+FMA GEMM micro-kernel: Y[T, out] = X[T, K] @ W[out, K]^T + b */
static void sgemm_nt_avx2_4x4(float *y, const float *x, const float *w, const float *b,
                              int T, int K, int N) {
    int o;
#ifdef AMA10_USE_OPENMP
    #pragma omp parallel for schedule(static) if(T * N > 8192)
#endif
    for (o = 0; o < (N & ~3); o += 4) {
        const float *w0 = w + (size_t)(o + 0) * K;
        const float *w1 = w + (size_t)(o + 1) * K;
        const float *w2 = w + (size_t)(o + 2) * K;
        const float *w3 = w + (size_t)(o + 3) * K;
        float b0 = b ? b[o + 0] : 0.0f;
        float b1 = b ? b[o + 1] : 0.0f;
        float b2 = b ? b[o + 2] : 0.0f;
        float b3 = b ? b[o + 3] : 0.0f;

        int t = 0;
        for (; t + 3 < T; t += 4) {
            const float *x0 = x + (size_t)(t + 0) * K;
            const float *x1 = x + (size_t)(t + 1) * K;
            const float *x2 = x + (size_t)(t + 2) * K;
            const float *x3 = x + (size_t)(t + 3) * K;

            __m256 c00 = _mm256_setzero_ps(), c01 = _mm256_setzero_ps(), c02 = _mm256_setzero_ps(), c03 = _mm256_setzero_ps();
            __m256 c10 = _mm256_setzero_ps(), c11 = _mm256_setzero_ps(), c12 = _mm256_setzero_ps(), c13 = _mm256_setzero_ps();
            __m256 c20 = _mm256_setzero_ps(), c21 = _mm256_setzero_ps(), c22 = _mm256_setzero_ps(), c23 = _mm256_setzero_ps();
            __m256 c30 = _mm256_setzero_ps(), c31 = _mm256_setzero_ps(), c32 = _mm256_setzero_ps(), c33 = _mm256_setzero_ps();

            int k = 0;
            for (; k + 7 < K; k += 8) {
                __m256 vx0 = _mm256_loadu_ps(x0 + k);
                __m256 vx1 = _mm256_loadu_ps(x1 + k);
                __m256 vx2 = _mm256_loadu_ps(x2 + k);
                __m256 vx3 = _mm256_loadu_ps(x3 + k);

                __m256 vw0 = _mm256_loadu_ps(w0 + k);
                c00 = _mm256_fmadd_ps(vx0, vw0, c00); c10 = _mm256_fmadd_ps(vx1, vw0, c10);
                c20 = _mm256_fmadd_ps(vx2, vw0, c20); c30 = _mm256_fmadd_ps(vx3, vw0, c30);

                __m256 vw1 = _mm256_loadu_ps(w1 + k);
                c01 = _mm256_fmadd_ps(vx0, vw1, c01); c11 = _mm256_fmadd_ps(vx1, vw1, c11);
                c21 = _mm256_fmadd_ps(vx2, vw1, c21); c31 = _mm256_fmadd_ps(vx3, vw1, c31);

                __m256 vw2 = _mm256_loadu_ps(w2 + k);
                c02 = _mm256_fmadd_ps(vx0, vw2, c02); c12 = _mm256_fmadd_ps(vx1, vw2, c12);
                c22 = _mm256_fmadd_ps(vx2, vw2, c22); c32 = _mm256_fmadd_ps(vx3, vw2, c32);

                __m256 vw3 = _mm256_loadu_ps(w3 + k);
                c03 = _mm256_fmadd_ps(vx0, vw3, c03); c13 = _mm256_fmadd_ps(vx1, vw3, c13);
                c23 = _mm256_fmadd_ps(vx2, vw3, c23); c33 = _mm256_fmadd_ps(vx3, vw3, c33);
            }

            float s00 = b0 + hsum256_ps(c00), s01 = b1 + hsum256_ps(c01), s02 = b2 + hsum256_ps(c02), s03 = b3 + hsum256_ps(c03);
            float s10 = b0 + hsum256_ps(c10), s11 = b1 + hsum256_ps(c11), s12 = b2 + hsum256_ps(c12), s13 = b3 + hsum256_ps(c13);
            float s20 = b0 + hsum256_ps(c20), s21 = b1 + hsum256_ps(c21), s22 = b2 + hsum256_ps(c22), s23 = b3 + hsum256_ps(c23);
            float s30 = b0 + hsum256_ps(c30), s31 = b1 + hsum256_ps(c31), s32 = b2 + hsum256_ps(c32), s33 = b3 + hsum256_ps(c33);
            for (; k < K; ++k) {
                s00 += x0[k]*w0[k]; s01 += x0[k]*w1[k]; s02 += x0[k]*w2[k]; s03 += x0[k]*w3[k];
                s10 += x1[k]*w0[k]; s11 += x1[k]*w1[k]; s12 += x1[k]*w2[k]; s13 += x1[k]*w3[k];
                s20 += x2[k]*w0[k]; s21 += x2[k]*w1[k]; s22 += x2[k]*w2[k]; s23 += x2[k]*w3[k];
                s30 += x3[k]*w0[k]; s31 += x3[k]*w1[k]; s32 += x3[k]*w2[k]; s33 += x3[k]*w3[k];
            }
            float *y0 = y + (size_t)(t + 0) * N + o;
            float *y1 = y + (size_t)(t + 1) * N + o;
            float *y2 = y + (size_t)(t + 2) * N + o;
            float *y3 = y + (size_t)(t + 3) * N + o;
            y0[0] = s00; y0[1] = s01; y0[2] = s02; y0[3] = s03;
            y1[0] = s10; y1[1] = s11; y1[2] = s12; y1[3] = s13;
            y2[0] = s20; y2[1] = s21; y2[2] = s22; y2[3] = s23;
            y3[0] = s30; y3[1] = s31; y3[2] = s32; y3[3] = s33;
        }
        for (; t < T; ++t) {
            const float *xt = x + (size_t)t * K;
            float *yt = y + (size_t)t * N + o;
            yt[0] = b0 + ama10_dot_f32(xt, w0, K);
            yt[1] = b1 + ama10_dot_f32(xt, w1, K);
            yt[2] = b2 + ama10_dot_f32(xt, w2, K);
            yt[3] = b3 + ama10_dot_f32(xt, w3, K);
        }
    }
    for (o = (N & ~3); o < N; ++o) {
        const float *wo = w + (size_t)o * K;
        float bias = b ? b[o] : 0.0f;
        for (int t = 0; t < T; ++t) {
            y[(size_t)t * N + o] = bias + ama10_dot_f32(x + (size_t)t * K, wo, K);
        }
    }
}
#endif

void ama10_linear_forward(float *y, const float *x, const float *w, const float *b,
                          int T, int in_dim, int out_dim,
                          int use_qat, int use_hadamard) {
    int do_fwht = (use_hadamard && is_power_of_two(in_dim)) ? 1 : 0;
    const float *x_eff = x;
    const float *w_eff = w;
    float *x_tmp = NULL;
    float *w_tmp = NULL;

    if (do_fwht) {
        x_tmp = ama10_alloc_f32((size_t)T * (size_t)in_dim);
        memcpy(x_tmp, x, (size_t)T * (size_t)in_dim * sizeof(float));
        for (int t = 0; t < T; ++t) ama10_fwht_inplace(x_tmp + (size_t)t * in_dim, in_dim);
        x_eff = x_tmp;
    }
    if (do_fwht || use_qat) {
        w_tmp = ama10_alloc_f32((size_t)out_dim * (size_t)in_dim);
        memcpy(w_tmp, w, (size_t)out_dim * (size_t)in_dim * sizeof(float));
        if (do_fwht) {
            for (int o = 0; o < out_dim; ++o) ama10_fwht_inplace(w_tmp + (size_t)o * in_dim, in_dim);
        }
        if (use_qat) {
            ama10_quant_ternary_weight(w_tmp, w_tmp, (size_t)out_dim * (size_t)in_dim);
        }
        w_eff = w_tmp;
    }

    if (ama10_ocl_linear_forward(y, x_eff, w_eff, b, T, in_dim, out_dim) != 0) {
#if AMA10_HAS_AVX2
        if (T >= 4 && out_dim >= 4 && in_dim >= 8) {
            sgemm_nt_avx2_4x4(y, x_eff, w_eff, b, T, in_dim, out_dim);
        } else
#endif
        {
            int o;
#ifdef AMA10_USE_OPENMP
            #pragma omp parallel for schedule(static) if(T * out_dim > 4096)
#endif
            for (o = 0; o < out_dim; ++o) {
                const float *wo = w_eff + (size_t)o * in_dim;
                float bias = b ? b[o] : 0.0f;
                for (int t = 0; t < T; ++t) {
                    const float *xt = x_eff + (size_t)t * in_dim;
                    y[(size_t)t * out_dim + o] = bias + ama10_dot_f32(xt, wo, in_dim);
                }
            }
        }
    }

    free(x_tmp);
    free(w_tmp);
}

void ama10_linear_backward(float *dx, float *dw, float *db,
                           const float *dy, const float *x, const float *w,
                           int T, int in_dim, int out_dim,
                           int use_qat, int use_hadamard) {
    int do_fwht = (use_hadamard && is_power_of_two(in_dim)) ? 1 : 0;
    const float *x_eff = x;
    const float *w_eff = w;
    float *x_tmp = NULL;
    float *w_tmp = NULL;
    float *dx_tmp = NULL;
    float *dw_tmp = NULL;

    if (do_fwht) {
        x_tmp = ama10_alloc_f32((size_t)T * (size_t)in_dim);
        memcpy(x_tmp, x, (size_t)T * (size_t)in_dim * sizeof(float));
        for (int t = 0; t < T; ++t) ama10_fwht_inplace(x_tmp + (size_t)t * in_dim, in_dim);
        x_eff = x_tmp;
    }
    if (do_fwht || use_qat) {
        w_tmp = ama10_alloc_f32((size_t)out_dim * (size_t)in_dim);
        memcpy(w_tmp, w, (size_t)out_dim * (size_t)in_dim * sizeof(float));
        if (do_fwht) {
            for (int o = 0; o < out_dim; ++o) ama10_fwht_inplace(w_tmp + (size_t)o * in_dim, in_dim);
        }
        if (use_qat) {
            ama10_quant_ternary_weight(w_tmp, w_tmp, (size_t)out_dim * (size_t)in_dim);
        }
        w_eff = w_tmp;
    }

    /* db += sum_t dy[t, o] */
    if (db) {
        for (int t = 0; t < T; ++t) {
            const float *dyt = dy + (size_t)t * out_dim;
            for (int o = 0; o < out_dim; ++o) db[o] += dyt[o];
        }
    }

    /* Fast pipelined GPU path when computing both dX and dW without FWHT: uploads dY once! */
    if (dx && dw && !do_fwht &&
        ama10_ocl_linear_backward_both(dx, dw, dy, x_eff, w_eff, T, in_dim, out_dim) == 0) {
        free(x_tmp);
        free(w_tmp);
        return;
    }

    /* dx += dy @ W_eff (if FWHT: transform back by H since H^T = H) */
    if (dx) {
        float *dx_dst = do_fwht ? (dx_tmp = ama10_alloc_f32((size_t)T * (size_t)in_dim)) : dx;
        if (ama10_ocl_linear_backward_dx(dx_dst, dy, w_eff, T, in_dim, out_dim) != 0) {
            int t;
#ifdef AMA10_USE_OPENMP
            #pragma omp parallel for schedule(static) if(T * in_dim > 4096)
#endif
            for (t = 0; t < T; ++t) {
                const float *dyt = dy + (size_t)t * out_dim;
                float *dxt = dx_dst + (size_t)t * in_dim;
                for (int o = 0; o < out_dim; ++o) {
                    float d = dyt[o];
                    const float *wo = w_eff + (size_t)o * in_dim;
                    ama10_axpy_f32(dxt, wo, d, in_dim);
                }
            }
        }
        if (do_fwht) {
            for (int tt = 0; tt < T; ++tt) {
                ama10_fwht_inplace(dx_tmp + (size_t)tt * in_dim, in_dim);
                float *dxt = dx + (size_t)tt * in_dim;
                const float *src = dx_tmp + (size_t)tt * in_dim;
                for (int i = 0; i < in_dim; ++i) dxt[i] += src[i];
            }
        }
    }

    /* dw += dy^T @ X_eff (STE for ternary QAT; inverse FWHT if rotated) */
    if (dw) {
        float *dw_dst = do_fwht ? (dw_tmp = ama10_alloc_f32((size_t)out_dim * (size_t)in_dim)) : dw;
        if (ama10_ocl_linear_backward_dw(dw_dst, dy, x_eff, T, in_dim, out_dim) != 0) {
            int o;
#ifdef AMA10_USE_OPENMP
            #pragma omp parallel for schedule(static) if(out_dim * in_dim > 4096)
#endif
            for (o = 0; o < out_dim; ++o) {
                float *dwo = dw_dst + (size_t)o * in_dim;
                for (int t = 0; t < T; ++t) {
                    float d = dy[(size_t)t * out_dim + o];
                    const float *xt = x_eff + (size_t)t * in_dim;
                    ama10_axpy_f32(dwo, xt, d, in_dim);
                }
            }
        }
        if (do_fwht) {
            for (int oo = 0; oo < out_dim; ++oo) {
                ama10_fwht_inplace(dw_tmp + (size_t)oo * in_dim, in_dim);
                float *dwo = dw + (size_t)oo * in_dim;
                const float *src = dw_tmp + (size_t)oo * in_dim;
                for (int i = 0; i < in_dim; ++i) dwo[i] += src[i];
            }
        }
    }

    free(x_tmp);
    free(w_tmp);
    free(dx_tmp);
    free(dw_tmp);
}

/* ---------------- RMSNorm ---------------- */

void ama10_rmsnorm_forward(float *y, float *rstd, const float *x, const float *g,
                           int T, int D, float eps) {
    float inv_D = 1.0f / (float)D;
    int t;
#ifdef AMA10_USE_OPENMP
    #pragma omp parallel for schedule(static) if(T >= 512)
#endif
    for (t = 0; t < T; ++t) {
        const float *xt = x + (size_t)t * D;
        float *yt = y + (size_t)t * D;
        float ss = 0.0f;
        for (int i = 0; i < D; ++i) ss += xt[i] * xt[i];
        float s = 1.0f / sqrtf(ss * inv_D + eps);
        if (rstd) rstd[t] = s;
        for (int i = 0; i < D; ++i) {
            yt[i] = xt[i] * s * g[i];
        }
    }
}

void ama10_rmsnorm_backward(float *dx, float *dg, const float *dy,
                            const float *x, const float *g, const float *rstd,
                            int T, int D) {
    float inv_D = 1.0f / (float)D;
    if (T >= 512 && dg == NULL) {
        int t;
#ifdef AMA10_USE_OPENMP
        #pragma omp parallel for schedule(static)
#endif
        for (t = 0; t < T; ++t) {
            const float *xt  = x  + (size_t)t * D;
            const float *dyt = dy + (size_t)t * D;
            float *dxt = dx ? (dx + (size_t)t * D) : NULL;
            float s = rstd[t];
            float dot = 0.0f;
            for (int i = 0; i < D; ++i) dot += dyt[i] * g[i] * (xt[i] * s);
            if (dxt) {
                float coeff = dot * inv_D;
                for (int i = 0; i < D; ++i) dxt[i] += s * (dyt[i] * g[i] - (xt[i] * s) * coeff);
            }
        }
        return;
    }
    for (int t = 0; t < T; ++t) {
        const float *xt  = x  + (size_t)t * D;
        const float *dyt = dy + (size_t)t * D;
        float *dxt = dx ? (dx + (size_t)t * D) : NULL;
        float s = rstd[t];

        float dot = 0.0f;
        for (int i = 0; i < D; ++i) {
            float x_hat = xt[i] * s;
            if (dg) dg[i] += dyt[i] * x_hat;
            dot += dyt[i] * g[i] * x_hat;
        }
        if (dxt) {
            float coeff = dot * inv_D;
            for (int i = 0; i < D; ++i) {
                float x_hat = xt[i] * s;
                dxt[i] += s * (dyt[i] * g[i] - x_hat * coeff);
            }
        }
    }
}

/* ---------------- Smooth L2 Normalization ---------------- */

void ama10_l2norm_forward(float *y, float *inv_norm, const float *x, int T, int D, float eps) {
    int t;
#ifdef AMA10_USE_OPENMP
    #pragma omp parallel for schedule(static) if(T >= 512)
#endif
    for (t = 0; t < T; ++t) {
        const float *xt = x + (size_t)t * D;
        float *yt = y + (size_t)t * D;
        float ss = 0.0f;
        for (int i = 0; i < D; ++i) ss += xt[i] * xt[i];
        float s = 1.0f / sqrtf(ss + eps);
        if (inv_norm) inv_norm[t] = s;
        for (int i = 0; i < D; ++i) yt[i] = xt[i] * s;
    }
}

void ama10_l2norm_backward(float *dx, const float *dy, const float *y, const float *inv_norm,
                           int T, int D) {
    int t;
#ifdef AMA10_USE_OPENMP
    #pragma omp parallel for schedule(static) if(T >= 512)
#endif
    for (t = 0; t < T; ++t) {
        const float *yt  = y  + (size_t)t * D;
        const float *dyt = dy + (size_t)t * D;
        float *dxt = dx + (size_t)t * D;
        float s = inv_norm[t];
        float dot = 0.0f;
        for (int i = 0; i < D; ++i) dot += dyt[i] * yt[i];
        for (int i = 0; i < D; ++i) {
            dxt[i] += s * (dyt[i] - yt[i] * dot);
        }
    }
}

/* ---------------- Activations & RoPE ---------------- */

float ama10_silu(float x) {
    float sig = 1.0f / (1.0f + expf(-x));
    return x * sig;
}

float ama10_silu_grad(float x) {
    float sig = 1.0f / (1.0f + expf(-x));
    return sig * (1.0f + x * (1.0f - sig));
}

void ama10_rope_forward(float *x, int T, int n_heads, int head_dim, float theta) {
    int half = head_dim / 2;
    for (int t = 0; t < T; ++t) {
        for (int h = 0; h < n_heads; ++h) {
            float *v = x + ((size_t)t * n_heads + h) * head_dim;
            for (int i = 0; i < half; ++i) {
                float freq = powf(theta, -2.0f * (float)i / (float)head_dim);
                float angle = (float)t * freq;
                float c = cosf(angle);
                float s = sinf(angle);
                float x0 = v[2 * i];
                float x1 = v[2 * i + 1];
                v[2 * i]     = x0 * c - x1 * s;
                v[2 * i + 1] = x0 * s + x1 * c;
            }
        }
    }
}

void ama10_rope_backward(float *dx, int T, int n_heads, int head_dim, float theta) {
    int half = head_dim / 2;
    for (int t = 0; t < T; ++t) {
        for (int h = 0; h < n_heads; ++h) {
            float *v = dx + ((size_t)t * n_heads + h) * head_dim;
            for (int i = 0; i < half; ++i) {
                float freq = powf(theta, -2.0f * (float)i / (float)head_dim);
                float angle = (float)t * freq;
                float c = cosf(angle);
                float s = sinf(angle);
                float dy0 = v[2 * i];
                float dy1 = v[2 * i + 1];
                v[2 * i]     =  dy0 * c + dy1 * s;
                v[2 * i + 1] = -dy0 * s + dy1 * c;
            }
        }
    }
}

/* ---------------- Cross-Entropy Loss ---------------- */

float ama10_cross_entropy_forward_backward(float *dlogits, const float *logits,
                                           const int *targets, int T, int V,
                                           int *out_valid_count) {
    int valid = 0;
    for (int t = 0; t < T; ++t) {
        if (targets[t] >= 0 && targets[t] < V) valid++;
    }
    if (out_valid_count) *out_valid_count = valid;
    if (dlogits) ama10_zero_f32(dlogits, (size_t)T * (size_t)V);
    if (valid == 0) return 0.0f;

    float inv_valid = 1.0f / (float)valid;
    double total_loss = 0.0;

    for (int t = 0; t < T; ++t) {
        int tgt = targets[t];
        if (tgt < 0 || tgt >= V) continue;
        const float *lt = logits + (size_t)t * V;
        float max_v = lt[0];
        for (int v = 1; v < V; ++v) {
            if (lt[v] > max_v) max_v = lt[v];
        }
        double sum_exp = 0.0;
        for (int v = 0; v < V; ++v) sum_exp += exp((double)(lt[v] - max_v));
        float log_z = max_v + (float)log(sum_exp);
        total_loss += (double)(log_z - lt[tgt]);

        if (dlogits) {
            float *dlt = dlogits + (size_t)t * V;
            float inv_sum = (float)(1.0 / sum_exp);
            for (int v = 0; v < V; ++v) {
                float prob = expf(lt[v] - max_v) * inv_sum;
                dlt[v] = (prob - (v == tgt ? 1.0f : 0.0f)) * inv_valid;
            }
        }
    }

    return (float)(total_loss * (double)inv_valid);
}
