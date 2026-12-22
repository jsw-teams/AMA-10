#include "ama10_spectral.h"

#include <math.h>
#include <stdlib.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

void ama10_dct1d_ortho(const float *in, float *out, int N) {
    float s0 = sqrtf(1.0f / (float)N);
    float sk = sqrtf(2.0f / (float)N);
    float pi_over_N = (float)M_PI / (float)N;

    for (int k = 0; k < N; ++k) {
        float acc = 0.0f;
        float fk = (float)k * pi_over_N;
        for (int n = 0; n < N; ++n) {
            acc += in[n] * cosf(fk * ((float)n + 0.5f));
        }
        out[k] = acc * (k == 0 ? s0 : sk);
    }
}

void ama10_idct1d_ortho(const float *in, float *out, int N) {
    float s0 = sqrtf(1.0f / (float)N);
    float sk = sqrtf(2.0f / (float)N);
    float pi_over_N = (float)M_PI / (float)N;

    for (int n = 0; n < N; ++n) {
        float acc = in[0] * s0;
        float fn = ((float)n + 0.5f) * pi_over_N;
        for (int k = 1; k < N; ++k) {
            acc += in[k] * sk * cosf(fn * (float)k);
        }
        out[n] = acc;
    }
}

void ama10_vision_patch_to_dct(const float *rgb_patch, float *dct_out, int S) {
    /* Separable 2D orthonormal DCT per RGB channel */
    float tmp_in[64], tmp_row[64], tmp_col_in[64], tmp_col_out[64];
    int use_heap = (S * S > 64);
    float *r_in  = use_heap ? (float *)malloc((size_t)(S * S) * sizeof(float)) : tmp_in;
    float *r_mid = use_heap ? (float *)malloc((size_t)(S * S) * sizeof(float)) : tmp_row;
    float *c_in  = use_heap ? (float *)malloc((size_t)S * sizeof(float)) : tmp_col_in;
    float *c_out = use_heap ? (float *)malloc((size_t)S * sizeof(float)) : tmp_col_out;

    for (int ch = 0; ch < 3; ++ch) {
        for (int y = 0; y < S; ++y) {
            for (int x = 0; x < S; ++x) r_in[y * S + x] = rgb_patch[(y * S + x) * 3 + ch];
            ama10_dct1d_ortho(r_in + y * S, r_mid + y * S, S);
        }
        for (int x = 0; x < S; ++x) {
            for (int y = 0; y < S; ++y) c_in[y] = r_mid[y * S + x];
            ama10_dct1d_ortho(c_in, c_out, S);
            for (int y = 0; y < S; ++y) dct_out[(y * S + x) * 3 + ch] = c_out[y];
        }
    }

    if (use_heap) { free(r_in); free(r_mid); free(c_in); free(c_out); }
}

void ama10_vision_dct_to_patch(const float *dct_in, float *rgb_out, int S) {
    float tmp_mid[64], tmp_col_in[64], tmp_col_out[64], tmp_row_out[64];
    int use_heap = (S * S > 64);
    float *mid   = use_heap ? (float *)malloc((size_t)(S * S) * sizeof(float)) : tmp_mid;
    float *c_in  = use_heap ? (float *)malloc((size_t)S * sizeof(float)) : tmp_col_in;
    float *c_out = use_heap ? (float *)malloc((size_t)S * sizeof(float)) : tmp_col_out;
    float *r_out = use_heap ? (float *)malloc((size_t)S * sizeof(float)) : tmp_row_out;

    for (int ch = 0; ch < 3; ++ch) {
        for (int x = 0; x < S; ++x) {
            for (int y = 0; y < S; ++y) c_in[y] = dct_in[(y * S + x) * 3 + ch];
            ama10_idct1d_ortho(c_in, c_out, S);
            for (int y = 0; y < S; ++y) mid[y * S + x] = c_out[y];
        }
        for (int y = 0; y < S; ++y) {
            ama10_idct1d_ortho(mid + y * S, r_out, S);
            for (int x = 0; x < S; ++x) rgb_out[(y * S + x) * 3 + ch] = r_out[x];
        }
    }

    if (use_heap) { free(mid); free(c_in); free(c_out); free(r_out); }
}

void ama10_geo3d_patch_to_dct(const float *pts_xyzrgb, float *dct_out, int n_pts) {
    /* Separable orthonormal 1D DCT across Morton-ordered 3D points for each of 6 channels (x,y,z,r,g,b) */
    float tmp_in[64], tmp_out[64];
    int use_heap = (n_pts > 64);
    float *cin  = use_heap ? (float *)malloc((size_t)n_pts * sizeof(float)) : tmp_in;
    float *cout = use_heap ? (float *)malloc((size_t)n_pts * sizeof(float)) : tmp_out;
    for (int ch = 0; ch < 6; ++ch) {
        for (int p = 0; p < n_pts; ++p) cin[p] = pts_xyzrgb[p * 6 + ch];
        ama10_dct1d_ortho(cin, cout, n_pts);
        for (int p = 0; p < n_pts; ++p) dct_out[p * 6 + ch] = cout[p];
    }
    if (use_heap) { free(cin); free(cout); }
}

void ama10_geo3d_dct_to_patch(const float *dct_in, float *pts_xyzrgb, int n_pts) {
    float tmp_in[64], tmp_out[64];
    int use_heap = (n_pts > 64);
    float *cin  = use_heap ? (float *)malloc((size_t)n_pts * sizeof(float)) : tmp_in;
    float *cout = use_heap ? (float *)malloc((size_t)n_pts * sizeof(float)) : tmp_out;
    for (int ch = 0; ch < 6; ++ch) {
        for (int p = 0; p < n_pts; ++p) cin[p] = dct_in[p * 6 + ch];
        ama10_idct1d_ortho(cin, cout, n_pts);
        for (int p = 0; p < n_pts; ++p) pts_xyzrgb[p * 6 + ch] = cout[p];
    }
    if (use_heap) { free(cin); free(cout); }
}

/* Smooth invertible compression: bounded = tanh(dct / gain), inverse = gain * atanh(clamp(bounded)) */
void ama10_spectral_compress(const float *dct_in, float *bounded_out, int dim, float gain) {
    float inv_g = 1.0f / (gain > 1e-4f ? gain : 1.0f);
    for (int i = 0; i < dim; ++i) {
        bounded_out[i] = tanhf(dct_in[i] * inv_g);
    }
}

void ama10_spectral_expand(const float *bounded_in, float *dct_out, int dim, float gain) {
    for (int i = 0; i < dim; ++i) {
        float v = bounded_in[i];
        if (v >  0.995f) v =  0.995f;
        if (v < -0.995f) v = -0.995f;
        dct_out[i] = gain * atanhf(v);
    }
}
