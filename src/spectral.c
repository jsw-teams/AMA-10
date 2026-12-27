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

/* ---------------- Pure-C11 Native 1080P (1920x1080) Lapped 2D-DCT Spectral Codec ----------------
   16x9 = 144 macro-tiles covering exact 1920x1080 (stride = 120px, lapped support = 160x160px).
   Each tile holds 8x8x3 = 192 orthonormal continuous 2D-DCT-II basis coefficients in [-1, 1] scale.
   Zero block seams at 1080P thanks to raised-cosine 2D lapped overlap-add! */

static void build_dct_basis_8xL(float *B, int L) {
    float s0 = sqrtf(1.0f / (float)L);
    float sk = sqrtf(2.0f / (float)L);
    float norm_scale = sqrtf((float)L / 8.0f); /* Matches 8x8 orthonormal DCT amplitude scale */
    for (int k = 0; k < 8; ++k) {
        float sc = (k == 0 ? s0 : sk) / norm_scale;
        for (int n = 0; n < L; ++n) {
            B[k * L + n] = sc * cosf((float)M_PI * (float)k * ((float)n + 0.5f) / (float)L);
        }
    }
}

void ama10_vision_encode_1080p(const unsigned char *rgb_1920x1080, float *out_tiles_144x192) {
    const int W = 1920, H = 1080, GW = 16, GH = 9, STR = 120, SUP = 160, PAD = 20;
    float B[8 * 160];
    build_dct_basis_8xL(B, SUP);
    float *tmp_row = (float *)malloc((size_t)SUP * 8 * sizeof(float));

    for (int gy = 0; gy < GH; ++gy) {
        int y0 = gy * STR - PAD;
        for (int gx = 0; gx < GW; ++gx) {
            int x0 = gx * STR - PAD;
            float *dst = out_tiles_144x192 + (size_t)(gy * GW + gx) * 192;
            for (int c = 0; c < 3; ++c) {
                /* Horizontal 160 -> 8 projection per row */
                for (int py = 0; py < SUP; ++py) {
                    int iy = y0 + py;
                    if (iy < 0) iy = 0;
                    if (iy >= H) iy = H - 1;
                    const unsigned char *row = rgb_1920x1080 + ((size_t)iy * W) * 3;
                    for (int kx = 0; kx < 8; ++kx) {
                        const float *bk = B + kx * SUP;
                        float acc = 0.0f;
                        for (int px = 0; px < SUP; ++px) {
                            int ix = x0 + px;
                            if (ix < 0) ix = 0;
                            if (ix >= W) ix = W - 1;
                            float v = ((float)row[ix * 3 + c] / 127.5f) - 1.0f;
                            acc += bk[px] * v;
                        }
                        tmp_row[py * 8 + kx] = acc;
                    }
                }
                /* Vertical 160 -> 8 projection -> exact 8x8 orthonormal 2D-DCT-II coefficients */
                float dct8[64];
                for (int ky = 0; ky < 8; ++ky) {
                    const float *bk = B + ky * SUP;
                    for (int kx = 0; kx < 8; ++kx) {
                        float acc = 0.0f;
                        for (int py = 0; py < SUP; ++py) acc += bk[py] * tmp_row[py * 8 + kx];
                        dct8[ky * 8 + kx] = acc;
                    }
                }
                /* Store as exact 8x8 spatial-domain equivalent so ama10_vision_patch_to_dct recovers dct8! */
                float mid[64], col_in[8], col_out[8], row_out[8];
                for (int x = 0; x < 8; ++x) {
                    for (int y = 0; y < 8; ++y) col_in[y] = dct8[y * 8 + x];
                    ama10_idct1d_ortho(col_in, col_out, 8);
                    for (int y = 0; y < 8; ++y) mid[y * 8 + x] = col_out[y];
                }
                for (int y = 0; y < 8; ++y) {
                    ama10_idct1d_ortho(mid + y * 8, row_out, 8);
                    for (int x = 0; x < 8; ++x) {
                        float v = row_out[x];
                        if (v < -1.0f) v = -1.0f;
                        if (v >  1.0f) v =  1.0f;
                        dst[(y * 8 + x) * 3 + c] = v;
                    }
                }
            }
        }
    }
    free(tmp_row);
}

void ama10_vision_decode_1080p_f32(const float *tiles_144x192, float *out_rgb_f32, int out_w, int out_h) {
    const int GW = 16, GH = 9;
    int str_x = out_w / GW; if (str_x < 1) str_x = 1;
    int str_y = out_h / GH; if (str_y < 1) str_y = 1;
    int pad_x = str_x / 6;  if (pad_x < 1) pad_x = 1;
    int pad_y = str_y / 6;  if (pad_y < 1) pad_y = 1;
    int sup_x = str_x + 2 * pad_x;
    int sup_y = str_y + 2 * pad_y;

    float *Bx = (float *)malloc(8 * (size_t)sup_x * sizeof(float));
    float *By = (float *)malloc(8 * (size_t)sup_y * sizeof(float));
    float *wx = (float *)malloc((size_t)sup_x * sizeof(float));
    float *wy = (float *)malloc((size_t)sup_y * sizeof(float));
    /* Orthonormal inverse basis scaled by sqrt(sup / 8) so DC & AC amplitudes match [-1, 1] exactly */
    float s0_8 = sqrtf(1.0f / 8.0f), sk_8 = sqrtf(2.0f / 8.0f);
    for (int k = 0; k < 8; ++k) {
        float sc = (k == 0 ? s0_8 : sk_8);
        for (int n = 0; n < sup_x; ++n) Bx[k * sup_x + n] = sc * cosf((float)M_PI * (float)k * ((float)n + 0.5f) / (float)sup_x);
        for (int n = 0; n < sup_y; ++n) By[k * sup_y + n] = sc * cosf((float)M_PI * (float)k * ((float)n + 0.5f) / (float)sup_y);
    }
    for (int n = 0; n < sup_x; ++n) {
        if (n < 2 * pad_x)              wx[n] = 0.5f * (1.0f - cosf((float)M_PI * ((float)n + 0.5f) / (float)(2 * pad_x)));
        else if (n >= sup_x - 2 * pad_x)wx[n] = 0.5f * (1.0f - cosf((float)M_PI * ((float)(sup_x - n) - 0.5f) / (float)(2 * pad_x)));
        else                            wx[n] = 1.0f;
    }
    for (int n = 0; n < sup_y; ++n) {
        if (n < 2 * pad_y)              wy[n] = 0.5f * (1.0f - cosf((float)M_PI * ((float)n + 0.5f) / (float)(2 * pad_y)));
        else if (n >= sup_y - 2 * pad_y)wy[n] = 0.5f * (1.0f - cosf((float)M_PI * ((float)(sup_y - n) - 0.5f) / (float)(2 * pad_y)));
        else                            wy[n] = 1.0f;
    }

    size_t npx = (size_t)out_w * (size_t)out_h;
    float *w_acc = (float *)calloc(npx, sizeof(float));
    for (size_t i = 0; i < npx * 3; ++i) out_rgb_f32[i] = 0.0f;
    float *mid = (float *)malloc(8 * (size_t)sup_x * sizeof(float));

    for (int gy = 0; gy < GH; ++gy) {
        int y0 = gy * str_y - pad_y;
        for (int gx = 0; gx < GW; ++gx) {
            int x0 = gx * str_x - pad_x;
            float dct_patch[192];
            ama10_vision_patch_to_dct(tiles_144x192 + (size_t)(gy * GW + gx) * 192, dct_patch, 8);
            for (int c = 0; c < 3; ++c) {
                /* 1D IDCT along x: [8, 8] -> [8, sup_x] */
                for (int ky = 0; ky < 8; ++ky) {
                    for (int px = 0; px < sup_x; ++px) {
                        float acc = 0.0f;
                        for (int kx = 0; kx < 8; ++kx) acc += dct_patch[(ky * 8 + kx) * 3 + c] * Bx[kx * sup_x + px];
                        mid[ky * sup_x + px] = acc;
                    }
                }
                /* 1D IDCT along y -> accumulate lapped window directly into 1080P canvas */
                for (int py = 0; py < sup_y; ++py) {
                    int iy = y0 + py;
                    if (iy < 0 || iy >= out_h) continue;
                    float wyv = wy[py];
                    for (int px = 0; px < sup_x; ++px) {
                        int ix = x0 + px;
                        if (ix < 0 || ix >= out_w) continue;
                        float acc = 0.0f;
                        for (int ky = 0; ky < 8; ++ky) acc += By[ky * sup_y + py] * mid[ky * sup_x + px];
                        float w2d = wyv * wx[px];
                        size_t pidx = (size_t)iy * (size_t)out_w + (size_t)ix;
                        out_rgb_f32[pidx * 3 + c] += w2d * acc;
                        if (c == 0) w_acc[pidx] += w2d;
                    }
                }
            }
        }
    }
    for (size_t i = 0; i < npx; ++i) {
        float inv_w = w_acc[i] > 1e-6f ? (1.0f / w_acc[i]) : 1.0f;
        for (int c = 0; c < 3; ++c) {
            float v = out_rgb_f32[i * 3 + c] * inv_w;
            if (v < -1.0f) v = -1.0f;
            if (v >  1.0f) v =  1.0f;
            out_rgb_f32[i * 3 + c] = v;
        }
    }
    free(Bx); free(By); free(wx); free(wy); free(w_acc); free(mid);
}

void ama10_vision_decode_1080p(const float *tiles_144x192, unsigned char *out_rgb_1920x1080) {
    const int W = 1920, H = 1080;
    size_t npx = (size_t)W * (size_t)H;
    float *f32 = (float *)malloc(npx * 3 * sizeof(float));
    ama10_vision_decode_1080p_f32(tiles_144x192, f32, W, H);
    for (size_t i = 0; i < npx * 3; ++i) {
        float v01 = 0.5f * (f32[i] + 1.0f);
        if (v01 < 0.0f) v01 = 0.0f;
        if (v01 > 1.0f) v01 = 1.0f;
        out_rgb_1920x1080[i] = (unsigned char)(v01 * 255.0f + 0.5f);
    }
    free(f32);
}

/* ---------------- Pure-C11 Radix-2 FFT + 16 kHz Log-Mel & Fast Griffin-Lim Vocoder ---------------- */

void ama10_fft_radix2(float *re, float *im, int N, int inverse) {
    int j = 0;
    for (int i = 1; i < N; ++i) {
        int bit = N >> 1;
        while (j & bit) { j ^= bit; bit >>= 1; }
        j ^= bit;
        if (i < j) {
            float tr = re[i]; re[i] = re[j]; re[j] = tr;
            float ti = im[i]; im[i] = im[j]; im[j] = ti;
        }
    }
    float sign = inverse ? 1.0f : -1.0f;
    for (int len = 2; len <= N; len <<= 1) {
        float ang = sign * 2.0f * (float)M_PI / (float)len;
        float wlen_r = cosf(ang), wlen_i = sinf(ang);
        int half = len >> 1;
        for (int i = 0; i < N; i += len) {
            float wr = 1.0f, wi = 0.0f;
            for (int k = 0; k < half; ++k) {
                int u = i + k, v = i + k + half;
                float vr = re[v] * wr - im[v] * wi;
                float vi = re[v] * wi + im[v] * wr;
                re[v] = re[u] - vr; im[v] = im[u] - vi;
                re[u] += vr;        im[u] += vi;
                float nwr = wr * wlen_r - wi * wlen_i;
                wi = wr * wlen_i + wi * wlen_r;
                wr = nwr;
            }
        }
    }
    if (inverse) {
        float inv_n = 1.0f / (float)N;
        for (int i = 0; i < N; ++i) { re[i] *= inv_n; im[i] *= inv_n; }
    }
}

static float hz_to_mel(float hz) { return 2595.0f * log10f(1.0f + hz / 700.0f); }
static float mel_to_hz(float m)  { return 700.0f * (powf(10.0f, m / 2595.0f) - 1.0f); }

static void build_mel_filterbank(float *fb, int n_mels, int n_bins, int n_fft, int sr) {
    float fmin = 50.0f;
    float fmax = (float)sr * 0.475f;
    float m_lo = hz_to_mel(fmin), m_hi = hz_to_mel(fmax);
    float *pts = (float *)malloc((size_t)(n_mels + 2) * sizeof(float));
    for (int i = 0; i < n_mels + 2; ++i) {
        float m = m_lo + (m_hi - m_lo) * (float)i / (float)(n_mels + 1);
        pts[i] = mel_to_hz(m) * (float)n_fft / (float)sr;
    }
    for (int m = 0; m < n_mels; ++m) {
        float left = pts[m], center = pts[m + 1], right = pts[m + 2];
        float sum = 0.0f;
        for (int k = 0; k < n_bins; ++k) {
            float fk = (float)k;
            float w = 0.0f;
            if (fk >= left && fk <= center && center > left) {
                w = (fk - left) / (center - left);
            } else if (fk > center && fk <= right && right > center) {
                w = (right - fk) / (right - center);
            }
            fb[m * n_bins + k] = w;
            sum += w;
        }
        if (sum > 1e-6f) {
            float inv = 1.0f / sum;
            for (int k = 0; k < n_bins; ++k) fb[m * n_bins + k] *= inv;
        }
    }
    free(pts);
}

int ama10_wav_to_logmel(const float *pcm, int n_samples, int sample_rate,
                        int n_fft, int hop, int n_mels,
                        float *out_mel, int max_frames) {
    if (n_samples < n_fft || n_fft <= 0 || hop <= 0 || n_mels <= 0) return 0;
    int n_bins = n_fft / 2 + 1;
    int n_frames = (n_samples - n_fft) / hop + 1;
    if (n_frames > max_frames) n_frames = max_frames;

    float *fb  = (float *)calloc((size_t)n_mels * (size_t)n_bins, sizeof(float));
    float *win = (float *)malloc((size_t)n_fft * sizeof(float));
    float *re  = (float *)malloc((size_t)n_fft * sizeof(float));
    float *im  = (float *)malloc((size_t)n_fft * sizeof(float));
    float *mag = (float *)malloc((size_t)n_bins * sizeof(float));
    build_mel_filterbank(fb, n_mels, n_bins, n_fft, sample_rate);
    for (int n = 0; n < n_fft; ++n) {
        win[n] = 0.5f * (1.0f - cosf(2.0f * (float)M_PI * (float)n / (float)n_fft));
    }
    float norm_fft = 1.0f / (float)(n_fft / 2);
    for (int f = 0; f < n_frames; ++f) {
        int base = f * hop;
        for (int n = 0; n < n_fft; ++n) {
            re[n] = pcm[base + n] * win[n];
            im[n] = 0.0f;
        }
        ama10_fft_radix2(re, im, n_fft, 0);
        for (int k = 0; k < n_bins; ++k) {
            mag[k] = sqrtf(re[k] * re[k] + im[k] * im[k]) * norm_fft;
        }
        float *dst = out_mel + (size_t)f * (size_t)n_mels;
        for (int m = 0; m < n_mels; ++m) {
            float acc = 0.0f;
            const float *row = fb + (size_t)m * (size_t)n_bins;
            for (int k = 0; k < n_bins; ++k) acc += row[k] * mag[k];
            float lm = log10f(acc + 1e-5f);
            float v = (lm + 2.0f) / 3.0f; /* Maps [-5, +1] -> [-1, +1] */
            if (v < -1.0f) v = -1.0f;
            if (v >  1.0f) v =  1.0f;
            dst[m] = v;
        }
    }
    free(fb); free(win); free(re); free(im); free(mag);
    return n_frames;
}

int ama10_logmel_to_wav_griffin_lim(const float *mel_frames, int n_frames, int n_mels,
                                    int sample_rate, int n_fft, int hop, int gl_iters,
                                    float *out_pcm, int max_samples) {
    if (n_frames <= 0 || n_mels <= 0 || n_fft <= 0 || hop <= 0) return 0;
    if (gl_iters < 4) gl_iters = 16;
    int n_bins = n_fft / 2 + 1;
    int total_samples = n_fft + (n_frames - 1) * hop;
    if (total_samples > max_samples) total_samples = max_samples;

    float *fb      = (float *)calloc((size_t)n_mels * (size_t)n_bins, sizeof(float));
    float *col_sum = (float *)calloc((size_t)n_bins, sizeof(float));
    float *win     = (float *)malloc((size_t)n_fft * sizeof(float));
    float *tgt_mag = (float *)calloc((size_t)n_frames * (size_t)n_bins, sizeof(float));
    float *spec_r  = (float *)calloc((size_t)n_frames * (size_t)n_bins, sizeof(float));
    float *spec_i  = (float *)calloc((size_t)n_frames * (size_t)n_bins, sizeof(float));
    float *prev_r  = (float *)calloc((size_t)n_frames * (size_t)n_bins, sizeof(float));
    float *prev_i  = (float *)calloc((size_t)n_frames * (size_t)n_bins, sizeof(float));
    float *re      = (float *)malloc((size_t)n_fft * sizeof(float));
    float *im      = (float *)malloc((size_t)n_fft * sizeof(float));
    float *w_acc   = (float *)calloc((size_t)total_samples, sizeof(float));

    build_mel_filterbank(fb, n_mels, n_bins, n_fft, sample_rate);
    for (int m = 0; m < n_mels; ++m) {
        for (int k = 0; k < n_bins; ++k) col_sum[k] += fb[m * n_bins + k];
    }
    for (int n = 0; n < n_fft; ++n) {
        win[n] = 0.5f * (1.0f - cosf(2.0f * (float)M_PI * (float)n / (float)n_fft));
    }

    float scale_fft = (float)(n_fft / 2);
    for (int f = 0; f < n_frames; ++f) {
        const float *mf = mel_frames + (size_t)f * (size_t)n_mels;
        float *tm = tgt_mag + (size_t)f * (size_t)n_bins;
        float mel_lin[256];
        for (int m = 0; m < n_mels && m < 256; ++m) {
            float v = mf[m];
            if (v < -1.0f) v = -1.0f;
            if (v >  1.0f) v =  1.0f;
            float lin = powf(10.0f, v * 3.0f - 2.0f) - 1e-5f;
            mel_lin[m] = lin > 0.0f ? lin : 0.0f;
        }
        for (int k = 0; k < n_bins; ++k) {
            float acc = 0.0f;
            for (int m = 0; m < n_mels && m < 256; ++m) acc += fb[m * n_bins + k] * mel_lin[m];
            tm[k] = (col_sum[k] > 1e-6f ? (acc / col_sum[k]) : 0.0f) * scale_fft;
            /* Deterministic non-zero initial phase prevents zero-phase impulse clicks */
            float ph = 0.785398f * (float)((f * 13 + k * 7) & 7);
            spec_r[(size_t)f * n_bins + k] = tm[k] * cosf(ph);
            spec_i[(size_t)f * n_bins + k] = tm[k] * sinf(ph);
        }
    }

    /* Fast Griffin-Lim (Perraudin et al.) with momentum 0.99 */
    const float mom = 0.99f;
    for (int it = 0; it < gl_iters; ++it) {
        for (int i = 0; i < total_samples; ++i) { out_pcm[i] = 0.0f; w_acc[i] = 0.0f; }
        for (int f = 0; f < n_frames; ++f) {
            const float *sr = spec_r + (size_t)f * (size_t)n_bins;
            const float *si = spec_i + (size_t)f * (size_t)n_bins;
            for (int k = 0; k < n_bins; ++k) { re[k] = sr[k]; im[k] = si[k]; }
            for (int k = 1; k < n_fft / 2; ++k) {
                re[n_fft - k] =  sr[k];
                im[n_fft - k] = -si[k];
            }
            ama10_fft_radix2(re, im, n_fft, 1);
            int base = f * hop;
            for (int n = 0; n < n_fft && (base + n) < total_samples; ++n) {
                out_pcm[base + n] += re[n] * win[n];
                w_acc[base + n]   += win[n] * win[n];
            }
        }
        for (int i = 0; i < total_samples; ++i) {
            if (w_acc[i] > 1e-6f) out_pcm[i] /= w_acc[i];
        }
        if (it + 1 == gl_iters) break;

        for (int f = 0; f < n_frames; ++f) {
            int base = f * hop;
            for (int n = 0; n < n_fft; ++n) {
                re[n] = (base + n < total_samples) ? (out_pcm[base + n] * win[n]) : 0.0f;
                im[n] = 0.0f;
            }
            ama10_fft_radix2(re, im, n_fft, 0);
            const float *tm = tgt_mag + (size_t)f * (size_t)n_bins;
            float *sr = spec_r + (size_t)f * (size_t)n_bins;
            float *si = spec_i + (size_t)f * (size_t)n_bins;
            float *pr = prev_r + (size_t)f * (size_t)n_bins;
            float *pi = prev_i + (size_t)f * (size_t)n_bins;
            for (int k = 0; k < n_bins; ++k) {
                float cr = re[k], ci = im[k];
                float er = cr + (it > 0 ? mom * (cr - pr[k]) : 0.0f);
                float ei = ci + (it > 0 ? mom * (ci - pi[k]) : 0.0f);
                pr[k] = cr; pi[k] = ci;
                float m = sqrtf(er * er + ei * ei) + 1e-8f;
                float sc = tm[k] / m;
                sr[k] = er * sc;
                si[k] = ei * sc;
            }
        }
    }

    for (int i = 0; i < total_samples; ++i) {
        if (out_pcm[i] < -0.98f) out_pcm[i] = -0.98f;
        if (out_pcm[i] >  0.98f) out_pcm[i] =  0.98f;
    }

    free(fb); free(col_sum); free(win); free(tgt_mag);
    free(spec_r); free(spec_i); free(prev_r); free(prev_i);
    free(re); free(im); free(w_acc);
    return total_samples;
}
