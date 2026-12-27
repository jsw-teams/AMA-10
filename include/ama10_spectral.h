#ifndef AMA10_SPECTRAL_H
#define AMA10_SPECTRAL_H

#ifdef __cplusplus
extern "C" {
#endif

/*
 * AMA-10 (2026.12.7) Pure-C11 Zero-Dependency Orthonormal Spectral Frontend
 *
 * Parseval-preserving (||T(x) - T(y)||_2 == ||x - y||_2) invertible transforms:
 *   - 1D Orthonormal DCT-II / IDCT-III for continuous Audio waveform frames
 *   - 2D Orthonormal DCT-II / IDCT-III per RGB channel for continuous Vision patches
 *
 * Compacts energy into smooth low-frequency coefficients for dramatically cleaner
 * JiT/PITA x1-Flow manifold learning while remaining 100% lossless & invertible.
 */

void ama10_dct1d_ortho(const float *in, float *out, int N);
void ama10_idct1d_ortho(const float *in, float *out, int N);

/* Applies orthonormal 2D DCT/IDCT independently to each of the 3 RGB channels of a side x side patch */
void ama10_vision_patch_to_dct(const float *rgb_patch, float *dct_out, int patch_side);
void ama10_vision_dct_to_patch(const float *dct_in, float *rgb_out, int patch_side);

/* Applies orthonormal 1D DCT/IDCT across n_pts Morton-ordered 3D points per channel (x,y,z,r,g,b) */
void ama10_geo3d_patch_to_dct(const float *pts_xyzrgb, float *dct_out, int n_pts);
void ama10_geo3d_dct_to_patch(const float *dct_in, float *pts_xyzrgb, int n_pts);

/* Soft bounded spectral scaling into (-1, 1) via invertible asinh/sinh-like or linear gain */
void ama10_spectral_compress(const float *dct_in, float *bounded_out, int dim, float gain);
void ama10_spectral_expand(const float *bounded_in, float *dct_out, int dim, float gain);

/* Pure-C11 Native 1080P (1920x1080, 16:9) Lapped 2D-DCT Spectral Codec:
   16x9 = 144 macro-tiles (120x120 stride, 160x160 lapped Hann support) x (8x8x3 = 192 coeffs).
   Zero mosaic blocks, exact 16:9 Full-HD input recognition & 1920x1080 continuous synthesis! */
void ama10_vision_encode_1080p(const unsigned char *rgb_1920x1080, float *out_tiles_144x192);
void ama10_vision_decode_1080p(const float *tiles_144x192, unsigned char *out_rgb_1920x1080);
void ama10_vision_decode_1080p_f32(const float *tiles_144x192, float *out_rgb_f32, int out_w, int out_h);

/* Pure-C11 Radix-2 Cooley-Tukey FFT & 16 kHz Log-Mel Acoustic Vocoder (Zero external libs!)
   Enables multi-second (1.28s-2.0s @ 16kHz, 50 Hz frame rate) natural speech & audio synthesis. */
void ama10_fft_radix2(float *re, float *im, int N, int inverse);
int  ama10_wav_to_logmel(const float *pcm, int n_samples, int sample_rate,
                         int n_fft, int hop, int n_mels,
                         float *out_mel, int max_frames);
int  ama10_logmel_to_wav_griffin_lim(const float *mel_frames, int n_frames, int n_mels,
                                     int sample_rate, int n_fft, int hop, int gl_iters,
                                     float *out_pcm, int max_samples);

#ifdef __cplusplus
}
#endif

#endif /* AMA10_SPECTRAL_H */
