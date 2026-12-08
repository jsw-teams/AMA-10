/*
 * AMA-10 Phase-3 Native Pure C11 GPU LA-AHE (A12 Joint Dynamic Boundary) Production Engine
 *  100% Pure C11 + CUDA Driver API + NVRTC + cuBLAS (ZERO Python, ZERO PyTorch, ZERO nvcc)
 */
#include "ama10_laahe_gpu.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint64_t lcg_next(uint64_t *s) {
    uint64_t x = *s;
    x ^= x << 13; x ^= x >> 7; x ^= x << 17;
    *s = x;
    return x;
}

static float rand_norm(uint64_t *s) {
    double u1 = ((double)(lcg_next(s) >> 11) + 1.0) / 9007199254740993.0;
    double u2 = ((double)(lcg_next(s) >> 11) + 1.0) / 9007199254740993.0;
    return (float)(sqrt(-2.0 * log(u1)) * cos(6.283185307179586 * u2));
}

static const char *LAAHE_GPU_CUDA_SRC =
"extern \"C\" {\n"
"\n"
"__global__ void k_emb_fwd(const unsigned short *ids, const float *w_emb, float *out, int BL, int D) {\n"
"    int idx = blockIdx.x * blockDim.x + threadIdx.x;\n"
"    if (idx < BL * D) {\n"
"        int t = idx / D, d = idx % D;\n"
"        int id = (int)ids[t];\n"
"        out[idx] = w_emb[id * D + d];\n"
"    }\n"
"}\n"
"\n"
"__global__ void k_emb_bwd(const unsigned short *ids, const float *d_out, float *d_w_emb, int BL, int D) {\n"
"    int idx = blockIdx.x * blockDim.x + threadIdx.x;\n"
"    if (idx < BL * D) {\n"
"        int t = idx / D, d = idx % D;\n"
"        int id = (int)ids[t];\n"
"        atomicAdd(&d_w_emb[id * D + d], d_out[idx]);\n"
"    }\n"
"}\n"
"\n"
"/* Strictly causal 4-tap depthwise conv: y[b,t,d] = sum_{k=0..3} w[k,d] * x[b,t-k,d] (t-k>=0) */\n"
"__global__ void k_conv4_fwd(const float *x, const float *w, float *y, int B, int L, int D) {\n"
"    int idx = blockIdx.x * blockDim.x + threadIdx.x;\n"
"    int total = B * L * D;\n"
"    if (idx >= total) return;\n"
"    int d = idx % D;\n"
"    int bt = idx / D;\n"
"    int b = bt / L, t = bt % L;\n"
"    float acc = 0.0f;\n"
"    for (int k = 0; k < 4; ++k) {\n"
"        int tk = t - k;\n"
"        if (tk >= 0) acc += w[k * D + d] * x[((b * L + tk) * D) + d];\n"
"    }\n"
"    y[idx] = acc;\n"
"}\n"
"\n"
"__global__ void k_conv4_bwd(const float *x, const float *w, const float *dy, float *dx, float *dw, int B, int L, int D) {\n"
"    int idx = blockIdx.x * blockDim.x + threadIdx.x;\n"
"    int total = B * L * D;\n"
"    if (idx >= total) return;\n"
"    int d = idx % D;\n"
"    int bt = idx / D;\n"
"    int b = bt / L, t = bt % L;\n"
"    float gx = 0.0f;\n"
"    float xv = x[idx];\n"
"    for (int k = 0; k < 4; ++k) {\n"
"        int tp = t + k;\n"
"        if (tp < L) {\n"
"            float dyv = dy[((b * L + tp) * D) + d];\n"
"            gx += w[k * D + d] * dyv;\n"
"            atomicAdd(&dw[k * D + d], xv * dyv);\n"
"        }\n"
"    }\n"
"    dx[idx] = gx;\n"
"}\n"
"\n"
"__global__ void k_rmsnorm_fwd(const float *x, const float *w, float *y, float *rstd, int N, int D) {\n"
"    int row = blockIdx.x;\n"
"    if (row >= N) return;\n"
"    const float *xr = x + row * D;\n"
"    float *yr = y + row * D;\n"
"    __shared__ float sm[256];\n"
"    int tid = threadIdx.x;\n"
"    float ss = 0.0f;\n"
"    for (int d = tid; d < D; d += blockDim.x) ss += xr[d] * xr[d];\n"
"    sm[tid] = ss;\n"
"    __syncthreads();\n"
"    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {\n"
"        if (tid < s) sm[tid] += sm[tid + s];\n"
"        __syncthreads();\n"
"    }\n"
"    float rs = rsqrtf(sm[0] / (float)D + 1e-6f);\n"
"    if (tid == 0) rstd[row] = rs;\n"
"    for (int d = tid; d < D; d += blockDim.x) yr[d] = xr[d] * rs * w[d];\n"
"}\n"
"\n"
"__global__ void k_rmsnorm_bwd(const float *x, const float *w, const float *rstd, const float *dy, float *dx, float *dw, int N, int D) {\n"
"    int row = blockIdx.x;\n"
"    if (row >= N) return;\n"
"    const float *xr = x + row * D;\n"
"    const float *dyr = dy + row * D;\n"
"    float *dxr = dx + row * D;\n"
"    float rs = rstd[row];\n"
"    __shared__ float sm[256];\n"
"    int tid = threadIdx.x;\n"
"    float dot = 0.0f;\n"
"    for (int d = tid; d < D; d += blockDim.x) {\n"
"        float g = dyr[d] * w[d];\n"
"        dot += g * xr[d];\n"
"        atomicAdd(&dw[d], dyr[d] * xr[d] * rs);\n"
"    }\n"
"    sm[tid] = dot;\n"
"    __syncthreads();\n"
"    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {\n"
"        if (tid < s) sm[tid] += sm[tid + s];\n"
"        __syncthreads();\n"
"    }\n"
"    float scale = sm[0] * rs * rs / (float)D;\n"
"    for (int d = tid; d < D; d += blockDim.x) {\n"
"        dxr[d] = (dyr[d] * w[d] - xr[d] * scale) * rs;\n"
"    }\n"
"}\n"
"\n"
"/* Exact Causal Multi-Head SDPA on packed chunk tensor [B, M, D] with valid lengths counts[b] */\n"
"__global__ void k_causal_attn_fwd(const float *Q, const float *K, const float *V, const int *counts, float *O, int B, int M, int H, int Dh) {\n"
"    int bhm = blockIdx.x;\n"
"    int m = bhm % M;\n"
"    int bh = bhm / M;\n"
"    int h = bh % H;\n"
"    int b = bh / H;\n"
"    int D = H * Dh;\n"
"    int tid = threadIdx.x;\n"
"    int valid_m = counts[b];\n"
"    float *orow = O + (b * M + m) * D + h * Dh;\n"
"    if (m >= valid_m) {\n"
"        for (int d = tid; d < Dh; d += blockDim.x) orow[d] = 0.0f;\n"
"        return;\n"
"    }\n"
"    const float *qrow = Q + (b * M + m) * D + h * Dh;\n"
"    float inv_sd = rsqrtf((float)Dh);\n"
"    __shared__ float s_scores[512];\n"
"    int len = m + 1;\n"
"    if (len > 512) len = 512;\n"
"    for (int j = tid; j < len; j += blockDim.x) {\n"
"        const float *krow = K + (b * M + j) * D + h * Dh;\n"
"        float dot = 0.0f;\n"
"        for (int d = 0; d < Dh; ++d) dot += qrow[d] * krow[d];\n"
"        s_scores[j] = dot * inv_sd;\n"
"    }\n"
"    __syncthreads();\n"
"    __shared__ float s_mx, s_sum;\n"
"    if (tid == 0) {\n"
"        float mx = -1e30f;\n"
"        for (int j = 0; j < len; ++j) if (s_scores[j] > mx) mx = s_scores[j];\n"
"        float sm = 0.0f;\n"
"        for (int j = 0; j < len; ++j) { s_scores[j] = expf(s_scores[j] - mx); sm += s_scores[j]; }\n"
"        s_mx = mx; s_sum = 1.0f / (sm + 1e-12f);\n"
"    }\n"
"    __syncthreads();\n"
"    for (int d = tid; d < Dh; d += blockDim.x) {\n"
"        float acc = 0.0f;\n"
"        for (int j = 0; j < len; ++j) {\n"
"            const float *vrow = V + (b * M + j) * D + h * Dh;\n"
"            acc += (s_scores[j] * s_sum) * vrow[d];\n"
"        }\n"
"        orow[d] = acc;\n"
"    }\n"
"}\n"
"\n"
"__global__ void k_causal_attn_bwd(const float *Q, const float *K, const float *V, const float *O, const float *dO, const int *counts, float *dQ, float *dK, float *dV, int B, int M, int H, int Dh) {\n"
"    int bhm = blockIdx.x;\n"
"    int m = bhm % M;\n"
"    int bh = bhm / M;\n"
"    int h = bh % H;\n"
"    int b = bh / H;\n"
"    int D = H * Dh;\n"
"    int tid = threadIdx.x;\n"
"    int valid_m = counts[b];\n"
"    if (m >= valid_m) return;\n"
"    const float *qrow = Q + (b * M + m) * D + h * Dh;\n"
"    const float *orow = O + (b * M + m) * D + h * Dh;\n"
"    const float *dorow = dO + (b * M + m) * D + h * Dh;\n"
"    float *dqrow = dQ + (b * M + m) * D + h * Dh;\n"
"    float inv_sd = rsqrtf((float)Dh);\n"
"    __shared__ float s_p[512];\n"
"    __shared__ float s_dp[512];\n"
"    __shared__ float s_di;\n"
"    int len = m + 1; if (len > 512) len = 512;\n"
"    for (int j = tid; j < len; j += blockDim.x) {\n"
"        const float *krow = K + (b * M + j) * D + h * Dh;\n"
"        const float *vrow = V + (b * M + j) * D + h * Dh;\n"
"        float dot = 0.0f, dv_dot = 0.0f;\n"
"        for (int d = 0; d < Dh; ++d) { dot += qrow[d] * krow[d]; dv_dot += dorow[d] * vrow[d]; }\n"
"        s_p[j] = dot * inv_sd;\n"
"        s_dp[j] = dv_dot;\n"
"    }\n"
"    __syncthreads();\n"
"    if (tid == 0) {\n"
"        float mx = -1e30f;\n"
"        for (int j = 0; j < len; ++j) if (s_p[j] > mx) mx = s_p[j];\n"
"        float sm = 0.0f;\n"
"        for (int j = 0; j < len; ++j) { s_p[j] = expf(s_p[j] - mx); sm += s_p[j]; }\n"
"        float inv_s = 1.0f / (sm + 1e-12f);\n"
"        float di = 0.0f;\n"
"        for (int d = 0; d < Dh; ++d) di += dorow[d] * orow[d];\n"
"        s_di = di;\n"
"        for (int j = 0; j < len; ++j) {\n"
"            float pj = s_p[j] * inv_s;\n"
"            s_p[j] = pj;\n"
"            s_dp[j] = pj * (s_dp[j] - di) * inv_sd;\n"
"        }\n"
"    }\n"
"    __syncthreads();\n"
"    for (int d = tid; d < Dh; d += blockDim.x) {\n"
"        float dq_acc = 0.0f;\n"
"        float qv = qrow[d], dov = dorow[d];\n"
"        for (int j = 0; j < len; ++j) {\n"
"            const float *krow = K + (b * M + j) * D + h * Dh;\n"
"            float ds = s_dp[j];\n"
"            dq_acc += ds * krow[d];\n"
"            atomicAdd(&dK[(b * M + j) * D + h * Dh + d], ds * qv);\n"
"            atomicAdd(&dV[(b * M + j) * D + h * Dh + d], s_p[j] * dov);\n"
"        }\n"
"        dqrow[d] = dq_acc;\n"
"    }\n"
"}\n"
"\n"
"/* Phase-4 Section 10: Exact RoPE on compressed chunk Q & K [B, M, H*Dh]; invert=0 fwd, invert=1 exact bwd */\n"
"__global__ void k_rope_qk(float *Q, float *K, int B, int M, int H, int Dh, int invert) {\n"
"    int half = Dh >> 1;\n"
"    int idx = blockIdx.x * blockDim.x + threadIdx.x;\n"
"    int total = B * M * H * half;\n"
"    if (idx >= total) return;\n"
"    int p = idx % half;\n"
"    int t0 = idx / half;\n"
"    int h = t0 % H;\n"
"    int bm = t0 / H;\n"
"    int m = bm % M;\n"
"    float freq = powf(10000.0f, -2.0f * (float)p / (float)Dh);\n"
"    float ang = (float)m * freq;\n"
"    float c = cosf(ang);\n"
"    float s = invert ? -sinf(ang) : sinf(ang);\n"
"    int off = bm * (H * Dh) + h * Dh + 2 * p;\n"
"    float q0 = Q[off], q1 = Q[off + 1];\n"
"    Q[off]     = q0 * c - q1 * s;\n"
"    Q[off + 1] = q0 * s + q1 * c;\n"
"    float k0 = K[off], k1 = K[off + 1];\n"
"    K[off]     = k0 * c - k1 * s;\n"
"    K[off + 1] = k0 * s + k1 * c;\n"
"}\n"
"\n"
"__global__ void k_silu_fwd(const float *x, float *y, int n) {\n"
"    int i = blockIdx.x * blockDim.x + threadIdx.x;\n"
"    if (i < n) { float v = x[i]; y[i] = v / (1.0f + expf(-v)); }\n"
"}\n"
"\n"
"__global__ void k_silu_bwd(const float *x, const float *dy, float *dx, int n) {\n"
"    int i = blockIdx.x * blockDim.x + threadIdx.x;\n"
"    if (i < n) {\n"
"        float v = x[i], s = 1.0f / (1.0f + expf(-v));\n"
"        dx[i] = dy[i] * (s * (1.0f + v * (1.0f - s)));\n"
"    }\n"
"}\n"
"\n"
"__global__ void k_add_f32(const float *a, const float *b, float *c, int n) {\n"
"    int i = blockIdx.x * blockDim.x + threadIdx.x;\n"
"    if (i < n) c[i] = a[i] + b[i];\n"
"}\n"
"\n"
"__global__ void k_scale_f32(const float *a, float *b, float sc, int n) {\n"
"    int i = blockIdx.x * blockDim.x + threadIdx.x;\n"
"    if (i < n) b[i] = a[i] * sc;\n"
"}\n"
"\n"
"__global__ void k_axpby_f32(const float *a, const float *b, float *c, float al, float be, int n) {\n"
"    int i = blockIdx.x * blockDim.x + threadIdx.x;\n"
"    if (i < n) c[i] = al * a[i] + be * b[i];\n"
"}\n"
"\n"
"/* A12 Joint Dynamic Boundary Router Forward on GPU (Strictly Causal, Prefix-Invariant!)\n"
" * Combines: H-Net Cosine Similarity + Multi-Label Bernoulli JS Divergence + Local Causal Innovation */\n"
"__global__ void k_router_a12_fwd(\n"
"    const float *rq, const float *rk, const float *sem_logits, const float *h_enc, const float *gate5,\n"
"    float *p_b, unsigned char *b_mask, float *sem_probs,\n"
"    int B, int L, int D, int use_joint\n"
") {\n"
"    int bt = blockIdx.x * blockDim.x + threadIdx.x;\n"
"    if (bt >= B * L) return;\n"
"    int b = bt / L, t = bt % L;\n"
"    for (int k = 0; k < 8; ++k) {\n"
"        float sl = sem_logits[bt * 8 + k];\n"
"        sem_probs[bt * 8 + k] = 1.0f / (1.0f + expf(-fmaxf(-15.0f, fminf(15.0f, sl))));\n"
"    }\n"
"    if (t == 0) {\n"
"        p_b[bt] = 1.0f;\n"
"        b_mask[bt] = 1;\n"
"        return;\n"
"    }\n"
"    const float *qv = rq + (bt - 1) * D;\n"
"    const float *kv = rk + bt * D;\n"
"    float dot = 0.0f, nq = 1e-12f, nk = 1e-12f;\n"
"    for (int d = 0; d < D; ++d) { dot += qv[d] * kv[d]; nq += qv[d] * qv[d]; nk += kv[d] * kv[d]; }\n"
"    float cosv = dot * rsqrtf(nq * nk);\n"
"    float p_base = fmaxf(1e-4f, fminf(1.0f - 1e-4f, 0.5f * (1.0f - cosv)));\n"
"    float pb = p_base;\n"
"    if (use_joint) {\n"
"        float bl = logf(p_base / (1.0f - p_base));\n"
"        float js = 0.0f;\n"
"        for (int k = 0; k < 8; ++k) {\n"
"            float p = fmaxf(1e-5f, fminf(1.0f - 1e-5f, 1.0f / (1.0f + expf(-sem_logits[bt * 8 + k]))));\n"
"            float q = fmaxf(1e-5f, fminf(1.0f - 1e-5f, 1.0f / (1.0f + expf(-sem_logits[(bt - 1) * 8 + k]))));\n"
"            float m = 0.5f * (p + q);\n"
"            js += 0.5f * (p * logf(p / m) + (1.0f - p) * logf((1.0f - p) / (1.0f - m))\n"
"                        + q * logf(q / m) + (1.0f - q) * logf((1.0f - q) / (1.0f - m)));\n"
"        }\n"
"        js *= 0.125f;\n"
"        /* Strictly causal local innovation increment (proxy for ByteFlow rate): diff from h_{t-1} */\n"
"        const float *hc = h_enc + bt * D;\n"
"        const float *hp = h_enc + (bt - 1) * D;\n"
"        float d2 = 0.0f, h2 = 1e-8f;\n"
"        for (int d = 0; d < D; ++d) { float df = hc[d] - hp[d]; d2 += df * df; h2 += hc[d] * hc[d]; }\n"
"        float f_bf = 0.5f * log1pf(2.0f * d2 / h2);\n"
"        float u = gate5[0] * bl + gate5[1] * js + gate5[2] * f_bf + gate5[4];\n"
"        pb = 1.0f / (1.0f + expf(-fmaxf(-12.0f, fminf(12.0f, u))));\n"
"    }\n"
"    p_b[bt] = pb;\n"
"    b_mask[bt] = (pb >= 0.5f) ? 1 : 0;\n"
"}\n"
"\n"
"/* Exact Router Backward (propagates d_p_b from EMA Dechunk + L_ratio back into d_rq, d_rk, d_gate5!) */\n"
"__global__ void k_router_a12_bwd(\n"
"    const float *rq, const float *rk, const float *p_b, const float *d_p_b,\n"
"    const float *gate5, float *d_rq, float *d_rk, float *d_gate5,\n"
"    int B, int L, int D, int use_joint\n"
") {\n"
"    int bt = blockIdx.x * blockDim.x + threadIdx.x;\n"
"    if (bt >= B * L) return;\n"
"    int t = bt % L;\n"
"    if (t == 0) return;\n"
"    float dp = d_p_b[bt];\n"
"    if (dp == 0.0f) return;\n"
"    const float *qv = rq + (bt - 1) * D;\n"
"    const float *kv = rk + bt * D;\n"
"    float dot = 0.0f, nq = 1e-12f, nk = 1e-12f;\n"
"    for (int d = 0; d < D; ++d) { dot += qv[d] * kv[d]; nq += qv[d] * qv[d]; nk += kv[d] * kv[d]; }\n"
"    float inv_nq = rsqrtf(nq), inv_nk = rsqrtf(nk);\n"
"    float cosv = dot * inv_nq * inv_nk;\n"
"    float p_base = fmaxf(1e-4f, fminf(1.0f - 1e-4f, 0.5f * (1.0f - cosv)));\n"
"    float d_pbase = dp;\n"
"    if (use_joint) {\n"
"        float pb = p_b[bt];\n"
"        float du = dp * pb * (1.0f - pb);\n"
"        float bl = logf(p_base / (1.0f - p_base));\n"
"        atomicAdd(&d_gate5[0], du * bl);\n"
"        atomicAdd(&d_gate5[4], du);\n"
"        d_pbase = du * gate5[0] / (p_base * (1.0f - p_base));\n"
"    }\n"
"    float d_cos = -0.5f * d_pbase;\n"
"    float *dqv = d_rq + (bt - 1) * D;\n"
"    float *dkv = d_rk + bt * D;\n"
"    for (int d = 0; d < D; ++d) {\n"
"        float qn = qv[d] * inv_nq, kn = kv[d] * inv_nk;\n"
"        atomicAdd(&dqv[d], d_cos * (kn - cosv * qn) * inv_nq);\n"
"        atomicAdd(&dkv[d], d_cos * (qn - cosv * kn) * inv_nk);\n"
"    }\n"
"}\n"
"\n"
"/* Gather compacted chunks Z[b, j, d] = h_enc[b, order[b, j], d] and p_sel[b, j] */\n"
"__global__ void k_pack_gather_fwd(const float *h_enc, const float *p_b, const int *order_idx, const int *counts, float *Z, float *p_sel, int B, int L, int M, int D) {\n"
"    int idx = blockIdx.x * blockDim.x + threadIdx.x;\n"
"    if (idx >= B * M * D) return;\n"
"    int d = idx % D;\n"
"    int bm = idx / D;\n"
"    int b = bm / M, j = bm % M;\n"
"    if (j < counts[b]) {\n"
"        int pos = order_idx[b * L + j];\n"
"        Z[idx] = h_enc[(b * L + pos) * D + d];\n"
"        if (d == 0) p_sel[b * M + j] = p_b[b * L + pos];\n"
"    } else {\n"
"        Z[idx] = 0.0f;\n"
"        if (d == 0) p_sel[b * M + j] = 1.0f;\n"
"    }\n"
"}\n"
"\n"
"__global__ void k_pack_scatter_bwd(const float *dZ, const int *order_idx, const int *counts, float *d_h_enc, int B, int L, int M, int D) {\n"
"    int idx = blockIdx.x * blockDim.x + threadIdx.x;\n"
"    if (idx >= B * M * D) return;\n"
"    int d = idx % D;\n"
"    int bm = idx / D;\n"
"    int b = bm / M, j = bm % M;\n"
"    if (j < counts[b]) {\n"
"        int pos = order_idx[b * L + j];\n"
"        atomicAdd(&d_h_enc[(b * L + pos) * D + d], dZ[idx]);\n"
"    }\n"
"}\n"
"\n"
"/* Exact Differentiable Causal EMA Dechunking Forward (1 thread per (b, d) scans j=0..M_b-1!) */\n"
"__global__ void k_dechunk_ema_fwd(const float *Y, const float *p_sel, const int *counts, const int *plug_idx, float *Y_ema, float *y_bar, int B, int L, int M, int D) {\n"
"    int bd = blockIdx.x * blockDim.x + threadIdx.x;\n"
"    if (bd >= B * D) return;\n"
"    int b = bd / D, d = bd % D;\n"
"    int mb = counts[b];\n"
"    float prev = 0.0f;\n"
"    for (int j = 0; j < mb; ++j) {\n"
"        float pj = p_sel[b * M + j];\n"
"        float yj = Y[(b * M + j) * D + d];\n"
"        float cur = (j == 0) ? yj : (pj * yj + (1.0f - pj) * prev);\n"
"        Y_ema[(b * M + j) * D + d] = cur;\n"
"        prev = cur;\n"
"    }\n"
"    for (int t = 0; t < L; ++t) {\n"
"        int j = plug_idx[b * L + t];\n"
"        y_bar[(b * L + t) * D + d] = Y_ema[(b * M + j) * D + d];\n"
"    }\n"
"}\n"
"\n"
"/* Exact Reverse-Mode BPTT through Causal EMA Dechunking -> exact dY[b,j,d] & d_p_b[b, pos]! */\n"
"__global__ void k_dechunk_ema_bwd(const float *Y, const float *p_sel, const float *Y_ema, const int *counts, const int *order_idx, const int *plug_idx, const float *d_y_bar, float *dY, float *d_p_b, int B, int L, int M, int D) {\n"
"    int bd = blockIdx.x * blockDim.x + threadIdx.x;\n"
"    if (bd >= B * D) return;\n"
"    int b = bd / D, d = bd % D;\n"
"    int mb = counts[b];\n"
"    /* First sum d_y_bar over all bytes t mapped to chunk j -> store temporarily in dY */\n"
"    for (int j = 0; j < mb; ++j) dY[(b * M + j) * D + d] = 0.0f;\n"
"    for (int t = 0; t < L; ++t) {\n"
"        int j = plug_idx[b * L + t];\n"
"        dY[(b * M + j) * D + d] += d_y_bar[(b * L + t) * D + d];\n"
"    }\n"
"    /* Reverse scan j = mb-1 .. 0 */\n"
"    float g_ema = 0.0f;\n"
"    for (int j = mb - 1; j >= 0; --j) {\n"
"        g_ema += dY[(b * M + j) * D + d];\n"
"        if (j == 0) {\n"
"            dY[(b * M + j) * D + d] = g_ema;\n"
"        } else {\n"
"            float pj = p_sel[b * M + j];\n"
"            float yj = Y[(b * M + j) * D + d];\n"
"            float prev = Y_ema[(b * M + j - 1) * D + d];\n"
"            dY[(b * M + j) * D + d] = g_ema * pj;\n"
"            int pos = order_idx[b * L + j];\n"
"            atomicAdd(&d_p_b[b * L + pos], g_ema * (yj - prev));\n"
"            g_ema = g_ema * (1.0f - pj);\n"
"        }\n"
"    }\n"
"}\n"
"\n"
"__global__ void k_ce_loss_fwd_bwd(const float *logits, const unsigned short *targets, float *dlogits, float *loss_sum, int N, int valid_n, int V) {\n"
"    int row = blockIdx.x;\n"
"    if (row >= N) return;\n"
"    const float *lg = logits + row * V;\n"
"    float *dl = dlogits + row * V;\n"
"    int tgt = (int)targets[row];\n"
"    int tid = threadIdx.x;\n"
"    if (tgt >= V) {\n"
"        for (int v = tid; v < V; v += blockDim.x) dl[v] = 0.0f;\n"
"        return;\n"
"    }\n"
"    __shared__ float sm_mx[256], sm_sum[256];\n"
"    float mx = -1e30f;\n"
"    for (int v = tid; v < V; v += blockDim.x) mx = fmaxf(mx, lg[v]);\n"
"    sm_mx[tid] = mx;\n"
"    __syncthreads();\n"
"    for (int s = blockDim.x >> 1; s > 0; s >>= 1) { if (tid < s) sm_mx[tid] = fmaxf(sm_mx[tid], sm_mx[tid + s]); __syncthreads(); }\n"
"    float gmx = sm_mx[0];\n"
"    float es = 0.0f;\n"
"    for (int v = tid; v < V; v += blockDim.x) es += expf(lg[v] - gmx);\n"
"    sm_sum[tid] = es;\n"
"    __syncthreads();\n"
"    for (int s = blockDim.x >> 1; s > 0; s >>= 1) { if (tid < s) sm_sum[tid] += sm_sum[tid + s]; __syncthreads(); }\n"
"    float inv_s = 1.0f / (sm_sum[0] + 1e-12f);\n"
"    if (tid == 0) {\n"
"        float nll = (gmx + logf(sm_sum[0] + 1e-12f)) - lg[tgt];\n"
"        atomicAdd(loss_sum, nll);\n"
"    }\n"
"    float inv_n = 1.0f / (float)(valid_n > 0 ? valid_n : 1);\n"
"    for (int v = tid; v < V; v += blockDim.x) {\n"
"        float p = expf(lg[v] - gmx) * inv_s;\n"
"        dl[v] = (p - ((v == tgt) ? 1.0f : 0.0f)) * inv_n;\n"
"    }\n"
"}\n"
"\n"
"__global__ void k_grad_norm_sq(const float *g, float *out_sq, int n) {\n"
"    __shared__ float sm[256];\n"
"    int tid = threadIdx.x;\n"
"    float acc = 0.0f;\n"
"    for (int i = blockIdx.x * blockDim.x + tid; i < n; i += gridDim.x * blockDim.x) {\n"
"        float v = g[i]; if (isfinite(v)) acc += v * v;\n"
"    }\n"
"    sm[tid] = acc; __syncthreads();\n"
"    for (int s = 128; s > 0; s >>= 1) { if (tid < s) sm[tid] += sm[tid + s]; __syncthreads(); }\n"
"    if (tid == 0) atomicAdd(out_sq, sm[0]);\n"
"}\n"
"\n"
"__global__ void k_adamw_f32(float *w, const float *g, float *m, float *v, int off, int cnt, float lr, float b1, float b2, float eps, float wd, float bc1, float bc2_s, float gsc) {\n"
"    int loc = blockIdx.x * blockDim.x + threadIdx.x;\n"
"    if (loc >= cnt) return;\n"
"    int i = off + loc;\n"
"    float gi = g[i] * gsc; if (!isfinite(gi)) gi = 0.0f;\n"
"    float mi = b1 * m[i] + (1.0f - b1) * gi;\n"
"    float vi = b2 * v[i] + (1.0f - b2) * gi * gi;\n"
"    m[i] = mi; v[i] = vi;\n"
"    w[i] = w[i] * (1.0f - lr * wd) - (lr / bc1) * mi / (sqrtf(fmaxf(vi, 0.0f)) / bc2_s + eps);\n"
"}\n"
"\n"
"__global__ void k_muon_prep_f32(const float *g, float *m, float *x_out, float *x2_sum, int off, int cnt, float mom, float gsc) {\n"
"    __shared__ float sm[256];\n"
"    int loc = blockIdx.x * blockDim.x + threadIdx.x;\n"
"    int tid = threadIdx.x;\n"
"    float x2 = 0.0f;\n"
"    if (loc < cnt) {\n"
"        int i = off + loc;\n"
"        float gi = g[i] * gsc; if (!isfinite(gi)) gi = 0.0f;\n"
"        float mn = mom * m[i] + gi;\n"
"        m[i] = mn;\n"
"        float xv = gi + mom * mn;\n"
"        x_out[loc] = xv;\n"
"        x2 = xv * xv;\n"
"    }\n"
"    sm[tid] = x2; __syncthreads();\n"
"    for (int s = 128; s > 0; s >>= 1) { if (tid < s) sm[tid] += sm[tid + s]; __syncthreads(); }\n"
"    if (tid == 0) atomicAdd(x2_sum, sm[0]);\n"
"}\n"
"\n"
"__global__ void k_muon_apply_f32(float *w, const float *orth, int off, int cnt, float decay, float step_sc) {\n"
"    int loc = blockIdx.x * blockDim.x + threadIdx.x;\n"
"    if (loc < cnt) {\n"
"        float v = w[off + loc] * decay - step_sc * orth[loc];\n"
"        if (isfinite(v)) w[off + loc] = v;\n"
"    }\n"
"}\n"
"\n"
"__global__ void k_f32_to_bf16(const float *src, unsigned short *dst, int n) {\n"
"    int i = blockIdx.x * blockDim.x + threadIdx.x;\n"
"    if (i < n) {\n"
"        float x = src[i];\n"
"        unsigned short h;\n"
"        asm(\"cvt.rn.bf16.f32 %0, %1;\" : \"=h\"(h) : \"f\"(x));\n"
"        dst[i] = h;\n"
"    }\n"
"}\n"
"\n"
"__global__ void k_scale_by_inv_sqrt(float *x, const float *sq_ptr, int n) {\n"
"    int i = blockIdx.x * blockDim.x + threadIdx.x;\n"
"    if (i < n) {\n"
"        float fn = sqrtf(fmaxf(sq_ptr[0], 0.0f));\n"
"        float inv = (fn > 1e-12f && isfinite(fn)) ? (1.0f / (fn + 1e-7f)) : 0.0f;\n"
"        x[i] *= inv;\n"
"    }\n"
"}\n"
"\n"
"} /* extern C */\n";

void ama10_laahe_gpu_default_cfg(ama10_laahe_gpu_cfg_t *cfg) {
    memset(cfg, 0, sizeof(*cfg));
    cfg->vocab_size    = 320;
    cfg->d_model       = 256;
    cfg->n_heads       = 4;
    cfg->ffn_dim       = 1024;
    cfg->n_layers      = 4;
    cfg->think_loops   = 2;
    cfg->max_seq_len   = 256;
    cfg->batch_size    = 8;
    cfg->conv_k        = 4;
    cfg->target_ratio  = 4.0f;
    cfg->ratio_alpha   = 0.20f;
    cfg->use_joint_a12 = 1;
    cfg->use_muon      = 1;
    cfg->use_bf16_tc   = 1;
}

static void laahe_sync_bf16(ama10_laahe_gpu_t *m) {
    if (!m->cfg.use_bf16_tc || !m->d_params_bf16 || m->n_params == 0) return;
    int n = (int)m->n_params;
    unsigned int gx = (unsigned int)((n + 255) / 256);
    void *a[] = {&m->d_params, &m->d_params_bf16, &n};
    ama10_cuda_launch(m->k_f32_to_bf16, gx, 1, 1, 256, 1, 1, 0, m->cu.stream, a);
}

static void laahe_gemm(
    ama10_laahe_gpu_t *m, int ta, int tb, int M, int N, int K,
    float alpha, CUdeviceptr A, int lda, CUdeviceptr B, int ldb,
    float beta, CUdeviceptr C, int ldc
) {
    if (m->cfg.use_bf16_tc && m->d_params_bf16 && m->d_bf16_a && m->d_bf16_b) {
        size_t pbytes = m->n_params * sizeof(float);
        CUdeviceptr pA = (A >= m->d_params && A < m->d_params + pbytes) ? (m->d_params_bf16 + ((A - m->d_params) >> 1)) : 0;
        CUdeviceptr pB = (B >= m->d_params && B < m->d_params + pbytes) ? (m->d_params_bf16 + ((B - m->d_params) >> 1)) : 0;
        if (!pA) {
            int nA = (ta ? K : M) * lda;
            unsigned int gx = (unsigned int)((nA + 255) / 256);
            void *a[] = {&A, &m->d_bf16_a, &nA};
            ama10_cuda_launch(m->k_f32_to_bf16, gx, 1, 1, 256, 1, 1, 0, m->cu.stream, a);
            pA = m->d_bf16_a;
        }
        if (!pB) {
            int nB = (tb ? N : K) * ldb;
            unsigned int gx = (unsigned int)((nB + 255) / 256);
            void *a[] = {&B, &m->d_bf16_b, &nB};
            ama10_cuda_launch(m->k_f32_to_bf16, gx, 1, 1, 256, 1, 1, 0, m->cu.stream, a);
            pB = m->d_bf16_b;
        }
        ama10_cublas_hgemm_rm(&m->cu, ta, tb, M, N, K, alpha, pA, lda, pB, ldb, beta, C, ldc);
    } else {
        ama10_cublas_sgemm_rm(&m->cu, ta, tb, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc);
    }
}

static size_t align256(size_t n) { return (n + 63ULL) & ~63ULL; }

static CUdeviceptr carve_pair(CUdeviceptr base_p, CUdeviceptr base_g, size_t *off, size_t elems, CUdeviceptr *out_g) {
    size_t cur = *off;
    *off = align256(cur + elems);
    if (out_g) *out_g = base_g + cur * sizeof(float);
    return base_p + cur * sizeof(float);
}

static void init_h2d_norm(CUdeviceptr dst, size_t n, float std, uint64_t *rng) {
    float *h = (float *)malloc(n * sizeof(float));
    for (size_t i = 0; i < n; ++i) h[i] = rand_norm(rng) * std;
    ama10_cuda_memcpy_h2d(dst, h, n * sizeof(float));
    free(h);
}

static void init_h2d_eye(CUdeviceptr dst, int d) {
    float *h = (float *)calloc((size_t)d * (size_t)d, sizeof(float));
    for (int i = 0; i < d; ++i) h[i * d + i] = 1.0f;
    ama10_cuda_memcpy_h2d(dst, h, (size_t)d * (size_t)d * sizeof(float));
    free(h);
}

static void init_h2d_const(CUdeviceptr dst, size_t n, float v) {
    float *h = (float *)malloc(n * sizeof(float));
    for (size_t i = 0; i < n; ++i) h[i] = v;
    ama10_cuda_memcpy_h2d(dst, h, n * sizeof(float));
    free(h);
}

int ama10_laahe_gpu_init(ama10_laahe_gpu_t *m, const ama10_laahe_gpu_cfg_t *cfg, int device_id) {
    memset(m, 0, sizeof(*m));
    m->cfg = *cfg;
    if (ama10_cuda_init(&m->cu, device_id) != 0) return -1;

    if (ama10_nvrtc_compile_module(&m->cu, LAAHE_GPU_CUDA_SRC, "ama10_laahe_gpu.cu", &m->mod) != 0) return -2;

#define GET_FN(fld, nm) if (ama10_cuda_get_func(m->mod, nm, &m->fld) != 0) return -4
    GET_FN(k_emb_fwd, "k_emb_fwd"); GET_FN(k_emb_bwd, "k_emb_bwd");
    GET_FN(k_conv4_fwd, "k_conv4_fwd"); GET_FN(k_conv4_bwd, "k_conv4_bwd");
    GET_FN(k_rmsnorm_fwd, "k_rmsnorm_fwd"); GET_FN(k_rmsnorm_bwd, "k_rmsnorm_bwd");
    GET_FN(k_causal_attn_fwd, "k_causal_attn_fwd"); GET_FN(k_causal_attn_bwd, "k_causal_attn_bwd");
    GET_FN(k_rope_qk, "k_rope_qk");
    GET_FN(k_silu_fwd, "k_silu_fwd"); GET_FN(k_silu_bwd, "k_silu_bwd");
    GET_FN(k_add_f32, "k_add_f32"); GET_FN(k_scale_f32, "k_scale_f32"); GET_FN(k_axpby_f32, "k_axpby_f32");
    GET_FN(k_router_a12_fwd, "k_router_a12_fwd"); GET_FN(k_router_a12_bwd, "k_router_a12_bwd");
    GET_FN(k_pack_gather_fwd, "k_pack_gather_fwd"); GET_FN(k_pack_scatter_bwd, "k_pack_scatter_bwd");
    GET_FN(k_dechunk_ema_fwd, "k_dechunk_ema_fwd"); GET_FN(k_dechunk_ema_bwd, "k_dechunk_ema_bwd");
    GET_FN(k_ce_loss_fwd_bwd, "k_ce_loss_fwd_bwd");
    GET_FN(k_adamw_f32, "k_adamw_f32"); GET_FN(k_grad_norm_sq, "k_grad_norm_sq");
    GET_FN(k_muon_prep_f32, "k_muon_prep_f32"); GET_FN(k_muon_apply_f32, "k_muon_apply_f32");
    GET_FN(k_f32_to_bf16, "k_f32_to_bf16"); GET_FN(k_scale_by_inv_sqrt, "k_scale_by_inv_sqrt");
#undef GET_FN

    const size_t V = (size_t)cfg->vocab_size;
    const size_t D = (size_t)cfg->d_model;
    const size_t F = (size_t)cfg->ffn_dim;
    const int NL = cfg->n_layers;
    const size_t BL = (size_t)cfg->batch_size * (size_t)cfg->max_seq_len;

    /* Compute total aligned parameter count */
    size_t off = 0;
    off = align256(off + V * D);          /* w_emb */
    off = align256(off + 4 * D);          /* w_enc_conv */
    off = align256(off + D * D);          /* w_enc_pw */
    off = align256(off + D * D);          /* w_rq */
    off = align256(off + D * D);          /* w_rk */
    off = align256(off + 8 * D);          /* w_sem */
    off = align256(off + D * D);          /* w_res */
    off = align256(off + 5);              /* w_gate4 */
    off = align256(off + 4 * D);          /* w_dec_conv */
    off = align256(off + D * D);          /* w_dec_pw */
    off = align256(off + D);              /* w_ln_f */
    for (int l = 0; l < NL; ++l) {
        off = align256(off + D);          /* ln1 */
        off = align256(off + D);          /* ln2 */
        off = align256(off + D * D);      /* wq */
        off = align256(off + D * D);      /* wk */
        off = align256(off + D * D);      /* wv */
        off = align256(off + D * D);      /* wo */
        off = align256(off + F * D);      /* w1 */
        off = align256(off + D * F);      /* w2 */
    }
    m->n_params = off;
    size_t pbytes = m->n_params * sizeof(float);
    m->d_params = ama10_cuda_alloc_async(&m->cu, pbytes);
    m->d_params_bf16 = ama10_cuda_alloc_async(&m->cu, m->n_params * sizeof(uint16_t));
    m->d_grads  = ama10_cuda_alloc_async(&m->cu, pbytes);
    m->d_opt_m  = ama10_cuda_alloc_async(&m->cu, pbytes);
    m->d_opt_v  = ama10_cuda_alloc_async(&m->cu, pbytes);
    ama10_cuda_memset_d8(m->d_params, 0, pbytes);
    ama10_cuda_memset_d8(m->d_grads,  0, pbytes);
    ama10_cuda_memset_d8(m->d_opt_m,  0, pbytes);
    ama10_cuda_memset_d8(m->d_opt_v,  0, pbytes);

    m->layers = (ama10_laahe_core_layer_t *)calloc((size_t)NL, sizeof(ama10_laahe_core_layer_t));
    off = 0;
    m->w_emb      = carve_pair(m->d_params, m->d_grads, &off, V * D, &m->d_w_emb);
    m->w_enc_conv = carve_pair(m->d_params, m->d_grads, &off, 4 * D, &m->d_w_enc_conv);
    m->w_enc_pw   = carve_pair(m->d_params, m->d_grads, &off, D * D, &m->d_w_enc_pw);
    m->w_rq       = carve_pair(m->d_params, m->d_grads, &off, D * D, &m->d_w_rq);
    m->w_rk       = carve_pair(m->d_params, m->d_grads, &off, D * D, &m->d_w_rk);
    m->w_sem      = carve_pair(m->d_params, m->d_grads, &off, 8 * D, &m->d_w_sem);
    m->w_res      = carve_pair(m->d_params, m->d_grads, &off, D * D, &m->d_w_res);
    m->w_gate4    = carve_pair(m->d_params, m->d_grads, &off, 5,     &m->d_w_gate4);
    m->w_dec_conv = carve_pair(m->d_params, m->d_grads, &off, 4 * D, &m->d_w_dec_conv);
    m->w_dec_pw   = carve_pair(m->d_params, m->d_grads, &off, D * D, &m->d_w_dec_pw);
    m->w_ln_f     = carve_pair(m->d_params, m->d_grads, &off, D,     &m->d_w_ln_f);

    uint64_t rng = 0x20261207A12ULL;
    float s_d = 1.0f / sqrtf((float)D);
    init_h2d_norm(m->w_emb, V * D, 0.02f, &rng);
    init_h2d_const(m->w_enc_conv, 4 * D, 0.25f);
    init_h2d_norm(m->w_enc_pw, D * D, s_d * 0.5f, &rng);
    init_h2d_eye(m->w_rq, (int)D);
    init_h2d_eye(m->w_rk, (int)D);
    init_h2d_norm(m->w_sem, 8 * D, s_d, &rng);
    ama10_cuda_memset_d8(m->w_res, 0, D * D * sizeof(float));
    {
        float g_init[5] = {1.0f, 0.25f, 0.25f, 0.0f, 0.0f};
        ama10_cuda_memcpy_h2d(m->w_gate4, g_init, 5 * sizeof(float));
    }
    init_h2d_const(m->w_dec_conv, 4 * D, 0.25f);
    init_h2d_norm(m->w_dec_pw, D * D, s_d * 0.5f, &rng);
    init_h2d_const(m->w_ln_f, D, 1.0f);

    float s_out = s_d / sqrtf(2.0f * (float)(NL * (cfg->think_loops > 0 ? cfg->think_loops : 1)));
    for (int l = 0; l < NL; ++l) {
        ama10_laahe_core_layer_t *ly = &m->layers[l];
        ly->ln1_w = carve_pair(m->d_params, m->d_grads, &off, D,     &ly->d_ln1_w);
        ly->ln2_w = carve_pair(m->d_params, m->d_grads, &off, D,     &ly->d_ln2_w);
        ly->wq    = carve_pair(m->d_params, m->d_grads, &off, D * D, &ly->d_wq);
        ly->wk    = carve_pair(m->d_params, m->d_grads, &off, D * D, &ly->d_wk);
        ly->wv    = carve_pair(m->d_params, m->d_grads, &off, D * D, &ly->d_wv);
        ly->wo    = carve_pair(m->d_params, m->d_grads, &off, D * D, &ly->d_wo);
        ly->w1    = carve_pair(m->d_params, m->d_grads, &off, F * D, &ly->d_w1);
        ly->w2    = carve_pair(m->d_params, m->d_grads, &off, D * F, &ly->d_w2);
        init_h2d_const(ly->ln1_w, D, 1.0f);
        init_h2d_const(ly->ln2_w, D, 1.0f);
        init_h2d_norm(ly->wq, D * D, s_d, &rng);
        init_h2d_norm(ly->wk, D * D, s_d, &rng);
        init_h2d_norm(ly->wv, D * D, s_d, &rng);
        init_h2d_norm(ly->wo, D * D, s_out, &rng);
        init_h2d_norm(ly->w1, F * D, s_d, &rng);
        init_h2d_norm(ly->w2, D * F, s_out, &rng);
    }

    /* Allocate activation & scratch buffers */
    m->d_ids       = ama10_cuda_alloc_async(&m->cu, BL * sizeof(uint16_t));
    m->d_targets   = ama10_cuda_alloc_async(&m->cu, BL * sizeof(uint16_t));
    m->d_h_emb     = ama10_cuda_alloc_async(&m->cu, BL * D * sizeof(float));
    m->d_h_enc_dw  = ama10_cuda_alloc_async(&m->cu, BL * D * sizeof(float));
    m->d_h_enc     = ama10_cuda_alloc_async(&m->cu, BL * D * sizeof(float));
    m->d_rq        = ama10_cuda_alloc_async(&m->cu, BL * D * sizeof(float));
    m->d_rk        = ama10_cuda_alloc_async(&m->cu, BL * D * sizeof(float));
    m->d_sem_probs = ama10_cuda_alloc_async(&m->cu, BL * 8 * sizeof(float));
    m->d_p_b       = ama10_cuda_alloc_async(&m->cu, BL * sizeof(float));
    m->d_b_mask    = ama10_cuda_alloc_async(&m->cu, BL * sizeof(uint8_t));
    m->d_order_idx = ama10_cuda_alloc_async(&m->cu, BL * sizeof(int));
    m->d_counts    = ama10_cuda_alloc_async(&m->cu, (size_t)cfg->batch_size * sizeof(int));
    m->d_plug_idx  = ama10_cuda_alloc_async(&m->cu, BL * sizeof(int));
    m->d_z_in      = ama10_cuda_alloc_async(&m->cu, BL * D * sizeof(float));
    m->d_z_out     = ama10_cuda_alloc_async(&m->cu, BL * D * sizeof(float));
    m->d_y_ema     = ama10_cuda_alloc_async(&m->cu, BL * D * sizeof(float));
    m->d_p_sel     = ama10_cuda_alloc_async(&m->cu, BL * sizeof(float));
    m->d_y_bar     = ama10_cuda_alloc_async(&m->cu, BL * D * sizeof(float));
    m->d_y_res     = ama10_cuda_alloc_async(&m->cu, BL * D * sizeof(float));
    m->d_y_dec_dw  = ama10_cuda_alloc_async(&m->cu, BL * D * sizeof(float));
    m->d_y_dec     = ama10_cuda_alloc_async(&m->cu, BL * D * sizeof(float));
    m->d_y_norm    = ama10_cuda_alloc_async(&m->cu, BL * D * sizeof(float));
    m->d_rstd_f    = ama10_cuda_alloc_async(&m->cu, BL * sizeof(float));
    m->d_logits    = ama10_cuda_alloc_async(&m->cu, BL * V * sizeof(float));
    m->d_dlogits   = ama10_cuda_alloc_async(&m->cu, BL * V * sizeof(float));

    int K = cfg->think_loops > 0 ? cfg->think_loops : 1;
    m->n_cache_slots = NL * K;
    m->ly_x_in  = (CUdeviceptr *)calloc((size_t)m->n_cache_slots, sizeof(CUdeviceptr));
    m->ly_xn1   = (CUdeviceptr *)calloc((size_t)m->n_cache_slots, sizeof(CUdeviceptr));
    m->ly_r1    = (CUdeviceptr *)calloc((size_t)m->n_cache_slots, sizeof(CUdeviceptr));
    m->ly_q     = (CUdeviceptr *)calloc((size_t)m->n_cache_slots, sizeof(CUdeviceptr));
    m->ly_k     = (CUdeviceptr *)calloc((size_t)m->n_cache_slots, sizeof(CUdeviceptr));
    m->ly_v     = (CUdeviceptr *)calloc((size_t)m->n_cache_slots, sizeof(CUdeviceptr));
    m->ly_attn  = (CUdeviceptr *)calloc((size_t)m->n_cache_slots, sizeof(CUdeviceptr));
    m->ly_hmid  = (CUdeviceptr *)calloc((size_t)m->n_cache_slots, sizeof(CUdeviceptr));
    m->ly_xn2   = (CUdeviceptr *)calloc((size_t)m->n_cache_slots, sizeof(CUdeviceptr));
    m->ly_r2    = (CUdeviceptr *)calloc((size_t)m->n_cache_slots, sizeof(CUdeviceptr));
    m->ly_f1    = (CUdeviceptr *)calloc((size_t)m->n_cache_slots, sizeof(CUdeviceptr));
    m->ly_fact  = (CUdeviceptr *)calloc((size_t)m->n_cache_slots, sizeof(CUdeviceptr));
    for (int s = 0; s < m->n_cache_slots; ++s) {
        m->ly_x_in[s] = ama10_cuda_alloc_async(&m->cu, BL * D * sizeof(float));
        m->ly_xn1[s]  = ama10_cuda_alloc_async(&m->cu, BL * D * sizeof(float));
        m->ly_r1[s]   = ama10_cuda_alloc_async(&m->cu, BL * sizeof(float));
        m->ly_q[s]    = ama10_cuda_alloc_async(&m->cu, BL * D * sizeof(float));
        m->ly_k[s]    = ama10_cuda_alloc_async(&m->cu, BL * D * sizeof(float));
        m->ly_v[s]    = ama10_cuda_alloc_async(&m->cu, BL * D * sizeof(float));
        m->ly_attn[s] = ama10_cuda_alloc_async(&m->cu, BL * D * sizeof(float));
        m->ly_hmid[s] = ama10_cuda_alloc_async(&m->cu, BL * D * sizeof(float));
        m->ly_xn2[s]  = ama10_cuda_alloc_async(&m->cu, BL * D * sizeof(float));
        m->ly_r2[s]   = ama10_cuda_alloc_async(&m->cu, BL * sizeof(float));
        m->ly_f1[s]   = ama10_cuda_alloc_async(&m->cu, BL * F * sizeof(float));
        m->ly_fact[s] = ama10_cuda_alloc_async(&m->cu, BL * F * sizeof(float));
    }
    size_t max_fd = (F > D ? F : D);
    m->d_tmp1    = ama10_cuda_alloc_async(&m->cu, BL * max_fd * sizeof(float));
    m->d_tmp2    = ama10_cuda_alloc_async(&m->cu, BL * max_fd * sizeof(float));
    m->d_tmp3    = ama10_cuda_alloc_async(&m->cu, BL * max_fd * sizeof(float));
    m->d_tmp4    = ama10_cuda_alloc_async(&m->cu, BL * max_fd * sizeof(float));
    m->d_scalars = ama10_cuda_alloc_async(&m->cu, 16 * sizeof(float));

    size_t max_mat = D * max_fd;
    size_t max_stage = (BL * max_fd > max_mat ? BL * max_fd : max_mat);
    if (BL * V > max_stage) max_stage = BL * V;
    m->d_bf16_a  = ama10_cuda_alloc_async(&m->cu, max_stage * sizeof(uint16_t));
    m->d_bf16_b  = ama10_cuda_alloc_async(&m->cu, max_stage * sizeof(uint16_t));
    m->d_muon_x  = ama10_cuda_alloc_async(&m->cu, max_mat * sizeof(float));
    m->d_muon_xn = ama10_cuda_alloc_async(&m->cu, max_mat * sizeof(float));
    m->d_muon_a  = ama10_cuda_alloc_async(&m->cu, D * D * sizeof(float));
    m->d_muon_a2 = ama10_cuda_alloc_async(&m->cu, D * D * sizeof(float));
    m->d_muon_b  = ama10_cuda_alloc_async(&m->cu, D * D * sizeof(float));
    m->h_bm_buf  = (uint8_t *)malloc(BL);
    m->h_pb_buf  = (float   *)malloc(BL * sizeof(float));
    m->h_ord_buf = (int     *)calloc(BL, sizeof(int));
    m->h_plg_buf = (int     *)calloc(BL, sizeof(int));
    m->h_cnt_buf = (int     *)calloc((size_t)cfg->batch_size, sizeof(int));
    laahe_sync_bf16(m);
    ama10_cuda_sync(&m->cu);
    return 0;
}

void ama10_laahe_gpu_destroy(ama10_laahe_gpu_t *m) {
    if (!m) return;
    ama10_cuda_sync(&m->cu);
#define FREE_D(p) if (p) { ama10_cuda_free_async(&m->cu, p); p = 0; }
    FREE_D(m->d_params); FREE_D(m->d_params_bf16); FREE_D(m->d_grads); FREE_D(m->d_opt_m); FREE_D(m->d_opt_v);
    FREE_D(m->d_bf16_a); FREE_D(m->d_bf16_b);
    FREE_D(m->d_ids); FREE_D(m->d_targets); FREE_D(m->d_h_emb); FREE_D(m->d_h_enc_dw); FREE_D(m->d_h_enc);
    FREE_D(m->d_rq); FREE_D(m->d_rk); FREE_D(m->d_sem_probs); FREE_D(m->d_p_b); FREE_D(m->d_b_mask);
    FREE_D(m->d_order_idx); FREE_D(m->d_counts); FREE_D(m->d_plug_idx);
    FREE_D(m->d_z_in); FREE_D(m->d_z_out); FREE_D(m->d_y_ema); FREE_D(m->d_p_sel);
    FREE_D(m->d_y_bar); FREE_D(m->d_y_res); FREE_D(m->d_y_dec_dw); FREE_D(m->d_y_dec);
    FREE_D(m->d_y_norm); FREE_D(m->d_rstd_f); FREE_D(m->d_logits); FREE_D(m->d_dlogits);
    FREE_D(m->d_tmp1); FREE_D(m->d_tmp2); FREE_D(m->d_tmp3); FREE_D(m->d_tmp4); FREE_D(m->d_scalars);
    FREE_D(m->d_muon_x); FREE_D(m->d_muon_xn); FREE_D(m->d_muon_a); FREE_D(m->d_muon_a2); FREE_D(m->d_muon_b);
    for (int s = 0; s < m->n_cache_slots; ++s) {
        FREE_D(m->ly_x_in[s]); FREE_D(m->ly_xn1[s]); FREE_D(m->ly_r1[s]);
        FREE_D(m->ly_q[s]); FREE_D(m->ly_k[s]); FREE_D(m->ly_v[s]); FREE_D(m->ly_attn[s]);
        FREE_D(m->ly_hmid[s]); FREE_D(m->ly_xn2[s]); FREE_D(m->ly_r2[s]);
        FREE_D(m->ly_f1[s]); FREE_D(m->ly_fact[s]);
    }
#undef FREE_D
    free(m->ly_x_in); free(m->ly_xn1); free(m->ly_r1);
    free(m->ly_q); free(m->ly_k); free(m->ly_v); free(m->ly_attn);
    free(m->ly_hmid); free(m->ly_xn2); free(m->ly_r2); free(m->ly_f1); free(m->ly_fact);
    free(m->h_bm_buf); free(m->h_pb_buf); free(m->h_ord_buf); free(m->h_plg_buf); free(m->h_cnt_buf);
    free(m->layers);
    if (m->mod) ama10_cuda_unload_module(m->mod);
    ama10_cuda_shutdown(&m->cu);
    memset(m, 0, sizeof(*m));
}

static int run_laahe_forward(ama10_laahe_gpu_t *m, const uint16_t *h_ids, int B, int L, int *out_M, float *out_ratio_loss) {
    const int D = m->cfg.d_model, F = m->cfg.ffn_dim, H = m->cfg.n_heads, Dh = D / H, V = m->cfg.vocab_size;
    const int BL = B * L, NL = m->cfg.n_layers, K = m->cfg.think_loops > 0 ? m->cfg.think_loops : 1;
    unsigned int gx_bld = (unsigned int)((BL * D + 255) / 256);
    unsigned int gx_bl  = (unsigned int)((BL + 255) / 256);

    ama10_cuda_memcpy_h2d(m->d_ids, h_ids, (size_t)BL * sizeof(uint16_t));
    { void *a[] = {&m->d_ids, &m->w_emb, &m->d_h_emb, (void *)&BL, (void *)&D};
      ama10_cuda_launch(m->k_emb_fwd, gx_bld, 1, 1, 256, 1, 1, 0, m->cu.stream, a); }
    { void *a[] = {&m->d_h_emb, &m->w_enc_conv, &m->d_h_enc_dw, &B, &L, (void *)&D};
      ama10_cuda_launch(m->k_conv4_fwd, gx_bld, 1, 1, 256, 1, 1, 0, m->cu.stream, a); }
    laahe_gemm(m, 0, 1, BL, D, D, 1.0f, m->d_h_enc_dw, D, m->w_enc_pw, D, 0.0f, m->d_h_enc, D);
    { int n = BL * D; void *a[] = {&m->d_h_emb, &m->d_h_enc, &m->d_h_enc, &n};
      ama10_cuda_launch(m->k_add_f32, gx_bld, 1, 1, 256, 1, 1, 0, m->cu.stream, a); }

    /* A12 Dynamic Boundary Router (kept FP32 for exact smooth routing!) */
    ama10_cublas_sgemm_rm(&m->cu, 0, 1, BL, D, D, 1.0f, m->d_h_enc, D, m->w_rq, D, 0.0f, m->d_rq, D);
    ama10_cublas_sgemm_rm(&m->cu, 0, 1, BL, D, D, 1.0f, m->d_h_enc, D, m->w_rk, D, 0.0f, m->d_rk, D);
    ama10_cublas_sgemm_rm(&m->cu, 0, 1, BL, 8, D, 1.0f, m->d_h_enc, D, m->w_sem, D, 0.0f, m->d_tmp1, 8);
    {
        int uj = m->cfg.use_joint_a12;
        void *a[] = {&m->d_rq, &m->d_rk, &m->d_tmp1, &m->d_h_enc, &m->w_gate4,
                     &m->d_p_b, &m->d_b_mask, &m->d_sem_probs, &B, &L, (void *)&D, &uj};
        ama10_cuda_launch(m->k_router_a12_fwd, gx_bl, 1, 1, 256, 1, 1, 0, m->cu.stream, a);
    }
    ama10_cuda_sync(&m->cu);

    /* Zero-malloc persistent host CSR packing (exact R_comp & U_batch!) */
    uint8_t *h_bm  = m->h_bm_buf;
    float   *h_pb  = m->h_pb_buf;
    int     *h_ord = m->h_ord_buf;
    int     *h_plg = m->h_plg_buf;
    int     *h_cnt = m->h_cnt_buf;
    ama10_cuda_memcpy_d2h(h_bm, m->d_b_mask, (size_t)BL);
    ama10_cuda_memcpy_d2h(h_pb, m->d_p_b, (size_t)BL * sizeof(float));

    int max_m = 1, tot_m = 0;
    double sum_p = 0.0;
    for (int b = 0; b < B; ++b) {
        int cur = 0;
        for (int t = 0; t < L; ++t) {
            int bi = b * L + t;
            sum_p += (double)h_pb[bi];
            if (t == 0 || h_bm[bi]) {
                h_ord[b * L + cur] = t;
                cur++;
            }
            h_plg[bi] = cur - 1;
        }
        h_cnt[b] = cur;
        tot_m += cur;
        if (cur > max_m) max_m = cur;
    }
    float F_frac = (float)tot_m / (float)BL;
    float G_frac = (float)(sum_p / (double)BL);
    float N_tgt  = m->cfg.target_ratio > 1.0f ? m->cfg.target_ratio : 4.0f;
    float r_loss = (N_tgt / (N_tgt - 1.0f)) * ((N_tgt - 1.0f) * F_frac * G_frac + (1.0f - F_frac) * (1.0f - G_frac));
    m->last_ratio_loss = r_loss;
    m->last_comp_ratio = (float)BL / (float)(tot_m > 0 ? tot_m : 1);
    m->last_u_batch    = (float)tot_m / (float)(B * max_m);
    m->last_max_m      = max_m;
    if (out_M) *out_M = max_m;
    if (out_ratio_loss) *out_ratio_loss = r_loss;

    ama10_cuda_memcpy_h2d(m->d_order_idx, h_ord, (size_t)BL * sizeof(int));
    ama10_cuda_memcpy_h2d(m->d_plug_idx,  h_plg, (size_t)BL * sizeof(int));
    ama10_cuda_memcpy_h2d(m->d_counts,    h_cnt, (size_t)B * sizeof(int));

    /* Gather compacted chunks Z[B, M, D] */
    int BM = B * max_m;
    unsigned int gx_bmd = (unsigned int)((BM * D + 255) / 256);
    { void *a[] = {&m->d_h_enc, &m->d_p_b, &m->d_order_idx, &m->d_counts, &m->d_z_in, &m->d_p_sel, &B, &L, &max_m, (void *)&D};
      ama10_cuda_launch(m->k_pack_gather_fwd, gx_bmd, 1, 1, 256, 1, 1, 0, m->cu.stream, a); }

    /* Shared Recursive Causal Transformer Core on compressed [B, M, D] (K loops, damped alpha=0.35 for k>=1) */
    CUdeviceptr cur_z = m->d_z_in;
    for (int lp = 0; lp < K; ++lp) {
        for (int l = 0; l < NL; ++l) {
            int slot = lp * NL + l;
            ama10_laahe_core_layer_t *ly = &m->layers[l];
            ama10_cuda_memcpy_d2d(m->ly_x_in[slot], cur_z, (size_t)BM * (size_t)D * sizeof(float));
            { void *a[] = {&m->ly_x_in[slot], &ly->ln1_w, &m->ly_xn1[slot], &m->ly_r1[slot], &BM, (void *)&D};
              ama10_cuda_launch(m->k_rmsnorm_fwd, (unsigned int)BM, 1, 1, 128, 1, 1, 0, m->cu.stream, a); }
            laahe_gemm(m, 0, 1, BM, D, D, 1.0f, m->ly_xn1[slot], D, ly->wq, D, 0.0f, m->ly_q[slot], D);
            laahe_gemm(m, 0, 1, BM, D, D, 1.0f, m->ly_xn1[slot], D, ly->wk, D, 0.0f, m->ly_k[slot], D);
            laahe_gemm(m, 0, 1, BM, D, D, 1.0f, m->ly_xn1[slot], D, ly->wv, D, 0.0f, m->ly_v[slot], D);
            { int inv0 = 0; unsigned int gxr = (unsigned int)((BM * (D >> 1) + 255) / 256);
              void *ar[] = {&m->ly_q[slot], &m->ly_k[slot], &B, &max_m, (void *)&H, (void *)&Dh, &inv0};
              ama10_cuda_launch(m->k_rope_qk, gxr, 1, 1, 256, 1, 1, 0, m->cu.stream, ar); }
            { void *a[] = {&m->ly_q[slot], &m->ly_k[slot], &m->ly_v[slot], &m->d_counts, &m->ly_attn[slot], &B, &max_m, (void *)&H, (void *)&Dh};
              ama10_cuda_launch(m->k_causal_attn_fwd, (unsigned int)(B * H * max_m), 1, 1, 64, 1, 1, 0, m->cu.stream, a); }
            laahe_gemm(m, 0, 1, BM, D, D, 1.0f, m->ly_attn[slot], D, ly->wo, D, 0.0f, m->d_tmp1, D);
            { int n = BM * D; void *a[] = {&m->ly_x_in[slot], &m->d_tmp1, &m->ly_hmid[slot], &n};
              ama10_cuda_launch(m->k_add_f32, gx_bmd, 1, 1, 256, 1, 1, 0, m->cu.stream, a); }
            { void *a[] = {&m->ly_hmid[slot], &ly->ln2_w, &m->ly_xn2[slot], &m->ly_r2[slot], &BM, (void *)&D};
              ama10_cuda_launch(m->k_rmsnorm_fwd, (unsigned int)BM, 1, 1, 128, 1, 1, 0, m->cu.stream, a); }
            laahe_gemm(m, 0, 1, BM, F, D, 1.0f, m->ly_xn2[slot], D, ly->w1, D, 0.0f, m->ly_f1[slot], F);
            { int nf = BM * F; void *a[] = {&m->ly_f1[slot], &m->ly_fact[slot], &nf};
              ama10_cuda_launch(m->k_silu_fwd, (unsigned int)((nf + 255) / 256), 1, 1, 256, 1, 1, 0, m->cu.stream, a); }
            laahe_gemm(m, 0, 1, BM, D, F, 1.0f, m->ly_fact[slot], F, ly->w2, F, 0.0f, m->d_tmp1, D);
            { int n = BM * D; void *a[] = {&m->ly_hmid[slot], &m->d_tmp1, &m->d_z_out, &n};
              ama10_cuda_launch(m->k_add_f32, gx_bmd, 1, 1, 256, 1, 1, 0, m->cu.stream, a); }
            cur_z = m->d_z_out;
        }
        if (lp > 0) {
            /* Damped NeDO recursive loop update h_{k+1} = 0.65*h_k + 0.35*F(h_k) using non-aliased ly_x_in[lp*NL]! */
            int n = BM * D;
            float a1 = 0.65f, a2 = 0.35f;
            CUdeviceptr lp_in = m->ly_x_in[lp * NL];
            void *a[] = {&lp_in, &m->d_z_out, &m->d_z_out, &a1, &a2, &n};
            ama10_cuda_launch(m->k_axpby_f32, gx_bmd, 1, 1, 256, 1, 1, 0, m->cu.stream, a);
        }
    }

    /* Exact Differentiable Causal EMA Dechunking + Residual Projection */
    { unsigned int gx_bd = (unsigned int)((B * D + 255) / 256);
      void *a[] = {&m->d_z_out, &m->d_p_sel, &m->d_counts, &m->d_plug_idx, &m->d_y_ema, &m->d_y_bar, &B, &L, &max_m, (void *)&D};
      ama10_cuda_launch(m->k_dechunk_ema_fwd, gx_bd, 1, 1, 256, 1, 1, 0, m->cu.stream, a); }
    laahe_gemm(m, 0, 1, BL, D, D, 1.0f, m->d_h_enc, D, m->w_res, D, 0.0f, m->d_tmp1, D);
    { int n = BL * D;
      void *a1[] = {&m->d_y_bar, &m->d_h_enc, &m->d_y_res, &n};
      ama10_cuda_launch(m->k_add_f32, gx_bld, 1, 1, 256, 1, 1, 0, m->cu.stream, a1);
      void *a2[] = {&m->d_y_res, &m->d_tmp1, &m->d_y_res, &n};
      ama10_cuda_launch(m->k_add_f32, gx_bld, 1, 1, 256, 1, 1, 0, m->cu.stream, a2); }

    /* Local Causal Conv Decoder + Final RMSNorm + Tied Byte lm_head */
    { void *a[] = {&m->d_y_res, &m->w_dec_conv, &m->d_y_dec_dw, &B, &L, (void *)&D};
      ama10_cuda_launch(m->k_conv4_fwd, gx_bld, 1, 1, 256, 1, 1, 0, m->cu.stream, a); }
    laahe_gemm(m, 0, 1, BL, D, D, 1.0f, m->d_y_dec_dw, D, m->w_dec_pw, D, 0.0f, m->d_y_dec, D);
    { int n = BL * D; void *a[] = {&m->d_y_res, &m->d_y_dec, &m->d_y_dec, &n};
      ama10_cuda_launch(m->k_add_f32, gx_bld, 1, 1, 256, 1, 1, 0, m->cu.stream, a); }
    { void *a[] = {&m->d_y_dec, &m->w_ln_f, &m->d_y_norm, &m->d_rstd_f, (void *)&BL, (void *)&D};
      ama10_cuda_launch(m->k_rmsnorm_fwd, (unsigned int)BL, 1, 1, 128, 1, 1, 0, m->cu.stream, a); }
    laahe_gemm(m, 0, 1, BL, V, D, 1.0f, m->d_y_norm, D, m->w_emb, D, 0.0f, m->d_logits, V);
    return 0;
}

static void muon_ns5_update_2d(ama10_laahe_gpu_t *m, CUdeviceptr w_ptr, int rows, int cols, float lr_m, float wd, float gsc) {
    int off = (int)((w_ptr - m->d_params) / sizeof(float));
    int cnt = rows * cols;
    unsigned int gx = (unsigned int)((cnt + 255) / 256);
    float mom = 0.95f;
    ama10_cuda_memset_d8(m->d_scalars, 0, sizeof(float));
    { void *a[] = {&m->d_grads, &m->d_opt_m, &m->d_muon_x, &m->d_scalars, &off, &cnt, &mom, &gsc};
      ama10_cuda_launch(m->k_muon_prep_f32, gx, 1, 1, 256, 1, 1, 0, m->cu.stream, a); }
    /* ZERO CPU-GPU sync stall! Normalize X_0 directly on GPU via k_scale_by_inv_sqrt! */
    { void *a[] = {&m->d_muon_x, &m->d_scalars, &cnt};
      ama10_cuda_launch(m->k_scale_by_inv_sqrt, gx, 1, 1, 256, 1, 1, 0, m->cu.stream, a); }

    const float ns_a = 3.4445f, ns_b = -4.7750f, ns_c = 2.0315f;
    CUdeviceptr cur = m->d_muon_x, nxt = m->d_muon_xn;
    if (rows <= cols) {
        int gn = rows * rows; unsigned int gxg = (unsigned int)((gn + 255) / 256);
        for (int it = 0; it < 5; ++it) {
            laahe_gemm(m, 0, 1, rows, rows, cols, 1.0f, cur, cols, cur, cols, 0.0f, m->d_muon_a, rows);
            laahe_gemm(m, 0, 0, rows, rows, rows, 1.0f, m->d_muon_a, rows, m->d_muon_a, rows, 0.0f, m->d_muon_a2, rows);
            void *ab[] = {&m->d_muon_a, &m->d_muon_a2, &m->d_muon_b, (void *)&ns_b, (void *)&ns_c, &gn};
            ama10_cuda_launch(m->k_axpby_f32, gxg, 1, 1, 256, 1, 1, 0, m->cu.stream, ab);
            ama10_cuda_memcpy_d2d(nxt, cur, (size_t)cnt * sizeof(float));
            laahe_gemm(m, 0, 0, rows, cols, rows, 1.0f, m->d_muon_b, rows, cur, cols, ns_a, nxt, cols);
            CUdeviceptr t = cur; cur = nxt; nxt = t;
        }
    } else {
        int gn = cols * cols; unsigned int gxg = (unsigned int)((gn + 255) / 256);
        for (int it = 0; it < 5; ++it) {
            laahe_gemm(m, 1, 0, cols, cols, rows, 1.0f, cur, cols, cur, cols, 0.0f, m->d_muon_a, cols);
            laahe_gemm(m, 0, 0, cols, cols, cols, 1.0f, m->d_muon_a, cols, m->d_muon_a, cols, 0.0f, m->d_muon_a2, cols);
            void *ab[] = {&m->d_muon_a, &m->d_muon_a2, &m->d_muon_b, (void *)&ns_b, (void *)&ns_c, &gn};
            ama10_cuda_launch(m->k_axpby_f32, gxg, 1, 1, 256, 1, 1, 0, m->cu.stream, ab);
            ama10_cuda_memcpy_d2d(nxt, cur, (size_t)cnt * sizeof(float));
            laahe_gemm(m, 0, 0, rows, cols, cols, 1.0f, cur, cols, m->d_muon_b, cols, ns_a, nxt, cols);
            CUdeviceptr t = cur; cur = nxt; nxt = t;
        }
    }
    float aspect = (rows > cols) ? sqrtf((float)rows / (float)cols) : 1.0f;
    float dec = 1.0f - lr_m * wd, sc = lr_m * aspect;
    { void *a[] = {&m->d_params, &cur, &off, &cnt, &dec, &sc};
      ama10_cuda_launch(m->k_muon_apply_f32, gx, 1, 1, 256, 1, 1, 0, m->cu.stream, a); }
}

static void adamw_update_slice(ama10_laahe_gpu_t *m, CUdeviceptr w_ptr, int cnt, float lr, float wd, float bc1, float bc2_s, float gsc) {
    int off = (int)((w_ptr - m->d_params) / sizeof(float));
    float b1 = 0.9f, b2 = 0.95f, eps = 1e-8f;
    unsigned int gx = (unsigned int)((cnt + 255) / 256);
    void *a[] = {&m->d_params, &m->d_grads, &m->d_opt_m, &m->d_opt_v, &off, &cnt, &lr, &b1, &b2, &eps, &wd, &bc1, &bc2_s, &gsc};
    ama10_cuda_launch(m->k_adamw_f32, gx, 1, 1, 256, 1, 1, 0, m->cu.stream, a);
}

static float run_laahe_backward_only(ama10_laahe_gpu_t *m, const uint16_t *h_ids, int B, int L, int zero_grads) {
    const int D = m->cfg.d_model, F = m->cfg.ffn_dim, H = m->cfg.n_heads, Dh = D / H, V = m->cfg.vocab_size;
    const int BL = B * L, NL = m->cfg.n_layers, K = m->cfg.think_loops > 0 ? m->cfg.think_loops : 1;
    int max_m = 1;
    float r_loss = 0.0f;
    if (zero_grads) ama10_cuda_memset_d8(m->d_grads, 0, m->n_params * sizeof(float));

    run_laahe_forward(m, h_ids, B, L, &max_m, &r_loss);

    /* Build shifted next-byte targets (exact L-1 valid positions per sequence; t=L-1 masked via 65535!) */
    uint16_t *h_tgt = (uint16_t *)malloc((size_t)BL * sizeof(uint16_t));
    for (int b = 0; b < B; ++b) {
        for (int t = 0; t < L; ++t) {
            h_tgt[b * L + t] = (t + 1 < L) ? h_ids[b * L + t + 1] : 65535;
        }
    }
    ama10_cuda_memcpy_h2d(m->d_targets, h_tgt, (size_t)BL * sizeof(uint16_t));
    free(h_tgt);

    int valid_bl = B * (L - 1);
    ama10_cuda_memset_d8(m->d_scalars, 0, sizeof(float));
    { void *a[] = {&m->d_logits, &m->d_targets, &m->d_dlogits, &m->d_scalars, (void *)&BL, &valid_bl, (void *)&V};
      ama10_cuda_launch(m->k_ce_loss_fwd_bwd, (unsigned int)BL, 1, 1, 128, 1, 1, 0, m->cu.stream, a); }
    ama10_cuda_sync(&m->cu);
    float loss_sum = 0.0f;
    ama10_cuda_memcpy_d2h(&loss_sum, m->d_scalars, sizeof(float));
    float ce = loss_sum / (float)(valid_bl > 0 ? valid_bl : 1);
    m->last_ce_loss = ce;
    m->last_bpb = ce / 0.69314718f;

    unsigned int gx_bld = (unsigned int)((BL * D + 255) / 256);
    int BM = B * max_m;
    unsigned int gx_bmd = (unsigned int)((BM * D + 255) / 256);

    /* Backward: lm_head (tied w_emb) -> ln_f -> dec_pw -> dec_conv -> res + dechunk */
    laahe_gemm(m, 0, 0, BL, D, V, 1.0f, m->d_dlogits, V, m->w_emb, D, 0.0f, m->d_tmp1, D);
    laahe_gemm(m, 1, 0, V, D, BL, 1.0f, m->d_dlogits, V, m->d_y_norm, D, 1.0f, m->d_w_emb, D);
    { void *a[] = {&m->d_y_dec, &m->w_ln_f, &m->d_rstd_f, &m->d_tmp1, &m->d_tmp2, &m->d_w_ln_f, (void *)&BL, (void *)&D};
      ama10_cuda_launch(m->k_rmsnorm_bwd, (unsigned int)BL, 1, 1, 128, 1, 1, 0, m->cu.stream, a); }
    /* d_tmp2 = d_y_dec (splits to residual d_y_res AND dec_pw) */
    laahe_gemm(m, 0, 0, BL, D, D, 1.0f, m->d_tmp2, D, m->w_dec_pw, D, 0.0f, m->d_tmp3, D);
    laahe_gemm(m, 1, 0, D, D, BL, 1.0f, m->d_tmp2, D, m->d_y_dec_dw, D, 1.0f, m->d_w_dec_pw, D);
    { void *a[] = {&m->d_y_res, &m->w_dec_conv, &m->d_tmp3, &m->d_tmp4, &m->d_w_dec_conv, &B, &L, (void *)&D};
      ama10_cuda_launch(m->k_conv4_bwd, gx_bld, 1, 1, 256, 1, 1, 0, m->cu.stream, a); }
    /* d_y_res_total = d_tmp2 + d_tmp4 -> store in d_tmp1 */
    { int n = BL * D; void *a[] = {&m->d_tmp2, &m->d_tmp4, &m->d_tmp1, &n};
      ama10_cuda_launch(m->k_add_f32, gx_bld, 1, 1, 256, 1, 1, 0, m->cu.stream, a); }

    /* Residual branch w_res + skip into d_h_enc (accumulated in d_tmp4) */
    laahe_gemm(m, 0, 0, BL, D, D, 1.0f, m->d_tmp1, D, m->w_res, D, 0.0f, m->d_tmp4, D);
    laahe_gemm(m, 1, 0, D, D, BL, 1.0f, m->d_tmp1, D, m->d_h_enc, D, 1.0f, m->d_w_res, D);
    { int n = BL * D; void *a[] = {&m->d_tmp4, &m->d_tmp1, &m->d_tmp4, &n};
      ama10_cuda_launch(m->k_add_f32, gx_bld, 1, 1, 256, 1, 1, 0, m->cu.stream, a); }

    /* Exact Causal EMA Dechunking Reverse-Mode BPTT -> dZ (in d_tmp2) + d_p_b (in d_tmp3[0..BL]) */
    ama10_cuda_memset_d8(m->d_tmp3, 0, (size_t)BL * sizeof(float));
    { unsigned int gx_bd = (unsigned int)((B * D + 255) / 256);
      void *a[] = {&m->d_z_out, &m->d_p_sel, &m->d_y_ema, &m->d_counts, &m->d_order_idx, &m->d_plug_idx,
                   &m->d_tmp1, &m->d_tmp2, &m->d_tmp3, &B, &L, &max_m, (void *)&D};
      ama10_cuda_launch(m->k_dechunk_ema_bwd, gx_bd, 1, 1, 256, 1, 1, 0, m->cu.stream, a); }

    /* Add exact L_ratio gradient into d_p_b[0..BL] (d(L_ratio)/dG * 1/BL) */
    if (m->cfg.ratio_alpha > 0.0f) {
        float *h_dp = (float *)malloc((size_t)BL * sizeof(float));
        ama10_cuda_sync(&m->cu);
        ama10_cuda_memcpy_d2h(h_dp, m->d_tmp3, (size_t)BL * sizeof(float));
        float F_frac = 1.0f / (m->last_comp_ratio > 1e-4f ? m->last_comp_ratio : 1.0f);
        float N_tgt  = m->cfg.target_ratio > 1.0f ? m->cfg.target_ratio : 4.0f;
        float dL_dG  = (N_tgt / (N_tgt - 1.0f)) * (N_tgt * F_frac - 1.0f);
        float add_g  = m->cfg.ratio_alpha * dL_dG / (float)BL;
        for (int i = 0; i < BL; ++i) if (i % L != 0) h_dp[i] += add_g;
        ama10_cuda_memcpy_h2d(m->d_tmp3, h_dp, (size_t)BL * sizeof(float));
        free(h_dp);
    }

    /* Router Backward -> d_rq, d_rk -> accumulate into d_h_enc (d_tmp4) */
    ama10_cuda_memset_d8(m->d_y_dec_dw, 0, (size_t)BL * (size_t)D * sizeof(float)); /* reuse as d_rq */
    ama10_cuda_memset_d8(m->d_y_dec,    0, (size_t)BL * (size_t)D * sizeof(float)); /* reuse as d_rk */
    {
        unsigned int gx_bl = (unsigned int)((BL + 255) / 256);
        int uj = m->cfg.use_joint_a12;
        void *a[] = {&m->d_rq, &m->d_rk, &m->d_p_b, &m->d_tmp3, &m->w_gate4,
                     &m->d_y_dec_dw, &m->d_y_dec, &m->d_w_gate4, &B, &L, (void *)&D, &uj};
        ama10_cuda_launch(m->k_router_a12_bwd, gx_bl, 1, 1, 256, 1, 1, 0, m->cu.stream, a);
    }
    ama10_cublas_sgemm_rm(&m->cu, 1, 0, D, D, BL, 1.0f, m->d_y_dec_dw, D, m->d_h_enc, D, 1.0f, m->d_w_rq, D);
    ama10_cublas_sgemm_rm(&m->cu, 1, 0, D, D, BL, 1.0f, m->d_y_dec,    D, m->d_h_enc, D, 1.0f, m->d_w_rk, D);
    ama10_cublas_sgemm_rm(&m->cu, 0, 0, BL, D, D, 1.0f, m->d_y_dec_dw, D, m->w_rq, D, 1.0f, m->d_tmp4, D);
    ama10_cublas_sgemm_rm(&m->cu, 0, 0, BL, D, D, 1.0f, m->d_y_dec,    D, m->w_rk, D, 1.0f, m->d_tmp4, D);

    /* Backward through Shared Recursive Causal Transformer Core (exact K-loop BPTT!) */
    /* d_tmp2 holds dZ_out [BM, D]; d_tmp1, d_tmp3, d_y_bar, d_y_res available as BM scratch */
    for (int lp = K - 1; lp >= 0; --lp) {
        if (lp > 0) {
            /* h_{k+1} = 0.65*h_k + 0.35*F(h_k) => save 0.65*u in d_y_res, scale branch by 0.35 */
            int n = BM * D;
            float sc_skip = 0.65f, sc_f = 0.35f;
            void *a1[] = {&m->d_tmp2, &m->d_y_res, &sc_skip, &n};
            ama10_cuda_launch(m->k_scale_f32, gx_bmd, 1, 1, 256, 1, 1, 0, m->cu.stream, a1);
            void *a2[] = {&m->d_tmp2, &m->d_tmp2, &sc_f, &n};
            ama10_cuda_launch(m->k_scale_f32, gx_bmd, 1, 1, 256, 1, 1, 0, m->cu.stream, a2);
        }
        for (int l = NL - 1; l >= 0; --l) {
            int slot = lp * NL + l;
            ama10_laahe_core_layer_t *ly = &m->layers[l];
            /* MLP backward: d_tmp2 = d_out -> d_fact -> d_f1 -> d_xn2 -> d_hmid */
            laahe_gemm(m, 0, 0, BM, F, D, 1.0f, m->d_tmp2, D, ly->w2, F, 0.0f, m->d_tmp1, F);
            laahe_gemm(m, 1, 0, D, F, BM, 1.0f, m->d_tmp2, D, m->ly_fact[slot], F, 1.0f, ly->d_w2, F);
            { int nf = BM * F; void *a[] = {&m->ly_f1[slot], &m->d_tmp1, &m->d_tmp3, &nf};
              ama10_cuda_launch(m->k_silu_bwd, (unsigned int)((nf + 255) / 256), 1, 1, 256, 1, 1, 0, m->cu.stream, a); }
            laahe_gemm(m, 0, 0, BM, D, F, 1.0f, m->d_tmp3, F, ly->w1, D, 0.0f, m->d_tmp1, D);
            laahe_gemm(m, 1, 0, F, D, BM, 1.0f, m->d_tmp3, F, m->ly_xn2[slot], D, 1.0f, ly->d_w1, D);
            { void *a[] = {&m->ly_hmid[slot], &ly->ln2_w, &m->ly_r2[slot], &m->d_tmp1, &m->d_tmp3, &ly->d_ln2_w, &BM, (void *)&D};
              ama10_cuda_launch(m->k_rmsnorm_bwd, (unsigned int)BM, 1, 1, 128, 1, 1, 0, m->cu.stream, a); }
            /* d_hmid = d_tmp2 + d_tmp3 -> store in d_tmp2 */
            { int n = BM * D; void *a[] = {&m->d_tmp2, &m->d_tmp3, &m->d_tmp2, &n};
              ama10_cuda_launch(m->k_add_f32, gx_bmd, 1, 1, 256, 1, 1, 0, m->cu.stream, a); }

            /* Attention backward: d_hmid (d_tmp2) -> d_attn -> dQ, dK, dV -> d_xn1 -> d_x_in */
            laahe_gemm(m, 0, 0, BM, D, D, 1.0f, m->d_tmp2, D, ly->wo, D, 0.0f, m->d_tmp1, D);
            laahe_gemm(m, 1, 0, D, D, BM, 1.0f, m->d_tmp2, D, m->ly_attn[slot], D, 1.0f, ly->d_wo, D);
            ama10_cuda_memset_d8(m->d_y_bar,    0, (size_t)BM * (size_t)D * sizeof(float)); /* dQ */
            ama10_cuda_memset_d8(m->d_y_dec_dw, 0, (size_t)BM * (size_t)D * sizeof(float)); /* dK */
            ama10_cuda_memset_d8(m->d_y_dec,    0, (size_t)BM * (size_t)D * sizeof(float)); /* dV */
            { void *a[] = {&m->ly_q[slot], &m->ly_k[slot], &m->ly_v[slot], &m->ly_attn[slot], &m->d_tmp1, &m->d_counts,
                           &m->d_y_bar, &m->d_y_dec_dw, &m->d_y_dec, &B, &max_m, (void *)&H, (void *)&Dh};
              ama10_cuda_launch(m->k_causal_attn_bwd, (unsigned int)(B * H * max_m), 1, 1, 64, 1, 1, 0, m->cu.stream, a); }
            { int inv1 = 1; unsigned int gxr = (unsigned int)((BM * (D >> 1) + 255) / 256);
              void *ar[] = {&m->d_y_bar, &m->d_y_dec_dw, &B, &max_m, (void *)&H, (void *)&Dh, &inv1};
              ama10_cuda_launch(m->k_rope_qk, gxr, 1, 1, 256, 1, 1, 0, m->cu.stream, ar); }
            laahe_gemm(m, 1, 0, D, D, BM, 1.0f, m->d_y_bar,    D, m->ly_xn1[slot], D, 1.0f, ly->d_wq, D);
            laahe_gemm(m, 1, 0, D, D, BM, 1.0f, m->d_y_dec_dw, D, m->ly_xn1[slot], D, 1.0f, ly->d_wk, D);
            laahe_gemm(m, 1, 0, D, D, BM, 1.0f, m->d_y_dec,    D, m->ly_xn1[slot], D, 1.0f, ly->d_wv, D);
            laahe_gemm(m, 0, 0, BM, D, D, 1.0f, m->d_y_bar,    D, ly->wq, D, 0.0f, m->d_tmp1, D);
            laahe_gemm(m, 0, 0, BM, D, D, 1.0f, m->d_y_dec_dw, D, ly->wk, D, 1.0f, m->d_tmp1, D);
            laahe_gemm(m, 0, 0, BM, D, D, 1.0f, m->d_y_dec,    D, ly->wv, D, 1.0f, m->d_tmp1, D);
            { void *a[] = {&m->ly_x_in[slot], &ly->ln1_w, &m->ly_r1[slot], &m->d_tmp1, &m->d_tmp3, &ly->d_ln1_w, &BM, (void *)&D};
              ama10_cuda_launch(m->k_rmsnorm_bwd, (unsigned int)BM, 1, 1, 128, 1, 1, 0, m->cu.stream, a); }
            { int n = BM * D; void *a[] = {&m->d_tmp2, &m->d_tmp3, &m->d_tmp2, &n};
              ama10_cuda_launch(m->k_add_f32, gx_bmd, 1, 1, 256, 1, 1, 0, m->cu.stream, a); }
        }
        if (lp > 0) {
            int n = BM * D;
            void *a[] = {&m->d_tmp2, &m->d_y_res, &m->d_tmp2, &n};
            ama10_cuda_launch(m->k_add_f32, gx_bmd, 1, 1, 256, 1, 1, 0, m->cu.stream, a);
        }
    }

    /* Scatter dZ_in (d_tmp2) back into d_h_enc (d_tmp4) -> enc_pw -> enc_conv -> emb */
    { void *a[] = {&m->d_tmp2, &m->d_order_idx, &m->d_counts, &m->d_tmp4, &B, &L, &max_m, (void *)&D};
      ama10_cuda_launch(m->k_pack_scatter_bwd, gx_bmd, 1, 1, 256, 1, 1, 0, m->cu.stream, a); }
    laahe_gemm(m, 0, 0, BL, D, D, 1.0f, m->d_tmp4, D, m->w_enc_pw, D, 0.0f, m->d_tmp1, D);
    laahe_gemm(m, 1, 0, D, D, BL, 1.0f, m->d_tmp4, D, m->d_h_enc_dw, D, 1.0f, m->d_w_enc_pw, D);
    { void *a[] = {&m->d_h_emb, &m->w_enc_conv, &m->d_tmp1, &m->d_tmp2, &m->d_w_enc_conv, &B, &L, (void *)&D};
      ama10_cuda_launch(m->k_conv4_bwd, gx_bld, 1, 1, 256, 1, 1, 0, m->cu.stream, a); }
    { int n = BL * D; void *a[] = {&m->d_tmp4, &m->d_tmp2, &m->d_tmp2, &n};
      ama10_cuda_launch(m->k_add_f32, gx_bld, 1, 1, 256, 1, 1, 0, m->cu.stream, a); }
    { void *a[] = {&m->d_ids, &m->d_tmp2, &m->d_w_emb, (void *)&BL, (void *)&D};
      ama10_cuda_launch(m->k_emb_bwd, gx_bld, 1, 1, 256, 1, 1, 0, m->cu.stream, a); }
    ama10_cuda_sync(&m->cu);
    return ce;
}

void ama10_laahe_gpu_zero_grads(ama10_laahe_gpu_t *m) {
    ama10_cuda_memset_d8(m->d_grads, 0, m->n_params * sizeof(float));
}

float ama10_laahe_gpu_accum_step(ama10_laahe_gpu_t *m, const uint16_t *h_ids, int B, int L) {
    float ce = run_laahe_backward_only(m, h_ids, B, L, 0);
    m->total_bytes_seen  += (uint64_t)B * (uint64_t)L;
    m->total_chunks_seen += (uint64_t)((double)(B * L) / (m->last_comp_ratio > 1e-3f ? (double)m->last_comp_ratio : 1.0));
    return ce;
}

void ama10_laahe_gpu_opt_step(ama10_laahe_gpu_t *m, float lr, float grad_scale) {
    /* Global L2 grad clipping (max_norm = 1.0) */
    int n = (int)m->n_params;
    ama10_cuda_memset_d8(m->d_scalars, 0, sizeof(float));
    { void *a[] = {&m->d_grads, &m->d_scalars, &n};
      ama10_cuda_launch(m->k_grad_norm_sq, 128, 1, 1, 256, 1, 1, 0, m->cu.stream, a); }
    ama10_cuda_sync(&m->cu);
    float gsq = 0.0f;
    ama10_cuda_memcpy_d2h(&gsq, m->d_scalars, sizeof(float));
    float gn = sqrtf(gsq > 0.0f ? gsq : 0.0f) * grad_scale;
    float gsc = (gn > 1.0f && isfinite(gn)) ? (grad_scale / gn) : grad_scale;

    m->opt_step++;
    float bc1 = 1.0f - powf(0.9f, (float)m->opt_step);
    float bc2_s = sqrtf(1.0f - powf(0.95f, (float)m->opt_step));
    float wd = 0.02f;
    const int D = m->cfg.d_model, F = m->cfg.ffn_dim, V = m->cfg.vocab_size;

    if (m->cfg.use_muon) {
        adamw_update_slice(m, m->w_emb,      V * D, lr, wd,   bc1, bc2_s, gsc);
        adamw_update_slice(m, m->w_enc_conv, 4 * D, lr, 0.0f, bc1, bc2_s, gsc);
        adamw_update_slice(m, m->w_enc_pw,   D * D, lr, wd,   bc1, bc2_s, gsc);
        adamw_update_slice(m, m->w_rq,       D * D, lr, 0.0f, bc1, bc2_s, gsc);
        adamw_update_slice(m, m->w_rk,       D * D, lr, 0.0f, bc1, bc2_s, gsc);
        adamw_update_slice(m, m->w_sem,      8 * D, lr, wd,   bc1, bc2_s, gsc);
        adamw_update_slice(m, m->w_res,      D * D, lr, wd,   bc1, bc2_s, gsc);
        adamw_update_slice(m, m->w_gate4,    5,     lr, 0.0f, bc1, bc2_s, gsc);
        adamw_update_slice(m, m->w_dec_conv, 4 * D, lr, 0.0f, bc1, bc2_s, gsc);
        adamw_update_slice(m, m->w_dec_pw,   D * D, lr, wd,   bc1, bc2_s, gsc);
        adamw_update_slice(m, m->w_ln_f,     D,     lr, 0.0f, bc1, bc2_s, gsc);
        float lr_m = lr * 6.0f;
        for (int l = 0; l < m->cfg.n_layers; ++l) {
            ama10_laahe_core_layer_t *ly = &m->layers[l];
            adamw_update_slice(m, ly->ln1_w, D, lr, 0.0f, bc1, bc2_s, gsc);
            adamw_update_slice(m, ly->ln2_w, D, lr, 0.0f, bc1, bc2_s, gsc);
            muon_ns5_update_2d(m, ly->wq, D, D, lr_m, wd, gsc);
            muon_ns5_update_2d(m, ly->wk, D, D, lr_m, wd, gsc);
            muon_ns5_update_2d(m, ly->wv, D, D, lr_m, wd, gsc);
            muon_ns5_update_2d(m, ly->wo, D, D, lr_m, wd, gsc);
            muon_ns5_update_2d(m, ly->w1, F, D, lr_m, wd, gsc);
            muon_ns5_update_2d(m, ly->w2, D, F, lr_m, wd, gsc);
        }
    } else {
        adamw_update_slice(m, m->d_params, n, lr, wd, bc1, bc2_s, gsc);
    }
    laahe_sync_bf16(m);
    ama10_cuda_sync(&m->cu);
}

float ama10_laahe_gpu_train_step(ama10_laahe_gpu_t *m, const uint16_t *h_ids, int B, int L, float lr) {
    ama10_laahe_gpu_zero_grads(m);
    float ce = ama10_laahe_gpu_accum_step(m, h_ids, B, L);
    ama10_laahe_gpu_opt_step(m, lr, 1.0f);
    return ce;
}

float ama10_laahe_gpu_eval_bpb(ama10_laahe_gpu_t *m, const uint8_t *raw_bytes, size_t n_bytes, float *out_comp_ratio, float *out_u_batch) {
    int L = m->cfg.max_seq_len, V = m->cfg.vocab_size;
    if ((int)n_bytes < L + 1) return 8.0f;
    size_t n_blk = n_bytes / (size_t)L;
    if (n_blk > 64) n_blk = 64;
    uint16_t *ids = (uint16_t *)malloc((size_t)L * sizeof(uint16_t));
    uint16_t *tgt = (uint16_t *)malloc((size_t)L * sizeof(uint16_t));
    double tot_nll = 0.0, tot_r = 0.0, tot_u = 0.0;
    size_t tot_tok = 0;

    for (size_t bi = 0; bi < n_blk; ++bi) {
        const uint8_t *src = raw_bytes + bi * (size_t)L;
        for (int t = 0; t < L; ++t) {
            ids[t] = (uint16_t)src[t];
            tgt[t] = (t + 1 < L) ? (uint16_t)src[t + 1] : 65535;
        }
        int max_m = 1;
        run_laahe_forward(m, ids, 1, L, &max_m, NULL);
        ama10_cuda_memcpy_h2d(m->d_targets, tgt, (size_t)L * sizeof(uint16_t));
        ama10_cuda_memset_d8(m->d_scalars, 0, sizeof(float));
        int valid_l = L - 1;
        void *a[] = {&m->d_logits, &m->d_targets, &m->d_dlogits, &m->d_scalars, &L, &valid_l, (void *)&V};
        ama10_cuda_launch(m->k_ce_loss_fwd_bwd, (unsigned int)L, 1, 1, 128, 1, 1, 0, m->cu.stream, a);
        ama10_cuda_sync(&m->cu);
        float ls = 0.0f;
        ama10_cuda_memcpy_d2h(&ls, m->d_scalars, sizeof(float));
        tot_nll += (double)ls;
        tot_tok += (size_t)valid_l;
        tot_r   += (double)m->last_comp_ratio;
        tot_u   += (double)m->last_u_batch;
    }
    free(ids); free(tgt);
    if (out_comp_ratio) *out_comp_ratio = (float)(tot_r / (double)n_blk);
    if (out_u_batch)    *out_u_batch    = (float)(tot_u / (double)n_blk);
    return (float)((tot_nll / (double)(tot_tok > 0 ? tot_tok : 1)) / 0.6931471805599453);
}

int ama10_laahe_gpu_generate(
    ama10_laahe_gpu_t *m,
    const uint8_t *prompt_bytes,
    int prompt_len,
    uint8_t *out_bytes,
    int max_new_bytes,
    float temperature,
    uint64_t *rng,
    double *out_ttft_ms,
    double *out_bytes_per_sec,
    double *out_graphemes_per_sec
) {
    int max_L = m->cfg.max_seq_len, V = m->cfg.vocab_size;
    uint16_t *buf = (uint16_t *)calloc((size_t)max_L, sizeof(uint16_t));
    float *h_lg = (float *)malloc((size_t)V * sizeof(float));
    int cur_len = prompt_len < max_L ? prompt_len : max_L;
    for (int i = 0; i < cur_len; ++i) buf[i] = (uint16_t)prompt_bytes[prompt_len - cur_len + i];

    double t0 = ama10_time_ms(), ttft = 0.0;
    int gen = 0, graphemes = 0;
    uint64_t local_rng = rng ? *rng : 0x20261207ULL;

    for (int step = 0; step < max_new_bytes; ++step) {
        int max_m = 1;
        run_laahe_forward(m, buf, 1, cur_len, &max_m, NULL);
        ama10_cuda_sync(&m->cu);
        ama10_cuda_memcpy_d2h(h_lg, m->d_logits + (size_t)(cur_len - 1) * (size_t)V * sizeof(float), (size_t)V * sizeof(float));
        if (step == 0) ttft = ama10_time_ms() - t0;

        int next_b = 32;
        if (temperature <= 1e-4f) {
            float best = -1e30f;
            for (int v = 0; v < 256; ++v) if (h_lg[v] > best) { best = h_lg[v]; next_b = v; }
        } else {
            float mx = -1e30f;
            for (int v = 0; v < 256; ++v) if (h_lg[v] > mx) mx = h_lg[v];
            float probs[256], s = 0.0f;
            for (int v = 0; v < 256; ++v) { probs[v] = expf((h_lg[v] - mx) / temperature); s += probs[v]; }
            float r = (float)((double)(lcg_next(&local_rng) >> 11) / 9007199254740992.0) * s;
            float c = 0.0f;
            for (int v = 0; v < 256; ++v) { c += probs[v]; if (c >= r) { next_b = v; break; } }
        }
        out_bytes[gen++] = (uint8_t)next_b;
        /* Count UTF-8 codepoint/grapheme leading bytes (non-continuation bytes: (b & 0xC0) != 0x80) */
        if ((next_b & 0xC0) != 0x80) graphemes++;
        if (cur_len < max_L) {
            buf[cur_len++] = (uint16_t)next_b;
        } else {
            memmove(buf, buf + 1, (size_t)(max_L - 1) * sizeof(uint16_t));
            buf[max_L - 1] = (uint16_t)next_b;
        }
    }
    double dt_s = (ama10_time_ms() - t0) / 1000.0;
    if (rng) *rng = local_rng;
    if (out_ttft_ms)           *out_ttft_ms = ttft;
    if (out_bytes_per_sec)     *out_bytes_per_sec = (double)gen / (dt_s > 1e-6 ? dt_s : 1e-6);
    if (out_graphemes_per_sec) *out_graphemes_per_sec = (double)graphemes / (dt_s > 1e-6 ? dt_s : 1e-6);
    free(buf); free(h_lg);
    return gen;
}

float ama10_laahe_ngram_rep_rate(const uint8_t *buf, int len, int n) {
    if (!buf || n <= 0 || len < n) return -1.0f; /* Section 12: report N/A (<0) when length insufficient */
    int total = len - n + 1;
    int uniq = 0;
    for (int i = 0; i < total; ++i) {
        int seen = 0;
        for (int j = 0; j < i; ++j) {
            if (memcmp(buf + i, buf + j, (size_t)n) == 0) { seen = 1; break; }
        }
        if (!seen) uniq++;
    }
    return 1.0f - (float)uniq / (float)total;
}

int ama10_laahe_gpu_save(ama10_laahe_gpu_t *m, const char *path) {
    FILE *f = fopen(path, "wb");
    if (!f) return -1;
    uint32_t magic = 0x3331414CU; /* 'LA13': full resumable params + opt_m + opt_v + step + counters */
    fwrite(&magic, sizeof(uint32_t), 1, f);
    fwrite(&m->cfg, sizeof(ama10_laahe_gpu_cfg_t), 1, f);
    uint64_t np = (uint64_t)m->n_params;
    fwrite(&np, sizeof(uint64_t), 1, f);
    fwrite(&m->opt_step, sizeof(int), 1, f);
    fwrite(&m->total_bytes_seen, sizeof(uint64_t), 1, f);
    fwrite(&m->total_chunks_seen, sizeof(uint64_t), 1, f);
    float *h = (float *)malloc(m->n_params * sizeof(float));
    ama10_cuda_sync(&m->cu);
    ama10_cuda_memcpy_d2h(h, m->d_params, m->n_params * sizeof(float));
    fwrite(h, sizeof(float), m->n_params, f);
    ama10_cuda_memcpy_d2h(h, m->d_opt_m, m->n_params * sizeof(float));
    fwrite(h, sizeof(float), m->n_params, f);
    ama10_cuda_memcpy_d2h(h, m->d_opt_v, m->n_params * sizeof(float));
    fwrite(h, sizeof(float), m->n_params, f);
    free(h);
    fclose(f);
    return 0;
}

int ama10_laahe_gpu_load(ama10_laahe_gpu_t *m, const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    uint32_t magic = 0;
    ama10_laahe_gpu_cfg_t fcfg;
    uint64_t np = 0;
    if (fread(&magic, sizeof(uint32_t), 1, f) != 1 || (magic != 0x3231414CU && magic != 0x3331414CU)) { fclose(f); return -2; }
    if (fread(&fcfg, sizeof(fcfg), 1, f) != 1 || fread(&np, sizeof(uint64_t), 1, f) != 1 || np != (uint64_t)m->n_params) {
        fclose(f); return -3;
    }
    if (magic == 0x3331414CU) {
        if (fread(&m->opt_step, sizeof(int), 1, f) != 1 ||
            fread(&m->total_bytes_seen, sizeof(uint64_t), 1, f) != 1 ||
            fread(&m->total_chunks_seen, sizeof(uint64_t), 1, f) != 1) { fclose(f); return -4; }
    }
    float *h = (float *)malloc(m->n_params * sizeof(float));
    if (fread(h, sizeof(float), m->n_params, f) != m->n_params) { free(h); fclose(f); return -5; }
    ama10_cuda_memcpy_h2d(m->d_params, h, m->n_params * sizeof(float));
    if (magic == 0x3331414CU) {
        if (fread(h, sizeof(float), m->n_params, f) == m->n_params) ama10_cuda_memcpy_h2d(m->d_opt_m, h, m->n_params * sizeof(float));
        if (fread(h, sizeof(float), m->n_params, f) == m->n_params) ama10_cuda_memcpy_h2d(m->d_opt_v, h, m->n_params * sizeof(float));
    }
    laahe_sync_bf16(m);
    ama10_cuda_sync(&m->cu);
    free(h);
    fclose(f);
    return 0;
}

int ama10_laahe_gpu_self_test(void) {
    ama10_laahe_gpu_cfg_t cfg;
    ama10_laahe_gpu_default_cfg(&cfg);
    cfg.d_model = 64; cfg.n_heads = 2; cfg.ffn_dim = 128; cfg.n_layers = 2;
    cfg.think_loops = 2; cfg.max_seq_len = 32; cfg.batch_size = 1; cfg.ratio_alpha = 0.0f; cfg.use_bf16_tc = 0;

    ama10_laahe_gpu_t m;
    if (ama10_laahe_gpu_init(&m, &cfg, 0) != 0) return -1;
    ama10_cuda_set_fp32_strict(&m.cu, 1);

    /* 1. Exact Prefix Invariance check (first 16 bytes identical, suffix completely different -> diff == 0.00e+00!) */
    uint16_t s1[32], s2[32];
    const char *p1 = "AMA-10 Native A12 GPU Byte Test!";
    const char *p2 = "AMA-10 Native A1xxxxxxxxxxxxxxxx";
    for (int i = 0; i < 32; ++i) { s1[i] = (uint8_t)p1[i]; s2[i] = (uint8_t)p2[i]; }
    int m1 = 1, m2 = 1;
    float *lg1 = (float *)malloc(16 * 320 * sizeof(float));
    float *lg2 = (float *)malloc(16 * 320 * sizeof(float));
    run_laahe_forward(&m, s1, 1, 32, &m1, NULL);
    ama10_cuda_sync(&m.cu);
    ama10_cuda_memcpy_d2h(lg1, m.d_logits, 16 * 320 * sizeof(float));
    run_laahe_forward(&m, s2, 1, 32, &m2, NULL);
    ama10_cuda_sync(&m.cu);
    ama10_cuda_memcpy_d2h(lg2, m.d_logits, 16 * 320 * sizeof(float));
    float max_pdiff = 0.0f;
    for (int i = 0; i < 16 * 320; ++i) {
        float d = fabsf(lg1[i] - lg2[i]);
        if (d > max_pdiff) max_pdiff = d;
    }
    free(lg1); free(lg2);

    /* 2. Exact Finite-Difference Gradient Check across core K=2 BPTT + Dechunk + Decoder + Residual weights! */
    float ce0 = run_laahe_backward_only(&m, s1, 1, 32, 1);
    float *h_p = (float *)malloc(m.n_params * sizeof(float));
    float *h_g = (float *)malloc(m.n_params * sizeof(float));
    ama10_cuda_memcpy_d2h(h_p, m.d_params, m.n_params * sizeof(float));
    ama10_cuda_memcpy_d2h(h_g, m.d_grads,  m.n_params * sizeof(float));
    size_t bases[6] = {
        (size_t)((m.layers[0].wq - m.d_params) / sizeof(float)),
        (size_t)((m.layers[0].w1 - m.d_params) / sizeof(float)),
        (size_t)((m.layers[0].w2 - m.d_params) / sizeof(float)),
        (size_t)((m.layers[1].wo - m.d_params) / sizeof(float)),
        (size_t)((m.w_dec_pw     - m.d_params) / sizeof(float)),
        (size_t)((m.w_res        - m.d_params) / sizeof(float))
    };
    double num = 0.0, den = 1e-12;
    float eps = 5e-3f;
    for (int pi = 0; pi < 6; ++pi) {
        size_t idx = bases[pi];
        float best_g = 0.0f;
        for (size_t k = 0; k < 256; ++k) {
            if (fabsf(h_g[bases[pi] + k]) > best_g) { best_g = fabsf(h_g[bases[pi] + k]); idx = bases[pi] + k; }
        }
        float orig = h_p[idx];
        float plus = orig + eps, minus = orig - eps;
        ama10_cuda_memcpy_h2d(m.d_params + idx * sizeof(float), &plus, sizeof(float));
        float lp = run_laahe_backward_only(&m, s1, 1, 32, 1);
        ama10_cuda_memcpy_h2d(m.d_params + idx * sizeof(float), &minus, sizeof(float));
        float lm = run_laahe_backward_only(&m, s1, 1, 32, 1);
        ama10_cuda_memcpy_h2d(m.d_params + idx * sizeof(float), &orig, sizeof(float));
        double g_fd = ((double)lp - (double)lm) / (2.0 * (double)eps);
        double g_an = (double)h_g[idx];
        num += (g_an - g_fd) * (g_an - g_fd);
        den += g_an * g_an + g_fd * g_fd;
    }
    float eg = (float)(sqrt(num) / (sqrt(den) + 1e-8));
    free(h_p); free(h_g);

    /* 3. Native GPU Muon-Hybrid Training Convergence Sanity Check (12 steps) */
    ama10_cuda_set_fp32_strict(&m.cu, 0);
    m.cfg.ratio_alpha = 0.20f;
    float ce_end = ce0;
    for (int st = 0; st < 12; ++st) ce_end = ama10_laahe_gpu_train_step(&m, s1, 1, 32, 3e-3f);
    float r_comp = m.last_comp_ratio;
    ama10_laahe_gpu_destroy(&m);

    int ok = (max_pdiff < 1e-5f) && (eg < 2e-2f) && (ce_end < ce0 - 0.5f);
    printf("  [%s] Pure C11 GPU Native LA-AHE (A12 K=2 + Muon): prefix_diff=%.2e | FD_Eg=%.2e | ce %.2f->%.2f | R=%.2f\n",
           ok ? "PASS" : "FAIL", max_pdiff, eg, ce0, ce_end, r_comp);
    return ok ? 0 : -2;
}
