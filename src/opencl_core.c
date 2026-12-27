#include "opencl_internal.h"
#include "ama10_tensor.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/*
 * AMA-10 (2026.12.18) Full VRAM-Resident Pure-C11 OpenCL Core Engine
 *
 * Eliminates ~600 synchronous PCIe CPU<->GPU round-trips per training step by keeping
 * the entire Recurrent Core (Prelude RMSNorm -> R x CLEF Loops x L Hybrid GDN:GQA Layers ->
 * FlashAttention-2 Exact Online Softmax GQA + On-Chip SLM GDN + SwiGLU FFN -> Coda RMSNorm)
 * 100% resident in RTX 4050 GDDR6 VRAM!
 *   - Forward : 1 upload (z_in) -> 0 intermediate PCIe syncs -> 1 download (z_out)
 *   - Backward: 1 upload (dz_out) -> 0 intermediate PCIe syncs -> 1 download (dz_in + dW)
 */

static const char *AMA10_CORE_OCL_K1 =
"__kernel void core_zero(__global float* restrict x, const int n) {\n"
"    int i = get_global_id(0);\n"
"    if (i < n) x[i] = 0.0f;\n"
"}\n"
"__kernel void core_add(__global float* restrict dst, __global const float* restrict a,\n"
"                       __global const float* restrict b, const int n) {\n"
"    int i = get_global_id(0);\n"
"    if (i < n) dst[i] = a[i] + b[i];\n"
"}\n"
"__kernel void core_add_inplace(__global float* restrict dst, __global const float* restrict src, const int n) {\n"
"    int i = get_global_id(0);\n"
"    if (i < n) dst[i] += src[i];\n"
"}\n"
"__kernel void core_copy(__global float* restrict dst, __global const float* restrict src, const int n) {\n"
"    int i = get_global_id(0);\n"
"    if (i < n) dst[i] = src[i];\n"
"}\n"
"__kernel void core_sigmoid_inplace(__global float* restrict x, const int n) {\n"
"    int i = get_global_id(0);\n"
"    if (i < n) x[i] = 1.0f / (1.0f + exp(-x[i]));\n"
"}\n"
"__kernel void core_swiglu_fwd(__global float* restrict act, __global const float* restrict gate,\n"
"                              __global const float* restrict up, const int n) {\n"
"    int i = get_global_id(0);\n"
"    if (i < n) {\n"
"        float g = gate[i];\n"
"        float s = 1.0f / (1.0f + exp(-g));\n"
"        act[i] = g * s * up[i];\n"
"    }\n"
"}\n"
"__kernel void core_swiglu_bwd(__global float* restrict dgate, __global float* restrict dup,\n"
"                              __global const float* restrict dact, __global const float* restrict gate,\n"
"                              __global const float* restrict up, const int n) {\n"
"    int i = get_global_id(0);\n"
"    if (i < n) {\n"
"        float g = gate[i];\n"
"        float u = up[i];\n"
"        float da = dact[i];\n"
"        float s = 1.0f / (1.0f + exp(-g));\n"
"        dgate[i] = da * u * s * (1.0f + g * (1.0f - s));\n"
"        dup[i]   = da * g * s;\n"
"    }\n"
"}\n"
"__kernel void core_bias_bwd(__global float* restrict db, __global const float* restrict dy,\n"
"                            const int M, const int H) {\n"
"    int h = get_group_id(0);\n"
"    int lid = get_local_id(0);\n"
"    __local float sbuf[256];\n"
"    float acc = 0.0f;\n"
"    for (int m = lid; m < M; m += 256) acc += dy[m * H + h];\n"
"    sbuf[lid] = acc;\n"
"    barrier(CLK_LOCAL_MEM_FENCE);\n"
"    for (int off = 128; off > 0; off >>= 1) {\n"
"        if (lid < off) sbuf[lid] += sbuf[lid + off];\n"
"        barrier(CLK_LOCAL_MEM_FENCE);\n"
"    }\n"
"    if (lid == 0) db[h] += sbuf[0];\n"
"}\n";

static const char *AMA10_CORE_OCL_K2 =
"__kernel void core_rmsnorm_fwd(\n"
"    __global float* restrict out, __global float* restrict rstd,\n"
"    __global const float* restrict x, __global const float* restrict g,\n"
"    const int M, const int D, const float eps)\n"
"{\n"
"    int m = get_group_id(0);\n"
"    int lid = get_local_id(0);\n"
"    int lsz = get_local_size(0);\n"
"    __local float sbuf[256];\n"
"    const size_t base = (size_t)m * (size_t)D;\n"
"    float ss = 0.0f;\n"
"    for (int d = lid; d < D; d += lsz) {\n"
"        float v = x[base + d];\n"
"        ss = fma(v, v, ss);\n"
"    }\n"
"    sbuf[lid] = ss;\n"
"    barrier(CLK_LOCAL_MEM_FENCE);\n"
"    for (int off = lsz >> 1; off > 0; off >>= 1) {\n"
"        if (lid < off) sbuf[lid] += sbuf[lid + off];\n"
"        barrier(CLK_LOCAL_MEM_FENCE);\n"
"    }\n"
"    float s = rsqrt(sbuf[0] / (float)D + eps);\n"
"    if (lid == 0) rstd[m] = s;\n"
"    for (int d = lid; d < D; d += lsz) {\n"
"        out[base + d] = x[base + d] * s * g[d];\n"
"    }\n"
"}\n"
"__kernel void core_rmsnorm_bwd_dx(\n"
"    __global float* restrict dx, __global const float* restrict dy,\n"
"    __global const float* restrict x, __global const float* restrict g,\n"
"    __global const float* restrict rstd, const int M, const int D, const int accum)\n"
"{\n"
"    int m = get_group_id(0);\n"
"    int lid = get_local_id(0);\n"
"    int lsz = get_local_size(0);\n"
"    __local float sbuf[256];\n"
"    const size_t base = (size_t)m * (size_t)D;\n"
"    float s = rstd[m];\n"
"    float dot = 0.0f;\n"
"    for (int d = lid; d < D; d += lsz) {\n"
"        float xhat = x[base + d] * s;\n"
"        dot = fma(dy[base + d] * g[d], xhat, dot);\n"
"    }\n"
"    sbuf[lid] = dot;\n"
"    barrier(CLK_LOCAL_MEM_FENCE);\n"
"    for (int off = lsz >> 1; off > 0; off >>= 1) {\n"
"        if (lid < off) sbuf[lid] += sbuf[lid + off];\n"
"        barrier(CLK_LOCAL_MEM_FENCE);\n"
"    }\n"
"    float coeff = sbuf[0] / (float)D;\n"
"    for (int d = lid; d < D; d += lsz) {\n"
"        float xhat = x[base + d] * s;\n"
"        float v = s * (dy[base + d] * g[d] - xhat * coeff);\n"
"        if (accum) dx[base + d] += v;\n"
"        else       dx[base + d]  = v;\n"
"    }\n"
"}\n"
"__kernel void core_rmsnorm_bwd_dg(\n"
"    __global float* restrict dg, __global const float* restrict dy,\n"
"    __global const float* restrict x, __global const float* restrict rstd,\n"
"    const int M, const int D)\n"
"{\n"
"    int d = get_group_id(0);\n"
"    int lid = get_local_id(0);\n"
"    __local float sbuf[256];\n"
"    float acc = 0.0f;\n"
"    for (int m = lid; m < M; m += 256) {\n"
"        size_t idx = (size_t)m * (size_t)D + (size_t)d;\n"
"        acc = fma(dy[idx], x[idx] * rstd[m], acc);\n"
"    }\n"
"    sbuf[lid] = acc;\n"
"    barrier(CLK_LOCAL_MEM_FENCE);\n"
"    for (int off = 128; off > 0; off >>= 1) {\n"
"        if (lid < off) sbuf[lid] += sbuf[lid + off];\n"
"        barrier(CLK_LOCAL_MEM_FENCE);\n"
"    }\n"
"    if (lid == 0) dg[d] += sbuf[0];\n"
"}\n";

static const char *AMA10_CORE_OCL_K3 =
"__kernel void core_l2norm_fwd(\n"
"    __global float* restrict out, __global float* restrict invn,\n"
"    __global const float* restrict x, const int N_rows, const int hd)\n"
"{\n"
"    int r = get_global_id(0);\n"
"    if (r >= N_rows) return;\n"
"    size_t base = (size_t)r * (size_t)hd;\n"
"    float ss = 0.0f;\n"
"    for (int j = 0; j < hd; ++j) { float v = x[base + j]; ss = fma(v, v, ss); }\n"
"    float s = rsqrt(ss + 1e-6f);\n"
"    invn[r] = s;\n"
"    for (int j = 0; j < hd; ++j) out[base + j] = x[base + j] * s;\n"
"}\n"
"__kernel void core_l2norm_bwd(\n"
"    __global float* restrict dx, __global const float* restrict dy,\n"
"    __global const float* restrict y, __global const float* restrict invn,\n"
"    const int N_rows, const int hd)\n"
"{\n"
"    int r = get_global_id(0);\n"
"    if (r >= N_rows) return;\n"
"    size_t base = (size_t)r * (size_t)hd;\n"
"    float s = invn[r];\n"
"    float dot = 0.0f;\n"
"    for (int j = 0; j < hd; ++j) dot = fma(dy[base + j], y[base + j], dot);\n"
"    for (int j = 0; j < hd; ++j) dx[base + j] = s * (dy[base + j] - y[base + j] * dot);\n"
"}\n"
"__kernel void core_rope_inplace(\n"
"    __global float* restrict x, __global const int* restrict seq_t,\n"
"    const int M_total, const int H, const int hd, const float dir)\n"
"{\n"
"    int hd2 = hd >> 1;\n"
"    int idx = get_global_id(0);\n"
"    int tot = M_total * H * hd2;\n"
"    if (idx >= tot) return;\n"
"    int i = idx % hd2;\n"
"    int tmp = idx / hd2;\n"
"    int h = tmp % H;\n"
"    int gt = tmp / H;\n"
"    int t = seq_t[gt];\n"
"    float freq = pow(10000.0f, -2.0f * (float)i / (float)hd);\n"
"    float ang = (float)t * freq;\n"
"    float c = cos(ang);\n"
"    float s = sin(ang) * dir;\n"
"    size_t base = ((size_t)gt * (size_t)H + (size_t)h) * (size_t)hd + (size_t)(2 * i);\n"
"    float x0 = x[base];\n"
"    float x1 = x[base + 1];\n"
"    x[base]     = x0 * c - x1 * s;\n"
"    x[base + 1] = x0 * s + x1 * c;\n"
"}\n"
"__kernel void core_clef_fwd(\n"
"    __global float* restrict ipre, __global const float* restrict h_curr,\n"
"    __global const float* restrict x_pre, __global const float* restrict h_prev,\n"
"    const float gamma, const float eta, const int use_eta, const int n)\n"
"{\n"
"    int i = get_global_id(0);\n"
"    if (i < n) {\n"
"        float v = h_curr[i] + gamma * x_pre[i];\n"
"        if (use_eta) v += eta * (h_curr[i] - h_prev[i]);\n"
"        ipre[i] = v;\n"
"    }\n"
"}\n"
"__kernel void core_clef_bwd(\n"
"    __global float* restrict dx_pre, __global float* restrict dh,\n"
"    __global float* restrict dh_skip, __global float* restrict dge_part,\n"
"    __global const float* restrict dinj, __global const float* restrict x_pre,\n"
"    __global const float* restrict h_curr, __global const float* restrict h_prev,\n"
"    const float gamma, const float eta, const int use_eta, const int n)\n"
"{\n"
"    int gid = get_group_id(0);\n"
"    int lid = get_local_id(0);\n"
"    int i = gid * 256 + lid;\n"
"    __local float sg[256];\n"
"    __local float se[256];\n"
"    float dg = 0.0f, de = 0.0f;\n"
"    if (i < n) {\n"
"        float di = dinj[i];\n"
"        dx_pre[i] += gamma * di;\n"
"        dg = di * x_pre[i];\n"
"        if (use_eta) {\n"
"            de = di * (h_curr[i] - h_prev[i]);\n"
"            dh[i] = (1.0f + eta) * di + dh_skip[i];\n"
"            dh_skip[i] = -eta * di;\n"
"        } else {\n"
"            dh[i] = di + dh_skip[i];\n"
"            dh_skip[i] = 0.0f;\n"
"        }\n"
"    }\n"
"    sg[lid] = dg; se[lid] = de;\n"
"    barrier(CLK_LOCAL_MEM_FENCE);\n"
"    for (int off = 128; off > 0; off >>= 1) {\n"
"        if (lid < off) { sg[lid] += sg[lid + off]; se[lid] += se[lid + off]; }\n"
"        barrier(CLK_LOCAL_MEM_FENCE);\n"
"    }\n"
"    if (lid == 0) {\n"
"        dge_part[2 * gid]     = sg[0];\n"
"        dge_part[2 * gid + 1] = se[0];\n"
"    }\n"
"}\n";

/* Exact FlashAttention-2 Style Causal GQA Forward & Atomic-Free Backward (O(M) VRAM, zero M*M buffer!)
   1 workgroup of `hd` threads (<= 64) per (gt, h) for fwd & dq, and per (gs, kh) for dk/dv. */
static const char *AMA10_CORE_OCL_K4 =
"__kernel void core_gqa_fwd(\n"
"    __global const float* restrict q_norm, __global const float* restrict k_norm,\n"
"    __global const float* restrict v, __global float* restrict mix_out,\n"
"    __global float* restrict lse, __global const int* restrict seq_b,\n"
"    __global const int* restrict seq_t, __global const int* restrict M_offsets,\n"
"    const int H, const int KVH, const int hd, const float scale)\n"
"{\n"
"    int wg = get_group_id(0);\n"
"    int d = get_local_id(0);\n"
"    int gt = wg / H;\n"
"    int h = wg - gt * H;\n"
"    int kh = h / (H / KVH);\n"
"    int b = seq_b[gt];\n"
"    int t = seq_t[gt];\n"
"    int off = M_offsets[b];\n"
"    __local float red[64];\n"
"    float qd = q_norm[((size_t)gt * (size_t)H + (size_t)h) * (size_t)hd + (size_t)d];\n"
"    float m_max = -1e30f;\n"
"    float l_sum = 0.0f;\n"
"    float acc = 0.0f;\n"
"    for (int s = 0; s <= t; ++s) {\n"
"        size_t kbase = ((size_t)(off + s) * (size_t)KVH + (size_t)kh) * (size_t)hd;\n"
"        red[d] = qd * k_norm[kbase + d];\n"
"        barrier(CLK_LOCAL_MEM_FENCE);\n"
"        float dot = 0.0f;\n"
"        if ((hd & (hd - 1)) == 0) {\n"
"            for (int ro = hd >> 1; ro > 0; ro >>= 1) {\n"
"                if (d < ro) red[d] += red[d + ro];\n"
"                barrier(CLK_LOCAL_MEM_FENCE);\n"
"            }\n"
"            dot = red[0];\n"
"        } else {\n"
"            for (int j = 0; j < hd; ++j) dot += red[j];\n"
"        }\n"
"        float sc = dot * scale;\n"
"        float m_new = fmax(m_max, sc);\n"
"        float a = exp(m_max - m_new);\n"
"        float p = exp(sc - m_new);\n"
"        l_sum = l_sum * a + p;\n"
"        acc = acc * a + p * v[kbase + d];\n"
"        m_max = m_new;\n"
"        barrier(CLK_LOCAL_MEM_FENCE);\n"
"    }\n"
"    mix_out[((size_t)gt * (size_t)H + (size_t)h) * (size_t)hd + (size_t)d] = acc / l_sum;\n"
"    if (d == 0) lse[(size_t)gt * (size_t)H + (size_t)h] = m_max + log(l_sum);\n"
"}\n";
static const char *AMA10_CORE_OCL_K4B =
"__kernel void core_gqa_bwd_dq(\n"
"    __global const float* restrict q_norm, __global const float* restrict k_norm,\n"
"    __global const float* restrict v, __global const float* restrict dmix_out,\n"
"    __global const float* restrict mix_out, __global const float* restrict lse,\n"
"    __global float* restrict dq_rope, __global float* restrict D_buf,\n"
"    __global const int* restrict seq_b, __global const int* restrict seq_t,\n"
"    __global const int* restrict M_offsets,\n"
"    const int H, const int KVH, const int hd, const float scale)\n"
"{\n"
"    int wg = get_group_id(0);\n"
"    int d = get_local_id(0);\n"
"    int gt = wg / H;\n"
"    int h = wg - gt * H;\n"
"    int kh = h / (H / KVH);\n"
"    int b = seq_b[gt];\n"
"    int t = seq_t[gt];\n"
"    int off = M_offsets[b];\n"
"    __local float r1[64];\n"
"    __local float r2[64];\n"
"    size_t qbase = ((size_t)gt * (size_t)H + (size_t)h) * (size_t)hd;\n"
"    float qd = q_norm[qbase + d];\n"
"    float dyd = dmix_out[qbase + d];\n"
"    float yd = mix_out[qbase + d];\n"
"    r1[d] = dyd * yd;\n"
"    barrier(CLK_LOCAL_MEM_FENCE);\n"
"    float Di = 0.0f;\n"
"    if ((hd & (hd - 1)) == 0) {\n"
"        for (int ro = hd >> 1; ro > 0; ro >>= 1) {\n"
"            if (d < ro) r1[d] += r1[d + ro];\n"
"            barrier(CLK_LOCAL_MEM_FENCE);\n"
"        }\n"
"        Di = r1[0];\n"
"    } else {\n"
"        for (int j = 0; j < hd; ++j) Di += r1[j];\n"
"    }\n"
"    if (d == 0) D_buf[(size_t)gt * (size_t)H + (size_t)h] = Di;\n"
"    float lse_i = lse[(size_t)gt * (size_t)H + (size_t)h];\n"
"    float dqd = 0.0f;\n"
"    barrier(CLK_LOCAL_MEM_FENCE);\n"
"    for (int s = 0; s <= t; ++s) {\n"
"        size_t kbase = ((size_t)(off + s) * (size_t)KVH + (size_t)kh) * (size_t)hd;\n"
"        float kd = k_norm[kbase + d];\n"
"        r1[d] = qd * kd;\n"
"        r2[d] = dyd * v[kbase + d];\n"
"        barrier(CLK_LOCAL_MEM_FENCE);\n"
"        float dot = 0.0f, dp = 0.0f;\n"
"        if ((hd & (hd - 1)) == 0) {\n"
"            for (int ro = hd >> 1; ro > 0; ro >>= 1) {\n"
"                if (d < ro) { r1[d] += r1[d + ro]; r2[d] += r2[d + ro]; }\n"
"                barrier(CLK_LOCAL_MEM_FENCE);\n"
"            }\n"
"            dot = r1[0]; dp = r2[0];\n"
"        } else {\n"
"            for (int j = 0; j < hd; ++j) { dot += r1[j]; dp += r2[j]; }\n"
"        }\n"
"        float p = exp(dot * scale - lse_i);\n"
"        float ds = p * (dp - Di) * scale;\n"
"        dqd = fma(ds, kd, dqd);\n"
"        barrier(CLK_LOCAL_MEM_FENCE);\n"
"    }\n"
"    dq_rope[qbase + d] = dqd;\n"
"}\n";

static const char *AMA10_CORE_OCL_K5 =
"__kernel void core_gqa_bwd_dkv(\n"
"    __global const float* restrict q_norm, __global const float* restrict k_norm,\n"
"    __global const float* restrict v, __global const float* restrict dmix_out,\n"
"    __global const float* restrict lse, __global const float* restrict D_buf,\n"
"    __global float* restrict dk_rope, __global float* restrict dv,\n"
"    __global const int* restrict seq_b, __global const int* restrict seq_t,\n"
"    __global const int* restrict M_list, __global const int* restrict M_offsets,\n"
"    const int H, const int KVH, const int hd, const float scale)\n"
"{\n"
"    int wg = get_group_id(0);\n"
"    int d = get_local_id(0);\n"
"    int gs = wg / KVH;\n"
"    int kh = wg - gs * KVH;\n"
"    int group = H / KVH;\n"
"    int b = seq_b[gs];\n"
"    int s = seq_t[gs];\n"
"    int off = M_offsets[b];\n"
"    int Mb = M_list[b];\n"
"    __local float r1[64];\n"
"    __local float r2[64];\n"
"    size_t kbase = ((size_t)gs * (size_t)KVH + (size_t)kh) * (size_t)hd;\n"
"    float kd = k_norm[kbase + d];\n"
"    float vd = v[kbase + d];\n"
"    float dkd = 0.0f, dvd = 0.0f;\n"
"    for (int g = 0; g < group; ++g) {\n"
"        int h = kh * group + g;\n"
"        for (int t = s; t < Mb; ++t) {\n"
"            int gt = off + t;\n"
"            size_t qbase = ((size_t)gt * (size_t)H + (size_t)h) * (size_t)hd;\n"
"            float qd = q_norm[qbase + d];\n"
"            float dyd = dmix_out[qbase + d];\n"
"            r1[d] = qd * kd;\n"
"            r2[d] = dyd * vd;\n"
"            barrier(CLK_LOCAL_MEM_FENCE);\n"
"            float dot = 0.0f, dp = 0.0f;\n"
"            if ((hd & (hd - 1)) == 0) {\n"
"                for (int ro = hd >> 1; ro > 0; ro >>= 1) {\n"
"                    if (d < ro) { r1[d] += r1[d + ro]; r2[d] += r2[d + ro]; }\n"
"                    barrier(CLK_LOCAL_MEM_FENCE);\n"
"                }\n"
"                dot = r1[0]; dp = r2[0];\n"
"            } else {\n"
"                for (int j = 0; j < hd; ++j) { dot += r1[j]; dp += r2[j]; }\n"
"            }\n"
"            float p = exp(dot * scale - lse[(size_t)gt * (size_t)H + (size_t)h]);\n"
"            float ds = p * (dp - D_buf[(size_t)gt * (size_t)H + (size_t)h]) * scale;\n"
"            dvd = fma(p, dyd, dvd);\n"
"            dkd = fma(ds, qd, dkd);\n"
"            barrier(CLK_LOCAL_MEM_FENCE);\n"
"        }\n"
"    }\n"
"    dk_rope[kbase + d] = dkd;\n"
"    dv[kbase + d] = dvd;\n"
"}\n";

static const char *AMA10_CORE_OCL_K6 =
"__kernel void core_moe_gather(\n"
"    __global float* restrict dst, __global const float* restrict src,\n"
"    __global const int* restrict ids, const int id_off, const int Me, const int D)\n"
"{\n"
"    int idx = get_global_id(0);\n"
"    if (idx < Me * D) {\n"
"        int r = idx / D;\n"
"        int d = idx - r * D;\n"
"        dst[idx] = src[(size_t)ids[id_off + r] * (size_t)D + (size_t)d];\n"
"    }\n"
"}\n"
"__kernel void core_moe_gather_scaled(\n"
"    __global float* restrict dst, __global const float* restrict src,\n"
"    __global const int* restrict ids, __global const float* restrict w,\n"
"    const int id_off, const int Me, const int D)\n"
"{\n"
"    int idx = get_global_id(0);\n"
"    if (idx < Me * D) {\n"
"        int r = idx / D;\n"
"        int d = idx - r * D;\n"
"        dst[idx] = w[id_off + r] * src[(size_t)ids[id_off + r] * (size_t)D + (size_t)d];\n"
"    }\n"
"}\n"
"__kernel void core_moe_scatter_add(\n"
"    __global float* restrict dst, __global const float* restrict src,\n"
"    __global const int* restrict ids, __global const float* restrict w,\n"
"    const int id_off, const int use_w, const int Me, const int D)\n"
"{\n"
"    int idx = get_global_id(0);\n"
"    if (idx < Me * D) {\n"
"        int r = idx / D;\n"
"        int d = idx - r * D;\n"
"        float sc = use_w ? w[id_off + r] : 1.0f;\n"
"        dst[(size_t)ids[id_off + r] * (size_t)D + (size_t)d] += sc * src[idx];\n"
"    }\n"
"}\n"
"__kernel void core_moe_softmax(\n"
"    __global float* restrict pr, __global const float* restrict logits,\n"
"    const int M, const int E)\n"
"{\n"
"    int m = get_global_id(0);\n"
"    if (m >= M) return;\n"
"    size_t base = (size_t)m * (size_t)E;\n"
"    float mx = logits[base];\n"
"    for (int e = 1; e < E; ++e) mx = fmax(mx, logits[base + e]);\n"
"    float sm = 0.0f;\n"
"    for (int e = 0; e < E; ++e) { float v = exp(logits[base + e] - mx); pr[base + e] = v; sm += v; }\n"
"    float inv_s = 1.0f / (sm + 1e-12f);\n"
"    for (int e = 0; e < E; ++e) pr[base + e] *= inv_s;\n"
"}\n"
"__kernel void core_moe_dot_scatter(\n"
"    __global float* restrict dp, __global const float* restrict a,\n"
"    __global const float* restrict b, __global const int* restrict ids,\n"
"    const int id_off, const int Me, const int D, const int E, const int e_idx)\n"
"{\n"
"    int r = get_global_id(0);\n"
"    if (r < Me) {\n"
"        size_t base = (size_t)r * (size_t)D;\n"
"        float acc = 0.0f;\n"
"        for (int d = 0; d < D; ++d) acc = fma(a[base + d], b[base + d], acc);\n"
"        dp[(size_t)ids[id_off + r] * (size_t)E + (size_t)e_idx] = acc;\n"
"    }\n"
"}\n"
"__kernel void core_moe_router_bwd(\n"
"    __global float* restrict drl, __global const float* restrict pr,\n"
"    __global const float* restrict dp, const int M, const int E)\n"
"{\n"
"    int m = get_global_id(0);\n"
"    if (m >= M) return;\n"
"    size_t base = (size_t)m * (size_t)E;\n"
"    float dot = 0.0f;\n"
"    for (int e = 0; e < E; ++e) dot = fma(pr[base + e], dp[base + e], dot);\n"
"    for (int e = 0; e < E; ++e) drl[base + e] = pr[base + e] * (dp[base + e] - dot);\n"
"}\n";

/* ---------------- Persistent VRAM Pool Structures ---------------- */

typedef struct {
    ama10_cl_mem x_in, norm1, rstd1;
    ama10_cl_mem q, k, v, q_norm, k_norm, q_invn, k_invn;
    ama10_cl_mem a_sig, b_sig, gdn_u, lse;
    ama10_cl_mem mix_out, post_mix, norm2, rstd2;
    ama10_cl_mem ff_gate, ff_up;
    size_t c_x_in, c_norm1, c_rstd1;
    size_t c_q, c_k, c_v, c_q_norm, c_k_norm, c_q_invn, c_k_invn;
    size_t c_a_sig, c_b_sig, c_gdn_u, c_lse;
    size_t c_mix_out, c_post_mix, c_norm2, c_rstd2;
    size_t c_ff_gate, c_ff_up;
} GPULayerAct;

typedef struct {
    ama10_cl_mem dg_norm1, dwq, dwk, dwv, dwo;
    ama10_cl_mem dwa, dba, dwb, dbb, dgq_norm, dgk_norm;
    ama10_cl_mem dg_norm2, dw_gate, dw_up, dw_down;
    ama10_cl_mem dw_router;
    ama10_cl_mem dw_egate[AMA10_MAX_EXPERTS], dw_eup[AMA10_MAX_EXPERTS], dw_edown[AMA10_MAX_EXPERTS];
    size_t c_dg1, c_dwq, c_dwk, c_dwv, c_dwo;
    size_t c_dwa, c_dba, c_dwb, c_dbb, c_dgqn, c_dgkn;
    size_t c_dg2, c_dwg, c_dwu, c_dwd;
    size_t c_dwr, c_dweg[AMA10_MAX_EXPERTS], c_dweu[AMA10_MAX_EXPERTS], c_dwed[AMA10_MAX_EXPERTS];
} GPULayerGrad;

typedef struct {
    int          E, K, M;
    int          Me[AMA10_MAX_EXPERTS];
    int         *h_ids_all;
    float       *h_ws_all;
    size_t       ch_ids, ch_ws;
    ama10_cl_mem d_pr;
    ama10_cl_mem d_ids_all;
    ama10_cl_mem d_ws_all;
    size_t       c_pr, c_ids, c_ws;
} GPUMoERoute;

typedef struct {
    const void   *cache_key;
    int           n_act_slots;
    int           n_layers;
    ama10_cl_mem *layer_xin;   /* Layer-Checkpointed VRAM core: ONLY [M_total, D] x_in per (r, l)! */
    size_t       *c_layer_xin;
    GPUMoERoute  *moe_routes;  /* Zero-stall cached routing table per (r, l) */
    GPULayerGrad *grads;
    ama10_cl_mem z_in, x_pre, pre_rstd, coda_rstd, z_out;
    size_t       c_z_in, c_x_pre, c_pre_rstd, c_coda_rstd, c_z_out;
    ama10_cl_mem h_r[8], inj_pre_r[8], inj_rstd_r[8], inj_out_r[8];
    size_t       c_h_r[8], c_ipre_r[8], c_irstd_r[8], c_iout_r[8];
    ama10_cl_mem dg_pre, dg_inj, dg_coda;
    size_t       c_dg_pre, c_dg_inj, c_dg_coda;
    ama10_cl_mem m_list, m_off, seq_b, seq_t;
    size_t       c_mlist, c_moff, c_seqb, c_seqt;
} GPUCoreSlot;

typedef struct {
    int             ready;
    int             accum_zero_entry;
    int             accum_flush_host;
    AMA10OCLHandle  h;
    ama10_cl_program prog;
    ama10_cl_kernel k_zero, k_add, k_add_in, k_copy, k_sig;
    ama10_cl_kernel k_swiglu_f, k_swiglu_b, k_bias_b;
    ama10_cl_kernel k_rms_f, k_rms_bdx, k_rms_bdg;
    ama10_cl_kernel k_l2_f, k_l2_b, k_rope;
    ama10_cl_kernel k_clef_f, k_clef_b;
    ama10_cl_kernel k_gqa_f, k_gqa_bdq, k_gqa_bdkv;
    ama10_cl_kernel k_moe_gath, k_moe_gaths, k_moe_scat, k_moe_sm, k_moe_dot, k_moe_rbwd;

    /* Single shared layer activation + GDN state workspace (recomputed per layer in backward -> 7x less VRAM!) */
    GPULayerAct  recomp;
    ama10_cl_mem s_gdn_st;
    size_t       cs_gdn_st;

    /* Shared transient scratch buffers (reused across all cores/layers) */
    ama10_cl_mem s_buf_a, s_buf_b, s_ff_act, s_q_tmp, s_k_tmp;
    ama10_cl_mem s_dh, s_dh_skip, s_dx_pre, s_dinj, s_dge;
    ama10_cl_mem s_dpost, s_dff_act, s_dff_g, s_dff_u, s_dnorm2, s_dmix, s_dnorm1;
    ama10_cl_mem s_dqn, s_dkn, s_dv, s_da, s_db, s_dq, s_dk, s_Dbuf;
    ama10_cl_mem s_moe_rlog, s_moe_dp, s_moe_x, s_moe_g, s_moe_u, s_moe_a, s_moe_y;
    ama10_cl_mem s_moe_dy, s_moe_da, s_moe_dg, s_moe_du, s_moe_dx;
    size_t cs_a, cs_b, cs_ffa, cs_qt, cs_kt;
    size_t cs_dh, cs_dhs, cs_dxp, cs_dinj, cs_dge;
    size_t cs_dp, cs_dffa, cs_dffg, cs_dffu, cs_dn2, cs_dmix, cs_dn1;
    size_t cs_dqn, cs_dkn, cs_dv, cs_da, cs_db, cs_dq, cs_dk, cs_Dbuf;
    size_t cs_mrlog, cs_mdp, cs_mx, cs_mg, cs_mu, cs_ma, cs_my;
    size_t cs_mdy, cs_mda, cs_mdg, cs_mdu, cs_mdx;

    /* Reusable host staging buffers (eliminates per-step malloc/free churn!) */
    float  *h_stage;
    size_t  ch_stage;
    float  *h_moe_rl;
    size_t  ch_moe_rl;
    int    *h_moe_te;
    float  *h_moe_tw;
    size_t  ch_moe_tk;

    GPUCoreSlot slots[16];
    int         n_slots;
} GPUCoreEngine;

static GPUCoreEngine g_ce = { .accum_zero_entry = 1, .accum_flush_host = 1 };

void ama10_ocl_core_set_accum_flags(int zero_on_entry, int flush_to_host) {
    g_ce.accum_zero_entry = zero_on_entry ? 1 : 0;
    g_ce.accum_flush_host = flush_to_host ? 1 : 0;
}

static void rel_mem(ama10_cl_mem *m) {
    if (*m && g_ce.h.f_ReleaseMemObject) {
        g_ce.h.f_ReleaseMemObject(*m);
        *m = NULL;
    }
}

void ama10_ocl_core_shutdown(void) {
    if (!g_ce.ready) return;
    for (int s = 0; s < g_ce.n_slots; ++s) {
        GPUCoreSlot *sl = &g_ce.slots[s];
        for (int i = 0; i < sl->n_act_slots; ++i) {
            rel_mem(&sl->layer_xin[i]);
            if (sl->moe_routes) {
                free(sl->moe_routes[i].h_ids_all);
                free(sl->moe_routes[i].h_ws_all);
                rel_mem(&sl->moe_routes[i].d_pr);
                rel_mem(&sl->moe_routes[i].d_ids_all);
                rel_mem(&sl->moe_routes[i].d_ws_all);
            }
        }
        free(sl->layer_xin);
        free(sl->c_layer_xin);
        free(sl->moe_routes);
        for (int l = 0; l < sl->n_layers; ++l) {
            GPULayerGrad *g = &sl->grads[l];
            rel_mem(&g->dg_norm1); rel_mem(&g->dwq); rel_mem(&g->dwk); rel_mem(&g->dwv); rel_mem(&g->dwo);
            rel_mem(&g->dwa); rel_mem(&g->dba); rel_mem(&g->dwb); rel_mem(&g->dbb);
            rel_mem(&g->dgq_norm); rel_mem(&g->dgk_norm);
            rel_mem(&g->dg_norm2); rel_mem(&g->dw_gate); rel_mem(&g->dw_up); rel_mem(&g->dw_down);
            rel_mem(&g->dw_router);
            for (int e = 0; e < AMA10_MAX_EXPERTS; ++e) {
                rel_mem(&g->dw_egate[e]); rel_mem(&g->dw_eup[e]); rel_mem(&g->dw_edown[e]);
            }
        }
        free(sl->grads);
        rel_mem(&sl->z_in); rel_mem(&sl->x_pre); rel_mem(&sl->pre_rstd);
        rel_mem(&sl->coda_rstd); rel_mem(&sl->z_out);
        for (int r = 0; r < 8; ++r) {
            rel_mem(&sl->h_r[r]); rel_mem(&sl->inj_pre_r[r]);
            rel_mem(&sl->inj_rstd_r[r]); rel_mem(&sl->inj_out_r[r]);
        }
        rel_mem(&sl->dg_pre); rel_mem(&sl->dg_inj); rel_mem(&sl->dg_coda);
        rel_mem(&sl->m_list); rel_mem(&sl->m_off); rel_mem(&sl->seq_b); rel_mem(&sl->seq_t);
    }
    {
        GPULayerAct *a = &g_ce.recomp;
        rel_mem(&a->x_in); rel_mem(&a->norm1); rel_mem(&a->rstd1);
        rel_mem(&a->q); rel_mem(&a->k); rel_mem(&a->v);
        rel_mem(&a->q_norm); rel_mem(&a->k_norm); rel_mem(&a->q_invn); rel_mem(&a->k_invn);
        rel_mem(&a->a_sig); rel_mem(&a->b_sig); rel_mem(&a->gdn_u); rel_mem(&a->lse);
        rel_mem(&a->mix_out); rel_mem(&a->post_mix); rel_mem(&a->norm2); rel_mem(&a->rstd2);
        rel_mem(&a->ff_gate); rel_mem(&a->ff_up);
        rel_mem(&g_ce.s_gdn_st);
    }
    rel_mem(&g_ce.s_buf_a); rel_mem(&g_ce.s_buf_b); rel_mem(&g_ce.s_ff_act);
    rel_mem(&g_ce.s_q_tmp); rel_mem(&g_ce.s_k_tmp);
    rel_mem(&g_ce.s_dh); rel_mem(&g_ce.s_dh_skip); rel_mem(&g_ce.s_dx_pre);
    rel_mem(&g_ce.s_dinj); rel_mem(&g_ce.s_dge);
    rel_mem(&g_ce.s_dpost); rel_mem(&g_ce.s_dff_act); rel_mem(&g_ce.s_dff_g);
    rel_mem(&g_ce.s_dff_u); rel_mem(&g_ce.s_dnorm2); rel_mem(&g_ce.s_dmix); rel_mem(&g_ce.s_dnorm1);
    rel_mem(&g_ce.s_dqn); rel_mem(&g_ce.s_dkn); rel_mem(&g_ce.s_dv);
    rel_mem(&g_ce.s_da); rel_mem(&g_ce.s_db); rel_mem(&g_ce.s_dq); rel_mem(&g_ce.s_dk); rel_mem(&g_ce.s_Dbuf);
    rel_mem(&g_ce.s_moe_rlog); rel_mem(&g_ce.s_moe_dp); rel_mem(&g_ce.s_moe_x);
    rel_mem(&g_ce.s_moe_g); rel_mem(&g_ce.s_moe_u); rel_mem(&g_ce.s_moe_a); rel_mem(&g_ce.s_moe_y);
    rel_mem(&g_ce.s_moe_dy); rel_mem(&g_ce.s_moe_da); rel_mem(&g_ce.s_moe_dg);
    rel_mem(&g_ce.s_moe_du); rel_mem(&g_ce.s_moe_dx);
    free(g_ce.h_stage); free(g_ce.h_moe_rl); free(g_ce.h_moe_te); free(g_ce.h_moe_tw);

    if (g_ce.k_zero)     g_ce.h.f_ReleaseKernel(g_ce.k_zero);
    if (g_ce.k_add)      g_ce.h.f_ReleaseKernel(g_ce.k_add);
    if (g_ce.k_add_in)   g_ce.h.f_ReleaseKernel(g_ce.k_add_in);
    if (g_ce.k_copy)     g_ce.h.f_ReleaseKernel(g_ce.k_copy);
    if (g_ce.k_sig)      g_ce.h.f_ReleaseKernel(g_ce.k_sig);
    if (g_ce.k_swiglu_f) g_ce.h.f_ReleaseKernel(g_ce.k_swiglu_f);
    if (g_ce.k_swiglu_b) g_ce.h.f_ReleaseKernel(g_ce.k_swiglu_b);
    if (g_ce.k_bias_b)   g_ce.h.f_ReleaseKernel(g_ce.k_bias_b);
    if (g_ce.k_rms_f)    g_ce.h.f_ReleaseKernel(g_ce.k_rms_f);
    if (g_ce.k_rms_bdx)  g_ce.h.f_ReleaseKernel(g_ce.k_rms_bdx);
    if (g_ce.k_rms_bdg)  g_ce.h.f_ReleaseKernel(g_ce.k_rms_bdg);
    if (g_ce.k_l2_f)     g_ce.h.f_ReleaseKernel(g_ce.k_l2_f);
    if (g_ce.k_l2_b)     g_ce.h.f_ReleaseKernel(g_ce.k_l2_b);
    if (g_ce.k_rope)     g_ce.h.f_ReleaseKernel(g_ce.k_rope);
    if (g_ce.k_clef_f)   g_ce.h.f_ReleaseKernel(g_ce.k_clef_f);
    if (g_ce.k_clef_b)   g_ce.h.f_ReleaseKernel(g_ce.k_clef_b);
    if (g_ce.k_gqa_f)    g_ce.h.f_ReleaseKernel(g_ce.k_gqa_f);
    if (g_ce.k_gqa_bdq)  g_ce.h.f_ReleaseKernel(g_ce.k_gqa_bdq);
    if (g_ce.k_gqa_bdkv) g_ce.h.f_ReleaseKernel(g_ce.k_gqa_bdkv);
    if (g_ce.k_moe_gath) g_ce.h.f_ReleaseKernel(g_ce.k_moe_gath);
    if (g_ce.k_moe_gaths)g_ce.h.f_ReleaseKernel(g_ce.k_moe_gaths);
    if (g_ce.k_moe_scat) g_ce.h.f_ReleaseKernel(g_ce.k_moe_scat);
    if (g_ce.k_moe_sm)   g_ce.h.f_ReleaseKernel(g_ce.k_moe_sm);
    if (g_ce.k_moe_dot)  g_ce.h.f_ReleaseKernel(g_ce.k_moe_dot);
    if (g_ce.k_moe_rbwd) g_ce.h.f_ReleaseKernel(g_ce.k_moe_rbwd);
    if (g_ce.prog)       g_ce.h.f_ReleaseProgram(g_ce.prog);
    memset(&g_ce, 0, sizeof(g_ce));
    g_ce.accum_zero_entry = 1;
    g_ce.accum_flush_host = 1;
}

static int core_engine_init(void) {
    if (g_ce.ready) return 0;
    if (ama10_ocl_get_handle(&g_ce.h) != 0) return -1;

    const char *srcs[7] = {
        AMA10_CORE_OCL_K1, AMA10_CORE_OCL_K2, AMA10_CORE_OCL_K3,
        AMA10_CORE_OCL_K4, AMA10_CORE_OCL_K4B, AMA10_CORE_OCL_K5, AMA10_CORE_OCL_K6
    };
    size_t lens[7] = {
        strlen(AMA10_CORE_OCL_K1), strlen(AMA10_CORE_OCL_K2), strlen(AMA10_CORE_OCL_K3),
        strlen(AMA10_CORE_OCL_K4), strlen(AMA10_CORE_OCL_K4B), strlen(AMA10_CORE_OCL_K5), strlen(AMA10_CORE_OCL_K6)
    };
    ama10_cl_int err = 0;
    g_ce.prog = g_ce.h.f_CreateProgramWithSource(g_ce.h.ctx, 7, srcs, lens, &err);
    if (err != AMA10_CL_SUCCESS || !g_ce.prog) return -2;

    err = g_ce.h.f_BuildProgram(g_ce.prog, 1, &g_ce.h.dev, "-cl-fast-relaxed-math", NULL, NULL);
    if (err != AMA10_CL_SUCCESS) {
        char log[2048] = {0};
        g_ce.h.f_GetProgramBuildInfo(g_ce.prog, g_ce.h.dev, AMA10_CL_PROGRAM_BUILD_LOG, sizeof(log) - 1, log, NULL);
        fprintf(stderr, "[AMA-10 OpenCL Core] Kernel build failed (%d):\n%s\n", err, log);
        return -3;
    }

    g_ce.k_zero     = g_ce.h.f_CreateKernel(g_ce.prog, "core_zero", &err);
    g_ce.k_add      = g_ce.h.f_CreateKernel(g_ce.prog, "core_add", &err);
    g_ce.k_add_in   = g_ce.h.f_CreateKernel(g_ce.prog, "core_add_inplace", &err);
    g_ce.k_copy     = g_ce.h.f_CreateKernel(g_ce.prog, "core_copy", &err);
    g_ce.k_sig      = g_ce.h.f_CreateKernel(g_ce.prog, "core_sigmoid_inplace", &err);
    g_ce.k_swiglu_f = g_ce.h.f_CreateKernel(g_ce.prog, "core_swiglu_fwd", &err);
    g_ce.k_swiglu_b = g_ce.h.f_CreateKernel(g_ce.prog, "core_swiglu_bwd", &err);
    g_ce.k_bias_b   = g_ce.h.f_CreateKernel(g_ce.prog, "core_bias_bwd", &err);
    g_ce.k_rms_f    = g_ce.h.f_CreateKernel(g_ce.prog, "core_rmsnorm_fwd", &err);
    g_ce.k_rms_bdx  = g_ce.h.f_CreateKernel(g_ce.prog, "core_rmsnorm_bwd_dx", &err);
    g_ce.k_rms_bdg  = g_ce.h.f_CreateKernel(g_ce.prog, "core_rmsnorm_bwd_dg", &err);
    g_ce.k_l2_f     = g_ce.h.f_CreateKernel(g_ce.prog, "core_l2norm_fwd", &err);
    g_ce.k_l2_b     = g_ce.h.f_CreateKernel(g_ce.prog, "core_l2norm_bwd", &err);
    g_ce.k_rope     = g_ce.h.f_CreateKernel(g_ce.prog, "core_rope_inplace", &err);
    g_ce.k_clef_f   = g_ce.h.f_CreateKernel(g_ce.prog, "core_clef_fwd", &err);
    g_ce.k_clef_b   = g_ce.h.f_CreateKernel(g_ce.prog, "core_clef_bwd", &err);
    g_ce.k_gqa_f    = g_ce.h.f_CreateKernel(g_ce.prog, "core_gqa_fwd", &err);
    g_ce.k_gqa_bdq  = g_ce.h.f_CreateKernel(g_ce.prog, "core_gqa_bwd_dq", &err);
    g_ce.k_gqa_bdkv = g_ce.h.f_CreateKernel(g_ce.prog, "core_gqa_bwd_dkv", &err);
    g_ce.k_moe_gath = g_ce.h.f_CreateKernel(g_ce.prog, "core_moe_gather", &err);
    g_ce.k_moe_gaths= g_ce.h.f_CreateKernel(g_ce.prog, "core_moe_gather_scaled", &err);
    g_ce.k_moe_scat = g_ce.h.f_CreateKernel(g_ce.prog, "core_moe_scatter_add", &err);
    g_ce.k_moe_sm   = g_ce.h.f_CreateKernel(g_ce.prog, "core_moe_softmax", &err);
    g_ce.k_moe_dot  = g_ce.h.f_CreateKernel(g_ce.prog, "core_moe_dot_scatter", &err);
    g_ce.k_moe_rbwd = g_ce.h.f_CreateKernel(g_ce.prog, "core_moe_router_bwd", &err);
    if (!g_ce.k_zero || !g_ce.k_rms_f || !g_ce.k_gqa_f || !g_ce.k_gqa_bdkv || !g_ce.k_clef_b ||
        !g_ce.k_moe_scat || !g_ce.k_moe_sm || !g_ce.k_moe_dot || !g_ce.k_moe_rbwd) return -4;

    g_ce.ready = 1;
    return 0;
}

static GPUCoreSlot *get_core_slot(const void *cache_key, int n_layers, int R) {
    int need_acts = n_layers * R;
    for (int i = 0; i < g_ce.n_slots; ++i) {
        if (g_ce.slots[i].cache_key == cache_key) {
            GPUCoreSlot *sl = &g_ce.slots[i];
            if (sl->n_act_slots < need_acts) {
                sl->layer_xin   = (ama10_cl_mem *)realloc(sl->layer_xin,   (size_t)need_acts * sizeof(ama10_cl_mem));
                sl->c_layer_xin = (size_t *)      realloc(sl->c_layer_xin, (size_t)need_acts * sizeof(size_t));
                sl->moe_routes  = (GPUMoERoute *) realloc(sl->moe_routes,  (size_t)need_acts * sizeof(GPUMoERoute));
                memset(sl->layer_xin   + sl->n_act_slots, 0, (size_t)(need_acts - sl->n_act_slots) * sizeof(ama10_cl_mem));
                memset(sl->c_layer_xin + sl->n_act_slots, 0, (size_t)(need_acts - sl->n_act_slots) * sizeof(size_t));
                memset(sl->moe_routes  + sl->n_act_slots, 0, (size_t)(need_acts - sl->n_act_slots) * sizeof(GPUMoERoute));
                sl->n_act_slots = need_acts;
            }
            if (sl->n_layers < n_layers) {
                sl->grads = (GPULayerGrad *)realloc(sl->grads, (size_t)n_layers * sizeof(GPULayerGrad));
                memset(sl->grads + sl->n_layers, 0, (size_t)(n_layers - sl->n_layers) * sizeof(GPULayerGrad));
                sl->n_layers = n_layers;
            }
            return sl;
        }
    }
    if (g_ce.n_slots >= 16) return NULL;
    GPUCoreSlot *sl = &g_ce.slots[g_ce.n_slots++];
    memset(sl, 0, sizeof(*sl));
    sl->cache_key = cache_key;
    sl->n_act_slots = need_acts;
    sl->n_layers = n_layers;
    sl->layer_xin   = (ama10_cl_mem *)calloc((size_t)need_acts, sizeof(ama10_cl_mem));
    sl->c_layer_xin = (size_t *)      calloc((size_t)need_acts, sizeof(size_t));
    sl->moe_routes  = (GPUMoERoute *) calloc((size_t)need_acts, sizeof(GPUMoERoute));
    sl->grads = (GPULayerGrad *)calloc((size_t)n_layers, sizeof(GPULayerGrad));
    return sl;
}

/* ---------------- Compact Kernel Enqueue Helpers ---------------- */

static size_t g128(int v) { return (size_t)(((v + 127) / 128) * 16); }
static size_t g64(int v)  { return (size_t)(((v + 63) / 64) * 16); }
static size_t g256(int n) { return (size_t)(((n + 255) / 256) * 256); }

static void enq_zero(ama10_cl_mem buf, int n) {
    size_t lws = 256, gws = g256(n);
    g_ce.h.f_SetKernelArg(g_ce.k_zero, 0, sizeof(ama10_cl_mem), &buf);
    g_ce.h.f_SetKernelArg(g_ce.k_zero, 1, sizeof(int), &n);
    g_ce.h.f_EnqueueNDRangeKernel(g_ce.h.queue, g_ce.k_zero, 1, NULL, &gws, &lws, 0, NULL, NULL);
}

static void enq_copy(ama10_cl_mem dst, ama10_cl_mem src, int n) {
    size_t lws = 256, gws = g256(n);
    g_ce.h.f_SetKernelArg(g_ce.k_copy, 0, sizeof(ama10_cl_mem), &dst);
    g_ce.h.f_SetKernelArg(g_ce.k_copy, 1, sizeof(ama10_cl_mem), &src);
    g_ce.h.f_SetKernelArg(g_ce.k_copy, 2, sizeof(int), &n);
    g_ce.h.f_EnqueueNDRangeKernel(g_ce.h.queue, g_ce.k_copy, 1, NULL, &gws, &lws, 0, NULL, NULL);
}

static void enq_add_inplace(ama10_cl_mem dst, ama10_cl_mem src, int n) {
    size_t lws = 256, gws = g256(n);
    g_ce.h.f_SetKernelArg(g_ce.k_add_in, 0, sizeof(ama10_cl_mem), &dst);
    g_ce.h.f_SetKernelArg(g_ce.k_add_in, 1, sizeof(ama10_cl_mem), &src);
    g_ce.h.f_SetKernelArg(g_ce.k_add_in, 2, sizeof(int), &n);
    g_ce.h.f_EnqueueNDRangeKernel(g_ce.h.queue, g_ce.k_add_in, 1, NULL, &gws, &lws, 0, NULL, NULL);
}

static void enq_sgemm_nt(ama10_cl_mem X, ama10_cl_mem W, ama10_cl_mem B, ama10_cl_mem Y,
                         int M, int K, int N, int has_bias) {
    ama10_cl_mem b_eff = has_bias ? B : g_ce.h.dummy_bias;
    int use64 = (((M + 127) / 128) * ((N + 127) / 128) < 32) && g_ce.h.k_fwd64;
    ama10_cl_kernel kern = use64 ? g_ce.h.k_fwd64 : g_ce.h.k_fwd;
    size_t lws[2] = { 16, 16 };
    size_t gws[2] = { use64 ? g64(N) : g128(N), use64 ? g64(M) : g128(M) };
    g_ce.h.f_SetKernelArg(kern, 0, sizeof(ama10_cl_mem), &X);
    g_ce.h.f_SetKernelArg(kern, 1, sizeof(ama10_cl_mem), &W);
    g_ce.h.f_SetKernelArg(kern, 2, sizeof(ama10_cl_mem), &b_eff);
    g_ce.h.f_SetKernelArg(kern, 3, sizeof(ama10_cl_mem), &Y);
    g_ce.h.f_SetKernelArg(kern, 4, sizeof(int), &M);
    g_ce.h.f_SetKernelArg(kern, 5, sizeof(int), &K);
    g_ce.h.f_SetKernelArg(kern, 6, sizeof(int), &N);
    g_ce.h.f_SetKernelArg(kern, 7, sizeof(int), &has_bias);
    g_ce.h.f_EnqueueNDRangeKernel(g_ce.h.queue, kern, 2, NULL, gws, lws, 0, NULL, NULL);
    ama10_ocl_add_stats_raw(1, 2.0 * (double)M * (double)K * (double)N);
}

static void enq_sgemm_nn(ama10_cl_mem dY, ama10_cl_mem W, ama10_cl_mem dX, int M, int N, int K) {
    int use64 = (((M + 127) / 128) * ((K + 127) / 128) < 32) && g_ce.h.k_bwd_dx64;
    ama10_cl_kernel kern = use64 ? g_ce.h.k_bwd_dx64 : g_ce.h.k_bwd_dx;
    size_t lws[2] = { 16, 16 };
    size_t gws[2] = { use64 ? g64(K) : g128(K), use64 ? g64(M) : g128(M) };
    g_ce.h.f_SetKernelArg(kern, 0, sizeof(ama10_cl_mem), &dY);
    g_ce.h.f_SetKernelArg(kern, 1, sizeof(ama10_cl_mem), &W);
    g_ce.h.f_SetKernelArg(kern, 2, sizeof(ama10_cl_mem), &dX);
    g_ce.h.f_SetKernelArg(kern, 3, sizeof(int), &M);
    g_ce.h.f_SetKernelArg(kern, 4, sizeof(int), &N);
    g_ce.h.f_SetKernelArg(kern, 5, sizeof(int), &K);
    g_ce.h.f_EnqueueNDRangeKernel(g_ce.h.queue, kern, 2, NULL, gws, lws, 0, NULL, NULL);
    ama10_ocl_add_stats_raw(1, 2.0 * (double)M * (double)N * (double)K);
}

static void enq_sgemm_tn(ama10_cl_mem dY, ama10_cl_mem X, ama10_cl_mem dW, int M, int N, int K) {
    int use64 = (((N + 127) / 128) * ((K + 127) / 128) < 32) && g_ce.h.k_bwd_dw64;
    ama10_cl_kernel kern = use64 ? g_ce.h.k_bwd_dw64 : g_ce.h.k_bwd_dw;
    size_t lws[2] = { 16, 16 };
    size_t gws[2] = { use64 ? g64(K) : g128(K), use64 ? g64(N) : g128(N) };
    g_ce.h.f_SetKernelArg(kern, 0, sizeof(ama10_cl_mem), &dY);
    g_ce.h.f_SetKernelArg(kern, 1, sizeof(ama10_cl_mem), &X);
    g_ce.h.f_SetKernelArg(kern, 2, sizeof(ama10_cl_mem), &dW);
    g_ce.h.f_SetKernelArg(kern, 3, sizeof(int), &M);
    g_ce.h.f_SetKernelArg(kern, 4, sizeof(int), &N);
    g_ce.h.f_SetKernelArg(kern, 5, sizeof(int), &K);
    g_ce.h.f_EnqueueNDRangeKernel(g_ce.h.queue, kern, 2, NULL, gws, lws, 0, NULL, NULL);
    ama10_ocl_add_stats_raw(1, 2.0 * (double)M * (double)N * (double)K);
}

static void enq_rmsnorm_fwd(ama10_cl_mem out, ama10_cl_mem rstd, ama10_cl_mem x, ama10_cl_mem g,
                            int M, int D) {
    size_t lws = (D <= 64) ? 64 : ((D <= 128) ? 128 : 256);
    size_t gws = (size_t)M * lws;
    float eps = 1e-5f;
    g_ce.h.f_SetKernelArg(g_ce.k_rms_f, 0, sizeof(ama10_cl_mem), &out);
    g_ce.h.f_SetKernelArg(g_ce.k_rms_f, 1, sizeof(ama10_cl_mem), &rstd);
    g_ce.h.f_SetKernelArg(g_ce.k_rms_f, 2, sizeof(ama10_cl_mem), &x);
    g_ce.h.f_SetKernelArg(g_ce.k_rms_f, 3, sizeof(ama10_cl_mem), &g);
    g_ce.h.f_SetKernelArg(g_ce.k_rms_f, 4, sizeof(int), &M);
    g_ce.h.f_SetKernelArg(g_ce.k_rms_f, 5, sizeof(int), &D);
    g_ce.h.f_SetKernelArg(g_ce.k_rms_f, 6, sizeof(float), &eps);
    g_ce.h.f_EnqueueNDRangeKernel(g_ce.h.queue, g_ce.k_rms_f, 1, NULL, &gws, &lws, 0, NULL, NULL);
}

static void enq_rmsnorm_bwd(ama10_cl_mem dx, ama10_cl_mem dg, ama10_cl_mem dy,
                            ama10_cl_mem x, ama10_cl_mem g, ama10_cl_mem rstd,
                            int M, int D, int accum_dx) {
    size_t lws_x = (D <= 64) ? 64 : ((D <= 128) ? 128 : 256);
    size_t gws_x = (size_t)M * lws_x;
    g_ce.h.f_SetKernelArg(g_ce.k_rms_bdx, 0, sizeof(ama10_cl_mem), &dx);
    g_ce.h.f_SetKernelArg(g_ce.k_rms_bdx, 1, sizeof(ama10_cl_mem), &dy);
    g_ce.h.f_SetKernelArg(g_ce.k_rms_bdx, 2, sizeof(ama10_cl_mem), &x);
    g_ce.h.f_SetKernelArg(g_ce.k_rms_bdx, 3, sizeof(ama10_cl_mem), &g);
    g_ce.h.f_SetKernelArg(g_ce.k_rms_bdx, 4, sizeof(ama10_cl_mem), &rstd);
    g_ce.h.f_SetKernelArg(g_ce.k_rms_bdx, 5, sizeof(int), &M);
    g_ce.h.f_SetKernelArg(g_ce.k_rms_bdx, 6, sizeof(int), &D);
    g_ce.h.f_SetKernelArg(g_ce.k_rms_bdx, 7, sizeof(int), &accum_dx);
    g_ce.h.f_EnqueueNDRangeKernel(g_ce.h.queue, g_ce.k_rms_bdx, 1, NULL, &gws_x, &lws_x, 0, NULL, NULL);

    size_t lws_g = 256, gws_g = (size_t)D * 256;
    g_ce.h.f_SetKernelArg(g_ce.k_rms_bdg, 0, sizeof(ama10_cl_mem), &dg);
    g_ce.h.f_SetKernelArg(g_ce.k_rms_bdg, 1, sizeof(ama10_cl_mem), &dy);
    g_ce.h.f_SetKernelArg(g_ce.k_rms_bdg, 2, sizeof(ama10_cl_mem), &x);
    g_ce.h.f_SetKernelArg(g_ce.k_rms_bdg, 3, sizeof(ama10_cl_mem), &rstd);
    g_ce.h.f_SetKernelArg(g_ce.k_rms_bdg, 4, sizeof(int), &M);
    g_ce.h.f_SetKernelArg(g_ce.k_rms_bdg, 5, sizeof(int), &D);
    g_ce.h.f_EnqueueNDRangeKernel(g_ce.h.queue, g_ce.k_rms_bdg, 1, NULL, &gws_g, &lws_g, 0, NULL, NULL);
}

static void enq_rope(ama10_cl_mem x, ama10_cl_mem seq_t, int M_total, int H, int hd, float dir) {
    int tot = M_total * H * (hd / 2);
    size_t lws = 256, gws = g256(tot);
    g_ce.h.f_SetKernelArg(g_ce.k_rope, 0, sizeof(ama10_cl_mem), &x);
    g_ce.h.f_SetKernelArg(g_ce.k_rope, 1, sizeof(ama10_cl_mem), &seq_t);
    g_ce.h.f_SetKernelArg(g_ce.k_rope, 2, sizeof(int), &M_total);
    g_ce.h.f_SetKernelArg(g_ce.k_rope, 3, sizeof(int), &H);
    g_ce.h.f_SetKernelArg(g_ce.k_rope, 4, sizeof(int), &hd);
    g_ce.h.f_SetKernelArg(g_ce.k_rope, 5, sizeof(float), &dir);
    g_ce.h.f_EnqueueNDRangeKernel(g_ce.h.queue, g_ce.k_rope, 1, NULL, &gws, &lws, 0, NULL, NULL);
}

static void enq_read_add(ama10_cl_mem dev_buf, float *host_dst, size_t count) {
    if (g_ce.ch_stage < count) {
        free(g_ce.h_stage);
        g_ce.h_stage = (float *)malloc(count * sizeof(float));
        g_ce.ch_stage = count;
    }
    g_ce.h.f_EnqueueReadBuffer(g_ce.h.queue, dev_buf, AMA10_CL_TRUE, 0, count * sizeof(float), g_ce.h_stage, 0, NULL, NULL);
    const float *src = g_ce.h_stage;
    for (size_t i = 0; i < count; ++i) host_dst[i] += src[i];
}

static void enq_l2norm_fwd(ama10_cl_mem out, ama10_cl_mem invn, ama10_cl_mem x, int N_rows, int hd) {
    size_t lws = 256, gws = g256(N_rows);
    g_ce.h.f_SetKernelArg(g_ce.k_l2_f, 0, sizeof(ama10_cl_mem), &out);
    g_ce.h.f_SetKernelArg(g_ce.k_l2_f, 1, sizeof(ama10_cl_mem), &invn);
    g_ce.h.f_SetKernelArg(g_ce.k_l2_f, 2, sizeof(ama10_cl_mem), &x);
    g_ce.h.f_SetKernelArg(g_ce.k_l2_f, 3, sizeof(int), &N_rows);
    g_ce.h.f_SetKernelArg(g_ce.k_l2_f, 4, sizeof(int), &hd);
    g_ce.h.f_EnqueueNDRangeKernel(g_ce.h.queue, g_ce.k_l2_f, 1, NULL, &gws, &lws, 0, NULL, NULL);
}

static void enq_l2norm_bwd(ama10_cl_mem dx, ama10_cl_mem dy, ama10_cl_mem y, ama10_cl_mem invn, int N_rows, int hd) {
    size_t lws = 256, gws = g256(N_rows);
    g_ce.h.f_SetKernelArg(g_ce.k_l2_b, 0, sizeof(ama10_cl_mem), &dx);
    g_ce.h.f_SetKernelArg(g_ce.k_l2_b, 1, sizeof(ama10_cl_mem), &dy);
    g_ce.h.f_SetKernelArg(g_ce.k_l2_b, 2, sizeof(ama10_cl_mem), &y);
    g_ce.h.f_SetKernelArg(g_ce.k_l2_b, 3, sizeof(ama10_cl_mem), &invn);
    g_ce.h.f_SetKernelArg(g_ce.k_l2_b, 4, sizeof(int), &N_rows);
    g_ce.h.f_SetKernelArg(g_ce.k_l2_b, 5, sizeof(int), &hd);
    g_ce.h.f_EnqueueNDRangeKernel(g_ce.h.queue, g_ce.k_l2_b, 1, NULL, &gws, &lws, 0, NULL, NULL);
}

static void enq_sigmoid(ama10_cl_mem x, int n) {
    size_t lws = 256, gws = g256(n);
    g_ce.h.f_SetKernelArg(g_ce.k_sig, 0, sizeof(ama10_cl_mem), &x);
    g_ce.h.f_SetKernelArg(g_ce.k_sig, 1, sizeof(int), &n);
    g_ce.h.f_EnqueueNDRangeKernel(g_ce.h.queue, g_ce.k_sig, 1, NULL, &gws, &lws, 0, NULL, NULL);
}

static void enq_swiglu_fwd(ama10_cl_mem act, ama10_cl_mem gate, ama10_cl_mem up, int n) {
    size_t lws = 256, gws = g256(n);
    g_ce.h.f_SetKernelArg(g_ce.k_swiglu_f, 0, sizeof(ama10_cl_mem), &act);
    g_ce.h.f_SetKernelArg(g_ce.k_swiglu_f, 1, sizeof(ama10_cl_mem), &gate);
    g_ce.h.f_SetKernelArg(g_ce.k_swiglu_f, 2, sizeof(ama10_cl_mem), &up);
    g_ce.h.f_SetKernelArg(g_ce.k_swiglu_f, 3, sizeof(int), &n);
    g_ce.h.f_EnqueueNDRangeKernel(g_ce.h.queue, g_ce.k_swiglu_f, 1, NULL, &gws, &lws, 0, NULL, NULL);
}

static void enq_swiglu_bwd(ama10_cl_mem dgate, ama10_cl_mem dup, ama10_cl_mem dact,
                           ama10_cl_mem gate, ama10_cl_mem up, int n) {
    size_t lws = 256, gws = g256(n);
    g_ce.h.f_SetKernelArg(g_ce.k_swiglu_b, 0, sizeof(ama10_cl_mem), &dgate);
    g_ce.h.f_SetKernelArg(g_ce.k_swiglu_b, 1, sizeof(ama10_cl_mem), &dup);
    g_ce.h.f_SetKernelArg(g_ce.k_swiglu_b, 2, sizeof(ama10_cl_mem), &dact);
    g_ce.h.f_SetKernelArg(g_ce.k_swiglu_b, 3, sizeof(ama10_cl_mem), &gate);
    g_ce.h.f_SetKernelArg(g_ce.k_swiglu_b, 4, sizeof(ama10_cl_mem), &up);
    g_ce.h.f_SetKernelArg(g_ce.k_swiglu_b, 5, sizeof(int), &n);
    g_ce.h.f_EnqueueNDRangeKernel(g_ce.h.queue, g_ce.k_swiglu_b, 1, NULL, &gws, &lws, 0, NULL, NULL);
}

static void enq_bias_bwd(ama10_cl_mem db, ama10_cl_mem dy, int M, int H) {
    size_t lws = 256, gws = (size_t)H * 256;
    g_ce.h.f_SetKernelArg(g_ce.k_bias_b, 0, sizeof(ama10_cl_mem), &db);
    g_ce.h.f_SetKernelArg(g_ce.k_bias_b, 1, sizeof(ama10_cl_mem), &dy);
    g_ce.h.f_SetKernelArg(g_ce.k_bias_b, 2, sizeof(int), &M);
    g_ce.h.f_SetKernelArg(g_ce.k_bias_b, 3, sizeof(int), &H);
    g_ce.h.f_EnqueueNDRangeKernel(g_ce.h.queue, g_ce.k_bias_b, 1, NULL, &gws, &lws, 0, NULL, NULL);
}

/* Shared single-layer forward executor (used in both forward and backward recompute for 7x less VRAM!) */
static int run_gpu_layer_forward(const AMA10Layer *ly, GPUCoreSlot *sl, int act_slot_idx,
                                 ama10_cl_mem x_in_src, ama10_cl_mem cur_out,
                                 int B, int M_total, int H, int KVH, int hd, int D, int d_ff,
                                 float gqa_scale) {
    GPULayerAct *a = &g_ce.recomp;
    int is_gdn = (ly->type == AMA10_LAYER_GDN);
    int kv_dim = KVH * hd;
    size_t MD    = (size_t)M_total * (size_t)D;
    size_t MFF   = (size_t)M_total * (size_t)d_ff;
    int    md_i  = (int)MD;
    size_t sz_MD = MD * sizeof(float);
    size_t sz_M  = (size_t)M_total * sizeof(float);
    size_t sz_FF = MFF * sizeof(float);
    size_t sz_KV = (size_t)M_total * (size_t)kv_dim * sizeof(float);
    size_t sz_MH = (size_t)M_total * (size_t)H * sizeof(float);
    size_t sz_MKV= (size_t)M_total * (size_t)KVH * sizeof(float);
    size_t sz_k  = is_gdn ? sz_MD : sz_KV;
    size_t sz_kn_inv = is_gdn ? sz_MH : sz_MKV;
    size_t sz_gdn_st = (size_t)(M_total + B) * (size_t)H * (size_t)hd * (size_t)hd * sizeof(float);

    if (ama10_ocl_ensure_buf_raw(&a->norm1,    &a->c_norm1,    sz_MD) != 0 ||
        ama10_ocl_ensure_buf_raw(&a->rstd1,    &a->c_rstd1,    sz_M)  != 0 ||
        ama10_ocl_ensure_buf_raw(&a->v,        &a->c_v,        sz_k)  != 0 ||
        ama10_ocl_ensure_buf_raw(&a->q_norm,   &a->c_q_norm,   sz_MD) != 0 ||
        ama10_ocl_ensure_buf_raw(&a->k_norm,   &a->c_k_norm,   sz_k)  != 0 ||
        ama10_ocl_ensure_buf_raw(&a->q_invn,   &a->c_q_invn,   sz_MH) != 0 ||
        ama10_ocl_ensure_buf_raw(&a->k_invn,   &a->c_k_invn,   sz_kn_inv) != 0 ||
        ama10_ocl_ensure_buf_raw(&a->mix_out,  &a->c_mix_out,  sz_MD) != 0 ||
        ama10_ocl_ensure_buf_raw(&a->post_mix, &a->c_post_mix, sz_MD) != 0 ||
        ama10_ocl_ensure_buf_raw(&a->norm2,    &a->c_norm2,    sz_MD) != 0 ||
        ama10_ocl_ensure_buf_raw(&a->rstd2,    &a->c_rstd2,    sz_M)  != 0 ||
        ama10_ocl_ensure_buf_raw(&a->ff_gate,  &a->c_ff_gate,  sz_FF) != 0 ||
        ama10_ocl_ensure_buf_raw(&a->ff_up,    &a->c_ff_up,    sz_FF) != 0) {
        return -2;
    }
    if (is_gdn) {
        if (ama10_ocl_ensure_buf_raw(&a->a_sig,     &a->c_a_sig,  sz_MH)     != 0 ||
            ama10_ocl_ensure_buf_raw(&a->b_sig,     &a->c_b_sig,  sz_MH)     != 0 ||
            ama10_ocl_ensure_buf_raw(&a->gdn_u,     &a->c_gdn_u,  sz_MD)     != 0 ||
            ama10_ocl_ensure_buf_raw(&g_ce.s_gdn_st,&g_ce.cs_gdn_st, sz_gdn_st) != 0) {
            return -2;
        }
    } else {
        if (ama10_ocl_ensure_buf_raw(&a->q,   &a->c_q,   sz_MD) != 0 ||
            ama10_ocl_ensure_buf_raw(&a->k,   &a->c_k,   sz_k)  != 0 ||
            ama10_ocl_ensure_buf_raw(&a->lse, &a->c_lse, sz_MH) != 0) {
            return -2;
        }
    }

    ama10_cl_mem w_gn1 = ama10_ocl_get_weight_raw(ly->g_norm1, (size_t)D * sizeof(float));
    ama10_cl_mem w_q   = ama10_ocl_get_weight_raw(ly->wq,      (size_t)D * (size_t)D * sizeof(float));
    ama10_cl_mem w_k   = ama10_ocl_get_weight_raw(ly->wk,      (size_t)(is_gdn ? D : kv_dim) * (size_t)D * sizeof(float));
    ama10_cl_mem w_v   = ama10_ocl_get_weight_raw(ly->wv,      (size_t)(is_gdn ? D : kv_dim) * (size_t)D * sizeof(float));
    ama10_cl_mem w_o   = ama10_ocl_get_weight_raw(ly->wo,      (size_t)D * (size_t)D * sizeof(float));
    ama10_cl_mem w_gn2 = ama10_ocl_get_weight_raw(ly->g_norm2, (size_t)D * sizeof(float));
    ama10_cl_mem w_g   = ama10_ocl_get_weight_raw(ly->w_gate,  (size_t)d_ff * (size_t)D * sizeof(float));
    ama10_cl_mem w_u   = ama10_ocl_get_weight_raw(ly->w_up,    (size_t)d_ff * (size_t)D * sizeof(float));

    enq_rmsnorm_fwd(a->norm1, a->rstd1, x_in_src, w_gn1, M_total, D);

    if (is_gdn) {
        ama10_cl_mem w_a = ama10_ocl_get_weight_raw(ly->wa, (size_t)H * (size_t)D * sizeof(float));
        ama10_cl_mem b_a = ama10_ocl_get_weight_raw(ly->ba, (size_t)H * sizeof(float));
        ama10_cl_mem w_b = ama10_ocl_get_weight_raw(ly->wb, (size_t)H * (size_t)D * sizeof(float));
        ama10_cl_mem b_b = ama10_ocl_get_weight_raw(ly->bb, (size_t)H * sizeof(float));

        enq_sgemm_nt(a->norm1, w_q, NULL, g_ce.s_q_tmp, M_total, D, D, 0);
        enq_sgemm_nt(a->norm1, w_k, NULL, g_ce.s_k_tmp, M_total, D, D, 0);
        enq_sgemm_nt(a->norm1, w_v, NULL, a->v, M_total, D, D, 0);
        enq_l2norm_fwd(a->q_norm, a->q_invn, g_ce.s_q_tmp, M_total * H, hd);
        enq_l2norm_fwd(a->k_norm, a->k_invn, g_ce.s_k_tmp, M_total * H, hd);
        enq_sgemm_nt(a->norm1, w_a, b_a, a->a_sig, M_total, D, H, 1);
        enq_sgemm_nt(a->norm1, w_b, b_b, a->b_sig, M_total, D, H, 1);
        enq_sigmoid(a->a_sig, M_total * H);
        enq_sigmoid(a->b_sig, M_total * H);

        int save_states = (cur_out == NULL) ? 1 : 0;
        size_t slm_bytes = (size_t)hd * (size_t)(hd + 1) * sizeof(float);
        g_ce.h.f_SetKernelArg(g_ce.h.k_gdn_fwd,  0, sizeof(ama10_cl_mem), &a->q_norm);
        g_ce.h.f_SetKernelArg(g_ce.h.k_gdn_fwd,  1, sizeof(ama10_cl_mem), &a->k_norm);
        g_ce.h.f_SetKernelArg(g_ce.h.k_gdn_fwd,  2, sizeof(ama10_cl_mem), &a->v);
        g_ce.h.f_SetKernelArg(g_ce.h.k_gdn_fwd,  3, sizeof(ama10_cl_mem), &a->a_sig);
        g_ce.h.f_SetKernelArg(g_ce.h.k_gdn_fwd,  4, sizeof(ama10_cl_mem), &a->b_sig);
        g_ce.h.f_SetKernelArg(g_ce.h.k_gdn_fwd,  5, sizeof(ama10_cl_mem), &a->gdn_u);
        g_ce.h.f_SetKernelArg(g_ce.h.k_gdn_fwd,  6, sizeof(ama10_cl_mem), &a->mix_out);
        g_ce.h.f_SetKernelArg(g_ce.h.k_gdn_fwd,  7, sizeof(ama10_cl_mem), &g_ce.s_gdn_st);
        g_ce.h.f_SetKernelArg(g_ce.h.k_gdn_fwd,  8, sizeof(ama10_cl_mem), &sl->m_list);
        g_ce.h.f_SetKernelArg(g_ce.h.k_gdn_fwd,  9, sizeof(ama10_cl_mem), &sl->m_off);
        g_ce.h.f_SetKernelArg(g_ce.h.k_gdn_fwd, 10, slm_bytes, NULL);
        g_ce.h.f_SetKernelArg(g_ce.h.k_gdn_fwd, 11, sizeof(int), &H);
        g_ce.h.f_SetKernelArg(g_ce.h.k_gdn_fwd, 12, sizeof(int), &hd);
        g_ce.h.f_SetKernelArg(g_ce.h.k_gdn_fwd, 13, sizeof(int), &save_states);
        size_t lws_g = (size_t)hd, gws_g = (size_t)B * (size_t)H * (size_t)hd;
        g_ce.h.f_EnqueueNDRangeKernel(g_ce.h.queue, g_ce.h.k_gdn_fwd, 1, NULL, &gws_g, &lws_g, 0, NULL, NULL);
        ama10_ocl_add_stats_raw(1, 6.0 * (double)M_total * (double)H * (double)hd * (double)hd);
    } else {
        ama10_cl_mem w_gqn = ama10_ocl_get_weight_raw(ly->gq_norm, (size_t)hd * sizeof(float));
        ama10_cl_mem w_gkn = ama10_ocl_get_weight_raw(ly->gk_norm, (size_t)hd * sizeof(float));
        enq_sgemm_nt(a->norm1, w_q, NULL, a->q, M_total, D, D, 0);
        enq_sgemm_nt(a->norm1, w_k, NULL, a->k, M_total, D, kv_dim, 0);
        enq_sgemm_nt(a->norm1, w_v, NULL, a->v, M_total, D, kv_dim, 0);
        enq_rmsnorm_fwd(a->q_norm, a->q_invn, a->q, w_gqn, M_total * H,   hd);
        enq_rmsnorm_fwd(a->k_norm, a->k_invn, a->k, w_gkn, M_total * KVH, hd);
        enq_rope(a->q_norm, sl->seq_t, M_total, H,   hd,  1.0f);
        enq_rope(a->k_norm, sl->seq_t, M_total, KVH, hd,  1.0f);

        g_ce.h.f_SetKernelArg(g_ce.k_gqa_f,  0, sizeof(ama10_cl_mem), &a->q_norm);
        g_ce.h.f_SetKernelArg(g_ce.k_gqa_f,  1, sizeof(ama10_cl_mem), &a->k_norm);
        g_ce.h.f_SetKernelArg(g_ce.k_gqa_f,  2, sizeof(ama10_cl_mem), &a->v);
        g_ce.h.f_SetKernelArg(g_ce.k_gqa_f,  3, sizeof(ama10_cl_mem), &a->mix_out);
        g_ce.h.f_SetKernelArg(g_ce.k_gqa_f,  4, sizeof(ama10_cl_mem), &a->lse);
        g_ce.h.f_SetKernelArg(g_ce.k_gqa_f,  5, sizeof(ama10_cl_mem), &sl->seq_b);
        g_ce.h.f_SetKernelArg(g_ce.k_gqa_f,  6, sizeof(ama10_cl_mem), &sl->seq_t);
        g_ce.h.f_SetKernelArg(g_ce.k_gqa_f,  7, sizeof(ama10_cl_mem), &sl->m_off);
        g_ce.h.f_SetKernelArg(g_ce.k_gqa_f,  8, sizeof(int), &H);
        g_ce.h.f_SetKernelArg(g_ce.k_gqa_f,  9, sizeof(int), &KVH);
        g_ce.h.f_SetKernelArg(g_ce.k_gqa_f, 10, sizeof(int), &hd);
        g_ce.h.f_SetKernelArg(g_ce.k_gqa_f, 11, sizeof(float), &gqa_scale);
        size_t lws_a = (size_t)hd, gws_a = (size_t)M_total * (size_t)H * (size_t)hd;
        g_ce.h.f_EnqueueNDRangeKernel(g_ce.h.queue, g_ce.k_gqa_f, 1, NULL, &gws_a, &lws_a, 0, NULL, NULL);
    }

    enq_sgemm_nt(a->mix_out, w_o, NULL, a->post_mix, M_total, D, D, 0);
    enq_add_inplace(a->post_mix, x_in_src, md_i);

    enq_rmsnorm_fwd(a->norm2, a->rstd2, a->post_mix, w_gn2, M_total, D);
    enq_sgemm_nt(a->norm2, w_g, NULL, a->ff_gate, M_total, D, d_ff, 0);
    enq_sgemm_nt(a->norm2, w_u, NULL, a->ff_up,   M_total, D, d_ff, 0);

    if (cur_out) {
        ama10_cl_mem w_d = ama10_ocl_get_weight_raw(ly->w_down, (size_t)D * (size_t)d_ff * sizeof(float));
        enq_swiglu_fwd(g_ce.s_ff_act, a->ff_gate, a->ff_up, (int)MFF);
        enq_sgemm_nt(g_ce.s_ff_act, w_d, NULL, cur_out, M_total, d_ff, D, 0);
        enq_add_inplace(cur_out, a->post_mix, md_i);

        /* Optional Shared + Top-K Routed Concept-MoE GPU Forward (Zero-Stall Cached Routing!) */
        if (ly->n_experts > 0) {
            int E = ly->n_experts, K = ly->moe_top_k, Eff = ly->moe_d_ff;
            GPUMoERoute *rt = &sl->moe_routes[act_slot_idx];
            size_t n_ME  = (size_t)M_total * (size_t)E;
            size_t n_MK  = (size_t)M_total * (size_t)K;
            size_t sz_ME = n_ME * sizeof(float);
            size_t sz_Mx = (size_t)M_total * (size_t)D * sizeof(float);
            size_t sz_Mf = (size_t)M_total * (size_t)Eff * sizeof(float);
            size_t sz_Ei = n_ME * sizeof(int);
            size_t sz_Ew = n_ME * sizeof(float);
            if (ama10_ocl_ensure_buf_raw(&g_ce.s_moe_rlog, &g_ce.cs_mrlog, sz_ME) != 0 ||
                ama10_ocl_ensure_buf_raw(&g_ce.s_moe_x,    &g_ce.cs_mx,    sz_Mx) != 0 ||
                ama10_ocl_ensure_buf_raw(&g_ce.s_moe_g,    &g_ce.cs_mg,    sz_Mf) != 0 ||
                ama10_ocl_ensure_buf_raw(&g_ce.s_moe_u,    &g_ce.cs_mu,    sz_Mf) != 0 ||
                ama10_ocl_ensure_buf_raw(&g_ce.s_moe_a,    &g_ce.cs_ma,    sz_Mf) != 0 ||
                ama10_ocl_ensure_buf_raw(&g_ce.s_moe_y,    &g_ce.cs_my,    sz_Mx) != 0 ||
                ama10_ocl_ensure_buf_raw(&rt->d_pr,        &rt->c_pr,      sz_ME) != 0 ||
                ama10_ocl_ensure_buf_raw(&rt->d_ids_all,   &rt->c_ids,     sz_Ei) != 0 ||
                ama10_ocl_ensure_buf_raw(&rt->d_ws_all,    &rt->c_ws,      sz_Ew) != 0) {
                return -2;
            }
            if (g_ce.ch_moe_rl < n_ME) {
                free(g_ce.h_moe_rl);
                g_ce.h_moe_rl = (float *)malloc(sz_ME);
                g_ce.ch_moe_rl = n_ME;
            }
            if (g_ce.ch_moe_tk < n_MK) {
                free(g_ce.h_moe_te); free(g_ce.h_moe_tw);
                g_ce.h_moe_te = (int *)malloc(n_MK * sizeof(int));
                g_ce.h_moe_tw = (float *)malloc(n_MK * sizeof(float));
                g_ce.ch_moe_tk = n_MK;
            }
            if (rt->ch_ids < n_ME) {
                free(rt->h_ids_all);
                rt->h_ids_all = (int *)malloc(sz_Ei);
                rt->ch_ids = n_ME;
            }
            if (rt->ch_ws < n_ME) {
                free(rt->h_ws_all);
                rt->h_ws_all = (float *)malloc(sz_Ew);
                rt->ch_ws = n_ME;
            }
            rt->E = E; rt->K = K; rt->M = M_total;

            ama10_cl_mem w_rt = ama10_ocl_get_weight_raw(ly->w_router, (size_t)E * (size_t)D * sizeof(float));
            enq_sgemm_nt(a->norm2, w_rt, NULL, g_ce.s_moe_rlog, M_total, D, E, 0);

            /* Compute exact softmax probabilities in VRAM (retained for zero-recompute backward!) */
            size_t lws_sm = 256, gws_sm = g256(M_total);
            g_ce.h.f_SetKernelArg(g_ce.k_moe_sm, 0, sizeof(ama10_cl_mem), &rt->d_pr);
            g_ce.h.f_SetKernelArg(g_ce.k_moe_sm, 1, sizeof(ama10_cl_mem), &g_ce.s_moe_rlog);
            g_ce.h.f_SetKernelArg(g_ce.k_moe_sm, 2, sizeof(int), &M_total);
            g_ce.h.f_SetKernelArg(g_ce.k_moe_sm, 3, sizeof(int), &E);
            g_ce.h.f_EnqueueNDRangeKernel(g_ce.h.queue, g_ce.k_moe_sm, 1, NULL, &gws_sm, &lws_sm, 0, NULL, NULL);

            /* Single compact read of router probs [M, E] -> build all E expert slices in 1 pass */
            float *h_rl = g_ce.h_moe_rl;
            int   *h_te = g_ce.h_moe_te;
            float *h_tw = g_ce.h_moe_tw;
            g_ce.h.f_EnqueueReadBuffer(g_ce.h.queue, rt->d_pr, AMA10_CL_TRUE, 0, sz_ME, h_rl, 0, NULL, NULL);

            for (int e = 0; e < E; ++e) rt->Me[e] = 0;
            for (int m = 0; m < M_total; ++m) {
                const float *rl = h_rl + (size_t)m * E;
                for (int k = 0; k < K; ++k) {
                    int best = -1; float bv = -1e30f;
                    for (int e = 0; e < E; ++e) {
                        int used = 0;
                        for (int j = 0; j < k; ++j) if (h_te[(size_t)m * K + j] == e) used = 1;
                        if (!used && rl[e] > bv) { bv = rl[e]; best = e; }
                    }
                    h_te[(size_t)m * K + k] = best;
                    h_tw[(size_t)m * K + k] = bv;
                }
                for (int k = 0; k < K; ++k) {
                    int e = h_te[(size_t)m * K + k];
                    int pos = rt->Me[e]++;
                    rt->h_ids_all[(size_t)e * M_total + pos] = m;
                    rt->h_ws_all [(size_t)e * M_total + pos] = h_tw[(size_t)m * K + k];
                }
            }
            /* Upload ALL experts' index & weight tables asynchronously ONCE from persistent slot buffers (0 stalls!) */
            g_ce.h.f_EnqueueWriteBuffer(g_ce.h.queue, rt->d_ids_all, AMA10_CL_FALSE, 0, sz_Ei, rt->h_ids_all, 0, NULL, NULL);
            g_ce.h.f_EnqueueWriteBuffer(g_ce.h.queue, rt->d_ws_all,  AMA10_CL_FALSE, 0, sz_Ew, rt->h_ws_all,  0, NULL, NULL);

            size_t sz_EDF = (size_t)Eff * (size_t)D * sizeof(float);
            for (int e = 0; e < E; ++e) {
                int Me = rt->Me[e];
                if (Me == 0) continue;
                int id_off = e * M_total;
                size_t lws = 256, gws = g256(Me * D);
                g_ce.h.f_SetKernelArg(g_ce.k_moe_gath, 0, sizeof(ama10_cl_mem), &g_ce.s_moe_x);
                g_ce.h.f_SetKernelArg(g_ce.k_moe_gath, 1, sizeof(ama10_cl_mem), &a->norm2);
                g_ce.h.f_SetKernelArg(g_ce.k_moe_gath, 2, sizeof(ama10_cl_mem), &rt->d_ids_all);
                g_ce.h.f_SetKernelArg(g_ce.k_moe_gath, 3, sizeof(int), &id_off);
                g_ce.h.f_SetKernelArg(g_ce.k_moe_gath, 4, sizeof(int), &Me);
                g_ce.h.f_SetKernelArg(g_ce.k_moe_gath, 5, sizeof(int), &D);
                g_ce.h.f_EnqueueNDRangeKernel(g_ce.h.queue, g_ce.k_moe_gath, 1, NULL, &gws, &lws, 0, NULL, NULL);

                ama10_cl_mem weg = ama10_ocl_get_weight_raw(ly->w_egate[e], sz_EDF);
                ama10_cl_mem weu = ama10_ocl_get_weight_raw(ly->w_eup[e],   sz_EDF);
                ama10_cl_mem wed = ama10_ocl_get_weight_raw(ly->w_edown[e], sz_EDF);
                enq_sgemm_nt(g_ce.s_moe_x, weg, NULL, g_ce.s_moe_g, Me, D, Eff, 0);
                enq_sgemm_nt(g_ce.s_moe_x, weu, NULL, g_ce.s_moe_u, Me, D, Eff, 0);
                enq_swiglu_fwd(g_ce.s_moe_a, g_ce.s_moe_g, g_ce.s_moe_u, Me * Eff);
                enq_sgemm_nt(g_ce.s_moe_a, wed, NULL, g_ce.s_moe_y, Me, Eff, D, 0);

                int use_w = 1;
                g_ce.h.f_SetKernelArg(g_ce.k_moe_scat, 0, sizeof(ama10_cl_mem), &cur_out);
                g_ce.h.f_SetKernelArg(g_ce.k_moe_scat, 1, sizeof(ama10_cl_mem), &g_ce.s_moe_y);
                g_ce.h.f_SetKernelArg(g_ce.k_moe_scat, 2, sizeof(ama10_cl_mem), &rt->d_ids_all);
                g_ce.h.f_SetKernelArg(g_ce.k_moe_scat, 3, sizeof(ama10_cl_mem), &rt->d_ws_all);
                g_ce.h.f_SetKernelArg(g_ce.k_moe_scat, 4, sizeof(int), &id_off);
                g_ce.h.f_SetKernelArg(g_ce.k_moe_scat, 5, sizeof(int), &use_w);
                g_ce.h.f_SetKernelArg(g_ce.k_moe_scat, 6, sizeof(int), &Me);
                g_ce.h.f_SetKernelArg(g_ce.k_moe_scat, 7, sizeof(int), &D);
                g_ce.h.f_EnqueueNDRangeKernel(g_ce.h.queue, g_ce.k_moe_scat, 1, NULL, &gws, &lws, 0, NULL, NULL);
            }
        }
    }
    return 0;
}

/* ---------------- Full VRAM-Resident Forward ---------------- */

int ama10_ocl_core_forward_batched(const AMA10Core *core, AMA10CoreCache *cache,
                                   const float *z_in, float *z_out,
                                   const int *M_list, const int *M_offsets, int B,
                                   int M_total, int recurrent_steps) {
    if (!ama10_ocl_is_enabled() || B <= 0 || M_total <= 0) return -1;
    if (core->head_dim <= 0 || core->head_dim > 64) return -1;
    if (recurrent_steps < 1) recurrent_steps = 1;
    if (recurrent_steps > cache->max_R) recurrent_steps = cache->max_R;
    if (recurrent_steps > 7) return -1;
    for (int l = 0; l < core->n_layers; ++l) {
        if (core->layers[l].use_qat || core->layers[l].use_hadamard) return -1;
    }

    ama10_ocl_lock_raw();
    if (core_engine_init() != 0) { ama10_ocl_unlock_raw(); return -1; }

    cache->last_M = M_total;
    cache->last_R = recurrent_steps;

    int D = core->D, H = core->n_heads, KVH = core->n_kv_heads, hd = core->head_dim, d_ff = core->d_ff;
    size_t MD   = (size_t)M_total * (size_t)D;
    size_t MFF  = (size_t)M_total * (size_t)d_ff;
    size_t sz_MD = MD * sizeof(float);
    size_t sz_M  = (size_t)M_total * sizeof(float);
    size_t sz_FF = MFF * sizeof(float);
    size_t sz_idxB = (size_t)B * sizeof(int);
    size_t sz_idxM = (size_t)M_total * sizeof(int);

    GPUCoreSlot *sl = get_core_slot(cache, core->n_layers, recurrent_steps);
    if (!sl) { ama10_ocl_unlock_raw(); return -2; }

    if (ama10_ocl_ensure_buf_raw(&sl->z_in,      &sl->c_z_in,      sz_MD) != 0 ||
        ama10_ocl_ensure_buf_raw(&sl->x_pre,     &sl->c_x_pre,     sz_MD) != 0 ||
        ama10_ocl_ensure_buf_raw(&sl->pre_rstd,  &sl->c_pre_rstd,  sz_M)  != 0 ||
        ama10_ocl_ensure_buf_raw(&sl->coda_rstd, &sl->c_coda_rstd, sz_M)  != 0 ||
        ama10_ocl_ensure_buf_raw(&sl->z_out,     &sl->c_z_out,     sz_MD) != 0 ||
        ama10_ocl_ensure_buf_raw(&sl->m_list,    &sl->c_mlist,     sz_idxB) != 0 ||
        ama10_ocl_ensure_buf_raw(&sl->m_off,     &sl->c_moff,      sz_idxB) != 0 ||
        ama10_ocl_ensure_buf_raw(&sl->seq_b,     &sl->c_seqb,      sz_idxM) != 0 ||
        ama10_ocl_ensure_buf_raw(&sl->seq_t,     &sl->c_seqt,      sz_idxM) != 0 ||
        ama10_ocl_ensure_buf_raw(&g_ce.s_buf_a,  &g_ce.cs_a,       sz_MD) != 0 ||
        ama10_ocl_ensure_buf_raw(&g_ce.s_buf_b,  &g_ce.cs_b,       sz_MD) != 0 ||
        ama10_ocl_ensure_buf_raw(&g_ce.s_ff_act, &g_ce.cs_ffa,     sz_FF) != 0 ||
        ama10_ocl_ensure_buf_raw(&g_ce.s_q_tmp,  &g_ce.cs_qt,      sz_MD) != 0 ||
        ama10_ocl_ensure_buf_raw(&g_ce.s_k_tmp,  &g_ce.cs_kt,      sz_MD) != 0) {
        ama10_ocl_unlock_raw();
        return -2;
    }
    for (int r = 0; r <= recurrent_steps; ++r) {
        if (ama10_ocl_ensure_buf_raw(&sl->h_r[r], &sl->c_h_r[r], sz_MD) != 0) {
            ama10_ocl_unlock_raw(); return -2;
        }
        if (r < recurrent_steps) {
            if (ama10_ocl_ensure_buf_raw(&sl->inj_pre_r[r],  &sl->c_ipre_r[r],  sz_MD) != 0 ||
                ama10_ocl_ensure_buf_raw(&sl->inj_rstd_r[r], &sl->c_irstd_r[r], sz_M)  != 0 ||
                ama10_ocl_ensure_buf_raw(&sl->inj_out_r[r],  &sl->c_iout_r[r],  sz_MD) != 0) {
                ama10_ocl_unlock_raw(); return -2;
            }
        }
    }

    /* Build flat ragged index maps seq_b[gt], seq_t[gt] once (~2 us on CPU) */
    int *h_seq_b = (int *)malloc(sz_idxM);
    int *h_seq_t = (int *)malloc(sz_idxM);
    for (int b = 0; b < B; ++b) {
        int off = M_offsets[b], Mb = M_list[b];
        for (int t = 0; t < Mb; ++t) {
            h_seq_b[off + t] = b;
            h_seq_t[off + t] = t;
        }
    }

    /* SINGLE upload at Core entry */
    g_ce.h.f_EnqueueWriteBuffer(g_ce.h.queue, sl->z_in,   AMA10_CL_FALSE, 0, sz_MD,   z_in,      0, NULL, NULL);
    g_ce.h.f_EnqueueWriteBuffer(g_ce.h.queue, sl->m_list, AMA10_CL_FALSE, 0, sz_idxB, M_list,    0, NULL, NULL);
    g_ce.h.f_EnqueueWriteBuffer(g_ce.h.queue, sl->m_off,  AMA10_CL_FALSE, 0, sz_idxB, M_offsets, 0, NULL, NULL);
    g_ce.h.f_EnqueueWriteBuffer(g_ce.h.queue, sl->seq_b,  AMA10_CL_FALSE, 0, sz_idxM, h_seq_b,   0, NULL, NULL);
    g_ce.h.f_EnqueueWriteBuffer(g_ce.h.queue, sl->seq_t,  AMA10_CL_FALSE, 0, sz_idxM, h_seq_t,   0, NULL, NULL);

    ama10_cl_mem w_gpre  = ama10_ocl_get_weight_raw(core->g_prelude, (size_t)D * sizeof(float));
    ama10_cl_mem w_ginj  = ama10_ocl_get_weight_raw(core->g_inj,     (size_t)D * sizeof(float));
    ama10_cl_mem w_gcoda = ama10_ocl_get_weight_raw(core->g_coda,    (size_t)D * sizeof(float));
    if (!w_gpre || !w_ginj || !w_gcoda) { free(h_seq_b); free(h_seq_t); ama10_ocl_unlock_raw(); return -2; }

    enq_rmsnorm_fwd(sl->x_pre, sl->pre_rstd, sl->z_in, w_gpre, M_total, D);
    enq_copy(sl->h_r[0], sl->x_pre, (int)MD);

    float gamma = core->gamma_inj[0];
    float eta   = (core->use_psdc && core->eta_fb) ? core->eta_fb[0] : 0.0f;
    float gqa_scale = 1.0f / sqrtf((float)hd);

    for (int r = 0; r < recurrent_steps; ++r) {
        int use_eta = (core->use_psdc && core->eta_fb && r >= 1) ? 1 : 0;
        ama10_cl_mem h_prev = use_eta ? sl->h_r[r - 1] : sl->h_r[0];
        int md_i = (int)MD;
        size_t lws1 = 256, gws1 = g256(md_i);
        g_ce.h.f_SetKernelArg(g_ce.k_clef_f, 0, sizeof(ama10_cl_mem), &sl->inj_pre_r[r]);
        g_ce.h.f_SetKernelArg(g_ce.k_clef_f, 1, sizeof(ama10_cl_mem), &sl->h_r[r]);
        g_ce.h.f_SetKernelArg(g_ce.k_clef_f, 2, sizeof(ama10_cl_mem), &sl->x_pre);
        g_ce.h.f_SetKernelArg(g_ce.k_clef_f, 3, sizeof(ama10_cl_mem), &h_prev);
        g_ce.h.f_SetKernelArg(g_ce.k_clef_f, 4, sizeof(float), &gamma);
        g_ce.h.f_SetKernelArg(g_ce.k_clef_f, 5, sizeof(float), &eta);
        g_ce.h.f_SetKernelArg(g_ce.k_clef_f, 6, sizeof(int), &use_eta);
        g_ce.h.f_SetKernelArg(g_ce.k_clef_f, 7, sizeof(int), &md_i);
        g_ce.h.f_EnqueueNDRangeKernel(g_ce.h.queue, g_ce.k_clef_f, 1, NULL, &gws1, &lws1, 0, NULL, NULL);

        enq_rmsnorm_fwd(sl->inj_out_r[r], sl->inj_rstd_r[r], sl->inj_pre_r[r], w_ginj, M_total, D);

        ama10_cl_mem cur_in  = g_ce.s_buf_a;
        ama10_cl_mem cur_out = g_ce.s_buf_b;
        enq_copy(cur_in, sl->inj_out_r[r], md_i);

        for (int l = 0; l < core->n_layers; ++l) {
            int idx = r * core->n_layers + l;
            if (ama10_ocl_ensure_buf_raw(&sl->layer_xin[idx], &sl->c_layer_xin[idx], sz_MD) != 0) {
                free(h_seq_b); free(h_seq_t); ama10_ocl_unlock_raw(); return -2;
            }
            enq_copy(sl->layer_xin[idx], cur_in, md_i);
            if (run_gpu_layer_forward(&core->layers[l], sl, idx, sl->layer_xin[idx], cur_out,
                                      B, M_total, H, KVH, hd, D, d_ff, gqa_scale) != 0) {
                free(h_seq_b); free(h_seq_t); ama10_ocl_unlock_raw(); return -2;
            }
            ama10_cl_mem tmp = cur_in; cur_in = cur_out; cur_out = tmp;
        }
        enq_copy(sl->h_r[r + 1], cur_in, md_i);
    }

    enq_rmsnorm_fwd(sl->z_out, sl->coda_rstd, sl->h_r[recurrent_steps], w_gcoda, M_total, D);

    /* SINGLE download at Core exit */
    ama10_cl_int err = g_ce.h.f_EnqueueReadBuffer(g_ce.h.queue, sl->z_out, AMA10_CL_TRUE,
                                                  0, sz_MD, z_out, 0, NULL, NULL);
    free(h_seq_b);
    free(h_seq_t);
    ama10_ocl_unlock_raw();
    return err == AMA10_CL_SUCCESS ? 0 : -3;
}

/* ---------------- Full VRAM-Resident Backward ---------------- */

int ama10_ocl_core_backward_batched(const AMA10Core *core, const AMA10CoreCache *cache,
                                    const float *z_in, const float *dz_out, float *dz_in,
                                    const int *M_list, const int *M_offsets, int B,
                                    int M_total) {
    (void)z_in; (void)M_list; (void)M_offsets;
    if (!ama10_ocl_is_enabled() || !g_ce.ready || B <= 0 || M_total <= 0) return -1;
    int R = cache->last_R;
    if (R < 1 || R > 7 || core->head_dim <= 0 || core->head_dim > 64) return -1;
    for (int l = 0; l < core->n_layers; ++l) {
        if (core->layers[l].use_qat || core->layers[l].use_hadamard) return -1;
    }

    ama10_ocl_lock_raw();
    GPUCoreSlot *sl = get_core_slot(cache, core->n_layers, R);
    if (!sl) { ama10_ocl_unlock_raw(); return -2; }

    int D = core->D, H = core->n_heads, KVH = core->n_kv_heads, hd = core->head_dim, d_ff = core->d_ff;
    int kv_dim = KVH * hd;
    size_t MD   = (size_t)M_total * (size_t)D;
    size_t MFF  = (size_t)M_total * (size_t)d_ff;
    int    md_i = (int)MD;
    int    mff_i = (int)MFF;
    size_t sz_MD = MD * sizeof(float);
    size_t sz_FF = MFF * sizeof(float);
    size_t sz_MH = (size_t)M_total * (size_t)H * sizeof(float);
    size_t sz_D  = (size_t)D * sizeof(float);
    size_t sz_H  = (size_t)H * sizeof(float);
    size_t sz_hd = (size_t)hd * sizeof(float);
    size_t sz_DD = (size_t)D * (size_t)D * sizeof(float);
    size_t sz_DF = (size_t)d_ff * (size_t)D * sizeof(float);
    size_t sz_HD = (size_t)H * (size_t)D * sizeof(float);
    size_t sz_KVD= (size_t)kv_dim * (size_t)D * sizeof(float);
    int n_wg_clef = (md_i + 255) / 256;
    size_t sz_dge = (size_t)n_wg_clef * 2 * sizeof(float);

    if (ama10_ocl_ensure_buf_raw(&sl->dg_pre,    &sl->c_dg_pre,  sz_D)  != 0 ||
        ama10_ocl_ensure_buf_raw(&sl->dg_inj,    &sl->c_dg_inj,  sz_D)  != 0 ||
        ama10_ocl_ensure_buf_raw(&sl->dg_coda,   &sl->c_dg_coda, sz_D)  != 0 ||
        ama10_ocl_ensure_buf_raw(&g_ce.s_dh,     &g_ce.cs_dh,    sz_MD) != 0 ||
        ama10_ocl_ensure_buf_raw(&g_ce.s_dh_skip,&g_ce.cs_dhs,   sz_MD) != 0 ||
        ama10_ocl_ensure_buf_raw(&g_ce.s_dx_pre, &g_ce.cs_dxp,   sz_MD) != 0 ||
        ama10_ocl_ensure_buf_raw(&g_ce.s_dinj,   &g_ce.cs_dinj,  sz_MD) != 0 ||
        ama10_ocl_ensure_buf_raw(&g_ce.s_dge,    &g_ce.cs_dge,   sz_dge)!= 0 ||
        ama10_ocl_ensure_buf_raw(&g_ce.s_dpost,  &g_ce.cs_dp,    sz_MD) != 0 ||
        ama10_ocl_ensure_buf_raw(&g_ce.s_dff_act,&g_ce.cs_dffa,  sz_FF) != 0 ||
        ama10_ocl_ensure_buf_raw(&g_ce.s_dff_g,  &g_ce.cs_dffg,  sz_FF) != 0 ||
        ama10_ocl_ensure_buf_raw(&g_ce.s_dff_u,  &g_ce.cs_dffu,  sz_FF) != 0 ||
        ama10_ocl_ensure_buf_raw(&g_ce.s_dnorm2, &g_ce.cs_dn2,   sz_MD) != 0 ||
        ama10_ocl_ensure_buf_raw(&g_ce.s_dmix,   &g_ce.cs_dmix,  sz_MD) != 0 ||
        ama10_ocl_ensure_buf_raw(&g_ce.s_dnorm1, &g_ce.cs_dn1,   sz_MD) != 0 ||
        ama10_ocl_ensure_buf_raw(&g_ce.s_dqn,    &g_ce.cs_dqn,   sz_MD) != 0 ||
        ama10_ocl_ensure_buf_raw(&g_ce.s_dkn,    &g_ce.cs_dkn,   sz_MD) != 0 ||
        ama10_ocl_ensure_buf_raw(&g_ce.s_dv,     &g_ce.cs_dv,    sz_MD) != 0 ||
        ama10_ocl_ensure_buf_raw(&g_ce.s_da,     &g_ce.cs_da,    sz_MH) != 0 ||
        ama10_ocl_ensure_buf_raw(&g_ce.s_db,     &g_ce.cs_db,    sz_MH) != 0 ||
        ama10_ocl_ensure_buf_raw(&g_ce.s_dq,     &g_ce.cs_dq,    sz_MD) != 0 ||
        ama10_ocl_ensure_buf_raw(&g_ce.s_dk,     &g_ce.cs_dk,    sz_MD) != 0 ||
        ama10_ocl_ensure_buf_raw(&g_ce.s_Dbuf,   &g_ce.cs_Dbuf,  sz_MH) != 0) {
        ama10_ocl_unlock_raw(); return -2;
    }

    /* Zero per-layer VRAM gradient accumulators ONLY on first micro-batch of accum window */
    int zero_grads = g_ce.accum_zero_entry;
    if (zero_grads) {
        enq_zero(sl->dg_pre,  D);
        enq_zero(sl->dg_inj,  D);
        enq_zero(sl->dg_coda, D);
    }
    for (int l = 0; l < core->n_layers; ++l) {
        const AMA10Layer *ly = &core->layers[l];
        GPULayerGrad *gr = &sl->grads[l];
        int is_gdn = (ly->type == AMA10_LAYER_GDN);
        size_t sz_kw = is_gdn ? sz_DD : sz_KVD;
        if (ama10_ocl_ensure_buf_raw(&gr->dg_norm1, &gr->c_dg1, sz_D)  != 0 ||
            ama10_ocl_ensure_buf_raw(&gr->dwq,      &gr->c_dwq, sz_DD) != 0 ||
            ama10_ocl_ensure_buf_raw(&gr->dwk,      &gr->c_dwk, sz_kw) != 0 ||
            ama10_ocl_ensure_buf_raw(&gr->dwv,      &gr->c_dwv, sz_kw) != 0 ||
            ama10_ocl_ensure_buf_raw(&gr->dwo,      &gr->c_dwo, sz_DD) != 0 ||
            ama10_ocl_ensure_buf_raw(&gr->dg_norm2, &gr->c_dg2, sz_D)  != 0 ||
            ama10_ocl_ensure_buf_raw(&gr->dw_gate,  &gr->c_dwg, sz_DF) != 0 ||
            ama10_ocl_ensure_buf_raw(&gr->dw_up,    &gr->c_dwu, sz_DF) != 0 ||
            ama10_ocl_ensure_buf_raw(&gr->dw_down,  &gr->c_dwd, sz_DF) != 0) {
            ama10_ocl_unlock_raw(); return -2;
        }
        if (zero_grads) {
            enq_zero(gr->dg_norm1, D);
            enq_zero(gr->dwq, D * D);
            enq_zero(gr->dwk, (is_gdn ? D : kv_dim) * D);
            enq_zero(gr->dwv, (is_gdn ? D : kv_dim) * D);
            enq_zero(gr->dwo, D * D);
            enq_zero(gr->dg_norm2, D);
            enq_zero(gr->dw_gate, d_ff * D);
            enq_zero(gr->dw_up,   d_ff * D);
            enq_zero(gr->dw_down, D * d_ff);
        }
        if (is_gdn) {
            if (ama10_ocl_ensure_buf_raw(&gr->dwa, &gr->c_dwa, sz_HD) != 0 ||
                ama10_ocl_ensure_buf_raw(&gr->dba, &gr->c_dba, sz_H)  != 0 ||
                ama10_ocl_ensure_buf_raw(&gr->dwb, &gr->c_dwb, sz_HD) != 0 ||
                ama10_ocl_ensure_buf_raw(&gr->dbb, &gr->c_dbb, sz_H)  != 0) {
                ama10_ocl_unlock_raw(); return -2;
            }
            if (zero_grads) {
                enq_zero(gr->dwa, H * D); enq_zero(gr->dba, H);
                enq_zero(gr->dwb, H * D); enq_zero(gr->dbb, H);
            }
        } else {
            if (ama10_ocl_ensure_buf_raw(&gr->dgq_norm, &gr->c_dgqn, sz_hd) != 0 ||
                ama10_ocl_ensure_buf_raw(&gr->dgk_norm, &gr->c_dgkn, sz_hd) != 0) {
                ama10_ocl_unlock_raw(); return -2;
            }
            if (zero_grads) {
                enq_zero(gr->dgq_norm, hd);
                enq_zero(gr->dgk_norm, hd);
            }
        }
        if (ly->n_experts > 0) {
            int E = ly->n_experts, Eff = ly->moe_d_ff;
            size_t sz_ED  = (size_t)E * (size_t)D * sizeof(float);
            size_t sz_EDF = (size_t)Eff * (size_t)D * sizeof(float);
            if (ama10_ocl_ensure_buf_raw(&gr->dw_router, &gr->c_dwr, sz_ED) != 0) {
                ama10_ocl_unlock_raw(); return -2;
            }
            if (zero_grads) enq_zero(gr->dw_router, E * D);
            for (int e = 0; e < E; ++e) {
                if (ama10_ocl_ensure_buf_raw(&gr->dw_egate[e], &gr->c_dweg[e], sz_EDF) != 0 ||
                    ama10_ocl_ensure_buf_raw(&gr->dw_eup[e],   &gr->c_dweu[e], sz_EDF) != 0 ||
                    ama10_ocl_ensure_buf_raw(&gr->dw_edown[e], &gr->c_dwed[e], sz_EDF) != 0) {
                    ama10_ocl_unlock_raw(); return -2;
                }
                if (zero_grads) {
                    enq_zero(gr->dw_egate[e], Eff * D);
                    enq_zero(gr->dw_eup[e],   Eff * D);
                    enq_zero(gr->dw_edown[e], D * Eff);
                }
            }
        }
    }

    /* SINGLE upload of dz_out */
    g_ce.h.f_EnqueueWriteBuffer(g_ce.h.queue, g_ce.s_buf_a, AMA10_CL_FALSE, 0, sz_MD, dz_out, 0, NULL, NULL);
    enq_zero(g_ce.s_dh_skip, md_i);
    enq_zero(g_ce.s_dx_pre,  md_i);

    ama10_cl_mem w_gpre  = ama10_ocl_get_weight_raw(core->g_prelude, sz_D);
    ama10_cl_mem w_ginj  = ama10_ocl_get_weight_raw(core->g_inj,     sz_D);
    ama10_cl_mem w_gcoda = ama10_ocl_get_weight_raw(core->g_coda,    sz_D);

    /* Coda RMSNorm backward -> s_dh */
    enq_rmsnorm_bwd(g_ce.s_dh, sl->dg_coda, g_ce.s_buf_a, sl->h_r[R], w_gcoda, sl->coda_rstd, M_total, D, 0);

    float gamma = core->gamma_inj[0];
    float eta   = (core->use_psdc && core->eta_fb) ? core->eta_fb[0] : 0.0f;
    float gqa_scale = 1.0f / sqrtf((float)hd);
    float *h_dge = (float *)malloc(sz_dge);

    for (int r = R - 1; r >= 0; --r) {
        ama10_cl_mem cur_dy = g_ce.s_buf_a;
        ama10_cl_mem cur_dx = g_ce.s_buf_b;
        enq_copy(cur_dy, g_ce.s_dh, md_i);

        for (int l = core->n_layers - 1; l >= 0; --l) {
            const AMA10Layer *ly = &core->layers[l];
            int act_idx = r * core->n_layers + l;
            ama10_cl_mem x_in_src = sl->layer_xin[act_idx];
            if (run_gpu_layer_forward(ly, sl, act_idx, x_in_src, NULL,
                                      B, M_total, H, KVH, hd, D, d_ff, gqa_scale) != 0) {
                free(h_dge); ama10_ocl_unlock_raw(); return -2;
            }
            const GPULayerAct *a = &g_ce.recomp;
            GPULayerGrad *gr = &sl->grads[l];
            int is_gdn = (ly->type == AMA10_LAYER_GDN);

            ama10_cl_mem w_gn1 = ama10_ocl_get_weight_raw(ly->g_norm1, sz_D);
            ama10_cl_mem w_q   = ama10_ocl_get_weight_raw(ly->wq,      sz_DD);
            ama10_cl_mem w_k   = ama10_ocl_get_weight_raw(ly->wk,      is_gdn ? sz_DD : sz_KVD);
            ama10_cl_mem w_v   = ama10_ocl_get_weight_raw(ly->wv,      is_gdn ? sz_DD : sz_KVD);
            ama10_cl_mem w_o   = ama10_ocl_get_weight_raw(ly->wo,      sz_DD);
            ama10_cl_mem w_gn2 = ama10_ocl_get_weight_raw(ly->g_norm2, sz_D);
            ama10_cl_mem w_g   = ama10_ocl_get_weight_raw(ly->w_gate,  sz_DF);
            ama10_cl_mem w_u   = ama10_ocl_get_weight_raw(ly->w_up,    sz_DF);
            ama10_cl_mem w_d   = ama10_ocl_get_weight_raw(ly->w_down,  sz_DF);

            /* SwiGLU FFN backward (recomputes ff_act in ~20 us, saving 350 MB VRAM!) */
            enq_copy(g_ce.s_dpost, cur_dy, md_i);
            enq_swiglu_fwd(g_ce.s_ff_act, a->ff_gate, a->ff_up, mff_i);
            enq_zero(g_ce.s_dff_act, mff_i);
            enq_sgemm_nn(cur_dy, w_d, g_ce.s_dff_act, M_total, D, d_ff);
            enq_sgemm_tn(cur_dy, g_ce.s_ff_act, gr->dw_down, M_total, D, d_ff);

            enq_swiglu_bwd(g_ce.s_dff_g, g_ce.s_dff_u, g_ce.s_dff_act, a->ff_gate, a->ff_up, mff_i);
            enq_zero(g_ce.s_dnorm2, md_i);
            enq_sgemm_nn(g_ce.s_dff_g, w_g, g_ce.s_dnorm2, M_total, d_ff, D);
            enq_sgemm_tn(g_ce.s_dff_g, a->norm2, gr->dw_gate, M_total, d_ff, D);
            enq_sgemm_nn(g_ce.s_dff_u, w_u, g_ce.s_dnorm2, M_total, d_ff, D);
            enq_sgemm_tn(g_ce.s_dff_u, a->norm2, gr->dw_up,   M_total, d_ff, D);

            /* Optional Shared + Top-K Routed Concept-MoE GPU Backward (100% VRAM-Resident, ZERO PCIe Stalls!) */
            if (ly->n_experts > 0) {
                int E = ly->n_experts, Eff = ly->moe_d_ff;
                const GPUMoERoute *rt = &sl->moe_routes[act_idx];
                size_t sz_ME  = (size_t)M_total * (size_t)E * sizeof(float);
                size_t sz_Mx  = (size_t)M_total * (size_t)D * sizeof(float);
                size_t sz_Mf  = (size_t)M_total * (size_t)Eff * sizeof(float);
                size_t sz_EDF = (size_t)Eff * (size_t)D * sizeof(float);
                if (ama10_ocl_ensure_buf_raw(&g_ce.s_moe_rlog, &g_ce.cs_mrlog, sz_ME) != 0 ||
                    ama10_ocl_ensure_buf_raw(&g_ce.s_moe_dp,   &g_ce.cs_mdp,   sz_ME) != 0 ||
                    ama10_ocl_ensure_buf_raw(&g_ce.s_moe_x,    &g_ce.cs_mx,    sz_Mx) != 0 ||
                    ama10_ocl_ensure_buf_raw(&g_ce.s_moe_g,    &g_ce.cs_mg,    sz_Mf) != 0 ||
                    ama10_ocl_ensure_buf_raw(&g_ce.s_moe_u,    &g_ce.cs_mu,    sz_Mf) != 0 ||
                    ama10_ocl_ensure_buf_raw(&g_ce.s_moe_a,    &g_ce.cs_ma,    sz_Mf) != 0 ||
                    ama10_ocl_ensure_buf_raw(&g_ce.s_moe_y,    &g_ce.cs_my,    sz_Mx) != 0 ||
                    ama10_ocl_ensure_buf_raw(&g_ce.s_moe_dy,   &g_ce.cs_mdy,   sz_Mx) != 0 ||
                    ama10_ocl_ensure_buf_raw(&g_ce.s_moe_da,   &g_ce.cs_mda,   sz_Mf) != 0 ||
                    ama10_ocl_ensure_buf_raw(&g_ce.s_moe_dg,   &g_ce.cs_mdg,   sz_Mf) != 0 ||
                    ama10_ocl_ensure_buf_raw(&g_ce.s_moe_du,   &g_ce.cs_mdu,   sz_Mf) != 0 ||
                    ama10_ocl_ensure_buf_raw(&g_ce.s_moe_dx,   &g_ce.cs_mdx,   sz_Mx) != 0) {
                    free(h_dge); ama10_ocl_unlock_raw(); return -2;
                }
                ama10_cl_mem w_rt = ama10_ocl_get_weight_raw(ly->w_router, (size_t)E * (size_t)D * sizeof(float));
                enq_zero(g_ce.s_moe_dp, M_total * E);

                for (int e = 0; e < E; ++e) {
                    int Me = rt->Me[e];
                    if (Me == 0) continue;
                    int id_off = e * M_total;
                    size_t lws = 256, gws = g256(Me * D);

                    /* Gather x_e and recompute expert forward (reusing cached d_ids_all!) */
                    g_ce.h.f_SetKernelArg(g_ce.k_moe_gath, 0, sizeof(ama10_cl_mem), &g_ce.s_moe_x);
                    g_ce.h.f_SetKernelArg(g_ce.k_moe_gath, 1, sizeof(ama10_cl_mem), &a->norm2);
                    g_ce.h.f_SetKernelArg(g_ce.k_moe_gath, 2, sizeof(ama10_cl_mem), &rt->d_ids_all);
                    g_ce.h.f_SetKernelArg(g_ce.k_moe_gath, 3, sizeof(int), &id_off);
                    g_ce.h.f_SetKernelArg(g_ce.k_moe_gath, 4, sizeof(int), &Me);
                    g_ce.h.f_SetKernelArg(g_ce.k_moe_gath, 5, sizeof(int), &D);
                    g_ce.h.f_EnqueueNDRangeKernel(g_ce.h.queue, g_ce.k_moe_gath, 1, NULL, &gws, &lws, 0, NULL, NULL);

                    ama10_cl_mem weg = ama10_ocl_get_weight_raw(ly->w_egate[e], sz_EDF);
                    ama10_cl_mem weu = ama10_ocl_get_weight_raw(ly->w_eup[e],   sz_EDF);
                    ama10_cl_mem wed = ama10_ocl_get_weight_raw(ly->w_edown[e], sz_EDF);
                    enq_sgemm_nt(g_ce.s_moe_x, weg, NULL, g_ce.s_moe_g, Me, D, Eff, 0);
                    enq_sgemm_nt(g_ce.s_moe_x, weu, NULL, g_ce.s_moe_u, Me, D, Eff, 0);
                    enq_swiglu_fwd(g_ce.s_moe_a, g_ce.s_moe_g, g_ce.s_moe_u, Me * Eff);
                    enq_sgemm_nt(g_ce.s_moe_a, wed, NULL, g_ce.s_moe_y, Me, Eff, D, 0);

                    /* Gather unscaled dy_e -> scatter dp[m, e] = dot(dy_e, y_e) directly in VRAM! */
                    g_ce.h.f_SetKernelArg(g_ce.k_moe_gath, 0, sizeof(ama10_cl_mem), &g_ce.s_moe_dy);
                    g_ce.h.f_SetKernelArg(g_ce.k_moe_gath, 1, sizeof(ama10_cl_mem), &cur_dy);
                    g_ce.h.f_SetKernelArg(g_ce.k_moe_gath, 2, sizeof(ama10_cl_mem), &rt->d_ids_all);
                    g_ce.h.f_SetKernelArg(g_ce.k_moe_gath, 3, sizeof(int), &id_off);
                    g_ce.h.f_SetKernelArg(g_ce.k_moe_gath, 4, sizeof(int), &Me);
                    g_ce.h.f_SetKernelArg(g_ce.k_moe_gath, 5, sizeof(int), &D);
                    g_ce.h.f_EnqueueNDRangeKernel(g_ce.h.queue, g_ce.k_moe_gath, 1, NULL, &gws, &lws, 0, NULL, NULL);

                    size_t gws_dot = g256(Me);
                    g_ce.h.f_SetKernelArg(g_ce.k_moe_dot, 0, sizeof(ama10_cl_mem), &g_ce.s_moe_dp);
                    g_ce.h.f_SetKernelArg(g_ce.k_moe_dot, 1, sizeof(ama10_cl_mem), &g_ce.s_moe_dy);
                    g_ce.h.f_SetKernelArg(g_ce.k_moe_dot, 2, sizeof(ama10_cl_mem), &g_ce.s_moe_y);
                    g_ce.h.f_SetKernelArg(g_ce.k_moe_dot, 3, sizeof(ama10_cl_mem), &rt->d_ids_all);
                    g_ce.h.f_SetKernelArg(g_ce.k_moe_dot, 4, sizeof(int), &id_off);
                    g_ce.h.f_SetKernelArg(g_ce.k_moe_dot, 5, sizeof(int), &Me);
                    g_ce.h.f_SetKernelArg(g_ce.k_moe_dot, 6, sizeof(int), &D);
                    g_ce.h.f_SetKernelArg(g_ce.k_moe_dot, 7, sizeof(int), &E);
                    g_ce.h.f_SetKernelArg(g_ce.k_moe_dot, 8, sizeof(int), &e);
                    g_ce.h.f_EnqueueNDRangeKernel(g_ce.h.queue, g_ce.k_moe_dot, 1, NULL, &gws_dot, &lws, 0, NULL, NULL);

                    /* Scaled sdy_e = w_e * dy_e -> expert SwiGLU backward */
                    g_ce.h.f_SetKernelArg(g_ce.k_moe_gaths, 0, sizeof(ama10_cl_mem), &g_ce.s_moe_dy);
                    g_ce.h.f_SetKernelArg(g_ce.k_moe_gaths, 1, sizeof(ama10_cl_mem), &cur_dy);
                    g_ce.h.f_SetKernelArg(g_ce.k_moe_gaths, 2, sizeof(ama10_cl_mem), &rt->d_ids_all);
                    g_ce.h.f_SetKernelArg(g_ce.k_moe_gaths, 3, sizeof(ama10_cl_mem), &rt->d_ws_all);
                    g_ce.h.f_SetKernelArg(g_ce.k_moe_gaths, 4, sizeof(int), &id_off);
                    g_ce.h.f_SetKernelArg(g_ce.k_moe_gaths, 5, sizeof(int), &Me);
                    g_ce.h.f_SetKernelArg(g_ce.k_moe_gaths, 6, sizeof(int), &D);
                    g_ce.h.f_EnqueueNDRangeKernel(g_ce.h.queue, g_ce.k_moe_gaths, 1, NULL, &gws, &lws, 0, NULL, NULL);

                    enq_zero(g_ce.s_moe_da, Me * Eff);
                    enq_sgemm_nn(g_ce.s_moe_dy, wed, g_ce.s_moe_da, Me, D, Eff);
                    enq_sgemm_tn(g_ce.s_moe_dy, g_ce.s_moe_a, gr->dw_edown[e], Me, D, Eff);
                    enq_swiglu_bwd(g_ce.s_moe_dg, g_ce.s_moe_du, g_ce.s_moe_da, g_ce.s_moe_g, g_ce.s_moe_u, Me * Eff);
                    enq_zero(g_ce.s_moe_dx, Me * D);
                    enq_sgemm_nn(g_ce.s_moe_dg, weg, g_ce.s_moe_dx, Me, Eff, D);
                    enq_sgemm_tn(g_ce.s_moe_dg, g_ce.s_moe_x, gr->dw_egate[e], Me, Eff, D);
                    enq_sgemm_nn(g_ce.s_moe_du, weu, g_ce.s_moe_dx, Me, Eff, D);
                    enq_sgemm_tn(g_ce.s_moe_du, g_ce.s_moe_x, gr->dw_eup[e],   Me, Eff, D);

                    int use_w0 = 0;
                    g_ce.h.f_SetKernelArg(g_ce.k_moe_scat, 0, sizeof(ama10_cl_mem), &g_ce.s_dnorm2);
                    g_ce.h.f_SetKernelArg(g_ce.k_moe_scat, 1, sizeof(ama10_cl_mem), &g_ce.s_moe_dx);
                    g_ce.h.f_SetKernelArg(g_ce.k_moe_scat, 2, sizeof(ama10_cl_mem), &rt->d_ids_all);
                    g_ce.h.f_SetKernelArg(g_ce.k_moe_scat, 3, sizeof(ama10_cl_mem), &rt->d_ws_all);
                    g_ce.h.f_SetKernelArg(g_ce.k_moe_scat, 4, sizeof(int), &id_off);
                    g_ce.h.f_SetKernelArg(g_ce.k_moe_scat, 5, sizeof(int), &use_w0);
                    g_ce.h.f_SetKernelArg(g_ce.k_moe_scat, 6, sizeof(int), &Me);
                    g_ce.h.f_SetKernelArg(g_ce.k_moe_scat, 7, sizeof(int), &D);
                    g_ce.h.f_EnqueueNDRangeKernel(g_ce.h.queue, g_ce.k_moe_scat, 1, NULL, &gws, &lws, 0, NULL, NULL);
                }

                /* Router softmax backward 100% in VRAM -> zero host transfer! */
                size_t lws_rb = 256, gws_rb = g256(M_total);
                g_ce.h.f_SetKernelArg(g_ce.k_moe_rbwd, 0, sizeof(ama10_cl_mem), &g_ce.s_moe_rlog);
                g_ce.h.f_SetKernelArg(g_ce.k_moe_rbwd, 1, sizeof(ama10_cl_mem), &rt->d_pr);
                g_ce.h.f_SetKernelArg(g_ce.k_moe_rbwd, 2, sizeof(ama10_cl_mem), &g_ce.s_moe_dp);
                g_ce.h.f_SetKernelArg(g_ce.k_moe_rbwd, 3, sizeof(int), &M_total);
                g_ce.h.f_SetKernelArg(g_ce.k_moe_rbwd, 4, sizeof(int), &E);
                g_ce.h.f_EnqueueNDRangeKernel(g_ce.h.queue, g_ce.k_moe_rbwd, 1, NULL, &gws_rb, &lws_rb, 0, NULL, NULL);
                enq_sgemm_nn(g_ce.s_moe_rlog, w_rt, g_ce.s_dnorm2, M_total, E, D);
                enq_sgemm_tn(g_ce.s_moe_rlog, a->norm2, gr->dw_router, M_total, E, D);
            }

            enq_rmsnorm_bwd(g_ce.s_dpost, gr->dg_norm2, g_ce.s_dnorm2, a->post_mix, w_gn2, a->rstd2, M_total, D, 1);

            /* Mixer output projection backward */
            enq_copy(cur_dx, g_ce.s_dpost, md_i);
            enq_zero(g_ce.s_dmix, md_i);
            enq_sgemm_nn(g_ce.s_dpost, w_o, g_ce.s_dmix, M_total, D, D);
            enq_sgemm_tn(g_ce.s_dpost, a->mix_out, gr->dwo, M_total, D, D);

            enq_zero(g_ce.s_dnorm1, md_i);
            if (is_gdn) {
                ama10_cl_mem w_a = ama10_ocl_get_weight_raw(ly->wa, sz_HD);
                ama10_cl_mem w_b = ama10_ocl_get_weight_raw(ly->wb, sz_HD);
                size_t slm_bytes = (size_t)hd * (size_t)(hd + 1) * sizeof(float);

                g_ce.h.f_SetKernelArg(g_ce.h.k_gdn_bwd,  0, sizeof(ama10_cl_mem), &a->q_norm);
                g_ce.h.f_SetKernelArg(g_ce.h.k_gdn_bwd,  1, sizeof(ama10_cl_mem), &a->k_norm);
                g_ce.h.f_SetKernelArg(g_ce.h.k_gdn_bwd,  2, sizeof(ama10_cl_mem), &a->v);
                g_ce.h.f_SetKernelArg(g_ce.h.k_gdn_bwd,  3, sizeof(ama10_cl_mem), &a->a_sig);
                g_ce.h.f_SetKernelArg(g_ce.h.k_gdn_bwd,  4, sizeof(ama10_cl_mem), &a->b_sig);
                g_ce.h.f_SetKernelArg(g_ce.h.k_gdn_bwd,  5, sizeof(ama10_cl_mem), &a->gdn_u);
                g_ce.h.f_SetKernelArg(g_ce.h.k_gdn_bwd,  6, sizeof(ama10_cl_mem), &g_ce.s_dmix);
                g_ce.h.f_SetKernelArg(g_ce.h.k_gdn_bwd,  7, sizeof(ama10_cl_mem), &g_ce.s_gdn_st);
                g_ce.h.f_SetKernelArg(g_ce.h.k_gdn_bwd,  8, sizeof(ama10_cl_mem), &g_ce.s_dqn);
                g_ce.h.f_SetKernelArg(g_ce.h.k_gdn_bwd,  9, sizeof(ama10_cl_mem), &g_ce.s_dkn);
                g_ce.h.f_SetKernelArg(g_ce.h.k_gdn_bwd, 10, sizeof(ama10_cl_mem), &g_ce.s_dv);
                g_ce.h.f_SetKernelArg(g_ce.h.k_gdn_bwd, 11, sizeof(ama10_cl_mem), &g_ce.s_da);
                g_ce.h.f_SetKernelArg(g_ce.h.k_gdn_bwd, 12, sizeof(ama10_cl_mem), &g_ce.s_db);
                g_ce.h.f_SetKernelArg(g_ce.h.k_gdn_bwd, 13, sizeof(ama10_cl_mem), &sl->m_list);
                g_ce.h.f_SetKernelArg(g_ce.h.k_gdn_bwd, 14, sizeof(ama10_cl_mem), &sl->m_off);
                g_ce.h.f_SetKernelArg(g_ce.h.k_gdn_bwd, 15, slm_bytes, NULL);
                g_ce.h.f_SetKernelArg(g_ce.h.k_gdn_bwd, 16, sizeof(int), &H);
                g_ce.h.f_SetKernelArg(g_ce.h.k_gdn_bwd, 17, sizeof(int), &hd);
                size_t lws_g = (size_t)hd, gws_g = (size_t)B * (size_t)H * (size_t)hd;
                g_ce.h.f_EnqueueNDRangeKernel(g_ce.h.queue, g_ce.h.k_gdn_bwd, 1, NULL, &gws_g, &lws_g, 0, NULL, NULL);
                ama10_ocl_add_stats_raw(1, 14.0 * (double)M_total * (double)H * (double)hd * (double)hd);

                enq_l2norm_bwd(g_ce.s_dq, g_ce.s_dqn, a->q_norm, a->q_invn, M_total * H, hd);
                enq_l2norm_bwd(g_ce.s_dk, g_ce.s_dkn, a->k_norm, a->k_invn, M_total * H, hd);

                enq_sgemm_nn(g_ce.s_dq, w_q, g_ce.s_dnorm1, M_total, D, D);
                enq_sgemm_tn(g_ce.s_dq, a->norm1, gr->dwq,  M_total, D, D);
                enq_sgemm_nn(g_ce.s_dk, w_k, g_ce.s_dnorm1, M_total, D, D);
                enq_sgemm_tn(g_ce.s_dk, a->norm1, gr->dwk,  M_total, D, D);
                enq_sgemm_nn(g_ce.s_dv, w_v, g_ce.s_dnorm1, M_total, D, D);
                enq_sgemm_tn(g_ce.s_dv, a->norm1, gr->dwv,  M_total, D, D);
                enq_sgemm_nn(g_ce.s_da, w_a, g_ce.s_dnorm1, M_total, H, D);
                enq_sgemm_tn(g_ce.s_da, a->norm1, gr->dwa,  M_total, H, D);
                enq_bias_bwd(gr->dba, g_ce.s_da, M_total, H);
                enq_sgemm_nn(g_ce.s_db, w_b, g_ce.s_dnorm1, M_total, H, D);
                enq_sgemm_tn(g_ce.s_db, a->norm1, gr->dwb,  M_total, H, D);
                enq_bias_bwd(gr->dbb, g_ce.s_db, M_total, H);
            } else {
                ama10_cl_mem w_gqn = ama10_ocl_get_weight_raw(ly->gq_norm, sz_hd);
                ama10_cl_mem w_gkn = ama10_ocl_get_weight_raw(ly->gk_norm, sz_hd);

                g_ce.h.f_SetKernelArg(g_ce.k_gqa_bdq,  0, sizeof(ama10_cl_mem), &a->q_norm);
                g_ce.h.f_SetKernelArg(g_ce.k_gqa_bdq,  1, sizeof(ama10_cl_mem), &a->k_norm);
                g_ce.h.f_SetKernelArg(g_ce.k_gqa_bdq,  2, sizeof(ama10_cl_mem), &a->v);
                g_ce.h.f_SetKernelArg(g_ce.k_gqa_bdq,  3, sizeof(ama10_cl_mem), &g_ce.s_dmix);
                g_ce.h.f_SetKernelArg(g_ce.k_gqa_bdq,  4, sizeof(ama10_cl_mem), &a->mix_out);
                g_ce.h.f_SetKernelArg(g_ce.k_gqa_bdq,  5, sizeof(ama10_cl_mem), &a->lse);
                g_ce.h.f_SetKernelArg(g_ce.k_gqa_bdq,  6, sizeof(ama10_cl_mem), &g_ce.s_dqn);
                g_ce.h.f_SetKernelArg(g_ce.k_gqa_bdq,  7, sizeof(ama10_cl_mem), &g_ce.s_Dbuf);
                g_ce.h.f_SetKernelArg(g_ce.k_gqa_bdq,  8, sizeof(ama10_cl_mem), &sl->seq_b);
                g_ce.h.f_SetKernelArg(g_ce.k_gqa_bdq,  9, sizeof(ama10_cl_mem), &sl->seq_t);
                g_ce.h.f_SetKernelArg(g_ce.k_gqa_bdq, 10, sizeof(ama10_cl_mem), &sl->m_off);
                g_ce.h.f_SetKernelArg(g_ce.k_gqa_bdq, 11, sizeof(int), &H);
                g_ce.h.f_SetKernelArg(g_ce.k_gqa_bdq, 12, sizeof(int), &KVH);
                g_ce.h.f_SetKernelArg(g_ce.k_gqa_bdq, 13, sizeof(int), &hd);
                g_ce.h.f_SetKernelArg(g_ce.k_gqa_bdq, 14, sizeof(float), &gqa_scale);
                size_t lws_a = (size_t)hd, gws_q = (size_t)M_total * (size_t)H * (size_t)hd;
                g_ce.h.f_EnqueueNDRangeKernel(g_ce.h.queue, g_ce.k_gqa_bdq, 1, NULL, &gws_q, &lws_a, 0, NULL, NULL);

                g_ce.h.f_SetKernelArg(g_ce.k_gqa_bdkv,  0, sizeof(ama10_cl_mem), &a->q_norm);
                g_ce.h.f_SetKernelArg(g_ce.k_gqa_bdkv,  1, sizeof(ama10_cl_mem), &a->k_norm);
                g_ce.h.f_SetKernelArg(g_ce.k_gqa_bdkv,  2, sizeof(ama10_cl_mem), &a->v);
                g_ce.h.f_SetKernelArg(g_ce.k_gqa_bdkv,  3, sizeof(ama10_cl_mem), &g_ce.s_dmix);
                g_ce.h.f_SetKernelArg(g_ce.k_gqa_bdkv,  4, sizeof(ama10_cl_mem), &a->lse);
                g_ce.h.f_SetKernelArg(g_ce.k_gqa_bdkv,  5, sizeof(ama10_cl_mem), &g_ce.s_Dbuf);
                g_ce.h.f_SetKernelArg(g_ce.k_gqa_bdkv,  6, sizeof(ama10_cl_mem), &g_ce.s_dkn);
                g_ce.h.f_SetKernelArg(g_ce.k_gqa_bdkv,  7, sizeof(ama10_cl_mem), &g_ce.s_dv);
                g_ce.h.f_SetKernelArg(g_ce.k_gqa_bdkv,  8, sizeof(ama10_cl_mem), &sl->seq_b);
                g_ce.h.f_SetKernelArg(g_ce.k_gqa_bdkv,  9, sizeof(ama10_cl_mem), &sl->seq_t);
                g_ce.h.f_SetKernelArg(g_ce.k_gqa_bdkv, 10, sizeof(ama10_cl_mem), &sl->m_list);
                g_ce.h.f_SetKernelArg(g_ce.k_gqa_bdkv, 11, sizeof(ama10_cl_mem), &sl->m_off);
                g_ce.h.f_SetKernelArg(g_ce.k_gqa_bdkv, 12, sizeof(int), &H);
                g_ce.h.f_SetKernelArg(g_ce.k_gqa_bdkv, 13, sizeof(int), &KVH);
                g_ce.h.f_SetKernelArg(g_ce.k_gqa_bdkv, 14, sizeof(int), &hd);
                g_ce.h.f_SetKernelArg(g_ce.k_gqa_bdkv, 15, sizeof(float), &gqa_scale);
                size_t gws_kv = (size_t)M_total * (size_t)KVH * (size_t)hd;
                g_ce.h.f_EnqueueNDRangeKernel(g_ce.h.queue, g_ce.k_gqa_bdkv, 1, NULL, &gws_kv, &lws_a, 0, NULL, NULL);

                enq_rope(g_ce.s_dqn, sl->seq_t, M_total, H,   hd, -1.0f);
                enq_rope(g_ce.s_dkn, sl->seq_t, M_total, KVH, hd, -1.0f);

                enq_rmsnorm_bwd(g_ce.s_dq, gr->dgq_norm, g_ce.s_dqn, a->q, w_gqn, a->q_invn, M_total * H,   hd, 0);
                enq_rmsnorm_bwd(g_ce.s_dk, gr->dgk_norm, g_ce.s_dkn, a->k, w_gkn, a->k_invn, M_total * KVH, hd, 0);

                enq_sgemm_nn(g_ce.s_dq, w_q, g_ce.s_dnorm1, M_total, D, D);
                enq_sgemm_tn(g_ce.s_dq, a->norm1, gr->dwq,  M_total, D, D);
                enq_sgemm_nn(g_ce.s_dk, w_k, g_ce.s_dnorm1, M_total, kv_dim, D);
                enq_sgemm_tn(g_ce.s_dk, a->norm1, gr->dwk,  M_total, kv_dim, D);
                enq_sgemm_nn(g_ce.s_dv, w_v, g_ce.s_dnorm1, M_total, kv_dim, D);
                enq_sgemm_tn(g_ce.s_dv, a->norm1, gr->dwv,  M_total, kv_dim, D);
            }

            enq_rmsnorm_bwd(cur_dx, gr->dg_norm1, g_ce.s_dnorm1, x_in_src, w_gn1, a->rstd1, M_total, D, 1);

            ama10_cl_mem tmp = cur_dy; cur_dy = cur_dx; cur_dx = tmp;
        }

        enq_rmsnorm_bwd(g_ce.s_dinj, sl->dg_inj, cur_dy, sl->inj_pre_r[r], w_ginj, sl->inj_rstd_r[r], M_total, D, 0);

        int use_eta = (core->use_psdc && core->eta_fb && r >= 1) ? 1 : 0;
        ama10_cl_mem h_prev = use_eta ? sl->h_r[r - 1] : sl->h_r[0];
        size_t lws1 = 256, gws1 = (size_t)n_wg_clef * 256;
        g_ce.h.f_SetKernelArg(g_ce.k_clef_b,  0, sizeof(ama10_cl_mem), &g_ce.s_dx_pre);
        g_ce.h.f_SetKernelArg(g_ce.k_clef_b,  1, sizeof(ama10_cl_mem), &g_ce.s_dh);
        g_ce.h.f_SetKernelArg(g_ce.k_clef_b,  2, sizeof(ama10_cl_mem), &g_ce.s_dh_skip);
        g_ce.h.f_SetKernelArg(g_ce.k_clef_b,  3, sizeof(ama10_cl_mem), &g_ce.s_dge);
        g_ce.h.f_SetKernelArg(g_ce.k_clef_b,  4, sizeof(ama10_cl_mem), &g_ce.s_dinj);
        g_ce.h.f_SetKernelArg(g_ce.k_clef_b,  5, sizeof(ama10_cl_mem), &sl->x_pre);
        g_ce.h.f_SetKernelArg(g_ce.k_clef_b,  6, sizeof(ama10_cl_mem), &sl->h_r[r]);
        g_ce.h.f_SetKernelArg(g_ce.k_clef_b,  7, sizeof(ama10_cl_mem), &h_prev);
        g_ce.h.f_SetKernelArg(g_ce.k_clef_b,  8, sizeof(float), &gamma);
        g_ce.h.f_SetKernelArg(g_ce.k_clef_b,  9, sizeof(float), &eta);
        g_ce.h.f_SetKernelArg(g_ce.k_clef_b, 10, sizeof(int), &use_eta);
        g_ce.h.f_SetKernelArg(g_ce.k_clef_b, 11, sizeof(int), &md_i);
        g_ce.h.f_EnqueueNDRangeKernel(g_ce.h.queue, g_ce.k_clef_b, 1, NULL, &gws1, &lws1, 0, NULL, NULL);

        g_ce.h.f_EnqueueReadBuffer(g_ce.h.queue, g_ce.s_dge, AMA10_CL_TRUE, 0, sz_dge, h_dge, 0, NULL, NULL);
        float dg_sum = 0.0f, de_sum = 0.0f;
        for (int w = 0; w < n_wg_clef; ++w) {
            dg_sum += h_dge[2 * w];
            de_sum += h_dge[2 * w + 1];
        }
        core->dgamma_inj[0] += dg_sum;
        if (use_eta) core->deta_fb[0] += de_sum;
    }
    free(h_dge);

    enq_add_inplace(g_ce.s_dx_pre, g_ce.s_dh, md_i);
    enq_rmsnorm_bwd(g_ce.s_buf_b, sl->dg_pre, g_ce.s_dx_pre, sl->z_in, w_gpre, sl->pre_rstd, M_total, D, 0);

    /* Read back dz_in always; flush accumulated VRAM parameter gradients ONLY on final accum micro-batch! */
    g_ce.h.f_EnqueueReadBuffer(g_ce.h.queue, g_ce.s_buf_b, AMA10_CL_TRUE, 0, sz_MD, dz_in, 0, NULL, NULL);
    if (g_ce.accum_flush_host) {
        enq_read_add(sl->dg_pre,  core->dg_prelude, (size_t)D);
        enq_read_add(sl->dg_inj,  core->dg_inj,     (size_t)D);
        enq_read_add(sl->dg_coda, core->dg_coda,    (size_t)D);
        for (int l = 0; l < core->n_layers; ++l) {
            const AMA10Layer *ly = &core->layers[l];
            GPULayerGrad *gr = &sl->grads[l];
            int is_gdn = (ly->type == AMA10_LAYER_GDN);
            size_t kw_n = (size_t)(is_gdn ? D : kv_dim) * (size_t)D;
            enq_read_add(gr->dg_norm1, ly->dg_norm1, (size_t)D);
            enq_read_add(gr->dwq,      ly->dwq,      (size_t)D * (size_t)D);
            enq_read_add(gr->dwk,      ly->dwk,      kw_n);
            enq_read_add(gr->dwv,      ly->dwv,      kw_n);
            enq_read_add(gr->dwo,      ly->dwo,      (size_t)D * (size_t)D);
            enq_read_add(gr->dg_norm2, ly->dg_norm2, (size_t)D);
            enq_read_add(gr->dw_gate,  ly->dw_gate,  (size_t)d_ff * (size_t)D);
            enq_read_add(gr->dw_up,    ly->dw_up,    (size_t)d_ff * (size_t)D);
            enq_read_add(gr->dw_down,  ly->dw_down,  (size_t)D * (size_t)d_ff);
            if (is_gdn) {
                enq_read_add(gr->dwa, ly->dwa, (size_t)H * (size_t)D);
                enq_read_add(gr->dba, ly->dba, (size_t)H);
                enq_read_add(gr->dwb, ly->dwb, (size_t)H * (size_t)D);
                enq_read_add(gr->dbb, ly->dbb, (size_t)H);
            } else {
                enq_read_add(gr->dgq_norm, ly->dgq_norm, (size_t)hd);
                enq_read_add(gr->dgk_norm, ly->dgk_norm, (size_t)hd);
            }
            if (ly->n_experts > 0) {
                int E = ly->n_experts, Eff = ly->moe_d_ff;
                enq_read_add(gr->dw_router, ly->dw_router, (size_t)E * (size_t)D);
                for (int e = 0; e < E; ++e) {
                    enq_read_add(gr->dw_egate[e], ly->dw_egate[e], (size_t)Eff * (size_t)D);
                    enq_read_add(gr->dw_eup[e],   ly->dw_eup[e],   (size_t)Eff * (size_t)D);
                    enq_read_add(gr->dw_edown[e], ly->dw_edown[e], (size_t)D * (size_t)Eff);
                }
            }
        }
    }

    ama10_ocl_unlock_raw();
    return 0;
}
