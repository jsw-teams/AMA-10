/*
 * AMA-10 Unified 1.034B MoE + Complete LA-AHE + BDH + CSM + NeDO + Cognitive Policy Engine
 * - 100% Pure C11 + SINGLE OpenCL Compute Backend (SM89 Inline PTX BF16 MMA + Intel FP16 + Portable!)
 * - KUDA-inspired deferred sync, permanent d_ones, GPU-resident CSR chunking, offset-aware zero-copy MoE/Muon,
 *   double-buffered non-blocking 8-bit momentum staging, and high-AI dynamic batch support!
 * - Bit-exact AMU1 checkpoint compatibility with runs/p4_warehouse/checkpoints/ama10_unified_1b.ama!
 */
#include "ama10_unified.h"
#include "ama10_synaptic_graph.h"
#include "ama10_sha256.h"
#include "ama10_jepa_v224_pairs.h"

#include <math.h>
#include <float.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifdef _WIN32
#include <direct.h>
#define AMA10_MKDIR(p) _mkdir(p)
#else
#include <sys/stat.h>
#define AMA10_MKDIR(p) mkdir(p, 0755)
#endif

static uint64_t uni_rng_next(uint64_t *s) {
    uint64_t x = *s ? *s : 0x20261208A10ULL;
    x ^= x << 13; x ^= x >> 7; x ^= x << 17;
    *s = x;
    return x;
}
static float uni_rand_norm(uint64_t *s) {
    double u1 = ((double)(uni_rng_next(s) >> 11) + 1.0) / 9007199254740993.0;
    double u2 = ((double)(uni_rng_next(s) >> 11)) / 9007199254740992.0;
    return (float)(sqrt(-2.0 * log(u1)) * cos(6.283185307179586 * u2));
}
static uint16_t host_f32_to_bf16(float f) {
    uint32_t u = 0; memcpy(&u, &f, 4); u += 0x7FFFu + ((u >> 16) & 1u); return (uint16_t)(u >> 16);
}
static float host_bf16_to_f32(uint16_t h) {
    uint32_t u = ((uint32_t)h) << 16; float f = 0.0f; memcpy(&f, &u, 4); return f;
}
static uint64_t fnv1a_bytes(const void *data, size_t n) {
    const uint8_t *p = (const uint8_t *)data;
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < n; ++i) { h ^= (uint64_t)p[i]; h *= 1099511628211ULL; }
    return h;
}

_Static_assert(sizeof(float) == 4 && FLT_RADIX == 2 && FLT_MANT_DIG == 24 && FLT_MAX_EXP == 128,
               "AMJ tensor payload requires IEEE-754 binary32");
_Static_assert(sizeof(int32_t) == 4 && sizeof(uint64_t) == 8, "AMJ schema requires fixed-width integers");
_Static_assert(sizeof(int) == 4, "AMA-10 config uses 32-bit int fields");
_Static_assert(sizeof(ama10_unified_cfg_t) == 92, "AMJ config schema assumes the 23-field v2 layout");

static int host_is_little_endian(void) {
    const uint16_t x = 1;
    return *((const uint8_t *)&x) == 1;
}

static int write_u32le(FILE *fp, uint32_t x) {
    uint8_t b[4] = {(uint8_t)x, (uint8_t)(x >> 8), (uint8_t)(x >> 16), (uint8_t)(x >> 24)};
    return fwrite(b, 1, sizeof(b), fp) == sizeof(b) ? 0 : -1;
}
static int read_u32le(FILE *fp, uint32_t *out) {
    uint8_t b[4];
    if (!out || fread(b, 1, sizeof(b), fp) != sizeof(b)) return -1;
    *out = (uint32_t)b[0] | ((uint32_t)b[1] << 8) | ((uint32_t)b[2] << 16) | ((uint32_t)b[3] << 24);
    return 0;
}
static int write_u64le(FILE *fp, uint64_t x) {
    uint8_t b[8]; for (unsigned i = 0; i < 8; ++i) b[i] = (uint8_t)(x >> (8u * i));
    return fwrite(b, 1, sizeof(b), fp) == sizeof(b) ? 0 : -1;
}
static int read_u64le(FILE *fp, uint64_t *out) {
    uint8_t b[8]; if (!out || fread(b, 1, sizeof(b), fp) != sizeof(b)) return -1;
    uint64_t x = 0; for (unsigned i = 0; i < 8; ++i) x |= (uint64_t)b[i] << (8u * i); *out = x;
    return 0;
}
static int write_f32le(FILE *fp, float x) { uint32_t u = 0; memcpy(&u, &x, sizeof(u)); return write_u32le(fp, u); }
static int read_f32le(FILE *fp, float *out) { uint32_t u = 0; if (read_u32le(fp, &u) != 0) return -1; memcpy(out, &u, sizeof(u)); return 0; }
static int write_f32_array(FILE *fp, const float *x, size_t n) {
    for (size_t i = 0; i < n; ++i) if (write_f32le(fp, x[i]) != 0) return -1;
    return 0;
}
static int read_f32_array(FILE *fp, float *x, size_t n) {
    for (size_t i = 0; i < n; ++i) if (read_f32le(fp, &x[i]) != 0) return -1;
    return 0;
}

static int write_amj_cfg_v2(FILE *fp, const ama10_unified_cfg_t *c) {
    const int32_t i0[12] = {c->byte_vocab_size,c->hidden_size,c->num_layers,c->num_heads,c->num_kv_heads,c->head_dim,
                            c->ffn_dim,c->num_experts,c->top_k_experts,c->max_byte_len,c->max_core_len,c->batch_size};
    const float f[8] = {c->target_ratio,c->lambda_ratio,c->lambda_label,c->lambda_inv,c->lambda_val,c->lambda_mem,c->lambda_comp,c->label_dropout};
    const int32_t i1[3] = {c->use_joint_a12,c->use_muon_opt,c->use_nedo_ctrl};
    for (size_t i = 0; i < 12; ++i) if (write_u32le(fp, (uint32_t)i0[i]) != 0) return -1;
    if (write_f32_array(fp, f, 8) != 0) return -1;
    for (size_t i = 0; i < 3; ++i) if (write_u32le(fp, (uint32_t)i1[i]) != 0) return -1;
    return 0;
}
static int read_amj_cfg_v2(FILE *fp, ama10_unified_cfg_t *c) {
    int32_t *i0[12] = {&c->byte_vocab_size,&c->hidden_size,&c->num_layers,&c->num_heads,&c->num_kv_heads,&c->head_dim,
                       &c->ffn_dim,&c->num_experts,&c->top_k_experts,&c->max_byte_len,&c->max_core_len,&c->batch_size};
    float *f[8] = {&c->target_ratio,&c->lambda_ratio,&c->lambda_label,&c->lambda_inv,&c->lambda_val,&c->lambda_mem,&c->lambda_comp,&c->label_dropout};
    int32_t *i1[3] = {&c->use_joint_a12,&c->use_muon_opt,&c->use_nedo_ctrl};
    uint32_t u = 0;
    for (size_t i = 0; i < 12; ++i) { if (read_u32le(fp, &u) != 0) return -1; *i0[i] = (int32_t)u; }
    for (size_t i = 0; i < 8; ++i) if (read_f32le(fp, f[i]) != 0) return -1;
    for (size_t i = 0; i < 3; ++i) { if (read_u32le(fp, &u) != 0) return -1; *i1[i] = (int32_t)u; }
    return 0;
}

static int sha256_file_path(const char *path, uint8_t digest[32], uint64_t *out_bytes) {
    if (!path || !digest) return -1;
    FILE *fp = fopen(path, "rb"); if (!fp) return -2;
    ama10_sha256_ctx_t ctx; ama10_sha256_init(&ctx);
    uint8_t buf[65536]; uint64_t total = 0;
    for (;;) {
        size_t n = fread(buf, 1, sizeof(buf), fp);
        if (n) { ama10_sha256_update(&ctx, buf, n); total += (uint64_t)n; }
        if (n < sizeof(buf)) { if (ferror(fp)) { fclose(fp); return -3; } break; }
    }
    if (fclose(fp) != 0) return -3;
    ama10_sha256_final(&ctx, digest);
    if (out_bytes) *out_bytes = total;
    return 0;
}

static int verify_sha256_trailer(FILE *fp, const char magic[4], uint8_t out_digest[32]) {
    if (!fp || !magic) return -1;
    uint8_t tail[36], combo[65536 + 36]; size_t tail_len = 0;
    ama10_sha256_ctx_t ctx; ama10_sha256_init(&ctx);
    if (fseek(fp, 0, SEEK_SET) != 0) return -2;
    for (;;) {
        uint8_t chunk[65536]; size_t n = fread(chunk, 1, sizeof(chunk), fp);
        if (ferror(fp)) return -2;
        if (n == 0) break;
        memcpy(combo, tail, tail_len); memcpy(combo + tail_len, chunk, n);
        size_t total = tail_len + n;
        if (total > sizeof(tail)) {
            size_t emit = total - sizeof(tail);
            ama10_sha256_update(&ctx, combo, emit);
            memcpy(tail, combo + emit, sizeof(tail)); tail_len = sizeof(tail);
        } else {
            memcpy(tail, combo, total); tail_len = total;
        }
        if (n < sizeof(chunk)) break;
    }
    if (tail_len != sizeof(tail) || memcmp(tail, magic, 4) != 0) return -3;
    uint8_t got[32]; ama10_sha256_final(&ctx, got);
    if (memcmp(got, tail + 4, 32) != 0) return -4;
    if (out_digest) memcpy(out_digest, got, 32);
    return fseek(fp, 0, SEEK_SET) == 0 ? 0 : -2;
}

static int append_sha256_trailer(const char *path, const char magic[4]) {
    uint8_t digest[32];
    if (sha256_file_path(path, digest, NULL) != 0) return -1;
    FILE *fp = fopen(path, "ab"); if (!fp) return -2;
    int ok = fwrite(magic, 1, 4, fp) == 4 && fwrite(digest, 1, sizeof(digest), fp) == sizeof(digest);
    if (fclose(fp) != 0) ok = 0;
    return ok ? 0 : -3;
}

static void init_f32_norm(ama10_ocl_ctx_t *ocl, ama10_cl_mem_t buf, size_t n, float std, uint64_t *rng) {
    float *h = (float *)malloc(n * sizeof(float));
    if (!h) return;
    for (size_t i = 0; i < n; ++i) h[i] = uni_rand_norm(rng) * std;
    ama10_ocl_h2d(ocl, buf, 0, h, n * sizeof(float));
    free(h);
}
static void init_f32_const(ama10_ocl_ctx_t *ocl, ama10_cl_mem_t buf, size_t n, float val) {
    float *h = (float *)malloc(n * sizeof(float));
    if (!h) return;
    for (size_t i = 0; i < n; ++i) h[i] = val;
    ama10_ocl_h2d(ocl, buf, 0, h, n * sizeof(float));
    free(h);
}
static void init_bf16_norm(ama10_ocl_ctx_t *ocl, ama10_cl_mem_t buf, size_t n, float std, uint64_t *rng) {
    uint16_t *h = (uint16_t *)malloc(n * sizeof(uint16_t));
    if (!h) return;
    for (size_t i = 0; i < n; ++i) h[i] = host_f32_to_bf16(uni_rand_norm(rng) * std);
    ama10_ocl_h2d(ocl, buf, 0, h, n * sizeof(uint16_t));
    free(h);
}
static int launch_f32_to_bf16(ama10_unified_t *m, ama10_cl_mem_t src, ama10_cl_mem_t dst, int n) {
    if (!m || !src || !dst || n <= 0) return -1;
    ama10_cl_kernel_t k = m->kern.k_f32_to_bf16;
    if (ama10_ocl_set_arg(k, 0, sizeof(src), &src) != 0 ||
        ama10_ocl_set_arg(k, 1, sizeof(dst), &dst) != 0 ||
        ama10_ocl_set_arg(k, 2, sizeof(n), &n) != 0) return -2;
    return ama10_ocl_launch_1d(&m->ocl, k, (size_t)n, 256);
}

/* Deterministic one-way CORE tensor migration. The legacy tensors are used
   only as conversion donors; no legacy temporal path remains active. */
static int map_core_temporal_to_jepa(ama10_unified_t *m) {
    if (!m || !m->jepa_core.initialized) return -1;
    const size_t D = (size_t)m->cfg.hidden_size;
    const size_t KV = (size_t)m->cfg.num_kv_heads * (size_t)m->cfg.head_dim;
    const int qpkv = (m->cfg.num_kv_heads > 0) ? m->cfg.num_heads / m->cfg.num_kv_heads : 0;
    if (D < AMA10_JEPA_CELL_NODES || KV == 0 || qpkv <= 0 || m->cfg.head_dim <= 0) return -2;
    const size_t wxn = (size_t)AMA10_JEPA_CELL_NODES * D;
    const size_t won = D * (size_t)AMA10_JEPA_GRAPH_NODES;
    for (int l = 0; l < m->cfg.num_layers; ++l) {
        ama10_uni_layer_t *ly = &m->layers[l];
        float *wxh = (float *)malloc(wxn * sizeof(float));
        float *woh = (float *)calloc(won, sizeof(float));
        if (!wxh || !woh) { free(wxh); free(woh); return -3; }
        if (ly->is_gqa) {
            uint16_t *wv = (uint16_t *)malloc(KV * D * sizeof(uint16_t));
            uint16_t *wo = (uint16_t *)malloc(D * D * sizeof(uint16_t));
            if (!wv || !wo || !ly->wv || !ly->wo ||
                ama10_ocl_d2h(&m->ocl, wv, ly->wv, 0, KV * D * sizeof(uint16_t)) != 0 ||
                ama10_ocl_d2h(&m->ocl, wo, ly->wo, 0, D * D * sizeof(uint16_t)) != 0) {
                free(wv); free(wo); free(wxh); free(woh); return -4;
            }
            for (int cell = 0; cell < AMA10_JEPA_CELL_NODES; ++cell) {
                int qhead = cell / m->cfg.head_dim;
                int kvhead = qhead / qpkv;
                int wv_row = kvhead * m->cfg.head_dim + cell % m->cfg.head_dim;
                if (wv_row < 0 || wv_row >= (int)KV) {
                    free(wv); free(wo); free(wxh); free(woh); return -5;
                }
                for (size_t d = 0; d < D; ++d)
                    wxh[(size_t)cell * D + d] = host_bf16_to_f32(wv[(size_t)wv_row * D + d]);
            }
            for (size_t d = 0; d < D; ++d)
                for (size_t cell = 0; cell < AMA10_JEPA_CELL_NODES; ++cell)
                    woh[d * AMA10_JEPA_GRAPH_NODES + cell] = host_bf16_to_f32(wo[d * D + cell]);
            free(wv); free(wo);
        } else {
            uint16_t *wx = (uint16_t *)malloc(wxn * sizeof(uint16_t));
            uint16_t *wo = (uint16_t *)malloc(D * (size_t)AMA10_JEPA_CELL_NODES * sizeof(uint16_t));
            if (!wx || !wo || !ly->w_bdh_x || !ly->w_bdh_o ||
                ama10_ocl_d2h(&m->ocl, wx, ly->w_bdh_x, 0, wxn * sizeof(uint16_t)) != 0 ||
                ama10_ocl_d2h(&m->ocl, wo, ly->w_bdh_o, 0, D * (size_t)AMA10_JEPA_CELL_NODES * sizeof(uint16_t)) != 0) {
                free(wx); free(wo); free(wxh); free(woh); return -6;
            }
            for (size_t i = 0; i < wxn; ++i) wxh[i] = host_bf16_to_f32(wx[i]);
            for (size_t d = 0; d < D; ++d)
                for (size_t cell = 0; cell < AMA10_JEPA_CELL_NODES; ++cell)
                    woh[d * AMA10_JEPA_GRAPH_NODES + cell] = host_bf16_to_f32(wo[d * AMA10_JEPA_CELL_NODES + cell]);
            free(wx); free(wo);
        }
        for (size_t d = 0; d < D; ++d) {
            for (int h = 0; h < AMA10_SYN_MICRO_HUBS; ++h) {
                size_t dst = d * AMA10_JEPA_GRAPH_NODES + AMA10_JEPA_CELL_NODES + (size_t)h;
                size_t base = d * AMA10_JEPA_GRAPH_NODES + (size_t)h * AMA10_SYN_NEURONS_PER_MICRO;
                float sum = 0.0f;
                for (int q = 0; q < AMA10_SYN_NEURONS_PER_MICRO; ++q) sum += woh[base + (size_t)q];
                woh[dst] = sum / (float)AMA10_SYN_NEURONS_PER_MICRO;
            }
            for (int h = 0; h < AMA10_SYN_CIRCUITS; ++h) {
                size_t dst = d * AMA10_JEPA_GRAPH_NODES + AMA10_JEPA_CELL_NODES + AMA10_SYN_MICRO_HUBS + (size_t)h;
                size_t base = d * AMA10_JEPA_GRAPH_NODES + AMA10_JEPA_CELL_NODES + (size_t)h * AMA10_SYN_MICRO_PER_CIRCUIT;
                float sum = 0.0f;
                for (int q = 0; q < AMA10_SYN_MICRO_PER_CIRCUIT; ++q) sum += woh[base + (size_t)q];
                woh[dst] = sum / (float)AMA10_SYN_MICRO_PER_CIRCUIT;
            }
        }
        int rc = (ama10_ocl_h2d(&m->ocl, ly->jepa_wx_master, 0, wxh, wxn * sizeof(float)) != 0 ||
                  ama10_ocl_h2d(&m->ocl, ly->jepa_wo_master, 0, woh, won * sizeof(float)) != 0 ||
                  launch_f32_to_bf16(m, ly->jepa_wx_master, ly->jepa_wx, (int)wxn) != 0 ||
                  launch_f32_to_bf16(m, ly->jepa_wo_master, ly->jepa_wo, (int)won) != 0) ? -7 : 0;
        free(wxh); free(woh);
        if (rc != 0) return rc;
    }
    ama10_ocl_finish(&m->ocl);
    return 0;
}

void ama10_unified_default_cfg(ama10_unified_cfg_t *cfg) {
    memset(cfg, 0, sizeof(*cfg));
    cfg->byte_vocab_size = 320;
    cfg->hidden_size     = 768;
    cfg->num_layers      = 16;
    cfg->num_heads       = 12;
    cfg->num_kv_heads    = 4;
    cfg->head_dim        = 64;
    cfg->ffn_dim         = 1536;
    cfg->num_experts     = 4;
    cfg->top_k_experts   = 2;
    cfg->max_byte_len    = 1024;
    cfg->max_core_len    = 640;
    cfg->batch_size      = 1;
    cfg->target_ratio    = 3.8f;
    cfg->lambda_ratio    = 0.0f;
    cfg->lambda_label    = 0.0f;
    cfg->lambda_inv      = 0.0f;
    cfg->lambda_val      = 0.05f;
    cfg->lambda_mem      = 0.01f;
    cfg->lambda_comp     = 0.02f;
    cfg->label_dropout   = 0.50f;
    cfg->use_joint_a12   = 0;
    cfg->use_muon_opt    = 1;
    cfg->use_nedo_ctrl   = 1;
}

/* ==================== HELPER KERNEL DISPATCHERS ==================== */
static void launch_add(ama10_unified_t *m, ama10_cl_mem_t a, ama10_cl_mem_t b, ama10_cl_mem_t o, int n) {
    ama10_cl_kernel_t k = m->kern.k_add_f32;
    ama10_ocl_set_arg(k, 0, sizeof(a), &a); ama10_ocl_set_arg(k, 1, sizeof(b), &b);
    ama10_ocl_set_arg(k, 2, sizeof(o), &o); ama10_ocl_set_arg(k, 3, sizeof(n), &n);
    ama10_ocl_launch_1d(&m->ocl, k, (size_t)n, 256);
}
static void launch_axpby(ama10_unified_t *m, ama10_cl_mem_t a, ama10_cl_mem_t b, ama10_cl_mem_t o, float al, float be, int n) {
    ama10_cl_kernel_t k = m->kern.k_axpby_f32;
    ama10_ocl_set_arg(k, 0, sizeof(a), &a); ama10_ocl_set_arg(k, 1, sizeof(b), &b);
    ama10_ocl_set_arg(k, 2, sizeof(o), &o); ama10_ocl_set_arg(k, 3, sizeof(al), &al);
    ama10_ocl_set_arg(k, 4, sizeof(be), &be); ama10_ocl_set_arg(k, 5, sizeof(n), &n);
    ama10_ocl_launch_1d(&m->ocl, k, (size_t)n, 256);
}
static void launch_rmsnorm_fwd(ama10_unified_t *m, ama10_cl_mem_t x, ama10_cl_mem_t w, ama10_cl_mem_t y, ama10_cl_mem_t rstd, int BT, int D) {
    float eps = 1e-6f;
    ama10_cl_kernel_t k = m->kern.k_rmsnorm_fwd;
    ama10_ocl_set_arg(k, 0, sizeof(x), &x); ama10_ocl_set_arg(k, 1, sizeof(w), &w);
    ama10_ocl_set_arg(k, 2, sizeof(y), &y); ama10_ocl_set_arg(k, 3, sizeof(rstd), &rstd);
    ama10_ocl_set_arg(k, 4, sizeof(BT), &BT); ama10_ocl_set_arg(k, 5, sizeof(D), &D);
    ama10_ocl_set_arg(k, 6, sizeof(eps), &eps);
    ama10_ocl_launch_1d(&m->ocl, k, (size_t)BT * 128, 128);
}
static void launch_rmsnorm_bwd(ama10_unified_t *m, ama10_cl_mem_t x, ama10_cl_mem_t w, ama10_cl_mem_t rstd, ama10_cl_mem_t dy, ama10_cl_mem_t dx, ama10_cl_mem_t dw, int BT, int D) {
    ama10_cl_kernel_t k = m->kern.k_rmsnorm_bwd;
    ama10_ocl_set_arg(k, 0, sizeof(x), &x); ama10_ocl_set_arg(k, 1, sizeof(w), &w);
    ama10_ocl_set_arg(k, 2, sizeof(rstd), &rstd); ama10_ocl_set_arg(k, 3, sizeof(dy), &dy);
    ama10_ocl_set_arg(k, 4, sizeof(dx), &dx); ama10_ocl_set_arg(k, 5, sizeof(dw), &dw);
    ama10_ocl_set_arg(k, 6, sizeof(BT), &BT); ama10_ocl_set_arg(k, 7, sizeof(D), &D);
    ama10_ocl_launch_1d(&m->ocl, k, (size_t)BT * 128, 128);
}
static void launch_accum_q8_sr(ama10_unified_t *m, ama10_cl_mem_t src_f32, ama10_cl_mem_t dst_qg, size_t qg_off, ama10_cl_mem_t dst_sg, size_t sg_off, int n, int overwrite) {
    uint64_t qoff = (uint64_t)qg_off, soff = (uint64_t)sg_off;
    uint32_t seed = (uint32_t)(m->opt_step * 977 + (int)(qg_off & 0xFFFFu) + 13);
    size_t nblk = ((size_t)n + 255ULL) / 256ULL;
    ama10_cl_kernel_t k = m->kern.k_accum_f32_to_q8_sr;
    ama10_ocl_set_arg(k, 0, sizeof(src_f32), &src_f32);
    ama10_ocl_set_arg(k, 1, sizeof(dst_qg), &dst_qg); ama10_ocl_set_arg(k, 2, sizeof(qoff), &qoff);
    ama10_ocl_set_arg(k, 3, sizeof(dst_sg), &dst_sg); ama10_ocl_set_arg(k, 4, sizeof(soff), &soff);
    ama10_ocl_set_arg(k, 5, sizeof(n), &n); ama10_ocl_set_arg(k, 6, sizeof(overwrite), &overwrite);
    ama10_ocl_set_arg(k, 7, sizeof(seed), &seed);
    ama10_ocl_launch_1d(&m->ocl, k, nblk * 256ULL, 256);
}

/* ==================== INIT, AUTONOMOUS RESOURCE ACQUIRE/RELEASE & DESTROY ==================== */
int ama10_unified_init(ama10_unified_t *m, const ama10_unified_cfg_t *cfg, int ocl_platform, int ocl_device) {
    if (!m || !cfg) return -1;
    memset(m, 0, sizeof(*m));
    m->cfg = *cfg;
    if (m->cfg.max_core_len <= 0 || m->cfg.max_core_len > m->cfg.max_byte_len)
        m->cfg.max_core_len = m->cfg.max_byte_len;
    if (ama10_ocl_init(&m->ocl, ocl_platform, ocl_device) != 0) return -2;
    if (ama10_ocl_kernels_init(&m->kern, &m->ocl) != 0) { ama10_ocl_destroy(&m->ocl); return -3; }
    if (ama10_ocl_upload_chunk_init(&m->transfer_chunk, &m->ocl, 4,
                                    AMA10_MORPH_MAX * sizeof(uint16_t) + 3 * sizeof(int)) != 0) {
        ama10_ocl_kernels_destroy(&m->kern);
        ama10_ocl_destroy(&m->ocl);
        return -4;
    }

    const size_t V  = (size_t)cfg->byte_vocab_size, D = (size_t)cfg->hidden_size;
    const size_t KV = (size_t)(cfg->num_kv_heads * cfg->head_dim), F = (size_t)cfg->ffn_dim;
    const size_t Dh = (size_t)cfg->head_dim;
    const size_t E  = (size_t)(cfg->num_experts > 1 ? cfg->num_experts : 1);
    const size_t BD = (size_t)AMA10_BDH_TOTAL;
    const size_t BL = (size_t)cfg->batch_size * (size_t)cfg->max_byte_len;
    const size_t BM = (size_t)cfg->batch_size * (size_t)m->cfg.max_core_len;
    uint64_t rng = 0x414D413130554E49ULL;

    /* Self-Designed AMA-Morph Cell Interface + Zero-Bypass AMA-CellDec Byte Speller */
    m->w_byte_emb  = ama10_ocl_alloc(&m->ocl, V * D * sizeof(float));
    m->w_bos_core  = ama10_ocl_alloc(&m->ocl, D * sizeof(float));
    m->w_slot_enc  = ama10_ocl_alloc(&m->ocl, (size_t)AMA10_MORPH_MAX * D * sizeof(float));
    m->w_len_enc   = ama10_ocl_alloc(&m->ocl, (size_t)AMA10_MORPH_MAX * D * sizeof(float));
    m->w_slot_dec  = ama10_ocl_alloc(&m->ocl, (size_t)AMA10_MORPH_MAX * D * sizeof(float));
    m->w_pref_slot = ama10_ocl_alloc(&m->ocl, (size_t)AMA10_MORPH_MAX * D * sizeof(float));
    m->w_dec_ln    = ama10_ocl_alloc(&m->ocl, D * sizeof(float));
    m->w_ln_f      = ama10_ocl_alloc(&m->ocl, D * sizeof(float));
    m->w_core_ln   = ama10_ocl_alloc(&m->ocl, D * sizeof(float));
    m->w_dec_gate  = ama10_ocl_alloc(&m->ocl, F * D * sizeof(uint16_t));
    m->w_dec_up    = ama10_ocl_alloc(&m->ocl, F * D * sizeof(uint16_t));
    m->w_dec_down  = ama10_ocl_alloc(&m->ocl, D * F * sizeof(uint16_t));

    float out_std = 0.02f / sqrtf(2.0f * (float)cfg->num_layers);
    init_f32_norm(&m->ocl, m->w_byte_emb, V * D, 0.02f, &rng);
    init_f32_norm(&m->ocl, m->w_bos_core, D, 0.02f, &rng);
    init_f32_norm(&m->ocl, m->w_slot_enc, (size_t)AMA10_MORPH_MAX * D, 0.15f, &rng);
    init_f32_norm(&m->ocl, m->w_len_enc,  (size_t)AMA10_MORPH_MAX * D, 0.02f, &rng);
    init_f32_norm(&m->ocl, m->w_slot_dec, (size_t)AMA10_MORPH_MAX * D, 0.10f, &rng);
    init_f32_norm(&m->ocl, m->w_pref_slot,(size_t)AMA10_MORPH_MAX * D, 0.15f, &rng);
    init_f32_const(&m->ocl, m->w_dec_ln, D, 1.0f);
    init_f32_const(&m->ocl, m->w_ln_f, D, 1.0f);
    init_f32_const(&m->ocl, m->w_core_ln, D, 1.0f);
    init_bf16_norm(&m->ocl, m->w_dec_gate, F * D, 0.02f, &rng);
    init_bf16_norm(&m->ocl, m->w_dec_up,   F * D, 0.02f, &rng);
    init_bf16_norm(&m->ocl, m->w_dec_down, D * F, out_std, &rng);

    size_t opt_el = 0;
    #define A256(x) (((x) + 255ULL) & ~255ULL)
    m->opt_off_dec_gate = opt_el; opt_el = A256(opt_el + F * D);
    m->opt_off_dec_up   = opt_el; opt_el = A256(opt_el + F * D);
    m->opt_off_dec_down = opt_el; opt_el = A256(opt_el + D * F);

    uint64_t core_mixer_p = 0;
    for (int l = 0; l < cfg->num_layers; ++l) {
        ama10_uni_layer_t *ly = &m->layers[l];
        ly->is_gqa = AMA10_LAYER_IS_GQA(l) ? 1 : 0;
        ly->ln1_w    = ama10_ocl_alloc(&m->ocl, D * sizeof(float));
        ly->ln2_w    = ama10_ocl_alloc(&m->ocl, D * sizeof(float));
        ly->w_router = ama10_ocl_alloc(&m->ocl, E * D * sizeof(float));
        ly->w_gate   = ama10_ocl_alloc(&m->ocl, E * F * D * sizeof(uint16_t));
        ly->w_up     = ama10_ocl_alloc(&m->ocl, E * F * D * sizeof(uint16_t));
        ly->w_down   = ama10_ocl_alloc(&m->ocl, E * D * F * sizeof(uint16_t));
        if (!ly->w_down) { ama10_unified_destroy(m); return -4; }

        init_f32_const(&m->ocl, ly->ln1_w, D, 1.0f);
        init_f32_const(&m->ocl, ly->ln2_w, D, 1.0f);
        init_f32_norm(&m->ocl, ly->w_router, E * D, 0.01f, &rng);
        init_bf16_norm(&m->ocl, ly->w_gate, E * F * D, 0.02f, &rng);
        init_bf16_norm(&m->ocl, ly->w_up,   E * F * D, 0.02f, &rng);
        init_bf16_norm(&m->ocl, ly->w_down, E * D * F, out_std, &rng);

        /* The 16 temporal mixer slots are replaced by one typed JEPA core.
           Each slot owns Wx[768,D] and Wo[D,828] in FP32 master format. */
        ly->jepa_wx = ama10_ocl_alloc(&m->ocl, (size_t)AMA10_JEPA_CELL_NODES * D * sizeof(uint16_t));
        ly->jepa_wo = ama10_ocl_alloc(&m->ocl, D * (size_t)AMA10_JEPA_GRAPH_NODES * sizeof(uint16_t));
        ly->jepa_wx_master = ama10_ocl_alloc(&m->ocl, (size_t)AMA10_JEPA_CELL_NODES * D * sizeof(float));
        ly->jepa_wo_master = ama10_ocl_alloc(&m->ocl, D * (size_t)AMA10_JEPA_GRAPH_NODES * sizeof(float));
        if (!ly->jepa_wx || !ly->jepa_wo || !ly->jepa_wx_master || !ly->jepa_wo_master) { ama10_unified_destroy(m); return -4; }
        init_f32_norm(&m->ocl, ly->jepa_wx_master, (size_t)AMA10_JEPA_CELL_NODES * D, 0.02f, &rng);
        init_f32_norm(&m->ocl, ly->jepa_wo_master, D * (size_t)AMA10_JEPA_GRAPH_NODES, out_std, &rng);

        if (ly->is_gqa) {
            /* Global QK-RMSNorm GQA Anchor Layer (every 4th layer: L3, L7, L11, L15 -> 4x smaller KV cache!) */
            ly->q_norm_w = ama10_ocl_alloc(&m->ocl, Dh * sizeof(float));
            ly->k_norm_w = ama10_ocl_alloc(&m->ocl, Dh * sizeof(float));
            ly->wq       = ama10_ocl_alloc(&m->ocl, D * D * sizeof(uint16_t));
            ly->wk       = ama10_ocl_alloc(&m->ocl, KV * D * sizeof(uint16_t));
            ly->wv       = ama10_ocl_alloc(&m->ocl, KV * D * sizeof(uint16_t));
            ly->wo       = ama10_ocl_alloc(&m->ocl, D * D * sizeof(uint16_t));
            init_f32_const(&m->ocl, ly->q_norm_w, Dh, 1.0f);
            init_f32_const(&m->ocl, ly->k_norm_w, Dh, 1.0f);
            init_bf16_norm(&m->ocl, ly->wq, D * D, 0.02f, &rng);
            init_bf16_norm(&m->ocl, ly->wk, KV * D, 0.02f, &rng);
            init_bf16_norm(&m->ocl, ly->wv, KV * D, 0.02f, &rng);
            init_bf16_norm(&m->ocl, ly->wo, D * D, out_std, &rng);
            ly->opt_off_wq = opt_el; opt_el = A256(opt_el + D * D);
            ly->opt_off_wk = opt_el; opt_el = A256(opt_el + KV * D);
            ly->opt_off_wv = opt_el; opt_el = A256(opt_el + KV * D);
            ly->opt_off_wo = opt_el; opt_el = A256(opt_el + D * D);
            core_mixer_p += (uint64_t)(2 * D + E * D);
        } else {
            /* Pure 12-Head Scale-Invariant Learned-Threshold Sparse BDH-GPU Synaptic Layer (ZERO GQA crutch!) */
            ly->w_bdh_x   = ama10_ocl_alloc(&m->ocl, BD * D * sizeof(uint16_t));
            ly->w_bdh_v   = ama10_ocl_alloc(&m->ocl, BD * D * sizeof(uint16_t));
            ly->w_bdh_g   = ama10_ocl_alloc(&m->ocl, BD * D * sizeof(uint16_t));
            ly->w_bdh_o   = ama10_ocl_alloc(&m->ocl, D * BD * sizeof(uint16_t));
            ly->a_bdh_lam = ama10_ocl_alloc(&m->ocl, AMA10_BDH_HEADS * sizeof(float));
            ly->b_bdh_thr = ama10_ocl_alloc(&m->ocl, AMA10_BDH_HEADS * sizeof(float));
            if (!ly->w_bdh_o) { ama10_unified_destroy(m); return -4; }
            init_bf16_norm(&m->ocl, ly->w_bdh_x, BD * D, 0.02f, &rng);
            init_bf16_norm(&m->ocl, ly->w_bdh_v, BD * D, 0.02f, &rng);
            init_bf16_norm(&m->ocl, ly->w_bdh_g, BD * D, 0.02f, &rng);
            init_bf16_norm(&m->ocl, ly->w_bdh_o, D * BD, out_std, &rng);
            float lams[AMA10_BDH_HEADS], thrs[AMA10_BDH_HEADS];
            for (int h = 0; h < AMA10_BDH_HEADS; ++h) {
                lams[h] = -0.2f + 0.42f * (float)h; /* spans fast local working memory (0.91) to deep episodic persistence (0.994) */
                thrs[h] = -0.35f;                   /* initial biological sparse firing threshold ~0.13 */
            }
            ama10_ocl_h2d(&m->ocl, ly->a_bdh_lam, 0, lams, sizeof(lams));
            ama10_ocl_h2d(&m->ocl, ly->b_bdh_thr, 0, thrs, sizeof(thrs));
            ly->opt_off_bdh_x = opt_el; opt_el = A256(opt_el + BD * D);
            ly->opt_off_bdh_v = opt_el; opt_el = A256(opt_el + BD * D);
            ly->opt_off_bdh_g = opt_el; opt_el = A256(opt_el + BD * D);
            ly->opt_off_bdh_o = opt_el; opt_el = A256(opt_el + D * BD);
            core_mixer_p += (uint64_t)(2 * D + E * D);
        }
        core_mixer_p += (uint64_t)AMA10_JEPA_CELL_NODES * (uint64_t)D +
                        (uint64_t)D * (uint64_t)AMA10_JEPA_GRAPH_NODES +
                        2ULL * (uint64_t)AMA10_JEPA_GRAPH_EDGES +
                        (uint64_t)AMA10_JEPA_GRAPH_NODES;
        ly->opt_off_gate = opt_el; opt_el = A256(opt_el + E * F * D);
        ly->opt_off_up   = opt_el; opt_el = A256(opt_el + E * F * D);
        ly->opt_off_down = opt_el; opt_el = A256(opt_el + E * D * F);
    }
    m->legacy_core_bf16_elems = opt_el;
    for (int l = 0; l < cfg->num_layers; ++l) {
        m->layers[l].opt_off_jepa_wx = opt_el;
        opt_el = A256(opt_el + (size_t)AMA10_JEPA_CELL_NODES * D);
        m->layers[l].opt_off_jepa_wo = opt_el;
        opt_el = A256(opt_el + D * (size_t)AMA10_JEPA_GRAPH_NODES);
    }
    #undef A256
    if (cfg->num_layers <= 0 || cfg->num_layers > AMA10_MAX_LAYERS ||
        ama10_synaptic_graph_build(&m->jepa_graph) != 0 ||
        ama10_jepa_core_init(&m->jepa_core, &m->ocl, &m->jepa_graph,
                             cfg->batch_size, m->cfg.max_core_len, cfg->hidden_size, cfg->num_layers) != 0) {
        ama10_unified_destroy(m);
        return -5;
    }
    /* Fresh initialization is independent of legacy donor tensors. CORE load
       invokes the explicit converter only after all checkpoint bytes arrive. */
    for (int l = 0; l < cfg->num_layers; ++l) {
        ama10_uni_layer_t *ly = &m->layers[l];
        size_t wxn = (size_t)AMA10_JEPA_CELL_NODES * D;
        size_t won = D * (size_t)AMA10_JEPA_GRAPH_NODES;
        if (launch_f32_to_bf16(m, ly->jepa_wx_master, ly->jepa_wx, (int)wxn) != 0 ||
            launch_f32_to_bf16(m, ly->jepa_wo_master, ly->jepa_wo, (int)won) != 0) {
            ama10_unified_destroy(m); return -6;
        }
    }    m->total_core_bf16_elems = opt_el;
    m->active_quant_bits = 16;

    uint64_t codec_p = (uint64_t)(V * D + (4 + 4 * AMA10_MORPH_MAX) * D + 3 * F * D);
    uint64_t per_l_exp = (uint64_t)(3 * F * D);
    m->total_params  = codec_p + core_mixer_p + (uint64_t)cfg->num_layers * E * per_l_exp;
    m->active_params = codec_p + core_mixer_p + (uint64_t)cfg->num_layers * (uint64_t)cfg->top_k_experts * per_l_exp;

    m->d_ids             = ama10_ocl_alloc(&m->ocl, BL * sizeof(uint16_t));
    m->d_targets         = ama10_ocl_alloc(&m->ocl, BL * sizeof(uint16_t));
    m->d_mask            = ama10_ocl_alloc(&m->ocl, BL * sizeof(uint8_t));
    m->d_cell_start      = ama10_ocl_alloc(&m->ocl, BM * sizeof(int));
    m->d_cell_len        = ama10_ocl_alloc(&m->ocl, BM * sizeof(int));
    m->d_cell_cnt        = ama10_ocl_alloc(&m->ocl, (size_t)cfg->batch_size * sizeof(int));
    m->d_byte_cell_idx   = ama10_ocl_alloc(&m->ocl, BL * sizeof(int));
    m->d_byte_open_start = ama10_ocl_alloc(&m->ocl, BL * sizeof(int));
    m->d_byte_open_len   = ama10_ocl_alloc(&m->ocl, BL * sizeof(int));
    m->d_z_in            = ama10_ocl_alloc(&m->ocl, BM * D * sizeof(float));
    m->d_z_out           = ama10_ocl_alloc(&m->ocl, BM * D * sizeof(float));
    m->d_u_dec           = ama10_ocl_alloc(&m->ocl, BL * D * sizeof(float));
    m->d_u_dec_norm      = ama10_ocl_alloc(&m->ocl, BL * D * sizeof(float));
    m->d_u_dec_rstd      = ama10_ocl_alloc(&m->ocl, BL * sizeof(float));
    m->d_dec_g           = ama10_ocl_alloc(&m->ocl, BL * F * sizeof(float));
    m->d_dec_u           = ama10_ocl_alloc(&m->ocl, BL * F * sizeof(float));
    m->d_dec_act         = ama10_ocl_alloc(&m->ocl, BL * F * sizeof(float));
    m->d_dec_out         = ama10_ocl_alloc(&m->ocl, BL * D * sizeof(float));
    m->d_y_dec           = ama10_ocl_alloc(&m->ocl, BL * D * sizeof(float));
    m->d_y_norm          = ama10_ocl_alloc(&m->ocl, BL * D * sizeof(float));
    m->d_rstd_f          = ama10_ocl_alloc(&m->ocl, BL * sizeof(float));
    m->d_logits          = ama10_ocl_alloc(&m->ocl, BL * V * sizeof(float));
    m->d_xnorm_shared    = ama10_ocl_alloc(&m->ocl, BM * D * sizeof(float));
    m->d_tmp_shared      = ama10_ocl_alloc(&m->ocl, BM * D * sizeof(float));
    m->d_h_final         = ama10_ocl_alloc(&m->ocl, BM * D * sizeof(float));
    m->d_h_final_norm    = ama10_ocl_alloc(&m->ocl, BM * D * sizeof(float));
    m->d_rstd_core       = ama10_ocl_alloc(&m->ocl, BM * sizeof(float));
    m->d_moe_x           = ama10_ocl_alloc(&m->ocl, BM * D * sizeof(float));
    m->d_moe_g           = ama10_ocl_alloc(&m->ocl, BM * F * sizeof(float));
    m->d_moe_u           = ama10_ocl_alloc(&m->ocl, BM * F * sizeof(float));
    m->d_moe_act         = ama10_ocl_alloc(&m->ocl, BM * F * sizeof(float));
    m->d_moe_out         = ama10_ocl_alloc(&m->ocl, BM * D * sizeof(float));
    m->d_router_logits   = ama10_ocl_alloc(&m->ocl, BM * E * sizeof(float));
    m->d_moe_load_f      = ama10_ocl_alloc(&m->ocl, 16 * sizeof(float));
    m->d_nedo_phi        = ama10_ocl_alloc(&m->ocl, 4 * sizeof(float));
    m->d_bdh_proj        = ama10_ocl_alloc(&m->ocl, D * sizeof(float));
    m->d_scalars         = ama10_ocl_alloc(&m->ocl, 16 * sizeof(float));
    m->d_loss_z          = ama10_ocl_alloc(&m->ocl, 4 * sizeof(float));
    m->d_ones            = ama10_ocl_alloc(&m->ocl, BM * sizeof(float));
    init_f32_const(&m->ocl, m->d_ones, BM, 1.0f);
    m->d_bdh_tmp         = ama10_ocl_alloc(&m->ocl, BM * BD * sizeof(float));

    for (int l = 0; l < cfg->num_layers; ++l) {
        ama10_uni_layer_t *ly = &m->layers[l];
        ly->x_in         = ama10_ocl_alloc(&m->ocl, BM * D * sizeof(float));
        ly->h_mid        = ama10_ocl_alloc(&m->ocl, BM * D * sizeof(float));
        ly->rstd1        = ama10_ocl_alloc(&m->ocl, BM * sizeof(float));
        ly->rstd2        = ama10_ocl_alloc(&m->ocl, BM * sizeof(float));
        ly->router_probs = ama10_ocl_alloc(&m->ocl, BM * E * sizeof(float));
        ly->moe_gates    = ama10_ocl_alloc(&m->ocl, E * BM * sizeof(float));
        ly->moe_top_idx  = ama10_ocl_alloc(&m->ocl, BM * (size_t)cfg->top_k_experts * sizeof(int));
        ly->moe_e_idx    = ama10_ocl_alloc(&m->ocl, E * BM * sizeof(int));
        ly->moe_e_cnt    = ama10_ocl_alloc(&m->ocl, 16 * sizeof(int));
        if (ly->is_gqa) {
            ly->q        = ama10_ocl_alloc(&m->ocl, BM * D * sizeof(float));
            ly->k        = ama10_ocl_alloc(&m->ocl, BM * KV * sizeof(float));
            ly->v        = ama10_ocl_alloc(&m->ocl, BM * KV * sizeof(float));
            ly->q_rstd   = ama10_ocl_alloc(&m->ocl, BM * (size_t)cfg->num_heads * sizeof(float));
            ly->k_rstd   = ama10_ocl_alloc(&m->ocl, BM * (size_t)cfg->num_kv_heads * sizeof(float));
            ly->attn_out = ama10_ocl_alloc(&m->ocl, BM * D * sizeof(float));
            ly->lse      = ama10_ocl_alloc(&m->ocl, BM * (size_t)cfg->num_heads * sizeof(float));
        } else {
            ly->bdh_xraw  = ama10_ocl_alloc(&m->ocl, BM * BD * sizeof(float));
            ly->bdh_xhat  = ama10_ocl_alloc(&m->ocl, BM * BD * sizeof(float));
            ly->bdh_invn  = ama10_ocl_alloc(&m->ocl, BM * (size_t)AMA10_BDH_HEADS * sizeof(float));
            ly->bdh_v     = ama10_ocl_alloc(&m->ocl, BM * BD * sizeof(float));
            ly->bdh_g     = ama10_ocl_alloc(&m->ocl, BM * BD * sizeof(float));
            ly->bdh_yrec  = ama10_ocl_alloc(&m->ocl, BM * BD * sizeof(float));
            ly->bdh_yout  = ama10_ocl_alloc(&m->ocl, BM * BD * sizeof(float));
            ly->bdh_znorm = ama10_ocl_alloc(&m->ocl, BM * (size_t)AMA10_BDH_HEADS * sizeof(float));
            ly->bdh_S_mem = ama10_ocl_alloc(&m->ocl, (size_t)AMA10_BDH_HEADS * AMA10_BDH_DIM * AMA10_BDH_DIM * sizeof(float));
            ly->bdh_Z_mem = ama10_ocl_alloc(&m->ocl, (size_t)AMA10_BDH_HEADS * AMA10_BDH_DIM * sizeof(float));
            ama10_ocl_zero(&m->ocl, ly->bdh_S_mem, 0, (size_t)AMA10_BDH_HEADS * AMA10_BDH_DIM * AMA10_BDH_DIM * sizeof(float));
            ama10_ocl_zero(&m->ocl, ly->bdh_Z_mem, 0, (size_t)AMA10_BDH_HEADS * AMA10_BDH_DIM * sizeof(float));
        }
    }

    m->h_tgt_buf = (uint16_t *)malloc(BL * sizeof(uint16_t));

    ama10_bdh_init(&m->bdh, 1024, 64, 32, 0.995f, 0.80f);
    ama10_bdh_set_adaptive_plasticity(&m->bdh, 1);
    ama10_bdh_build_coarse_index(&m->bdh, 16, 4);
    m->nedo_phi[0] = 0.0f; m->nedo_phi[1] = 0.0f; m->nedo_phi[2] = 0.0f; m->nedo_phi[3] = 0.0f;
    ama10_ocl_h2d(&m->ocl, m->d_nedo_phi, 0, m->nedo_phi, 4 * sizeof(float));
    ama10_ocl_zero(&m->ocl, m->d_bdh_proj, 0, D * sizeof(float));
    m->value_stop_w[0] = 0.35f; m->value_stop_w[1] = 0.35f; m->value_stop_w[2] = -0.25f; m->value_stop_w[3] = 0.05f;
    for (int i = 0; i < 16; ++i) m->policy_w[i] = 0.1f;
    m->vram_cap_ratio = 0.85f;
    snprintf(m->opt_offload_path, sizeof(m->opt_offload_path), "runs/selftest_tx/ama10_default_scratch.opt");
    ama10_ocl_finish(&m->ocl);
    m->weights_valid = 1;
    return 0;
}

int ama10_unified_acquire_train_resources(ama10_unified_t *m) {
    if (!m || m->train_resources_active) return 0;
    const ama10_unified_cfg_t *c = &m->cfg;
    const size_t V = (size_t)c->byte_vocab_size, D = (size_t)c->hidden_size;
    const size_t KV = (size_t)(c->num_kv_heads * c->head_dim), F = (size_t)c->ffn_dim;
    const size_t Dh = (size_t)c->head_dim;
    const size_t E = (size_t)(c->num_experts > 1 ? c->num_experts : 1);
    const size_t BD = (size_t)AMA10_BDH_TOTAL;
    const size_t BL = (size_t)c->batch_size * (size_t)c->max_byte_len;
    const size_t BM = (size_t)c->batch_size * (size_t)c->max_core_len;
    size_t terminal_edge_capacity_bytes, terminal_node_capacity_bytes;

    if (c->batch_size <= 0 ||
        (size_t)c->batch_size > SIZE_MAX / ((size_t)AMA10_JEPA_GRAPH_EDGES * sizeof(float)) ||
        (size_t)c->batch_size > SIZE_MAX / ((size_t)AMA10_JEPA_GRAPH_NODES * sizeof(float))) return -8;
    terminal_edge_capacity_bytes = (size_t)c->batch_size * (size_t)AMA10_JEPA_GRAPH_EDGES * sizeof(float);
    terminal_node_capacity_bytes = (size_t)c->batch_size * (size_t)AMA10_JEPA_GRAPH_NODES * sizeof(float);

    #define AL_G(d, mm, vv, cnt) do { \
        d  = ama10_ocl_alloc(&m->ocl, (cnt) * sizeof(float)); \
        mm = ama10_ocl_alloc(&m->ocl, (cnt) * sizeof(float)); \
        vv = ama10_ocl_alloc(&m->ocl, (cnt) * sizeof(float)); \
        ama10_ocl_zero(&m->ocl, d, 0, (cnt) * sizeof(float)); \
        ama10_ocl_zero(&m->ocl, mm, 0, (cnt) * sizeof(float)); \
        ama10_ocl_zero(&m->ocl, vv, 0, (cnt) * sizeof(float)); \
    } while (0)
    AL_G(m->d_byte_emb,  m->m_byte_emb,  m->v_byte_emb,  V * D);
    AL_G(m->d_bos_core,  m->m_bos_core,  m->v_bos_core,  D);
    AL_G(m->d_slot_enc,  m->m_slot_enc,  m->v_slot_enc,  (size_t)AMA10_MORPH_MAX * D);
    AL_G(m->d_len_enc,   m->m_len_enc,   m->v_len_enc,   (size_t)AMA10_MORPH_MAX * D);
    AL_G(m->d_slot_dec,  m->m_slot_dec,  m->v_slot_dec,  (size_t)AMA10_MORPH_MAX * D);
    AL_G(m->d_pref_slot, m->m_pref_slot, m->v_pref_slot, (size_t)AMA10_MORPH_MAX * D);
    AL_G(m->d_dec_ln,    m->m_dec_ln,    m->v_dec_ln,    D);
    AL_G(m->d_ln_f,      m->m_ln_f,      m->v_ln_f,      D);
    AL_G(m->d_core_ln,   m->m_core_ln,   m->v_core_ln,   D);
    #undef AL_G

    #define NB256(cnt) (((cnt) + 255ULL) / 256ULL)
    m->dg_dec_gate = ama10_ocl_alloc(&m->ocl, F * D * sizeof(int8_t)); m->sg_dec_gate = ama10_ocl_alloc(&m->ocl, NB256(F * D) * sizeof(float));
    m->dg_dec_up   = ama10_ocl_alloc(&m->ocl, F * D * sizeof(int8_t)); m->sg_dec_up   = ama10_ocl_alloc(&m->ocl, NB256(F * D) * sizeof(float));
    m->dg_dec_down = ama10_ocl_alloc(&m->ocl, D * F * sizeof(int8_t)); m->sg_dec_down = ama10_ocl_alloc(&m->ocl, NB256(D * F) * sizeof(float));

    m->d_dlogits = ama10_ocl_alloc(&m->ocl, BL * V * sizeof(float));
    m->d_du_dec  = ama10_ocl_alloc(&m->ocl, BL * D * sizeof(float));
    m->d_dx      = ama10_ocl_alloc(&m->ocl, BM * D * sizeof(float));
    m->d_dx_tmp  = ama10_ocl_alloc(&m->ocl, BM * D * sizeof(float));
    m->d_dq      = ama10_ocl_alloc(&m->ocl, BM * D * sizeof(float));
    m->d_dk      = ama10_ocl_alloc(&m->ocl, BM * KV * sizeof(float));
    m->d_dv      = ama10_ocl_alloc(&m->ocl, BM * KV * sizeof(float));
    m->d_dattn   = ama10_ocl_alloc(&m->ocl, BM * D * sizeof(float));
    m->d_dmoe_x  = ama10_ocl_alloc(&m->ocl, BM * D * sizeof(float));
    m->d_dmoe_out = ama10_ocl_alloc(&m->ocl, BM * D * sizeof(float));
    m->d_drouter_logits = ama10_ocl_alloc(&m->ocl, BM * E * sizeof(float));
    m->d_dmoe_gates = ama10_ocl_alloc(&m->ocl, E * BM * sizeof(float));
    m->d_bdh_dxh = ama10_ocl_alloc(&m->ocl, BM * BD * sizeof(float));
    m->d_bdh_dxr = ama10_ocl_alloc(&m->ocl, BM * BD * sizeof(float));
    m->d_bdh_dv  = ama10_ocl_alloc(&m->ocl, BM * BD * sizeof(float));
    m->d_bdh_dg  = ama10_ocl_alloc(&m->ocl, BM * BD * sizeof(float));

    m->jepa_terminal_edge_capacity_bytes = terminal_edge_capacity_bytes;
    m->jepa_terminal_node_capacity_bytes = terminal_node_capacity_bytes;
    m->d_jepa_terminal_fast = ama10_ocl_alloc(&m->ocl, m->jepa_terminal_edge_capacity_bytes);
    m->d_jepa_terminal_slow = ama10_ocl_alloc(&m->ocl, m->jepa_terminal_edge_capacity_bytes);
    m->d_jepa_terminal_previous = ama10_ocl_alloc(&m->ocl, m->jepa_terminal_node_capacity_bytes);
    if (!m->d_jepa_terminal_fast || !m->d_jepa_terminal_slow || !m->d_jepa_terminal_previous) {
        ama10_ocl_finish(&m->ocl);
        ama10_ocl_free(&m->ocl, &m->d_jepa_terminal_fast, m->jepa_terminal_edge_capacity_bytes);
        ama10_ocl_free(&m->ocl, &m->d_jepa_terminal_slow, m->jepa_terminal_edge_capacity_bytes);
        ama10_ocl_free(&m->ocl, &m->d_jepa_terminal_previous, m->jepa_terminal_node_capacity_bytes);
        m->jepa_terminal_edge_capacity_bytes = 0;
        m->jepa_terminal_node_capacity_bytes = 0;
        return -9;
    }

    size_t max_mat = (F * D > D * D) ? (F * D) : (D * D);
    if (BD * D > max_mat) max_mat = BD * D;
    size_t jepa_wx_elems = (size_t)AMA10_JEPA_CELL_NODES * D;
    size_t jepa_wo_elems = D * (size_t)AMA10_JEPA_GRAPH_NODES;
    if (jepa_wx_elems > max_mat) max_mat = jepa_wx_elems;
    if (jepa_wo_elems > max_mat) max_mat = jepa_wo_elems;
    m->grad_stage_elems = max_mat; m->opt_stage_elems = max_mat;
    m->d_grad_stage = ama10_ocl_alloc(&m->ocl, max_mat * sizeof(float));
    m->d_muon_xn    = ama10_ocl_alloc(&m->ocl, max_mat * sizeof(float));
    size_t gdim = (BD > D) ? BD : D;
    m->d_muon_a  = ama10_ocl_alloc(&m->ocl, gdim * gdim * sizeof(float));
    m->d_muon_a2 = ama10_ocl_alloc(&m->ocl, gdim * gdim * sizeof(float));
    m->d_muon_b  = ama10_ocl_alloc(&m->ocl, gdim * gdim * sizeof(float));
    size_t nblk_st = (max_mat + 255ULL) / 256ULL;
    m->d_opt_qm_stage[0] = ama10_ocl_alloc(&m->ocl, max_mat * sizeof(int8_t));
    m->d_opt_qm_stage[1] = ama10_ocl_alloc(&m->ocl, max_mat * sizeof(int8_t));
    m->d_opt_qv_stage    = ama10_ocl_alloc(&m->ocl, max_mat * sizeof(uint8_t));
    m->d_opt_sm_stage[0] = ama10_ocl_alloc(&m->ocl, nblk_st * sizeof(float));
    m->d_opt_sm_stage[1] = ama10_ocl_alloc(&m->ocl, nblk_st * sizeof(float));
    m->d_opt_sv_stage    = ama10_ocl_alloc(&m->ocl, nblk_st * sizeof(float));

    for (int l = 0; l < c->num_layers; ++l) {
        ama10_uni_layer_t *ly = &m->layers[l];
        ly->d_ln1 = ama10_ocl_alloc(&m->ocl, D * sizeof(float));
        ly->m_ln1 = ama10_ocl_alloc(&m->ocl, D * sizeof(float)); ama10_ocl_zero(&m->ocl, ly->m_ln1, 0, D * sizeof(float));
        ly->v_ln1 = ama10_ocl_alloc(&m->ocl, D * sizeof(float)); ama10_ocl_zero(&m->ocl, ly->v_ln1, 0, D * sizeof(float));
        ly->d_ln2 = ama10_ocl_alloc(&m->ocl, D * sizeof(float));
        ly->m_ln2 = ama10_ocl_alloc(&m->ocl, D * sizeof(float)); ama10_ocl_zero(&m->ocl, ly->m_ln2, 0, D * sizeof(float));
        ly->v_ln2 = ama10_ocl_alloc(&m->ocl, D * sizeof(float)); ama10_ocl_zero(&m->ocl, ly->v_ln2, 0, D * sizeof(float));
        ly->d_w_router = ama10_ocl_alloc(&m->ocl, E * D * sizeof(float));
        ly->m_w_router = ama10_ocl_alloc(&m->ocl, E * D * sizeof(float)); ama10_ocl_zero(&m->ocl, ly->m_w_router, 0, E * D * sizeof(float));
        ly->v_w_router = ama10_ocl_alloc(&m->ocl, E * D * sizeof(float)); ama10_ocl_zero(&m->ocl, ly->v_w_router, 0, E * D * sizeof(float));
        ly->d_jepa_wx = ama10_ocl_alloc(&m->ocl, (size_t)AMA10_JEPA_CELL_NODES * D * sizeof(float));
        ly->d_jepa_wo = ama10_ocl_alloc(&m->ocl, D * (size_t)AMA10_JEPA_GRAPH_NODES * sizeof(float));
        ama10_ocl_zero(&m->ocl, ly->d_jepa_wx, 0, (size_t)AMA10_JEPA_CELL_NODES * D * sizeof(float));
        ama10_ocl_zero(&m->ocl, ly->d_jepa_wo, 0, D * (size_t)AMA10_JEPA_GRAPH_NODES * sizeof(float));
        ly->d_jepa_gate_fast = ama10_ocl_alloc(&m->ocl, AMA10_JEPA_GRAPH_EDGES * sizeof(float));
        ly->m_jepa_gate_fast = ama10_ocl_alloc(&m->ocl, AMA10_JEPA_GRAPH_EDGES * sizeof(float));
        ly->v_jepa_gate_fast = ama10_ocl_alloc(&m->ocl, AMA10_JEPA_GRAPH_EDGES * sizeof(float));
        ly->d_jepa_gate_slow = ama10_ocl_alloc(&m->ocl, AMA10_JEPA_GRAPH_EDGES * sizeof(float));
        ly->m_jepa_gate_slow = ama10_ocl_alloc(&m->ocl, AMA10_JEPA_GRAPH_EDGES * sizeof(float));
        ly->v_jepa_gate_slow = ama10_ocl_alloc(&m->ocl, AMA10_JEPA_GRAPH_EDGES * sizeof(float));
        ly->d_jepa_threshold = ama10_ocl_alloc(&m->ocl, AMA10_JEPA_GRAPH_NODES * sizeof(float));
        ly->m_jepa_threshold = ama10_ocl_alloc(&m->ocl, AMA10_JEPA_GRAPH_NODES * sizeof(float));
        ly->v_jepa_threshold = ama10_ocl_alloc(&m->ocl, AMA10_JEPA_GRAPH_NODES * sizeof(float));
        ama10_ocl_zero(&m->ocl, ly->d_jepa_gate_fast, 0, AMA10_JEPA_GRAPH_EDGES * sizeof(float));
        ama10_ocl_zero(&m->ocl, ly->m_jepa_gate_fast, 0, AMA10_JEPA_GRAPH_EDGES * sizeof(float));
        ama10_ocl_zero(&m->ocl, ly->v_jepa_gate_fast, 0, AMA10_JEPA_GRAPH_EDGES * sizeof(float));
        ama10_ocl_zero(&m->ocl, ly->d_jepa_gate_slow, 0, AMA10_JEPA_GRAPH_EDGES * sizeof(float));
        ama10_ocl_zero(&m->ocl, ly->m_jepa_gate_slow, 0, AMA10_JEPA_GRAPH_EDGES * sizeof(float));
        ama10_ocl_zero(&m->ocl, ly->v_jepa_gate_slow, 0, AMA10_JEPA_GRAPH_EDGES * sizeof(float));
        ama10_ocl_zero(&m->ocl, ly->d_jepa_threshold, 0, AMA10_JEPA_GRAPH_NODES * sizeof(float));
        ama10_ocl_zero(&m->ocl, ly->m_jepa_threshold, 0, AMA10_JEPA_GRAPH_NODES * sizeof(float));
        ama10_ocl_zero(&m->ocl, ly->v_jepa_threshold, 0, AMA10_JEPA_GRAPH_NODES * sizeof(float));
        ly->dg_jepa_wx = ama10_ocl_alloc(&m->ocl, (size_t)AMA10_JEPA_CELL_NODES * D * sizeof(int8_t));
        ly->sg_jepa_wx = ama10_ocl_alloc(&m->ocl, NB256((size_t)AMA10_JEPA_CELL_NODES * D) * sizeof(float));
        ly->dg_jepa_wo = ama10_ocl_alloc(&m->ocl, D * (size_t)AMA10_JEPA_GRAPH_NODES * sizeof(int8_t));
        ly->sg_jepa_wo = ama10_ocl_alloc(&m->ocl, NB256(D * (size_t)AMA10_JEPA_GRAPH_NODES) * sizeof(float));
        if (ly->is_gqa) {
            ly->d_q_norm = ama10_ocl_alloc(&m->ocl, Dh * sizeof(float));
            ly->m_q_norm = ama10_ocl_alloc(&m->ocl, Dh * sizeof(float)); ama10_ocl_zero(&m->ocl, ly->m_q_norm, 0, Dh * sizeof(float));
            ly->v_q_norm = ama10_ocl_alloc(&m->ocl, Dh * sizeof(float)); ama10_ocl_zero(&m->ocl, ly->v_q_norm, 0, Dh * sizeof(float));
            ly->d_k_norm = ama10_ocl_alloc(&m->ocl, Dh * sizeof(float));
            ly->m_k_norm = ama10_ocl_alloc(&m->ocl, Dh * sizeof(float)); ama10_ocl_zero(&m->ocl, ly->m_k_norm, 0, Dh * sizeof(float));
            ly->v_k_norm = ama10_ocl_alloc(&m->ocl, Dh * sizeof(float)); ama10_ocl_zero(&m->ocl, ly->v_k_norm, 0, Dh * sizeof(float));
            ly->dg_q = ama10_ocl_alloc(&m->ocl, D * D * sizeof(int8_t));  ly->sg_q = ama10_ocl_alloc(&m->ocl, NB256(D * D) * sizeof(float));
            ly->dg_k = ama10_ocl_alloc(&m->ocl, KV * D * sizeof(int8_t)); ly->sg_k = ama10_ocl_alloc(&m->ocl, NB256(KV * D) * sizeof(float));
            ly->dg_v = ama10_ocl_alloc(&m->ocl, KV * D * sizeof(int8_t)); ly->sg_v = ama10_ocl_alloc(&m->ocl, NB256(KV * D) * sizeof(float));
            ly->dg_o = ama10_ocl_alloc(&m->ocl, D * D * sizeof(int8_t));  ly->sg_o = ama10_ocl_alloc(&m->ocl, NB256(D * D) * sizeof(float));
        } else {
            ly->da_bdh_lam = ama10_ocl_alloc(&m->ocl, AMA10_BDH_HEADS * sizeof(float));
            ly->m_bdh_lam  = ama10_ocl_alloc(&m->ocl, AMA10_BDH_HEADS * sizeof(float)); ama10_ocl_zero(&m->ocl, ly->m_bdh_lam, 0, AMA10_BDH_HEADS * sizeof(float));
            ly->v_bdh_lam  = ama10_ocl_alloc(&m->ocl, AMA10_BDH_HEADS * sizeof(float)); ama10_ocl_zero(&m->ocl, ly->v_bdh_lam, 0, AMA10_BDH_HEADS * sizeof(float));
            ly->db_bdh_thr = ama10_ocl_alloc(&m->ocl, AMA10_BDH_HEADS * sizeof(float));
            ly->m_bdh_thr  = ama10_ocl_alloc(&m->ocl, AMA10_BDH_HEADS * sizeof(float)); ama10_ocl_zero(&m->ocl, ly->m_bdh_thr, 0, AMA10_BDH_HEADS * sizeof(float));
            ly->v_bdh_thr  = ama10_ocl_alloc(&m->ocl, AMA10_BDH_HEADS * sizeof(float)); ama10_ocl_zero(&m->ocl, ly->v_bdh_thr, 0, AMA10_BDH_HEADS * sizeof(float));
            ly->dg_bdh_x = ama10_ocl_alloc(&m->ocl, BD * D * sizeof(int8_t)); ly->sg_bdh_x = ama10_ocl_alloc(&m->ocl, NB256(BD * D) * sizeof(float));
            ly->dg_bdh_v = ama10_ocl_alloc(&m->ocl, BD * D * sizeof(int8_t)); ly->sg_bdh_v = ama10_ocl_alloc(&m->ocl, NB256(BD * D) * sizeof(float));
            ly->dg_bdh_g = ama10_ocl_alloc(&m->ocl, BD * D * sizeof(int8_t)); ly->sg_bdh_g = ama10_ocl_alloc(&m->ocl, NB256(BD * D) * sizeof(float));
            ly->dg_bdh_o = ama10_ocl_alloc(&m->ocl, D * BD * sizeof(int8_t)); ly->sg_bdh_o = ama10_ocl_alloc(&m->ocl, NB256(D * BD) * sizeof(float));
        }
        ly->dg_gate = ama10_ocl_alloc(&m->ocl, E * F * D * sizeof(int8_t)); ly->sg_gate = ama10_ocl_alloc(&m->ocl, NB256(E * F * D) * sizeof(float));
        ly->dg_up   = ama10_ocl_alloc(&m->ocl, E * F * D * sizeof(int8_t)); ly->sg_up   = ama10_ocl_alloc(&m->ocl, NB256(E * F * D) * sizeof(float));
        ly->dg_down = ama10_ocl_alloc(&m->ocl, E * D * F * sizeof(int8_t)); ly->sg_down = ama10_ocl_alloc(&m->ocl, NB256(E * D * F) * sizeof(float));
        ly->moe_out_bf16 = ama10_ocl_alloc(&m->ocl, (size_t)c->top_k_experts * BM * D * sizeof(uint16_t));
    }
    #undef NB256
    if (ama10_jepa_core_enable_training_cache(&m->jepa_core, &m->ocl, 1) != 0) {
        ama10_ocl_finish(&m->ocl);
        ama10_ocl_free(&m->ocl, &m->d_jepa_terminal_fast, m->jepa_terminal_edge_capacity_bytes);
        ama10_ocl_free(&m->ocl, &m->d_jepa_terminal_slow, m->jepa_terminal_edge_capacity_bytes);
        ama10_ocl_free(&m->ocl, &m->d_jepa_terminal_previous, m->jepa_terminal_node_capacity_bytes);
        m->jepa_terminal_edge_capacity_bytes = 0;
        m->jepa_terminal_node_capacity_bytes = 0;
        return -7;
    }
    if (!m->opt_host_qm) {
        size_t nb = (m->total_core_bf16_elems + 255ULL) / 256ULL;
        m->opt_host_qm = (int8_t *)calloc(m->total_core_bf16_elems, 1);
        m->opt_host_sm = (float *)calloc(nb, sizeof(float));
        for (size_t i = 0; i < nb; ++i) m->opt_host_sm[i] = 1e-12f;
        if (!c->use_muon_opt) {
            m->opt_host_qv = (uint8_t *)calloc(m->total_core_bf16_elems, 1);
            m->opt_host_sv = (float *)calloc(nb, sizeof(float));
            for (size_t i = 0; i < nb; ++i) m->opt_host_sv[i] = 1e-12f;
        }
    }
    if (!m->d_opt_qm_gpu && !m->ocl.info.is_unified_mem && m->ocl.info.global_mem_bytes > 0) {
        double cap_r = (m->vram_cap_ratio > 0.30f && m->vram_cap_ratio <= 0.94f) ? (double)m->vram_cap_ratio : 0.85;
        size_t safe_cap = (size_t)((double)m->ocl.info.global_mem_bytes * cap_r);
        size_t used_b = (size_t)m->ocl.live_bytes;
        if (safe_cap > used_b + 64ULL * 1024ULL * 1024ULL) {
            size_t avail = safe_cap - used_b;
            size_t max_el = (avail / 260ULL) * 256ULL;
            if (max_el > m->total_core_bf16_elems) max_el = m->total_core_bf16_elems;
            if (max_el > m->ocl.info.max_mem_alloc_bytes) max_el = (size_t)(m->ocl.info.max_mem_alloc_bytes & ~255ULL);
            size_t gnb = (max_el + 255ULL) / 256ULL;
            if (max_el >= 16ULL * 1024ULL * 1024ULL) {
                m->d_opt_qm_gpu = ama10_ocl_alloc(&m->ocl, max_el);
                m->d_opt_sm_gpu = ama10_ocl_alloc(&m->ocl, gnb * sizeof(float));
                if (m->d_opt_qm_gpu && m->d_opt_sm_gpu) {
                    ama10_ocl_h2d(&m->ocl, m->d_opt_qm_gpu, 0, m->opt_host_qm, max_el);
                    ama10_ocl_h2d(&m->ocl, m->d_opt_sm_gpu, 0, m->opt_host_sm, gnb * sizeof(float));
                    m->opt_gpu_elems = max_el;
                } else {
                    ama10_ocl_free(&m->ocl, &m->d_opt_qm_gpu, max_el);
                    ama10_ocl_free(&m->ocl, &m->d_opt_sm_gpu, gnb * sizeof(float));
                    m->opt_gpu_elems = 0;
                }
            }
        }
    }
    m->train_resources_active = 1;
    ama10_unified_zero_grads(m);
    ama10_ocl_finish(&m->ocl);
    return 0;
}

void ama10_unified_release_train_resources(ama10_unified_t *m) {
    if (!m || !m->train_resources_active) return;
    ama10_ocl_finish(&m->ocl);
    const ama10_unified_cfg_t *c = &m->cfg;
    const size_t V = (size_t)c->byte_vocab_size, D = (size_t)c->hidden_size;
    const size_t KV = (size_t)(c->num_kv_heads * c->head_dim), F = (size_t)c->ffn_dim;
    const size_t Dh = (size_t)c->head_dim;
    const size_t E = (size_t)(c->num_experts > 1 ? c->num_experts : 1);
    const size_t BD = (size_t)AMA10_BDH_TOTAL;
    const size_t BL = (size_t)c->batch_size * (size_t)c->max_byte_len;
    const size_t BM = (size_t)c->batch_size * (size_t)c->max_core_len;

    #define FR_G(d, mm, vv, cnt) do { \
        ama10_ocl_free(&m->ocl, &d, (cnt) * sizeof(float)); \
        ama10_ocl_free(&m->ocl, &mm, (cnt) * sizeof(float)); \
        ama10_ocl_free(&m->ocl, &vv, (cnt) * sizeof(float)); \
    } while (0)
    FR_G(m->d_byte_emb,  m->m_byte_emb,  m->v_byte_emb,  V * D);
    FR_G(m->d_bos_core,  m->m_bos_core,  m->v_bos_core,  D);
    FR_G(m->d_slot_enc,  m->m_slot_enc,  m->v_slot_enc,  (size_t)AMA10_MORPH_MAX * D);
    FR_G(m->d_len_enc,   m->m_len_enc,   m->v_len_enc,   (size_t)AMA10_MORPH_MAX * D);
    FR_G(m->d_slot_dec,  m->m_slot_dec,  m->v_slot_dec,  (size_t)AMA10_MORPH_MAX * D);
    FR_G(m->d_pref_slot, m->m_pref_slot, m->v_pref_slot, (size_t)AMA10_MORPH_MAX * D);
    FR_G(m->d_dec_ln,    m->m_dec_ln,    m->v_dec_ln,    D);
    FR_G(m->d_ln_f,      m->m_ln_f,      m->v_ln_f,      D);
    FR_G(m->d_core_ln,   m->m_core_ln,   m->v_core_ln,   D);
    #undef FR_G

    #define NB256(cnt) (((cnt) + 255ULL) / 256ULL)
    ama10_ocl_free(&m->ocl, &m->dg_dec_gate, F * D * sizeof(int8_t)); ama10_ocl_free(&m->ocl, &m->sg_dec_gate, NB256(F * D) * sizeof(float));
    ama10_ocl_free(&m->ocl, &m->dg_dec_up,   F * D * sizeof(int8_t)); ama10_ocl_free(&m->ocl, &m->sg_dec_up,   NB256(F * D) * sizeof(float));
    ama10_ocl_free(&m->ocl, &m->dg_dec_down, D * F * sizeof(int8_t)); ama10_ocl_free(&m->ocl, &m->sg_dec_down, NB256(D * F) * sizeof(float));

    ama10_ocl_free(&m->ocl, &m->d_dlogits, BL * V * sizeof(float));
    ama10_ocl_free(&m->ocl, &m->d_du_dec,  BL * D * sizeof(float));
    ama10_ocl_free(&m->ocl, &m->d_dx, BM * D * sizeof(float));
    ama10_ocl_free(&m->ocl, &m->d_dx_tmp, BM * D * sizeof(float));
    ama10_ocl_free(&m->ocl, &m->d_dq, BM * D * sizeof(float));
    ama10_ocl_free(&m->ocl, &m->d_dk, BM * KV * sizeof(float));
    ama10_ocl_free(&m->ocl, &m->d_dv, BM * KV * sizeof(float));
    ama10_ocl_free(&m->ocl, &m->d_dattn, BM * D * sizeof(float));
    ama10_ocl_free(&m->ocl, &m->d_dmoe_x, BM * D * sizeof(float));
    ama10_ocl_free(&m->ocl, &m->d_dmoe_out, BM * D * sizeof(float));
    ama10_ocl_free(&m->ocl, &m->d_drouter_logits, BM * E * sizeof(float));
    ama10_ocl_free(&m->ocl, &m->d_dmoe_gates, E * BM * sizeof(float));
    ama10_ocl_free(&m->ocl, &m->d_bdh_dxh, BM * BD * sizeof(float));
    ama10_ocl_free(&m->ocl, &m->d_bdh_dxr, BM * BD * sizeof(float));
    ama10_ocl_free(&m->ocl, &m->d_bdh_dv, BM * BD * sizeof(float));
    ama10_ocl_free(&m->ocl, &m->d_bdh_dg, BM * BD * sizeof(float));
    ama10_ocl_free(&m->ocl, &m->d_jepa_terminal_fast, m->jepa_terminal_edge_capacity_bytes);
    ama10_ocl_free(&m->ocl, &m->d_jepa_terminal_slow, m->jepa_terminal_edge_capacity_bytes);
    ama10_ocl_free(&m->ocl, &m->d_jepa_terminal_previous, m->jepa_terminal_node_capacity_bytes);
    m->jepa_terminal_edge_capacity_bytes = 0;
    m->jepa_terminal_node_capacity_bytes = 0;

    size_t max_mat = m->grad_stage_elems, gdim = (BD > D) ? BD : D, nblk_st = (max_mat + 255ULL) / 256ULL;
    ama10_ocl_free(&m->ocl, &m->d_grad_stage, max_mat * sizeof(float));
    ama10_ocl_free(&m->ocl, &m->d_muon_xn, max_mat * sizeof(float));
    ama10_ocl_free(&m->ocl, &m->d_muon_a, gdim * gdim * sizeof(float));
    ama10_ocl_free(&m->ocl, &m->d_muon_a2, gdim * gdim * sizeof(float));
    ama10_ocl_free(&m->ocl, &m->d_muon_b, gdim * gdim * sizeof(float));
    ama10_ocl_free(&m->ocl, &m->d_opt_qm_stage[0], max_mat * sizeof(int8_t));
    ama10_ocl_free(&m->ocl, &m->d_opt_qm_stage[1], max_mat * sizeof(int8_t));
    ama10_ocl_free(&m->ocl, &m->d_opt_qv_stage, max_mat * sizeof(uint8_t));
    ama10_ocl_free(&m->ocl, &m->d_opt_sm_stage[0], nblk_st * sizeof(float));
    ama10_ocl_free(&m->ocl, &m->d_opt_sm_stage[1], nblk_st * sizeof(float));
    ama10_ocl_free(&m->ocl, &m->d_opt_sv_stage, nblk_st * sizeof(float));

    for (int l = 0; l < c->num_layers; ++l) {
        ama10_uni_layer_t *ly = &m->layers[l];
        ama10_ocl_free(&m->ocl, &ly->d_jepa_wx, (size_t)AMA10_JEPA_CELL_NODES * D * sizeof(float));
        ama10_ocl_free(&m->ocl, &ly->d_jepa_wo, D * (size_t)AMA10_JEPA_GRAPH_NODES * sizeof(float));
        ama10_ocl_free(&m->ocl, &ly->dg_jepa_wx, (size_t)AMA10_JEPA_CELL_NODES * D * sizeof(int8_t));
        ama10_ocl_free(&m->ocl, &ly->sg_jepa_wx, NB256((size_t)AMA10_JEPA_CELL_NODES * D) * sizeof(float));
        ama10_ocl_free(&m->ocl, &ly->dg_jepa_wo, D * (size_t)AMA10_JEPA_GRAPH_NODES * sizeof(int8_t));
        ama10_ocl_free(&m->ocl, &ly->sg_jepa_wo, NB256(D * (size_t)AMA10_JEPA_GRAPH_NODES) * sizeof(float));
        ama10_ocl_free(&m->ocl, &ly->d_jepa_gate_fast, AMA10_JEPA_GRAPH_EDGES * sizeof(float));
        ama10_ocl_free(&m->ocl, &ly->m_jepa_gate_fast, AMA10_JEPA_GRAPH_EDGES * sizeof(float));
        ama10_ocl_free(&m->ocl, &ly->v_jepa_gate_fast, AMA10_JEPA_GRAPH_EDGES * sizeof(float));
        ama10_ocl_free(&m->ocl, &ly->d_jepa_gate_slow, AMA10_JEPA_GRAPH_EDGES * sizeof(float));
        ama10_ocl_free(&m->ocl, &ly->m_jepa_gate_slow, AMA10_JEPA_GRAPH_EDGES * sizeof(float));
        ama10_ocl_free(&m->ocl, &ly->v_jepa_gate_slow, AMA10_JEPA_GRAPH_EDGES * sizeof(float));
        ama10_ocl_free(&m->ocl, &ly->d_jepa_threshold, AMA10_JEPA_GRAPH_NODES * sizeof(float));
        ama10_ocl_free(&m->ocl, &ly->m_jepa_threshold, AMA10_JEPA_GRAPH_NODES * sizeof(float));
        ama10_ocl_free(&m->ocl, &ly->v_jepa_threshold, AMA10_JEPA_GRAPH_NODES * sizeof(float));
        ama10_ocl_free(&m->ocl, &ly->d_ln1, D * sizeof(float));
        ama10_ocl_free(&m->ocl, &ly->m_ln1, D * sizeof(float));
        ama10_ocl_free(&m->ocl, &ly->v_ln1, D * sizeof(float));
        ama10_ocl_free(&m->ocl, &ly->d_ln2, D * sizeof(float));
        ama10_ocl_free(&m->ocl, &ly->m_ln2, D * sizeof(float));
        ama10_ocl_free(&m->ocl, &ly->v_ln2, D * sizeof(float));
        ama10_ocl_free(&m->ocl, &ly->d_w_router, E * D * sizeof(float));
        ama10_ocl_free(&m->ocl, &ly->m_w_router, E * D * sizeof(float));
        ama10_ocl_free(&m->ocl, &ly->v_w_router, E * D * sizeof(float));
        if (ly->is_gqa) {
            ama10_ocl_free(&m->ocl, &ly->d_q_norm, Dh * sizeof(float));
            ama10_ocl_free(&m->ocl, &ly->m_q_norm, Dh * sizeof(float));
            ama10_ocl_free(&m->ocl, &ly->v_q_norm, Dh * sizeof(float));
            ama10_ocl_free(&m->ocl, &ly->d_k_norm, Dh * sizeof(float));
            ama10_ocl_free(&m->ocl, &ly->m_k_norm, Dh * sizeof(float));
            ama10_ocl_free(&m->ocl, &ly->v_k_norm, Dh * sizeof(float));
            ama10_ocl_free(&m->ocl, &ly->dg_q, D * D * sizeof(int8_t));  ama10_ocl_free(&m->ocl, &ly->sg_q, NB256(D * D) * sizeof(float));
            ama10_ocl_free(&m->ocl, &ly->dg_k, KV * D * sizeof(int8_t)); ama10_ocl_free(&m->ocl, &ly->sg_k, NB256(KV * D) * sizeof(float));
            ama10_ocl_free(&m->ocl, &ly->dg_v, KV * D * sizeof(int8_t)); ama10_ocl_free(&m->ocl, &ly->sg_v, NB256(KV * D) * sizeof(float));
            ama10_ocl_free(&m->ocl, &ly->dg_o, D * D * sizeof(int8_t));  ama10_ocl_free(&m->ocl, &ly->sg_o, NB256(D * D) * sizeof(float));
        } else {
            ama10_ocl_free(&m->ocl, &ly->da_bdh_lam, AMA10_BDH_HEADS * sizeof(float));
            ama10_ocl_free(&m->ocl, &ly->m_bdh_lam,  AMA10_BDH_HEADS * sizeof(float));
            ama10_ocl_free(&m->ocl, &ly->v_bdh_lam,  AMA10_BDH_HEADS * sizeof(float));
            ama10_ocl_free(&m->ocl, &ly->db_bdh_thr, AMA10_BDH_HEADS * sizeof(float));
            ama10_ocl_free(&m->ocl, &ly->m_bdh_thr,  AMA10_BDH_HEADS * sizeof(float));
            ama10_ocl_free(&m->ocl, &ly->v_bdh_thr,  AMA10_BDH_HEADS * sizeof(float));
            ama10_ocl_free(&m->ocl, &ly->dg_bdh_x, BD * D * sizeof(int8_t)); ama10_ocl_free(&m->ocl, &ly->sg_bdh_x, NB256(BD * D) * sizeof(float));
            ama10_ocl_free(&m->ocl, &ly->dg_bdh_v, BD * D * sizeof(int8_t)); ama10_ocl_free(&m->ocl, &ly->sg_bdh_v, NB256(BD * D) * sizeof(float));
            ama10_ocl_free(&m->ocl, &ly->dg_bdh_g, BD * D * sizeof(int8_t)); ama10_ocl_free(&m->ocl, &ly->sg_bdh_g, NB256(BD * D) * sizeof(float));
            ama10_ocl_free(&m->ocl, &ly->dg_bdh_o, D * BD * sizeof(int8_t)); ama10_ocl_free(&m->ocl, &ly->sg_bdh_o, NB256(D * BD) * sizeof(float));
        }
        ama10_ocl_free(&m->ocl, &ly->dg_gate, E * F * D * sizeof(int8_t)); ama10_ocl_free(&m->ocl, &ly->sg_gate, NB256(E * F * D) * sizeof(float));
        ama10_ocl_free(&m->ocl, &ly->dg_up,   E * F * D * sizeof(int8_t)); ama10_ocl_free(&m->ocl, &ly->sg_up,   NB256(E * F * D) * sizeof(float));
        ama10_ocl_free(&m->ocl, &ly->dg_down, E * D * F * sizeof(int8_t)); ama10_ocl_free(&m->ocl, &ly->sg_down, NB256(E * D * F) * sizeof(float));
        ama10_ocl_free(&m->ocl, &ly->moe_out_bf16, (size_t)c->top_k_experts * BM * D * sizeof(uint16_t));
    }
    #undef NB256
    if (ama10_jepa_core_enable_training_cache(&m->jepa_core, &m->ocl, 0) != 0)
        fprintf(stderr, "[JEPA] training activity cache release failed\n");
    if (m->d_opt_qm_gpu && m->opt_gpu_elems > 0) {
        size_t gnb = (m->opt_gpu_elems + 255ULL) / 256ULL;
        if (m->opt_host_qm) ama10_ocl_d2h(&m->ocl, m->opt_host_qm, m->d_opt_qm_gpu, 0, m->opt_gpu_elems);
        if (m->opt_host_sm) ama10_ocl_d2h(&m->ocl, m->opt_host_sm, m->d_opt_sm_gpu, 0, gnb * sizeof(float));
        ama10_ocl_free(&m->ocl, &m->d_opt_qm_gpu, m->opt_gpu_elems);
        ama10_ocl_free(&m->ocl, &m->d_opt_sm_gpu, gnb * sizeof(float));
        m->opt_gpu_elems = 0;
    }
    m->train_resources_active = 0;
}

void ama10_unified_destroy(ama10_unified_t *m) {
    if (!m) return;
    int upload_cleanup_rc = ama10_ocl_upload_chunk_destroy(&m->transfer_chunk);
    if (upload_cleanup_rc == -3) {
        fprintf(stderr, "[UPLOAD] cleanup fence failed; retaining model owner for chunk=%llu record=%llu generation=%llu\n",
                (unsigned long long)m->transfer_chunk.chunk_id,
                (unsigned long long)m->transfer_chunk.record_id,
                (unsigned long long)m->transfer_chunk.generation);
        return;
    }
    if (upload_cleanup_rc == -2)
        fprintf(stderr, "[UPLOAD] source quarantined after failed fence: chunk=%llu record=%llu generation=%llu\n",
                (unsigned long long)m->transfer_chunk.chunk_id,
                (unsigned long long)m->transfer_chunk.record_id,
                (unsigned long long)m->transfer_chunk.generation);
    int destroy_finish_status = INT32_MIN;
    if (ama10_ocl_finish_status(&m->ocl, &destroy_finish_status) != 0) {
        fprintf(stderr, "[TEARDOWN] abort unified destroy before device release: compute clFinish status=%d\n",
                destroy_finish_status);
        return;
    }
    ama10_unified_release_train_resources(m);
    const ama10_unified_cfg_t *c = &m->cfg;
    const size_t V = (size_t)c->byte_vocab_size, D = (size_t)c->hidden_size;
    const size_t KV = (size_t)(c->num_kv_heads * c->head_dim), F = (size_t)c->ffn_dim;
    const size_t Dh = (size_t)c->head_dim;
    const size_t E = (size_t)(c->num_experts > 1 ? c->num_experts : 1);
    const size_t BD = (size_t)AMA10_BDH_TOTAL;
    const size_t BL = (size_t)c->batch_size * (size_t)c->max_byte_len;
    const size_t BM = (size_t)c->batch_size * (size_t)c->max_core_len;

    ama10_ocl_free(&m->ocl, &m->w_byte_emb,  V * D * sizeof(float));
    ama10_ocl_free(&m->ocl, &m->w_bos_core,  D * sizeof(float));
    ama10_ocl_free(&m->ocl, &m->w_slot_enc,  (size_t)AMA10_MORPH_MAX * D * sizeof(float));
    ama10_ocl_free(&m->ocl, &m->w_len_enc,   (size_t)AMA10_MORPH_MAX * D * sizeof(float));
    ama10_ocl_free(&m->ocl, &m->w_slot_dec,  (size_t)AMA10_MORPH_MAX * D * sizeof(float));
    ama10_ocl_free(&m->ocl, &m->w_pref_slot, (size_t)AMA10_MORPH_MAX * D * sizeof(float));
    ama10_ocl_free(&m->ocl, &m->w_dec_ln,    D * sizeof(float));
    ama10_ocl_free(&m->ocl, &m->w_ln_f,      D * sizeof(float));
    ama10_ocl_free(&m->ocl, &m->w_core_ln,   D * sizeof(float));
    ama10_ocl_free(&m->ocl, &m->w_dec_gate,  F * D * sizeof(uint16_t));
    ama10_ocl_free(&m->ocl, &m->w_dec_up,    F * D * sizeof(uint16_t));
    ama10_ocl_free(&m->ocl, &m->w_dec_down,  D * F * sizeof(uint16_t));

    for (int l = 0; l < c->num_layers; ++l) {
        ama10_uni_layer_t *ly = &m->layers[l];
        ama10_ocl_free(&m->ocl, &ly->ln1_w, D * sizeof(float));
        ama10_ocl_free(&m->ocl, &ly->ln2_w, D * sizeof(float));
        ama10_ocl_free(&m->ocl, &ly->w_router, E * D * sizeof(float));
        ama10_ocl_free(&m->ocl, &ly->jepa_wx, (size_t)AMA10_JEPA_CELL_NODES * D * sizeof(uint16_t));
        ama10_ocl_free(&m->ocl, &ly->jepa_wo, D * (size_t)AMA10_JEPA_GRAPH_NODES * sizeof(uint16_t));
        ama10_ocl_free(&m->ocl, &ly->jepa_wx_master, (size_t)AMA10_JEPA_CELL_NODES * D * sizeof(float));
        ama10_ocl_free(&m->ocl, &ly->jepa_wo_master, D * (size_t)AMA10_JEPA_GRAPH_NODES * sizeof(float));
        ama10_ocl_free(&m->ocl, &ly->w_gate, E * F * D * sizeof(uint16_t));
        ama10_ocl_free(&m->ocl, &ly->w_up, E * F * D * sizeof(uint16_t));
        ama10_ocl_free(&m->ocl, &ly->w_down, E * D * F * sizeof(uint16_t));
        if (ly->is_gqa) {
            ama10_ocl_free(&m->ocl, &ly->q_norm_w, Dh * sizeof(float));
            ama10_ocl_free(&m->ocl, &ly->k_norm_w, Dh * sizeof(float));
            ama10_ocl_free(&m->ocl, &ly->wq, D * D * sizeof(uint16_t));
            ama10_ocl_free(&m->ocl, &ly->wk, KV * D * sizeof(uint16_t));
            ama10_ocl_free(&m->ocl, &ly->wv, KV * D * sizeof(uint16_t));
            ama10_ocl_free(&m->ocl, &ly->wo, D * D * sizeof(uint16_t));
            ama10_ocl_free(&m->ocl, &ly->q, BM * D * sizeof(float));
            ama10_ocl_free(&m->ocl, &ly->k, BM * KV * sizeof(float));
            ama10_ocl_free(&m->ocl, &ly->v, BM * KV * sizeof(float));
            ama10_ocl_free(&m->ocl, &ly->q_rstd, BM * (size_t)c->num_heads * sizeof(float));
            ama10_ocl_free(&m->ocl, &ly->k_rstd, BM * (size_t)c->num_kv_heads * sizeof(float));
            ama10_ocl_free(&m->ocl, &ly->attn_out, BM * D * sizeof(float));
            ama10_ocl_free(&m->ocl, &ly->lse, BM * (size_t)c->num_heads * sizeof(float));
        } else {
            ama10_ocl_free(&m->ocl, &ly->w_bdh_x, BD * D * sizeof(uint16_t));
            ama10_ocl_free(&m->ocl, &ly->w_bdh_v, BD * D * sizeof(uint16_t));
            ama10_ocl_free(&m->ocl, &ly->w_bdh_g, BD * D * sizeof(uint16_t));
            ama10_ocl_free(&m->ocl, &ly->w_bdh_o, D * BD * sizeof(uint16_t));
            ama10_ocl_free(&m->ocl, &ly->a_bdh_lam, AMA10_BDH_HEADS * sizeof(float));
            ama10_ocl_free(&m->ocl, &ly->b_bdh_thr, AMA10_BDH_HEADS * sizeof(float));
            ama10_ocl_free(&m->ocl, &ly->bdh_xraw, BM * BD * sizeof(float));
            ama10_ocl_free(&m->ocl, &ly->bdh_xhat, BM * BD * sizeof(float));
            ama10_ocl_free(&m->ocl, &ly->bdh_invn, BM * (size_t)AMA10_BDH_HEADS * sizeof(float));
            ama10_ocl_free(&m->ocl, &ly->bdh_v, BM * BD * sizeof(float));
            ama10_ocl_free(&m->ocl, &ly->bdh_g, BM * BD * sizeof(float));
            ama10_ocl_free(&m->ocl, &ly->bdh_yrec, BM * BD * sizeof(float));
            ama10_ocl_free(&m->ocl, &ly->bdh_yout, BM * BD * sizeof(float));
            ama10_ocl_free(&m->ocl, &ly->bdh_znorm, BM * (size_t)AMA10_BDH_HEADS * sizeof(float));
            ama10_ocl_free(&m->ocl, &ly->bdh_S_mem, (size_t)AMA10_BDH_HEADS * AMA10_BDH_DIM * AMA10_BDH_DIM * sizeof(float));
            ama10_ocl_free(&m->ocl, &ly->bdh_Z_mem, (size_t)AMA10_BDH_HEADS * AMA10_BDH_DIM * sizeof(float));
        }
        ama10_ocl_free(&m->ocl, &ly->qw_q, 0); ama10_ocl_free(&m->ocl, &ly->sw_q, 0);
        ama10_ocl_free(&m->ocl, &ly->qw_k, 0); ama10_ocl_free(&m->ocl, &ly->sw_k, 0);
        ama10_ocl_free(&m->ocl, &ly->qw_v, 0); ama10_ocl_free(&m->ocl, &ly->sw_v, 0);
        ama10_ocl_free(&m->ocl, &ly->qw_o, 0); ama10_ocl_free(&m->ocl, &ly->sw_o, 0);
        ama10_ocl_free(&m->ocl, &ly->qw_bdh_x, 0); ama10_ocl_free(&m->ocl, &ly->sw_bdh_x, 0);
        ama10_ocl_free(&m->ocl, &ly->qw_bdh_v, 0); ama10_ocl_free(&m->ocl, &ly->sw_bdh_v, 0);
        ama10_ocl_free(&m->ocl, &ly->qw_bdh_g, 0); ama10_ocl_free(&m->ocl, &ly->sw_bdh_g, 0);
        ama10_ocl_free(&m->ocl, &ly->qw_bdh_o, 0); ama10_ocl_free(&m->ocl, &ly->sw_bdh_o, 0);
        ama10_ocl_free(&m->ocl, &ly->qw_gate, 0); ama10_ocl_free(&m->ocl, &ly->sw_gate, 0);
        ama10_ocl_free(&m->ocl, &ly->qw_up, 0); ama10_ocl_free(&m->ocl, &ly->sw_up, 0);
        ama10_ocl_free(&m->ocl, &ly->qw_down, 0); ama10_ocl_free(&m->ocl, &ly->sw_down, 0);
        ama10_ocl_free(&m->ocl, &ly->x_in, BM * D * sizeof(float));
        ama10_ocl_free(&m->ocl, &ly->h_mid, BM * D * sizeof(float));
        ama10_ocl_free(&m->ocl, &ly->rstd1, BM * sizeof(float));
        ama10_ocl_free(&m->ocl, &ly->rstd2, BM * sizeof(float));
        ama10_ocl_free(&m->ocl, &ly->router_probs, BM * E * sizeof(float));
        ama10_ocl_free(&m->ocl, &ly->moe_gates, E * BM * sizeof(float));
        ama10_ocl_free(&m->ocl, &ly->moe_top_idx, BM * (size_t)c->top_k_experts * sizeof(int));
        ama10_ocl_free(&m->ocl, &ly->moe_e_idx, E * BM * sizeof(int));
        ama10_ocl_free(&m->ocl, &ly->moe_e_cnt, 16 * sizeof(int));
        ama10_ocl_free(&m->ocl, &ly->pk_q8, 0); ama10_ocl_free(&m->ocl, &ly->pk_sc, 0);
        ama10_ocl_free(&m->ocl, &ly->pv_q8, 0); ama10_ocl_free(&m->ocl, &ly->pv_sc, 0);
        free(ly->lr_shared_gate);
    }
    ama10_ocl_free(&m->ocl, &m->d_page_table, 0);
    ama10_ocl_free(&m->ocl, &m->d_ids, BL * sizeof(uint16_t));
    ama10_ocl_free(&m->ocl, &m->d_targets, BL * sizeof(uint16_t));
    ama10_ocl_free(&m->ocl, &m->d_mask, BL * sizeof(uint8_t));
    ama10_ocl_free(&m->ocl, &m->d_cell_start, BM * sizeof(int));
    ama10_ocl_free(&m->ocl, &m->d_cell_len, BM * sizeof(int));
    ama10_ocl_free(&m->ocl, &m->d_cell_cnt, (size_t)c->batch_size * sizeof(int));
    ama10_ocl_free(&m->ocl, &m->d_byte_cell_idx, BL * sizeof(int));
    ama10_ocl_free(&m->ocl, &m->d_byte_open_start, BL * sizeof(int));
    ama10_ocl_free(&m->ocl, &m->d_byte_open_len, BL * sizeof(int));
    ama10_ocl_free(&m->ocl, &m->d_z_in, BM * D * sizeof(float));
    ama10_ocl_free(&m->ocl, &m->d_z_out, BM * D * sizeof(float));
    ama10_ocl_free(&m->ocl, &m->d_u_dec, BL * D * sizeof(float));
    ama10_ocl_free(&m->ocl, &m->d_u_dec_norm, BL * D * sizeof(float));
    ama10_ocl_free(&m->ocl, &m->d_u_dec_rstd, BL * sizeof(float));
    ama10_ocl_free(&m->ocl, &m->d_dec_g, BL * F * sizeof(float));
    ama10_ocl_free(&m->ocl, &m->d_dec_u, BL * F * sizeof(float));
    ama10_ocl_free(&m->ocl, &m->d_dec_act, BL * F * sizeof(float));
    ama10_ocl_free(&m->ocl, &m->d_dec_out, BL * D * sizeof(float));
    ama10_ocl_free(&m->ocl, &m->d_y_dec, BL * D * sizeof(float));
    ama10_ocl_free(&m->ocl, &m->d_y_norm, BL * D * sizeof(float));
    ama10_ocl_free(&m->ocl, &m->d_rstd_f, BL * sizeof(float));
    ama10_ocl_free(&m->ocl, &m->d_logits, BL * V * sizeof(float));
    ama10_ocl_free(&m->ocl, &m->d_xnorm_shared, BM * D * sizeof(float));
    ama10_ocl_free(&m->ocl, &m->d_tmp_shared, BM * D * sizeof(float));
    ama10_ocl_free(&m->ocl, &m->d_h_final, BM * D * sizeof(float));
    ama10_ocl_free(&m->ocl, &m->d_h_final_norm, BM * D * sizeof(float));
    ama10_ocl_free(&m->ocl, &m->d_rstd_core, BM * sizeof(float));
    ama10_ocl_free(&m->ocl, &m->d_moe_x, BM * D * sizeof(float));
    ama10_ocl_free(&m->ocl, &m->d_moe_g, BM * F * sizeof(float));
    ama10_ocl_free(&m->ocl, &m->d_moe_u, BM * F * sizeof(float));
    ama10_ocl_free(&m->ocl, &m->d_moe_act, BM * F * sizeof(float));
    ama10_ocl_free(&m->ocl, &m->d_moe_out, BM * D * sizeof(float));
    ama10_ocl_free(&m->ocl, &m->d_router_logits, BM * E * sizeof(float));
    ama10_ocl_free(&m->ocl, &m->d_moe_load_f, 16 * sizeof(float));
    ama10_ocl_free(&m->ocl, &m->d_nedo_phi, 4 * sizeof(float));
    ama10_ocl_free(&m->ocl, &m->d_bdh_proj, D * sizeof(float));
    ama10_ocl_free(&m->ocl, &m->d_scalars, 16 * sizeof(float));
    ama10_ocl_free(&m->ocl, &m->d_loss_z, 4 * sizeof(float));
    ama10_ocl_free(&m->ocl, &m->d_ones, BM * sizeof(float));
    ama10_ocl_free(&m->ocl, &m->d_bdh_tmp, BM * BD * sizeof(float));

    free(m->h_tgt_buf);
    free(m->opt_host_qm); free(m->opt_host_qv); free(m->opt_host_sm); free(m->opt_host_sv);
    free(m->ram_best_buf);
    ama10_bdh_destroy(&m->bdh);
    ama10_jepa_core_destroy(&m->jepa_core, &m->ocl);
    ama10_synaptic_graph_destroy(&m->jepa_graph);
    if (m->jepa_v224_state_owned && m->jepa_v224_state) {
        ama10_jepa_v224_checkpoint_state_free(m->jepa_v224_state);
        free(m->jepa_v224_state);
        m->jepa_v224_state = NULL;
        m->jepa_v224_state_owned = 0;
    }
    ama10_ocl_kernels_destroy(&m->kern);
    size_t upload_reaped = 0;
    int upload_finish_status = INT32_MIN;
    int upload_reap_rc = ama10_ocl_upload_quarantine_reap(&m->ocl, &upload_reaped,
                                                           &upload_finish_status);
    if (upload_reap_rc == 0 && upload_reaped > 0)
        fprintf(stderr, "[UPLOAD] reaped %zu quarantined staging owner(s) after compute-queue clFinish status=%d (ctx=%llu)\n",
                upload_reaped, upload_finish_status, (unsigned long long)m->ocl.identity);
    else if (upload_reap_rc != 0)
        fprintf(stderr, "[UPLOAD] compute-queue clFinish/reaper failed status=%d; source owners remain isolated for process lifetime (ctx=%llu)\n",
                upload_finish_status, (unsigned long long)m->ocl.identity);
    ama10_ocl_destroy(&m->ocl);
    if (ama10_unified_source_generation_lock_release(m) != 0)
        fprintf(stderr, "[CHECKPOINT] source generation lock cleanup failed; inspect the stale source .lock before retry.\n");
    if (ama10_unified_generation_lock_release(m) != 0)
        fprintf(stderr, "[CHECKPOINT] generation lock cleanup failed; inspect the stale .lock before retry.\n");
    memset(m, 0, sizeof(*m));
}

int ama10_unified_enable_jepa_v224_state(ama10_unified_t *m) {
    if (!m) return -1;
    if (m->jepa_v224_state) return 0;
    ama10_jepa_v224_checkpoint_state_t *state =
        (ama10_jepa_v224_checkpoint_state_t *)calloc(1, sizeof(*state));
    if (!state) return -2;
    if (ama10_jepa_v224_checkpoint_state_init(state) != 0) {
        free(state);
        return -3;
    }
    m->jepa_v224_state = state;
    m->jepa_v224_state_owned = 1;
    return 0;
}

static void clear_jepa_v224_state(ama10_jepa_v224_checkpoint_state_t *state) {
    if (!state) return;
    for (size_t i = 0; i < AMA10_JEPA_V224_CKPT_TENSOR_COUNT; ++i) {
        ama10_jepa_v224_tensor_state_t *tensor = &state->tensors[i];
        size_t count = ama10_jepa_v224_checkpoint_tensor_count((ama10_jepa_v224_tensor_id_t)i);
        if (tensor->weight) memset(tensor->weight, 0, count * sizeof(float));
        if (tensor->adam_m) memset(tensor->adam_m, 0, count * sizeof(float));
        if (tensor->adam_v) memset(tensor->adam_v, 0, count * sizeof(float));
    }
    state->query_schema_version = 0;
    state->objective_schema_version = 0;
    state->pair_filter_version = 0;
    state->reserved = 0;
    state->optimizer_step = 0;
    state->sampler_epoch = 0;
    state->next_train_record = 0;
    state->train_record_count = 0;
    state->sampler_seed = 0;
    state->sampler_rng_state = 0;
    memset(state->source_core_sha256, 0, 32);
    memset(state->source_vision_sha256, 0, 32);
    memset(state->v224_pack_sha256, 0, 32);
    memset(state->pair_filter_sha256, 0, 32);
    state->sources_bound = 0;
}

/* ==================== COGNITIVE POLICY, VALUE STOPPING & MEMORY AUDIT ==================== */
void ama10_unified_probe_resources(ama10_unified_t *m, ama10_resource_state_t *out_rho) {
    memset(out_rho, 0, sizeof(*out_rho));
    out_rho->dev_mem_mb       = (double)m->ocl.info.global_mem_bytes / 1048576.0;
    out_rho->dev_used_mb      = (double)m->ocl.live_bytes / 1048576.0;
    out_rho->free_ram_mb      = ama10_ocl_system_free_ram_mb();
    out_rho->mem_budget_mb    = out_rho->dev_mem_mb * 0.85;
    out_rho->latency_budget_ms = 250.0;
    out_rho->energy_budget_j  = 15.0;
    out_rho->compute_budget_gflops = m->ocl.info.probe_peak_gflops > 10.0 ? m->ocl.info.probe_peak_gflops : ((double)m->ocl.info.compute_units * 120.0);
    out_rho->is_unified_mem   = m->ocl.info.is_unified_mem;
    out_rho->compute_units    = (int)m->ocl.info.compute_units;
}

void ama10_unified_cognitive_decide(ama10_unified_t *m, const uint8_t *raw_input, size_t input_len, int has_learning_signal, ama10_cognitive_action_t *out_act) {
    ama10_resource_state_t rho; ama10_unified_probe_resources(m, &rho);
    memset(out_act, 0, sizeof(*out_act));
    uint32_t mod = AMA10_MOD_TEXT;
    if (raw_input && input_len >= 4) {
        if (memcmp(raw_input, "RIFF", 4) == 0 || memcmp(raw_input, "PCM:", 4) == 0 || strstr((const char *)raw_input, "PCM:")) mod |= AMA10_MOD_AUDIO;
        if (memcmp(raw_input, "P6\n", 3) == 0 || memcmp(raw_input, "IMG:", 4) == 0 || strstr((const char *)raw_input, "IMG:")) mod |= AMA10_MOD_VISION;
        if (memcmp(raw_input, "VID:", 4) == 0 || strstr((const char *)raw_input, "VID:")) mod |= AMA10_MOD_VIDEO;
    }
    int hist[256] = {0};
    for (size_t i = 0; i < input_len; ++i) hist[raw_input[i]]++;
    float H_in = 0.0f;
    if (input_len > 0) for (int b = 0; b < 256; ++b) if (hist[b] > 0) { float p = (float)hist[b] / (float)input_len; H_in -= p * log2f(p); }

    int cand_q[3] = {16, 8, 4}, best_q = 16; float best_J = 1e30f;
    for (int i = 0; i < 3; ++i) {
        int q = cand_q[i];
        float l_task = (q == 16) ? 1.00f : ((q == 8) ? 1.008f : 1.035f);
        float m_est = (float)m->total_params * (float)q / (8.0f * 1048576.0f) + 320.0f;
        float t_est = (q == 4) ? 25.0f : ((q == 8) ? 45.0f : 85.0f);
        if (rho.is_unified_mem) t_est *= 2.2f;
        float e_est = t_est * (rho.is_unified_mem ? 0.015f : 0.045f);
        float c_est = (float)m->active_params / 1e9f * 4.0f;
        float J = l_task + 0.35f * (m_est / (float)(rho.mem_budget_mb > 100.0 ? rho.mem_budget_mb : 100.0))
                + 0.20f * (t_est / (float)rho.latency_budget_ms) + 0.15f * (e_est / (float)rho.energy_budget_j)
                + 0.10f * (c_est / (float)(rho.compute_budget_gflops > 10.0 ? rho.compute_budget_gflops : 10.0));
        if (has_learning_signal && q < 16) J += 5.0f;
        if (J < best_J) { best_J = J; best_q = q; }
    }
    float phi_0[4] = {fminf(1.0f, H_in / 6.0f), fminf(1.0f, (float)input_len / 256.0f), 0.25f, 1.0f}, v_gain = 0.0f;
    for (int k = 0; k < 4; ++k) v_gain += m->value_stop_w[k] * phi_0[k];
    int k_depth = (v_gain > 0.45f) ? 3 : ((v_gain > 0.22f) ? 2 : 1);
    if (rho.is_unified_mem && k_depth > 2) k_depth = 2;

    out_act->modality_mask = mod; out_act->quant_bits = best_q; out_act->think_loops = k_depth;
    out_act->enable_bdh_write = (H_in > 3.0f || has_learning_signal) ? 1 : 0;
    out_act->enable_local_learn = has_learning_signal ? 1 : 0;
    out_act->policy_score_J = best_J;
    if (out_act->enable_local_learn) ama10_unified_acquire_train_resources(m);
    else ama10_unified_release_train_resources(m);
}

void ama10_unified_update_csm(ama10_unified_t *m, const float *mod_feat_8, float bdh_surprise, const ama10_cognitive_action_t *act) {
    for (int i = 0; i < 8; ++i) {
        float z = mod_feat_8 ? mod_feat_8[i] : 0.0f;
        m->csm_state[i] = 0.85f * m->csm_state[i] + 0.15f * tanhf(z + 0.25f * bdh_surprise);
    }
    m->csm_state[8] = (float)(act ? act->modality_mask : 1u);
    m->csm_state[9] = (float)(act ? act->think_loops : 1);
    m->csm_state[10] = bdh_surprise;
    m->csm_state[11] = (float)(act ? act->policy_score_J : 0.0f);
}

float ama10_unified_train_value_stop(ama10_unified_t *m, const float *loop_losses, const float *loop_costs, const float (*phi_k)[4], int K, float lr) {
    if (!m || !loop_losses || !loop_costs || !phi_k || K < 2) return 0.0f;
    float lam_c = (m->cfg.lambda_comp > 0.0f) ? m->cfg.lambda_comp : 0.02f, sum_l = 0.0f; int cnt = 0;
    for (int k = 0; k < K - 1; ++k) {
        float vk_star = 0.0f, cum_c = 0.0f;
        for (int j = k + 1; j < K; ++j) { cum_c += loop_costs[j]; float g = (loop_losses[k] - loop_losses[j]) - lam_c * cum_c; if (g > vk_star) vk_star = g; }
        float pred = 0.0f; for (int i = 0; i < 4; ++i) pred += m->value_stop_w[i] * phi_k[k][i];
        float err = pred - vk_star, grad = (fabsf(err) <= 0.2f) ? err : ((err > 0.0f) ? 0.2f : -0.2f);
        m->value_stop_steps++;
        float bc1 = 1.0f - powf(0.9f, (float)m->value_stop_steps), bc2 = 1.0f - powf(0.99f, (float)m->value_stop_steps);
        for (int i = 0; i < 4; ++i) {
            float gi = grad * phi_k[k][i];
            m->value_stop_m[i] = 0.9f * m->value_stop_m[i] + 0.1f * gi;
            m->value_stop_v[i] = 0.99f * m->value_stop_v[i] + 0.01f * gi * gi;
            m->value_stop_w[i] -= lr * (m->value_stop_m[i] / bc1) / (sqrtf(m->value_stop_v[i] / bc2) + 1e-8f);
        }
        sum_l += 0.5f * err * err; cnt++;
    }
    m->last_loss_value = cnt > 0 ? (sum_l / (float)cnt) : 0.0f;
    return m->last_loss_value;
}

void ama10_unified_audit_memory(ama10_unified_t *m, ama10_memory_audit_t *out) {
    memset(out, 0, sizeof(*out));
    const ama10_unified_cfg_t *c = &m->cfg;
    double q_bytes = (m->active_quant_bits == 4) ? 0.5 : ((m->active_quant_bits == 8) ? 1.0 : 2.0);
    double meta_mb = (m->active_quant_bits < 16) ? ((double)m->total_core_bf16_elems / 64.0 * 4.0 / 1048576.0) : 0.0;
    double jepa_matrix_params = (double)c->num_layers *
        ((double)AMA10_JEPA_CELL_NODES * (double)c->hidden_size +
         (double)c->hidden_size * (double)AMA10_JEPA_GRAPH_NODES);
    double jepa_gate_params = (double)c->num_layers *
        (2.0 * (double)AMA10_JEPA_GRAPH_EDGES + (double)AMA10_JEPA_GRAPH_NODES);
    int n_gqa = 0, n_bdh = 0;
    for (int l = 0; l < c->num_layers; ++l) { if (m->layers[l].is_gqa) n_gqa++; else n_bdh++; }
    out->m_weights_mb  = ((double)m->total_core_bf16_elems * q_bytes +
                          (double)((c->byte_vocab_size + 4 + 4 * AMA10_MORPH_MAX) * c->hidden_size) * 4.0 +
                          jepa_matrix_params * 4.0 + jepa_gate_params * 4.0) / 1048576.0 + meta_mb;
    out->m_kv_mb       = (m->paged_kv_pages > 0) ? ((double)n_gqa * 2.0 * (double)m->paged_kv_pages * (double)m->paged_kv_page_sz * (double)(c->num_kv_heads * c->head_dim) / 1048576.0) : 0.0;
    out->m_bdh_mb      = ((double)(1024 * 64 * 4 * 2) + (double)n_bdh * (double)(AMA10_BDH_HEADS * AMA10_BDH_DIM * AMA10_BDH_DIM) * 4.0) / 1048576.0;
    out->m_csm_mb      = (double)sizeof(m->csm_state) / 1048576.0;
    out->m_grads_mb    = m->train_resources_active ?
        ((double)m->total_core_bf16_elems * 1.015625 +
         jepa_matrix_params * 4.0 + jepa_gate_params * 12.0) / 1048576.0 : 0.0;
    out->m_opt_host_mb = m->opt_host_qm ? ((double)m->total_core_bf16_elems * (m->opt_host_qv ? 2.03125 : 1.015625) / 1048576.0) : 0.0;
    out->m_total_dev_mb = (double)m->ocl.live_bytes / 1048576.0;
    out->m_scratch_mb  = fmax(0.0, out->m_total_dev_mb - out->m_weights_mb - out->m_kv_mb - out->m_grads_mb);
    out->host_ram_mb   = ama10_ocl_process_ram_mb();
}

/* ==================== NATIVE SINGLE-COPY INT8 / INT4 QUANTIZATION ==================== */
static void quantize_bf16_buf_to_q(ama10_ocl_ctx_t *ocl, ama10_cl_mem_t *src_bf16, size_t n_rows, size_t K, int bits, ama10_cl_mem_t *dst_q, ama10_cl_mem_t *dst_sc) {
    size_t n_el = n_rows * K, ngrp = (K + 63ULL) >> 6;
    uint16_t *h16 = (uint16_t *)malloc(n_el * sizeof(uint16_t));
    ama10_ocl_d2h(ocl, h16, *src_bf16, 0, n_el * sizeof(uint16_t));
    float *hsc = (float *)malloc(n_rows * ngrp * sizeof(float));
    if (bits == 8) {
        int8_t *hq = (int8_t *)malloc(n_el);
        for (size_t r = 0; r < n_rows; ++r) for (size_t g = 0; g < ngrp; ++g) {
            size_t k0 = g << 6, k1 = (k0 + 64 < K) ? (k0 + 64) : K; float mx = 1e-8f;
            for (size_t k = k0; k < k1; ++k) { float v = fabsf(host_bf16_to_f32(h16[r * K + k])); if (v > mx) mx = v; }
            float s = mx / 127.0f; hsc[r * ngrp + g] = s;
            for (size_t k = k0; k < k1; ++k) {
                int q = (int)lrintf(host_bf16_to_f32(h16[r * K + k]) / s);
                if (q < -127) q = -127;
                if (q > 127) q = 127;
                hq[r * K + k] = (int8_t)q;
            }
        }
        *dst_q = ama10_ocl_alloc(ocl, n_el); *dst_sc = ama10_ocl_alloc(ocl, n_rows * ngrp * sizeof(float));
        ama10_ocl_h2d(ocl, *dst_q, 0, hq, n_el); ama10_ocl_h2d(ocl, *dst_sc, 0, hsc, n_rows * ngrp * sizeof(float));
        free(hq);
    } else {
        size_t hK = K >> 1; uint8_t *hq = (uint8_t *)calloc(n_rows * hK, 1);
        for (size_t r = 0; r < n_rows; ++r) for (size_t g = 0; g < ngrp; ++g) {
            size_t k0 = g << 6, k1 = (k0 + 64 < K) ? (k0 + 64) : K; float mx = 1e-8f;
            for (size_t k = k0; k < k1; ++k) { float v = fabsf(host_bf16_to_f32(h16[r * K + k])); if (v > mx) mx = v; }
            float s = mx / 7.0f; hsc[r * ngrp + g] = s;
            for (size_t k = k0; k < k1; k += 2) {
                int q0 = (int)lrintf(host_bf16_to_f32(h16[r * K + k]) / s) + 8;
                int q1 = (int)lrintf(host_bf16_to_f32(h16[r * K + k + 1]) / s) + 8;
                if (q0 < 0) q0 = 0;
                if (q0 > 15) q0 = 15;
                if (q1 < 0) q1 = 0;
                if (q1 > 15) q1 = 15;
                hq[r * hK + (k >> 1)] = (uint8_t)((q0 & 15) | ((q1 & 15) << 4));
            }
        }
        *dst_q = ama10_ocl_alloc(ocl, n_rows * hK); *dst_sc = ama10_ocl_alloc(ocl, n_rows * ngrp * sizeof(float));
        ama10_ocl_h2d(ocl, *dst_q, 0, hq, n_rows * hK); ama10_ocl_h2d(ocl, *dst_sc, 0, hsc, n_rows * ngrp * sizeof(float));
        free(hq);
    }
    free(h16); free(hsc);
    ama10_ocl_free(ocl, src_bf16, n_el * sizeof(uint16_t));
}

int ama10_unified_quantize_weights(ama10_unified_t *m, int bits) {
    if (!m || (bits != 4 && bits != 8)) return -1;
    ama10_unified_release_train_resources(m);
    const size_t D = (size_t)m->cfg.hidden_size, KV = (size_t)(m->cfg.num_kv_heads * m->cfg.head_dim);
    const size_t F = (size_t)m->cfg.ffn_dim, E = (size_t)(m->cfg.num_experts > 1 ? m->cfg.num_experts : 1);
    const size_t BD = (size_t)AMA10_BDH_TOTAL;
    for (int l = 0; l < m->cfg.num_layers; ++l) {
        ama10_uni_layer_t *ly = &m->layers[l];
        if (ly->is_gqa) {
            if (ly->wq) {
                quantize_bf16_buf_to_q(&m->ocl, &ly->wq, D, D, bits, &ly->qw_q, &ly->sw_q);
                quantize_bf16_buf_to_q(&m->ocl, &ly->wk, KV, D, bits, &ly->qw_k, &ly->sw_k);
                quantize_bf16_buf_to_q(&m->ocl, &ly->wv, KV, D, bits, &ly->qw_v, &ly->sw_v);
                quantize_bf16_buf_to_q(&m->ocl, &ly->wo, D, D, bits, &ly->qw_o, &ly->sw_o);
            }
        } else {
            if (ly->w_bdh_x) {
                quantize_bf16_buf_to_q(&m->ocl, &ly->w_bdh_x, BD, D, bits, &ly->qw_bdh_x, &ly->sw_bdh_x);
                quantize_bf16_buf_to_q(&m->ocl, &ly->w_bdh_v, BD, D, bits, &ly->qw_bdh_v, &ly->sw_bdh_v);
                quantize_bf16_buf_to_q(&m->ocl, &ly->w_bdh_g, BD, D, bits, &ly->qw_bdh_g, &ly->sw_bdh_g);
                quantize_bf16_buf_to_q(&m->ocl, &ly->w_bdh_o, D, BD, bits, &ly->qw_bdh_o, &ly->sw_bdh_o);
            }
        }
        if (ly->w_gate) {
            quantize_bf16_buf_to_q(&m->ocl, &ly->w_gate, E * F, D, bits, &ly->qw_gate, &ly->sw_gate);
            quantize_bf16_buf_to_q(&m->ocl, &ly->w_up,   E * F, D, bits, &ly->qw_up,   &ly->sw_up);
            quantize_bf16_buf_to_q(&m->ocl, &ly->w_down, E * D, F, bits, &ly->qw_down, &ly->sw_down);
        }
    }
    m->active_quant_bits = bits;
    ama10_ocl_finish(&m->ocl);
    return 0;
}

/* ==================== UNIFIED FORWARD & BACKWARD (3:1 BDH-GPU : GLOBAL QK-NORM GQA + MoE) ==================== */
static void run_core_layer_fwd(ama10_unified_t *m, int l, ama10_cl_mem_t x_next, int B, int M) {
    const ama10_unified_cfg_t *c = &m->cfg;
    const int BM = B * M, D = c->hidden_size, F = c->ffn_dim, E = c->num_experts, Ke = c->top_k_experts;
    ama10_uni_layer_t *ly = &m->layers[l];

    launch_rmsnorm_fwd(m, ly->x_in, ly->ln1_w, m->d_xnorm_shared, ly->rstd1, BM, D);
    if (l == 0) {
        m->jepa_runtime_error = 0;
        if (ama10_jepa_core_reset(&m->jepa_core, &m->ocl, B) != 0) {
            m->jepa_runtime_error = -1;
            fprintf(stderr, "[JEPA] state reset failed before context pass\n");
            return;
        }
    }
    int jrc = ama10_jepa_context_forward(&m->jepa_core, &m->ocl, &m->kern,
                                         m->d_xnorm_shared, ly->jepa_wx, ly->jepa_wo,
                                         m->d_tmp_shared, B, M, l, 0);
    if (jrc != 0) {
        m->jepa_runtime_error = jrc;
        fprintf(stderr, "[JEPA] context forward failed layer=%d rc=%d\n", l, jrc);
        return;
    }
    m->prof_step_flops += 2.0 * (double)BM * (double)D *
                          (double)(AMA10_JEPA_CELL_NODES + AMA10_JEPA_GRAPH_NODES);
    launch_add(m, ly->x_in, m->d_tmp_shared, ly->h_mid, BM * D);

    launch_rmsnorm_fwd(m, ly->h_mid, ly->ln2_w, m->d_xnorm_shared, ly->rstd2, BM, D);
    ama10_ocl_sgemm(&m->ocl, &m->kern, 0, 1, BM, E, D, 1.0f, m->d_xnorm_shared, 0, D, ly->w_router, 0, D, 0.0f, m->d_router_logits, 0, E);
    ama10_ocl_zero(&m->ocl, m->d_moe_load_f, 0, 16 * sizeof(float));
    {
        ama10_cl_kernel_t k = m->kern.k_moe_router_fwd;
        ama10_ocl_set_arg(k, 0, sizeof(m->d_router_logits), &m->d_router_logits);
        ama10_ocl_set_arg(k, 1, sizeof(ly->router_probs), &ly->router_probs);
        ama10_ocl_set_arg(k, 2, sizeof(ly->moe_gates), &ly->moe_gates);
        ama10_ocl_set_arg(k, 3, sizeof(ly->moe_top_idx), &ly->moe_top_idx);
        ama10_ocl_set_arg(k, 4, sizeof(m->d_moe_load_f), &m->d_moe_load_f);
        ama10_ocl_set_arg(k, 5, sizeof(BM), &BM); ama10_ocl_set_arg(k, 6, sizeof(E), &E); ama10_ocl_set_arg(k, 7, sizeof(Ke), &Ke);
        ama10_ocl_launch_1d(&m->ocl, k, (size_t)BM, 64);
    }
    {
        ama10_cl_kernel_t k = m->kern.k_moe_build_indices;
        ama10_ocl_set_arg(k, 0, sizeof(ly->moe_gates), &ly->moe_gates);
        ama10_ocl_set_arg(k, 1, sizeof(ly->moe_e_idx), &ly->moe_e_idx);
        ama10_ocl_set_arg(k, 2, sizeof(ly->moe_e_cnt), &ly->moe_e_cnt);
        ama10_ocl_set_arg(k, 3, sizeof(BM), &BM); ama10_ocl_set_arg(k, 4, sizeof(E), &E);
        ama10_ocl_launch_1d(&m->ocl, k, (size_t)E, 16);
    }
    ama10_ocl_d2h(&m->ocl, ly->h_moe_cnt, ly->moe_e_cnt, 0, (size_t)E * sizeof(int));
    ama10_ocl_zero(&m->ocl, m->d_tmp_shared, 0, (size_t)BM * (size_t)D * sizeof(float));

    size_t ex_tok_off = 0, ex_tok_cap = (size_t)Ke * (size_t)BM;
    for (int e = 0; e < E; ++e) {
        int ne = ly->h_moe_cnt[e];
        if (ne <= 0) continue;
        m->expert_touched[l][e] = 1;
        uint64_t idx_off = (uint64_t)e * (uint64_t)BM;
        {
            ama10_cl_kernel_t k = m->kern.k_gather_rows;
            ama10_ocl_set_arg(k, 0, sizeof(m->d_xnorm_shared), &m->d_xnorm_shared);
            ama10_ocl_set_arg(k, 1, sizeof(ly->moe_e_idx), &ly->moe_e_idx);
            ama10_ocl_set_arg(k, 2, sizeof(idx_off), &idx_off);
            ama10_ocl_set_arg(k, 3, sizeof(m->d_moe_x), &m->d_moe_x);
            ama10_ocl_set_arg(k, 4, sizeof(ne), &ne); ama10_ocl_set_arg(k, 5, sizeof(D), &D);
            ama10_ocl_launch_1d(&m->ocl, k, (size_t)ne * (size_t)D, 256);
        }
        size_t off_e = (size_t)e * (size_t)F * (size_t)D;
        ama10_ocl_bgemm_f32_bf16(&m->ocl, &m->kern, 0, 1, ne, F, D, 1.0f, m->d_moe_x, 0, D, ly->w_gate, off_e, D, 0.0f, m->d_moe_g, 0, F);
        ama10_ocl_bgemm_f32_bf16(&m->ocl, &m->kern, 0, 1, ne, F, D, 1.0f, m->d_moe_x, 0, D, ly->w_up,   off_e, D, 0.0f, m->d_moe_u, 0, F);
        {
            int nf = ne * F;
            ama10_cl_kernel_t k = m->kern.k_silu_mul_fwd;
            ama10_ocl_set_arg(k, 0, sizeof(m->d_moe_g), &m->d_moe_g);
            ama10_ocl_set_arg(k, 1, sizeof(m->d_moe_u), &m->d_moe_u);
            ama10_ocl_set_arg(k, 2, sizeof(m->d_moe_act), &m->d_moe_act);
            ama10_ocl_set_arg(k, 3, sizeof(nf), &nf);
            ama10_ocl_launch_1d(&m->ocl, k, (size_t)nf, 256);
        }
        ama10_ocl_bgemm_f32_bf16(&m->ocl, &m->kern, 0, 1, ne, D, F, 1.0f, m->d_moe_act, 0, F, ly->w_down, off_e, F, 0.0f, m->d_moe_out, 0, D);
        m->prof_step_flops += 6.0 * (double)ne * (double)F * (double)D;
        if (m->train_resources_active && ly->moe_out_bf16 && ex_tok_off + (size_t)ne <= ex_tok_cap) {
            uint64_t save_off = (uint64_t)(ex_tok_off * (size_t)D);
            ama10_cl_kernel_t k = m->kern.k_scatter_add_save_bf16;
            ama10_ocl_set_arg(k, 0, sizeof(m->d_moe_out), &m->d_moe_out);
            ama10_ocl_set_arg(k, 1, sizeof(ly->moe_e_idx), &ly->moe_e_idx);
            ama10_ocl_set_arg(k, 2, sizeof(idx_off), &idx_off);
            ama10_ocl_set_arg(k, 3, sizeof(ly->moe_gates), &ly->moe_gates);
            ama10_ocl_set_arg(k, 4, sizeof(idx_off), &idx_off);
            ama10_ocl_set_arg(k, 5, sizeof(m->d_tmp_shared), &m->d_tmp_shared);
            ama10_ocl_set_arg(k, 6, sizeof(ly->moe_out_bf16), &ly->moe_out_bf16);
            ama10_ocl_set_arg(k, 7, sizeof(save_off), &save_off);
            ama10_ocl_set_arg(k, 8, sizeof(ne), &ne); ama10_ocl_set_arg(k, 9, sizeof(D), &D);
            ama10_ocl_launch_1d(&m->ocl, k, (size_t)ne * (size_t)D, 256);
        } else {
            ama10_cl_kernel_t k = m->kern.k_scatter_add;
            ama10_ocl_set_arg(k, 0, sizeof(m->d_moe_out), &m->d_moe_out);
            ama10_ocl_set_arg(k, 1, sizeof(ly->moe_e_idx), &ly->moe_e_idx);
            ama10_ocl_set_arg(k, 2, sizeof(idx_off), &idx_off);
            ama10_ocl_set_arg(k, 3, sizeof(ly->moe_gates), &ly->moe_gates);
            ama10_ocl_set_arg(k, 4, sizeof(idx_off), &idx_off);
            ama10_ocl_set_arg(k, 5, sizeof(m->d_tmp_shared), &m->d_tmp_shared);
            ama10_ocl_set_arg(k, 6, sizeof(ne), &ne); ama10_ocl_set_arg(k, 7, sizeof(D), &D);
            ama10_ocl_launch_1d(&m->ocl, k, (size_t)ne * (size_t)D, 256);
        }
        ex_tok_off += (size_t)ne;
    }
    launch_add(m, ly->h_mid, m->d_tmp_shared, x_next, BM * D);
}

static void run_core_layer_bwd(ama10_unified_t *m, int l, int B, int M,
                              ama10_cl_mem_t terminal_d_fast,
                              ama10_cl_mem_t terminal_d_slow,
                              ama10_cl_mem_t terminal_d_previous_activity) {
    if (!m || m->jepa_runtime_error != 0) return;
    const ama10_unified_cfg_t *c = &m->cfg;
    const int BM = B * M, D = c->hidden_size, F = c->ffn_dim, E = c->num_experts;
    ama10_uni_layer_t *ly = &m->layers[l];
    int freeze = m->freeze_core_layers;

    launch_rmsnorm_fwd(m, ly->h_mid, ly->ln2_w, m->d_xnorm_shared, ly->rstd2, BM, D);
    ama10_ocl_zero(&m->ocl, m->d_dx_tmp, 0, (size_t)BM * (size_t)D * sizeof(float));
    ama10_ocl_zero(&m->ocl, m->d_dmoe_gates, 0, (size_t)E * (size_t)BM * sizeof(float));

    size_t ex_tok_off = 0, ex_tok_cap = (size_t)c->top_k_experts * (size_t)BM;
    int ovw_attn = m->accum_first_micro ? 1 : 0;
    for (int e = 0; e < E; ++e) {
        int ne = ly->h_moe_cnt[e];
        if (ne <= 0) continue;
        size_t off_e = (size_t)e * (size_t)F * (size_t)D;
        size_t s_off_e = off_e >> 8;
        int ovw_e = m->expert_grad_inited[l][e] ? 0 : 1;
        uint64_t idx_off = (uint64_t)e * (uint64_t)BM, zero_off = 0ULL;
        {
            ama10_cl_kernel_t k = m->kern.k_gather_rows;
            ama10_ocl_set_arg(k, 0, sizeof(m->d_xnorm_shared), &m->d_xnorm_shared);
            ama10_ocl_set_arg(k, 1, sizeof(ly->moe_e_idx), &ly->moe_e_idx);
            ama10_ocl_set_arg(k, 2, sizeof(idx_off), &idx_off);
            ama10_ocl_set_arg(k, 3, sizeof(m->d_moe_x), &m->d_moe_x);
            ama10_ocl_set_arg(k, 4, sizeof(ne), &ne); ama10_ocl_set_arg(k, 5, sizeof(D), &D);
            ama10_ocl_launch_1d(&m->ocl, k, (size_t)ne * (size_t)D, 256);
        }
        ama10_ocl_bgemm_f32_bf16(&m->ocl, &m->kern, 0, 1, ne, F, D, 1.0f, m->d_moe_x, 0, D, ly->w_gate, off_e, D, 0.0f, m->d_moe_g, 0, F);
        ama10_ocl_bgemm_f32_bf16(&m->ocl, &m->kern, 0, 1, ne, F, D, 1.0f, m->d_moe_x, 0, D, ly->w_up,   off_e, D, 0.0f, m->d_moe_u, 0, F);
        {
            int nf = ne * F;
            ama10_cl_kernel_t k = m->kern.k_silu_mul_fwd;
            ama10_ocl_set_arg(k, 0, sizeof(m->d_moe_g), &m->d_moe_g);
            ama10_ocl_set_arg(k, 1, sizeof(m->d_moe_u), &m->d_moe_u);
            ama10_ocl_set_arg(k, 2, sizeof(m->d_moe_act), &m->d_moe_act);
            ama10_ocl_set_arg(k, 3, sizeof(nf), &nf);
            ama10_ocl_launch_1d(&m->ocl, k, (size_t)nf, 256);
        }
        int used_cache = (ly->moe_out_bf16 && ex_tok_off + (size_t)ne <= ex_tok_cap) ? 1 : 0;
        if (used_cache) {
            uint64_t ex_off = (uint64_t)(ex_tok_off * (size_t)D);
            ama10_cl_kernel_t k = m->kern.k_scatter_bwd_bf16;
            ama10_ocl_set_arg(k, 0, sizeof(m->d_dx), &m->d_dx);
            ama10_ocl_set_arg(k, 1, sizeof(ly->moe_out_bf16), &ly->moe_out_bf16);
            ama10_ocl_set_arg(k, 2, sizeof(ex_off), &ex_off);
            ama10_ocl_set_arg(k, 3, sizeof(ly->moe_e_idx), &ly->moe_e_idx);
            ama10_ocl_set_arg(k, 4, sizeof(idx_off), &idx_off);
            ama10_ocl_set_arg(k, 5, sizeof(ly->moe_gates), &ly->moe_gates);
            ama10_ocl_set_arg(k, 6, sizeof(idx_off), &idx_off);
            ama10_ocl_set_arg(k, 7, sizeof(m->d_dmoe_out), &m->d_dmoe_out);
            ama10_ocl_set_arg(k, 8, sizeof(m->d_dmoe_gates), &m->d_dmoe_gates);
            ama10_ocl_set_arg(k, 9, sizeof(idx_off), &idx_off);
            ama10_ocl_set_arg(k, 10, sizeof(ne), &ne); ama10_ocl_set_arg(k, 11, sizeof(D), &D);
            ama10_ocl_launch_1d(&m->ocl, k, (size_t)ne * 128ULL, 128);
        } else {
            ama10_ocl_bgemm_f32_bf16(&m->ocl, &m->kern, 0, 1, ne, D, F, 1.0f, m->d_moe_act, 0, F, ly->w_down, off_e, F, 0.0f, m->d_moe_out, 0, D);
            ama10_cl_kernel_t k = m->kern.k_scatter_bwd;
            ama10_ocl_set_arg(k, 0, sizeof(m->d_dx), &m->d_dx);
            ama10_ocl_set_arg(k, 1, sizeof(m->d_moe_out), &m->d_moe_out);
            ama10_ocl_set_arg(k, 2, sizeof(ly->moe_e_idx), &ly->moe_e_idx);
            ama10_ocl_set_arg(k, 3, sizeof(idx_off), &idx_off);
            ama10_ocl_set_arg(k, 4, sizeof(ly->moe_gates), &ly->moe_gates);
            ama10_ocl_set_arg(k, 5, sizeof(idx_off), &idx_off);
            ama10_ocl_set_arg(k, 6, sizeof(m->d_dmoe_out), &m->d_dmoe_out);
            ama10_ocl_set_arg(k, 7, sizeof(m->d_dmoe_gates), &m->d_dmoe_gates);
            ama10_ocl_set_arg(k, 8, sizeof(idx_off), &idx_off);
            ama10_ocl_set_arg(k, 9, sizeof(ne), &ne); ama10_ocl_set_arg(k, 10, sizeof(D), &D);
            ama10_ocl_launch_1d(&m->ocl, k, (size_t)ne * 128ULL, 128);
        }
        ex_tok_off += (size_t)ne;
        if (!freeze) {
            ama10_ocl_sgemm(&m->ocl, &m->kern, 1, 0, D, F, ne, 1.0f, m->d_dmoe_out, 0, D, m->d_moe_act, 0, F, 0.0f, m->d_grad_stage, 0, F);
            launch_accum_q8_sr(m, m->d_grad_stage, ly->dg_down, off_e, ly->sg_down, s_off_e, D * F, ovw_e);
        }
        ama10_ocl_bgemm_f32_bf16(&m->ocl, &m->kern, 0, 0, ne, F, D, 1.0f, m->d_dmoe_out, 0, D, ly->w_down, off_e, F, 0.0f, m->d_moe_act, 0, F);
        {
            int nf = ne * F;
            ama10_cl_kernel_t k = m->kern.k_silu_mul_bwd;
            ama10_ocl_set_arg(k, 0, sizeof(m->d_moe_g), &m->d_moe_g);
            ama10_ocl_set_arg(k, 1, sizeof(m->d_moe_u), &m->d_moe_u);
            ama10_ocl_set_arg(k, 2, sizeof(m->d_moe_act), &m->d_moe_act);
            ama10_ocl_set_arg(k, 3, sizeof(m->d_moe_g), &m->d_moe_g);
            ama10_ocl_set_arg(k, 4, sizeof(m->d_moe_u), &m->d_moe_u);
            ama10_ocl_set_arg(k, 5, sizeof(nf), &nf);
            ama10_ocl_launch_1d(&m->ocl, k, (size_t)nf, 256);
        }
        if (!freeze) {
            ama10_ocl_sgemm(&m->ocl, &m->kern, 1, 0, F, D, ne, 1.0f, m->d_moe_g, 0, F, m->d_moe_x, 0, D, 0.0f, m->d_grad_stage, 0, D);
            launch_accum_q8_sr(m, m->d_grad_stage, ly->dg_gate, off_e, ly->sg_gate, s_off_e, F * D, ovw_e);
            ama10_ocl_sgemm(&m->ocl, &m->kern, 1, 0, F, D, ne, 1.0f, m->d_moe_u, 0, F, m->d_moe_x, 0, D, 0.0f, m->d_grad_stage, 0, D);
            launch_accum_q8_sr(m, m->d_grad_stage, ly->dg_up, off_e, ly->sg_up, s_off_e, F * D, ovw_e);
            m->expert_grad_inited[l][e] = 1;
        }
        ama10_ocl_bgemm_f32_bf16(&m->ocl, &m->kern, 0, 0, ne, D, F, 1.0f, m->d_moe_g, 0, F, ly->w_gate, off_e, D, 0.0f, m->d_dmoe_x, 0, D);
        ama10_ocl_bgemm_f32_bf16(&m->ocl, &m->kern, 0, 0, ne, D, F, 1.0f, m->d_moe_u, 0, F, ly->w_up,   off_e, D, 1.0f, m->d_dmoe_x, 0, D);
        m->prof_step_flops += ((freeze ? 12.0 : 18.0) - (used_cache ? 2.0 : 0.0)) * (double)ne * (double)F * (double)D;
        {
            ama10_cl_kernel_t k = m->kern.k_scatter_add;
            ama10_ocl_set_arg(k, 0, sizeof(m->d_dmoe_x), &m->d_dmoe_x);
            ama10_ocl_set_arg(k, 1, sizeof(ly->moe_e_idx), &ly->moe_e_idx);
            ama10_ocl_set_arg(k, 2, sizeof(idx_off), &idx_off);
            ama10_ocl_set_arg(k, 3, sizeof(m->d_ones), &m->d_ones);
            ama10_ocl_set_arg(k, 4, sizeof(zero_off), &zero_off);
            ama10_ocl_set_arg(k, 5, sizeof(m->d_dx_tmp), &m->d_dx_tmp);
            ama10_ocl_set_arg(k, 6, sizeof(ne), &ne); ama10_ocl_set_arg(k, 7, sizeof(D), &D);
            ama10_ocl_launch_1d(&m->ocl, k, (size_t)ne * (size_t)D, 256);
        }
    }
    {
        float aux = 0.01f;
        ama10_cl_kernel_t k = m->kern.k_moe_router_bwd;
        ama10_ocl_set_arg(k, 0, sizeof(ly->router_probs), &ly->router_probs);
        ama10_ocl_set_arg(k, 1, sizeof(ly->moe_gates), &ly->moe_gates);
        ama10_ocl_set_arg(k, 2, sizeof(m->d_dmoe_gates), &m->d_dmoe_gates);
        ama10_ocl_set_arg(k, 3, sizeof(m->d_moe_load_f), &m->d_moe_load_f);
        ama10_ocl_set_arg(k, 4, sizeof(m->d_drouter_logits), &m->d_drouter_logits);
        ama10_ocl_set_arg(k, 5, sizeof(BM), &BM); ama10_ocl_set_arg(k, 6, sizeof(E), &E); ama10_ocl_set_arg(k, 7, sizeof(aux), &aux);
        ama10_ocl_launch_1d(&m->ocl, k, (size_t)BM, 64);
    }
    if (!freeze) ama10_ocl_sgemm(&m->ocl, &m->kern, 1, 0, E, D, BM, 1.0f, m->d_drouter_logits, 0, E, m->d_xnorm_shared, 0, D, 1.0f, ly->d_w_router, 0, D);
    ama10_ocl_sgemm(&m->ocl, &m->kern, 0, 0, BM, D, E, 1.0f, m->d_drouter_logits, 0, E, ly->w_router, 0, D, 1.0f, m->d_dx_tmp, 0, D);
    launch_rmsnorm_bwd(m, ly->h_mid, ly->ln2_w, ly->rstd2, m->d_dx_tmp, m->d_tmp_shared, freeze ? m->d_grad_stage : ly->d_ln2, BM, D);
    launch_add(m, m->d_dx, m->d_tmp_shared, m->d_dx, BM * D);

    launch_rmsnorm_fwd(m, ly->x_in, ly->ln1_w, m->d_xnorm_shared, ly->rstd1, BM, D);
    int jrc;
    if (terminal_d_fast || terminal_d_slow || terminal_d_previous_activity) {
        jrc = ama10_jepa_context_backward_terminal(&m->jepa_core, &m->ocl, &m->kern,
                                                    m->d_xnorm_shared, ly->jepa_wx, ly->jepa_wo,
                                                    m->d_dx, m->d_dx_tmp,
                                                    ly->d_jepa_wx, ly->d_jepa_wo,
                                                    ly->d_jepa_gate_fast, ly->d_jepa_gate_slow,
                                                    ly->d_jepa_threshold,
                                                    terminal_d_fast, terminal_d_slow,
                                                    terminal_d_previous_activity,
                                                    B, M, l, ovw_attn);
    } else {
        jrc = ama10_jepa_context_backward(&m->jepa_core, &m->ocl, &m->kern,
                                           m->d_xnorm_shared, ly->jepa_wx, ly->jepa_wo,
                                           m->d_dx, m->d_dx_tmp,
                                           ly->d_jepa_wx, ly->d_jepa_wo,
                                           ly->d_jepa_gate_fast, ly->d_jepa_gate_slow,
                                           ly->d_jepa_threshold,
                                           B, M, l, ovw_attn);
    }
    if (jrc != 0) {
        m->jepa_runtime_error = jrc;
        fprintf(stderr, "[JEPA] context backward failed layer=%d rc=%d\n", l, jrc);
        return;
    }    launch_rmsnorm_bwd(m, ly->x_in, ly->ln1_w, ly->rstd1, m->d_dx_tmp, m->d_tmp_shared, freeze ? m->d_grad_stage : ly->d_ln1, BM, D);
    launch_add(m, m->d_dx, m->d_tmp_shared, m->d_dx, BM * D);
}

/* ==================== SELF-DESIGNED AMA-MORPH + ZERO-BYPASS AMA-CELLDEC FORWARD & BACKWARD ==================== */
static void run_celldec_fwd(ama10_unified_t *m, ama10_cl_mem_t h_core, ama10_cl_mem_t bos_vec, int B, int L, int M) {
    const ama10_unified_cfg_t *c = &m->cfg;
    const int D = c->hidden_size, F = c->ffn_dim, V = c->byte_vocab_size, BL = B * L;
    {
        ama10_cl_kernel_t k = m->kern.k_celldec_fuse_fwd;
        ama10_ocl_set_arg(k, 0, sizeof(h_core), &h_core);
        ama10_ocl_set_arg(k, 1, sizeof(bos_vec), &bos_vec);
        ama10_ocl_set_arg(k, 2, sizeof(m->d_ids), &m->d_ids);
        ama10_ocl_set_arg(k, 3, sizeof(m->w_byte_emb), &m->w_byte_emb);
        ama10_ocl_set_arg(k, 4, sizeof(m->w_slot_dec), &m->w_slot_dec);
        ama10_ocl_set_arg(k, 5, sizeof(m->w_pref_slot), &m->w_pref_slot);
        ama10_ocl_set_arg(k, 6, sizeof(m->d_byte_cell_idx), &m->d_byte_cell_idx);
        ama10_ocl_set_arg(k, 7, sizeof(m->d_byte_open_start), &m->d_byte_open_start);
        ama10_ocl_set_arg(k, 8, sizeof(m->d_byte_open_len), &m->d_byte_open_len);
        ama10_ocl_set_arg(k, 9, sizeof(m->d_u_dec), &m->d_u_dec);
        ama10_ocl_set_arg(k, 10, sizeof(B), &B); ama10_ocl_set_arg(k, 11, sizeof(L), &L);
        ama10_ocl_set_arg(k, 12, sizeof(M), &M); ama10_ocl_set_arg(k, 13, sizeof(D), &D); ama10_ocl_set_arg(k, 14, sizeof(V), &V);
        ama10_ocl_launch_1d(&m->ocl, k, (size_t)BL * (size_t)D, 256);
    }
    launch_rmsnorm_fwd(m, m->d_u_dec, m->w_dec_ln, m->d_u_dec_norm, m->d_u_dec_rstd, BL, D);
    ama10_ocl_bgemm_f32_bf16(&m->ocl, &m->kern, 0, 1, BL, F, D, 1.0f, m->d_u_dec_norm, 0, D, m->w_dec_gate, 0, D, 0.0f, m->d_dec_g, 0, F);
    ama10_ocl_bgemm_f32_bf16(&m->ocl, &m->kern, 0, 1, BL, F, D, 1.0f, m->d_u_dec_norm, 0, D, m->w_dec_up,   0, D, 0.0f, m->d_dec_u, 0, F);
    {
        int nf = BL * F;
        ama10_cl_kernel_t k = m->kern.k_silu_mul_fwd;
        ama10_ocl_set_arg(k, 0, sizeof(m->d_dec_g), &m->d_dec_g);
        ama10_ocl_set_arg(k, 1, sizeof(m->d_dec_u), &m->d_dec_u);
        ama10_ocl_set_arg(k, 2, sizeof(m->d_dec_act), &m->d_dec_act);
        ama10_ocl_set_arg(k, 3, sizeof(nf), &nf);
        ama10_ocl_launch_1d(&m->ocl, k, (size_t)nf, 256);
    }
    ama10_ocl_bgemm_f32_bf16(&m->ocl, &m->kern, 0, 1, BL, D, F, 1.0f, m->d_dec_act, 0, F, m->w_dec_down, 0, F, 0.0f, m->d_dec_out, 0, D);
    launch_add(m, m->d_u_dec, m->d_dec_out, m->d_y_dec, BL * D);
    launch_rmsnorm_fwd(m, m->d_y_dec, m->w_ln_f, m->d_y_norm, m->d_rstd_f, BL, D);
    ama10_ocl_sgemm(&m->ocl, &m->kern, 0, 1, BL, V, D, 1.0f, m->d_y_norm, 0, D, m->w_byte_emb, 0, D, 0.0f, m->d_logits, 0, V);
    m->prof_step_flops += 2.0 * (double)BL * (double)D * (double)(3 * F + V);
}

static void run_celldec_bwd(
    ama10_unified_t *m, ama10_cl_mem_t h_core, ama10_cl_mem_t bos_vec,
    ama10_cl_mem_t dh_core, ama10_cl_mem_t dbos_vec, int B, int L, int M, int update_dec_w
) {
    const ama10_unified_cfg_t *c = &m->cfg;
    const int D = c->hidden_size, F = c->ffn_dim, V = c->byte_vocab_size, BL = B * L;
    int ovw = m->accum_first_micro ? 1 : 0;

    if (update_dec_w)
        ama10_ocl_sgemm(&m->ocl, &m->kern, 1, 0, V, D, BL, 1.0f, m->d_dlogits, 0, V, m->d_y_norm, 0, D, 1.0f, m->d_byte_emb, 0, D);
    ama10_ocl_sgemm(&m->ocl, &m->kern, 0, 0, BL, D, V, 1.0f, m->d_dlogits, 0, V, m->w_byte_emb, 0, D, 0.0f, m->d_y_norm, 0, D);
    launch_rmsnorm_bwd(m, m->d_y_dec, m->w_ln_f, m->d_rstd_f, m->d_y_norm, m->d_du_dec, update_dec_w ? m->d_ln_f : m->d_grad_stage, BL, D);

    if (update_dec_w) {
        ama10_ocl_sgemm(&m->ocl, &m->kern, 1, 0, D, F, BL, 1.0f, m->d_du_dec, 0, D, m->d_dec_act, 0, F, 0.0f, m->d_grad_stage, 0, F);
        launch_accum_q8_sr(m, m->d_grad_stage, m->dg_dec_down, 0, m->sg_dec_down, 0, D * F, ovw);
    }
    ama10_ocl_bgemm_f32_bf16(&m->ocl, &m->kern, 0, 0, BL, F, D, 1.0f, m->d_du_dec, 0, D, m->w_dec_down, 0, F, 0.0f, m->d_dec_act, 0, F);
    {
        int nf = BL * F;
        ama10_cl_kernel_t k = m->kern.k_silu_mul_bwd;
        ama10_ocl_set_arg(k, 0, sizeof(m->d_dec_g), &m->d_dec_g);
        ama10_ocl_set_arg(k, 1, sizeof(m->d_dec_u), &m->d_dec_u);
        ama10_ocl_set_arg(k, 2, sizeof(m->d_dec_act), &m->d_dec_act);
        ama10_ocl_set_arg(k, 3, sizeof(m->d_dec_g), &m->d_dec_g);
        ama10_ocl_set_arg(k, 4, sizeof(m->d_dec_u), &m->d_dec_u);
        ama10_ocl_set_arg(k, 5, sizeof(nf), &nf);
        ama10_ocl_launch_1d(&m->ocl, k, (size_t)nf, 256);
    }
    if (update_dec_w) {
        ama10_ocl_sgemm(&m->ocl, &m->kern, 1, 0, F, D, BL, 1.0f, m->d_dec_g, 0, F, m->d_u_dec_norm, 0, D, 0.0f, m->d_grad_stage, 0, D);
        launch_accum_q8_sr(m, m->d_grad_stage, m->dg_dec_gate, 0, m->sg_dec_gate, 0, F * D, ovw);
        ama10_ocl_sgemm(&m->ocl, &m->kern, 1, 0, F, D, BL, 1.0f, m->d_dec_u, 0, F, m->d_u_dec_norm, 0, D, 0.0f, m->d_grad_stage, 0, D);
        launch_accum_q8_sr(m, m->d_grad_stage, m->dg_dec_up, 0, m->sg_dec_up, 0, F * D, ovw);
    }
    ama10_ocl_bgemm_f32_bf16(&m->ocl, &m->kern, 0, 0, BL, D, F, 1.0f, m->d_dec_g, 0, F, m->w_dec_gate, 0, D, 0.0f, m->d_dec_out, 0, D);
    ama10_ocl_bgemm_f32_bf16(&m->ocl, &m->kern, 0, 0, BL, D, F, 1.0f, m->d_dec_u, 0, F, m->w_dec_up,   0, D, 1.0f, m->d_dec_out, 0, D);
    launch_rmsnorm_bwd(m, m->d_u_dec, m->w_dec_ln, m->d_u_dec_rstd, m->d_dec_out, m->d_y_norm, update_dec_w ? m->d_dec_ln : m->d_grad_stage, BL, D);
    launch_add(m, m->d_du_dec, m->d_y_norm, m->d_du_dec, BL * D);

    ama10_ocl_zero(&m->ocl, dh_core, 0, (size_t)(B * M) * (size_t)D * sizeof(float));
    {
        ama10_cl_mem_t dw_e = update_dec_w ? m->d_byte_emb  : NULL;
        ama10_cl_mem_t dw_s = update_dec_w ? m->d_slot_dec  : NULL;
        ama10_cl_mem_t dw_p = update_dec_w ? m->d_pref_slot : NULL;
        ama10_cl_kernel_t k = m->kern.k_celldec_fuse_bwd;
        ama10_ocl_set_arg(k, 0, sizeof(m->d_du_dec), &m->d_du_dec);
        ama10_ocl_set_arg(k, 1, sizeof(h_core), &h_core);
        ama10_ocl_set_arg(k, 2, sizeof(bos_vec), &bos_vec);
        ama10_ocl_set_arg(k, 3, sizeof(m->d_ids), &m->d_ids);
        ama10_ocl_set_arg(k, 4, sizeof(m->w_byte_emb), &m->w_byte_emb);
        ama10_ocl_set_arg(k, 5, sizeof(m->w_slot_dec), &m->w_slot_dec);
        ama10_ocl_set_arg(k, 6, sizeof(m->w_pref_slot), &m->w_pref_slot);
        ama10_ocl_set_arg(k, 7, sizeof(m->d_byte_cell_idx), &m->d_byte_cell_idx);
        ama10_ocl_set_arg(k, 8, sizeof(m->d_byte_open_start), &m->d_byte_open_start);
        ama10_ocl_set_arg(k, 9, sizeof(m->d_byte_open_len), &m->d_byte_open_len);
        ama10_ocl_set_arg(k, 10, sizeof(dh_core), &dh_core);
        ama10_ocl_set_arg(k, 11, sizeof(dbos_vec), &dbos_vec);
        ama10_ocl_set_arg(k, 12, sizeof(dw_e), &dw_e);
        ama10_ocl_set_arg(k, 13, sizeof(dw_s), &dw_s);
        ama10_ocl_set_arg(k, 14, sizeof(dw_p), &dw_p);
        ama10_ocl_set_arg(k, 15, sizeof(B), &B); ama10_ocl_set_arg(k, 16, sizeof(L), &L);
        ama10_ocl_set_arg(k, 17, sizeof(M), &M); ama10_ocl_set_arg(k, 18, sizeof(D), &D); ama10_ocl_set_arg(k, 19, sizeof(V), &V);
        ama10_ocl_launch_1d(&m->ocl, k, (size_t)B * (size_t)D, 256);
    }
    m->prof_step_flops += 4.0 * (double)BL * (double)D * (double)(3 * F + V);
}

static int run_unified_forward(ama10_unified_t *m, const uint16_t *h_bytes, int B, int L, int *out_M) {
    const ama10_unified_cfg_t *c = &m->cfg;
    const int D = c->hidden_size, V = c->byte_vocab_size, BL = B * L, mcl = c->max_core_len;

    ama10_ocl_h2d_noblock(&m->ocl, m->d_ids, 0, h_bytes, (size_t)BL * sizeof(uint16_t));
    {
        ama10_cl_kernel_t k = m->kern.k_morph_segment;
        ama10_ocl_set_arg(k, 0, sizeof(m->d_ids), &m->d_ids);
        ama10_ocl_set_arg(k, 1, sizeof(m->d_cell_start), &m->d_cell_start);
        ama10_ocl_set_arg(k, 2, sizeof(m->d_cell_len), &m->d_cell_len);
        ama10_ocl_set_arg(k, 3, sizeof(m->d_cell_cnt), &m->d_cell_cnt);
        ama10_ocl_set_arg(k, 4, sizeof(m->d_byte_cell_idx), &m->d_byte_cell_idx);
        ama10_ocl_set_arg(k, 5, sizeof(m->d_byte_open_start), &m->d_byte_open_start);
        ama10_ocl_set_arg(k, 6, sizeof(m->d_byte_open_len), &m->d_byte_open_len);
        ama10_ocl_set_arg(k, 7, sizeof(m->d_scalars), &m->d_scalars);
        ama10_ocl_set_arg(k, 8, sizeof(B), &B); ama10_ocl_set_arg(k, 9, sizeof(L), &L);
        ama10_ocl_set_arg(k, 10, sizeof(mcl), &mcl);
        ama10_ocl_launch_1d(&m->ocl, k, 1, 1);
    }
    float st[3] = {1.0f, 1.0f, 1.0f};
    ama10_ocl_d2h(&m->ocl, st, m->d_scalars, 0, sizeof(st));
    int max_m = (int)(st[0] + 0.5f), tot_m = (int)(st[1] + 0.5f);
    if (max_m < 1) max_m = 1;
    if (max_m > mcl) max_m = mcl;
    if (tot_m < 1) tot_m = 1;
    m->last_comp_ratio = (float)BL / (float)tot_m;
    m->last_u_batch    = (float)tot_m / (float)(B * max_m);
    m->last_max_m      = max_m;
    m->last_loss_ratio = 0.0f;
    if (out_M) *out_M = max_m;

    int BM = B * max_m;
    {
        ama10_cl_kernel_t k = m->kern.k_morph_encode_fwd;
        ama10_ocl_set_arg(k, 0, sizeof(m->d_ids), &m->d_ids);
        ama10_ocl_set_arg(k, 1, sizeof(m->w_byte_emb), &m->w_byte_emb);
        ama10_ocl_set_arg(k, 2, sizeof(m->w_slot_enc), &m->w_slot_enc);
        ama10_ocl_set_arg(k, 3, sizeof(m->w_len_enc), &m->w_len_enc);
        ama10_ocl_set_arg(k, 4, sizeof(m->d_cell_start), &m->d_cell_start);
        ama10_ocl_set_arg(k, 5, sizeof(m->d_cell_len), &m->d_cell_len);
        ama10_ocl_set_arg(k, 6, sizeof(m->d_cell_cnt), &m->d_cell_cnt);
        ama10_ocl_set_arg(k, 7, sizeof(m->layers[0].x_in), &m->layers[0].x_in);
        ama10_ocl_set_arg(k, 8, sizeof(B), &B); ama10_ocl_set_arg(k, 9, sizeof(L), &L);
        ama10_ocl_set_arg(k, 10, sizeof(max_m), &max_m); ama10_ocl_set_arg(k, 11, sizeof(mcl), &mcl);
        ama10_ocl_set_arg(k, 12, sizeof(D), &D); ama10_ocl_set_arg(k, 13, sizeof(V), &V);
        ama10_ocl_launch_1d(&m->ocl, k, (size_t)BM * (size_t)D, 256);
    }
    for (int l = 0; l < c->num_layers; ++l) {
        ama10_cl_mem_t x_next = (l + 1 < c->num_layers) ? m->layers[l + 1].x_in : m->d_h_final;
        run_core_layer_fwd(m, l, x_next, B, max_m);
    }
    if (m->jepa_runtime_error != 0) return -10 + m->jepa_runtime_error;
    launch_rmsnorm_fwd(m, m->d_h_final, m->w_core_ln, m->d_z_out, m->d_rstd_core, BM, D);
    run_celldec_fwd(m, m->d_z_out, m->w_bos_core, B, L, max_m);
    return 0;
}

void ama10_unified_zero_grads(ama10_unified_t *m) {
    if (!m || !m->train_resources_active || m->training_poisoned) return;
    const ama10_unified_cfg_t *c = &m->cfg;
    const size_t V = (size_t)c->byte_vocab_size, D = (size_t)c->hidden_size, Dh = (size_t)c->head_dim;
    const size_t E = (size_t)(c->num_experts > 1 ? c->num_experts : 1);
    #define AMA10_NB256(cnt) (((cnt) + 255ULL) / 256ULL)
    ama10_ocl_zero(&m->ocl, m->d_byte_emb,  0, V * D * sizeof(float));
    ama10_ocl_zero(&m->ocl, m->d_bos_core,  0, D * sizeof(float));
    ama10_ocl_zero(&m->ocl, m->d_slot_enc,  0, (size_t)AMA10_MORPH_MAX * D * sizeof(float));
    ama10_ocl_zero(&m->ocl, m->d_len_enc,   0, (size_t)AMA10_MORPH_MAX * D * sizeof(float));
    ama10_ocl_zero(&m->ocl, m->d_slot_dec,  0, (size_t)AMA10_MORPH_MAX * D * sizeof(float));
    ama10_ocl_zero(&m->ocl, m->d_pref_slot, 0, (size_t)AMA10_MORPH_MAX * D * sizeof(float));
    ama10_ocl_zero(&m->ocl, m->d_dec_ln,    0, D * sizeof(float));
    ama10_ocl_zero(&m->ocl, m->d_ln_f,      0, D * sizeof(float));
    ama10_ocl_zero(&m->ocl, m->d_core_ln,   0, D * sizeof(float));
    for (int l = 0; l < c->num_layers; ++l) {
        ama10_uni_layer_t *ly = &m->layers[l];
        ama10_ocl_zero(&m->ocl, ly->d_ln1, 0, D * sizeof(float));
        ama10_ocl_zero(&m->ocl, ly->d_ln2, 0, D * sizeof(float));
        ama10_ocl_zero(&m->ocl, ly->d_w_router, 0, E * D * sizeof(float));
        ama10_ocl_zero(&m->ocl, ly->d_jepa_wx, 0, (size_t)AMA10_JEPA_CELL_NODES * D * sizeof(float));
        ama10_ocl_zero(&m->ocl, ly->d_jepa_wo, 0, D * (size_t)AMA10_JEPA_GRAPH_NODES * sizeof(float));
        ama10_ocl_zero(&m->ocl, ly->dg_jepa_wx, 0, (size_t)AMA10_JEPA_CELL_NODES * D * sizeof(int8_t));
        ama10_ocl_zero(&m->ocl, ly->sg_jepa_wx, 0, AMA10_NB256((size_t)AMA10_JEPA_CELL_NODES * D) * sizeof(float));
        ama10_ocl_zero(&m->ocl, ly->dg_jepa_wo, 0, D * (size_t)AMA10_JEPA_GRAPH_NODES * sizeof(int8_t));
        ama10_ocl_zero(&m->ocl, ly->sg_jepa_wo, 0, AMA10_NB256(D * (size_t)AMA10_JEPA_GRAPH_NODES) * sizeof(float));
        ama10_ocl_zero(&m->ocl, ly->d_jepa_gate_fast, 0, AMA10_JEPA_GRAPH_EDGES * sizeof(float));
        ama10_ocl_zero(&m->ocl, ly->d_jepa_gate_slow, 0, AMA10_JEPA_GRAPH_EDGES * sizeof(float));
        ama10_ocl_zero(&m->ocl, ly->d_jepa_threshold, 0, AMA10_JEPA_GRAPH_NODES * sizeof(float));
        if (ly->is_gqa) {
            ama10_ocl_zero(&m->ocl, ly->d_q_norm, 0, Dh * sizeof(float));
            ama10_ocl_zero(&m->ocl, ly->d_k_norm, 0, Dh * sizeof(float));
        } else {
            ama10_ocl_zero(&m->ocl, ly->da_bdh_lam, 0, AMA10_BDH_HEADS * sizeof(float));
            ama10_ocl_zero(&m->ocl, ly->db_bdh_thr, 0, AMA10_BDH_HEADS * sizeof(float));
        }
    }
    memset(m->expert_touched, 0, sizeof(m->expert_touched));
    memset(m->expert_grad_inited, 0, sizeof(m->expert_grad_inited));
    m->accum_first_micro = 1;
    m->checkpoint_boundary = 0;
    #undef AMA10_NB256
}

float ama10_unified_accum_step_masked_scaled(ama10_unified_t *m, const uint16_t *h_bytes,
                                              const uint8_t *h_mask, int B, int L,
                                              float loss_scale) {
    if (!m || !h_bytes || B <= 0 || L <= 1 || B > INT_MAX / L ||
        B > m->cfg.batch_size || L > m->cfg.max_byte_len ||
        !isfinite(loss_scale) || loss_scale < 0.0f || m->training_poisoned) return NAN;
    if (loss_scale == 0.0f) {
        m->last_loss_byte = 0.0f;
        m->last_bpb = 0.0f;
        return 0.0f;
    }
    if (!m->train_resources_active && ama10_unified_acquire_train_resources(m) != 0) return NAN;
    const ama10_unified_cfg_t *c = &m->cfg;
    const int D = c->hidden_size, V = c->byte_vocab_size, BL = B * L, mcl = c->max_core_len;

    double t_fwd0 = ama10_time_ms();
    int max_m = 1;
    run_unified_forward(m, h_bytes, B, L, &max_m);

    int valid_bl = 0;
    for (int b = 0; b < B; ++b) {
        for (int t = 0; t < L; ++t) {
            int idx = b * L + t;
            int keep = (h_mask == NULL) ? 1 : (h_mask[idx] != 0 ? 1 : 0);
            if (t + 1 < L && h_bytes[idx] != AMA10_PROTO_EOS && keep) { m->h_tgt_buf[idx] = h_bytes[idx + 1]; valid_bl++; }
            else m->h_tgt_buf[idx] = 65535;
        }
    }
    ama10_ocl_h2d_noblock(&m->ocl, m->d_targets, 0, m->h_tgt_buf, (size_t)BL * sizeof(uint16_t));
    if (h_mask) ama10_ocl_h2d_noblock(&m->ocl, m->d_mask, 0, h_mask, (size_t)BL);

    float inv_norm = 1.0f / (float)(valid_bl > 0 ? valid_bl : 1);
    float inv_norm_scaled = inv_norm * loss_scale;
    ama10_ocl_zero(&m->ocl, m->d_scalars, 0, 4 * sizeof(float));
    {
        int use_mask = h_mask ? 1 : 0, write_dl = 1;
        ama10_cl_kernel_t k = m->kern.k_ce_loss_fwd_bwd;
        ama10_ocl_set_arg(k, 0, sizeof(m->d_logits), &m->d_logits); ama10_ocl_set_arg(k, 1, sizeof(m->d_targets), &m->d_targets);
        ama10_ocl_set_arg(k, 2, sizeof(m->d_mask), &m->d_mask); ama10_ocl_set_arg(k, 3, sizeof(m->d_dlogits), &m->d_dlogits);
        ama10_ocl_set_arg(k, 4, sizeof(m->d_scalars), &m->d_scalars); ama10_ocl_set_arg(k, 5, sizeof(m->d_tmp_shared), &m->d_tmp_shared);
        ama10_ocl_set_arg(k, 6, sizeof(BL), &BL); ama10_ocl_set_arg(k, 7, sizeof(V), &V);
        ama10_ocl_set_arg(k, 8, sizeof(inv_norm_scaled), &inv_norm_scaled); ama10_ocl_set_arg(k, 9, sizeof(use_mask), &use_mask);
        ama10_ocl_set_arg(k, 10, sizeof(write_dl), &write_dl);
        ama10_ocl_launch_1d(&m->ocl, k, (size_t)BL * 128, 128);
    }
    double t_bwd0 = ama10_time_ms();
    m->prof_fwd_ms += (t_bwd0 - t_fwd0);

    run_celldec_bwd(m, m->d_z_out, m->w_bos_core, m->d_z_in, m->d_bos_core, B, L, max_m, 1);

    int BM = B * max_m;
    launch_rmsnorm_bwd(m, m->d_h_final, m->w_core_ln, m->d_rstd_core, m->d_z_in, m->d_dx,
                       m->freeze_core_layers ? m->d_grad_stage : m->d_core_ln, BM, D);
    for (int l = c->num_layers - 1; l >= 0; --l) run_core_layer_bwd(m, l, B, max_m, NULL, NULL, NULL);

    {
        ama10_cl_kernel_t k = m->kern.k_morph_encode_bwd;
        ama10_ocl_set_arg(k, 0, sizeof(m->d_dx), &m->d_dx);
        ama10_ocl_set_arg(k, 1, sizeof(m->d_ids), &m->d_ids);
        ama10_ocl_set_arg(k, 2, sizeof(m->w_byte_emb), &m->w_byte_emb);
        ama10_ocl_set_arg(k, 3, sizeof(m->w_slot_enc), &m->w_slot_enc);
        ama10_ocl_set_arg(k, 4, sizeof(m->d_cell_start), &m->d_cell_start);
        ama10_ocl_set_arg(k, 5, sizeof(m->d_cell_len), &m->d_cell_len);
        ama10_ocl_set_arg(k, 6, sizeof(m->d_cell_cnt), &m->d_cell_cnt);
        ama10_ocl_set_arg(k, 7, sizeof(m->d_byte_emb), &m->d_byte_emb);
        ama10_ocl_set_arg(k, 8, sizeof(m->d_slot_enc), &m->d_slot_enc);
        ama10_ocl_set_arg(k, 9, sizeof(m->d_len_enc), &m->d_len_enc);
        ama10_ocl_set_arg(k, 10, sizeof(B), &B); ama10_ocl_set_arg(k, 11, sizeof(L), &L);
        ama10_ocl_set_arg(k, 12, sizeof(max_m), &max_m); ama10_ocl_set_arg(k, 13, sizeof(mcl), &mcl);
        ama10_ocl_set_arg(k, 14, sizeof(D), &D); ama10_ocl_set_arg(k, 15, sizeof(V), &V);
        ama10_ocl_launch_1d(&m->ocl, k, (size_t)B * (size_t)D, 256);
    }

    m->accum_first_micro = 0;
    m->d_seen_bytes += (uint64_t)BL;
    float loss_sum = 0.0f;
    ama10_ocl_d2h_noblock(&m->ocl, &loss_sum, m->d_scalars, 0, sizeof(float));
    ama10_ocl_finish(&m->ocl);
    m->prof_bwd_ms += (ama10_time_ms() - t_bwd0);

    float ce = loss_sum * inv_norm * loss_scale;
    m->last_loss_byte = ce;
    m->last_bpb = ce / 0.69314718f;
    return ce;
}

float ama10_unified_accum_step_masked(ama10_unified_t *m, const uint16_t *h_bytes,
                                      const uint8_t *h_mask, int B, int L) {
    return ama10_unified_accum_step_masked_scaled(m, h_bytes, h_mask, B, L, 1.0f);
}

float ama10_unified_accum_step(ama10_unified_t *m, const uint16_t *h_bytes, int B, int L) {
    return ama10_unified_accum_step_masked(m, h_bytes, NULL, B, L);
}

/* ==================== ZERO-COPY PIPELINED MUON NS-5 ON TENSOR CORES + SPARSE EXPERT SKIP ==================== */
static void adamw_f32_update(ama10_unified_t *m, ama10_cl_mem_t w, ama10_cl_mem_t g, ama10_cl_mem_t mm, ama10_cl_mem_t vv, int n, float lr, float wd, float bc1, float bc2_s, float gsc) {
    float b1 = 0.9f, b2 = 0.95f, eps = 1e-8f;
    ama10_cl_kernel_t k = m->kern.k_adamw_f32;
    ama10_ocl_set_arg(k, 0, sizeof(w), &w); ama10_ocl_set_arg(k, 1, sizeof(g), &g);
    ama10_ocl_set_arg(k, 2, sizeof(mm), &mm); ama10_ocl_set_arg(k, 3, sizeof(vv), &vv);
    ama10_ocl_set_arg(k, 4, sizeof(n), &n); ama10_ocl_set_arg(k, 5, sizeof(lr), &lr);
    ama10_ocl_set_arg(k, 6, sizeof(b1), &b1); ama10_ocl_set_arg(k, 7, sizeof(b2), &b2);
    ama10_ocl_set_arg(k, 8, sizeof(eps), &eps); ama10_ocl_set_arg(k, 9, sizeof(wd), &wd);
    ama10_ocl_set_arg(k, 10, sizeof(bc1), &bc1); ama10_ocl_set_arg(k, 11, sizeof(bc2_s), &bc2_s);
    ama10_ocl_set_arg(k, 12, sizeof(gsc), &gsc);
    ama10_ocl_launch_1d(&m->ocl, k, (size_t)n, 256);
}

static void adamw_f32_update_offset(ama10_unified_t *m, ama10_cl_mem_t w, size_t w_offset,
                                    ama10_cl_mem_t g, ama10_cl_mem_t mm, ama10_cl_mem_t vv,
                                    int n, float lr, float wd, float bc1, float bc2_s, float gsc) {
    float b1 = 0.9f, b2 = 0.95f, eps = 1e-8f;
    uint64_t off = (uint64_t)w_offset;
    ama10_cl_kernel_t k = m->kern.k_adamw_f32_offset;
    ama10_ocl_set_arg(k, 0, sizeof(w), &w); ama10_ocl_set_arg(k, 1, sizeof(off), &off);
    ama10_ocl_set_arg(k, 2, sizeof(g), &g); ama10_ocl_set_arg(k, 3, sizeof(mm), &mm);
    ama10_ocl_set_arg(k, 4, sizeof(vv), &vv); ama10_ocl_set_arg(k, 5, sizeof(n), &n);
    ama10_ocl_set_arg(k, 6, sizeof(lr), &lr); ama10_ocl_set_arg(k, 7, sizeof(b1), &b1);
    ama10_ocl_set_arg(k, 8, sizeof(b2), &b2); ama10_ocl_set_arg(k, 9, sizeof(eps), &eps);
    ama10_ocl_set_arg(k, 10, sizeof(wd), &wd); ama10_ocl_set_arg(k, 11, sizeof(bc1), &bc1);
    ama10_ocl_set_arg(k, 12, sizeof(bc2_s), &bc2_s); ama10_ocl_set_arg(k, 13, sizeof(gsc), &gsc);
    ama10_ocl_launch_1d(&m->ocl, k, (size_t)n, 256);
}

static void launch_axpby_bf16(ama10_unified_t *m, ama10_cl_mem_t a, ama10_cl_mem_t b, ama10_cl_mem_t o, float al, float be, int n) {
    ama10_cl_kernel_t k = m->kern.k_axpby_bf16;
    ama10_ocl_set_arg(k, 0, sizeof(a), &a); ama10_ocl_set_arg(k, 1, sizeof(b), &b);
    ama10_ocl_set_arg(k, 2, sizeof(o), &o); ama10_ocl_set_arg(k, 3, sizeof(al), &al);
    ama10_ocl_set_arg(k, 4, sizeof(be), &be); ama10_ocl_set_arg(k, 5, sizeof(n), &n);
    ama10_ocl_launch_1d(&m->ocl, k, ((size_t)n + 3ULL) >> 2, 256);
}

typedef struct {
    ama10_cl_mem_t w_buf, g_buf, sg_buf;
    size_t w_off, g_off, opt_off;
    int rows, cols, dt;
    ama10_cl_mem_t master_buf;
} ama10_muon_job_t;

static void muon_ns5_bf16_compute_part(
    ama10_unified_t *m, const ama10_muon_job_t *jb, float lr_m, float wd, float gsc
) {
    int rows = jb->rows, cols = jb->cols, n = rows * cols;
    uint64_t w_off = (uint64_t)jb->w_off;
    const float ns_a = 3.4445f, ns_b = -4.7750f, ns_c = 2.0315f;
    float aspect = (rows > cols) ? sqrtf((float)rows / (float)cols) : 1.0f;
    float decay = powf(1.0f - lr_m * wd, (float)(jb->dt > 0 ? jb->dt : 1));
    float step_sc = lr_m * aspect;
    uint32_t seed = (uint32_t)(m->opt_step * 2654435761u ^ (uint32_t)jb->opt_off);
    (void)gsc;

    if (!m->kern.force_portable_gemm && !jb->master_buf) {
        {
            ama10_cl_kernel_t k = m->kern.k_scale_f32_to_bf16;
            ama10_ocl_set_arg(k, 0, sizeof(m->d_grad_stage), &m->d_grad_stage);
            ama10_ocl_set_arg(k, 1, sizeof(m->d_scalars), &m->d_scalars);
            ama10_ocl_set_arg(k, 2, sizeof(m->d_muon_xn), &m->d_muon_xn);
            ama10_ocl_set_arg(k, 3, sizeof(n), &n);
            ama10_ocl_launch_1d(&m->ocl, k, ((size_t)n + 3ULL) >> 2, 256);
        }
        ama10_cl_mem_t cur = m->d_muon_xn, nxt = m->d_grad_stage;
        if (rows <= cols) {
            int gn = rows * rows;
            for (int it = 0; it < 5; ++it) {
                ama10_ocl_bgemm_bf16_to_bf16(&m->ocl, &m->kern, 0, 1, rows, rows, cols, 1.0f, cur, 0, cols, cur, 0, cols, 0.0f, m->d_muon_a, m->d_muon_a, 0, rows);
                ama10_ocl_bgemm_bf16_to_bf16(&m->ocl, &m->kern, 0, 1, rows, rows, rows, 1.0f, m->d_muon_a, 0, rows, m->d_muon_a, 0, rows, 0.0f, m->d_muon_a2, m->d_muon_a2, 0, rows);
                launch_axpby_bf16(m, m->d_muon_a, m->d_muon_a2, m->d_muon_b, ns_b, ns_c, gn);
                ama10_ocl_bgemm_bf16_to_bf16(&m->ocl, &m->kern, 0, 0, rows, cols, rows, 1.0f, m->d_muon_b, 0, rows, cur, 0, cols, ns_a, cur, nxt, 0, cols);
                ama10_cl_mem_t t = cur; cur = nxt; nxt = t;
            }
            m->prof_step_flops += 5.0 * (4.0 * (double)rows * rows * cols + 2.0 * (double)rows * rows * rows);
        } else {
            int gn = cols * cols;
            for (int it = 0; it < 5; ++it) {
                ama10_ocl_bgemm_bf16_to_bf16(&m->ocl, &m->kern, 1, 0, cols, cols, rows, 1.0f, cur, 0, cols, cur, 0, cols, 0.0f, m->d_muon_a, m->d_muon_a, 0, cols);
                ama10_ocl_bgemm_bf16_to_bf16(&m->ocl, &m->kern, 0, 1, cols, cols, cols, 1.0f, m->d_muon_a, 0, cols, m->d_muon_a, 0, cols, 0.0f, m->d_muon_a2, m->d_muon_a2, 0, cols);
                launch_axpby_bf16(m, m->d_muon_a, m->d_muon_a2, m->d_muon_b, ns_b, ns_c, gn);
                ama10_ocl_bgemm_bf16_to_bf16(&m->ocl, &m->kern, 0, 1, rows, cols, cols, 1.0f, cur, 0, cols, m->d_muon_b, 0, cols, ns_a, cur, nxt, 0, cols);
                ama10_cl_mem_t t = cur; cur = nxt; nxt = t;
            }
            m->prof_step_flops += 5.0 * (4.0 * (double)cols * cols * rows + 2.0 * (double)cols * cols * cols);
        }
        ama10_cl_kernel_t k = m->kern.k_muon_apply_wd_bf16_from_bf16_sr;
        ama10_ocl_set_arg(k, 0, sizeof(jb->w_buf), &jb->w_buf); ama10_ocl_set_arg(k, 1, sizeof(w_off), &w_off);
        ama10_ocl_set_arg(k, 2, sizeof(cur), &cur); ama10_ocl_set_arg(k, 3, sizeof(n), &n);
        ama10_ocl_set_arg(k, 4, sizeof(decay), &decay); ama10_ocl_set_arg(k, 5, sizeof(step_sc), &step_sc);
        ama10_ocl_set_arg(k, 6, sizeof(seed), &seed);
        ama10_ocl_launch_1d(&m->ocl, k, ((size_t)n + 3ULL) >> 2, 256);
    } else {
        {
            ama10_cl_kernel_t k = m->kern.k_scale_by_inv_sqrt;
            ama10_ocl_set_arg(k, 0, sizeof(m->d_grad_stage), &m->d_grad_stage);
            ama10_ocl_set_arg(k, 1, sizeof(m->d_scalars), &m->d_scalars);
            ama10_ocl_set_arg(k, 2, sizeof(n), &n);
            ama10_ocl_launch_1d(&m->ocl, k, (size_t)n, 256);
        }
        ama10_cl_mem_t cur = m->d_grad_stage, nxt = m->d_muon_xn;
        if (rows <= cols) {
            int gn = rows * rows;
            for (int it = 0; it < 5; ++it) {
                ama10_ocl_sgemm(&m->ocl, &m->kern, 0, 1, rows, rows, cols, 1.0f, cur, 0, cols, cur, 0, cols, 0.0f, m->d_muon_a, 0, rows);
                ama10_ocl_sgemm(&m->ocl, &m->kern, 0, 0, rows, rows, rows, 1.0f, m->d_muon_a, 0, rows, m->d_muon_a, 0, rows, 0.0f, m->d_muon_a2, 0, rows);
                launch_axpby(m, m->d_muon_a, m->d_muon_a2, m->d_muon_b, ns_b, ns_c, gn);
                ama10_ocl_copy_d2d(&m->ocl, nxt, 0, cur, 0, (size_t)n * sizeof(float));
                ama10_ocl_sgemm(&m->ocl, &m->kern, 0, 0, rows, cols, rows, 1.0f, m->d_muon_b, 0, rows, cur, 0, cols, ns_a, nxt, 0, cols);
                ama10_cl_mem_t t = cur; cur = nxt; nxt = t;
            }
            m->prof_step_flops += 5.0 * (4.0 * (double)rows * rows * cols + 2.0 * (double)rows * rows * rows);
        } else {
            int gn = cols * cols;
            for (int it = 0; it < 5; ++it) {
                ama10_ocl_sgemm(&m->ocl, &m->kern, 1, 0, cols, cols, rows, 1.0f, cur, 0, cols, cur, 0, cols, 0.0f, m->d_muon_a, 0, cols);
                ama10_ocl_sgemm(&m->ocl, &m->kern, 0, 0, cols, cols, cols, 1.0f, m->d_muon_a, 0, cols, m->d_muon_a, 0, cols, 0.0f, m->d_muon_a2, 0, cols);
                launch_axpby(m, m->d_muon_a, m->d_muon_a2, m->d_muon_b, ns_b, ns_c, gn);
                ama10_ocl_copy_d2d(&m->ocl, nxt, 0, cur, 0, (size_t)n * sizeof(float));
                ama10_ocl_sgemm(&m->ocl, &m->kern, 0, 0, rows, cols, cols, 1.0f, cur, 0, cols, m->d_muon_b, 0, cols, ns_a, nxt, 0, cols);
                ama10_cl_mem_t t = cur; cur = nxt; nxt = t;
            }
            m->prof_step_flops += 5.0 * (4.0 * (double)cols * cols * rows + 2.0 * (double)cols * cols * cols);
        }
        if (jb->master_buf) {
            ama10_cl_kernel_t k = m->kern.k_muon_apply_wd_f32;
            ama10_ocl_set_arg(k, 0, sizeof(jb->master_buf), &jb->master_buf);
            ama10_ocl_set_arg(k, 1, sizeof(cur), &cur); ama10_ocl_set_arg(k, 2, sizeof(n), &n);
            ama10_ocl_set_arg(k, 3, sizeof(decay), &decay); ama10_ocl_set_arg(k, 4, sizeof(step_sc), &step_sc);
            ama10_ocl_launch_1d(&m->ocl, k, (size_t)n, 256);
            (void)launch_f32_to_bf16(m, jb->master_buf, jb->w_buf, n);
        } else {
            ama10_cl_kernel_t k = m->kern.k_muon_apply_wd_bf16_sr;
            ama10_ocl_set_arg(k, 0, sizeof(jb->w_buf), &jb->w_buf); ama10_ocl_set_arg(k, 1, sizeof(w_off), &w_off);
            ama10_ocl_set_arg(k, 2, sizeof(cur), &cur); ama10_ocl_set_arg(k, 3, sizeof(n), &n);
            ama10_ocl_set_arg(k, 4, sizeof(decay), &decay); ama10_ocl_set_arg(k, 5, sizeof(step_sc), &step_sc);
            ama10_ocl_set_arg(k, 6, sizeof(seed), &seed);
            ama10_ocl_launch_1d(&m->ocl, k, (size_t)n, 256);
        }
    }
    m->opt_host_dirty = 1;
}

void ama10_unified_opt_step(ama10_unified_t *m, float lr, float grad_scale) {
    ama10_unified_opt_step_groups(m, lr, grad_scale, AMA10_OPT_UPDATE_ALL);
}

void ama10_unified_opt_step_groups(ama10_unified_t *m, float lr, float grad_scale,
                                   uint32_t update_groups) {
    if (!m || !m->train_resources_active) return;
    if (m->training_poisoned) return;
    if ((update_groups & ~AMA10_OPT_UPDATE_ALL) != 0 || update_groups == 0) return;
    double t_opt0 = ama10_time_ms();
    const ama10_unified_cfg_t *c = &m->cfg;
    const int V = c->byte_vocab_size, D = c->hidden_size, F = c->ffn_dim, E = c->num_experts;
    m->opt_step++;
    float bc1 = 1.0f - powf(0.9f, (float)m->opt_step), bc2_s = sqrtf(1.0f - powf(0.95f, (float)m->opt_step)), wd = 0.02f;

    if (update_groups & AMA10_OPT_UPDATE_BYTE_EMBED)
        adamw_f32_update(m, m->w_byte_emb, m->d_byte_emb, m->m_byte_emb, m->v_byte_emb,
                         V * D, lr, 0.0f, bc1, bc2_s, grad_scale);
    if (update_groups & AMA10_OPT_UPDATE_LANGUAGE_HEAD) {
        adamw_f32_update(m, m->w_bos_core,  m->d_bos_core,  m->m_bos_core,  m->v_bos_core,  D, lr, 0.0f, bc1, bc2_s, grad_scale);
        adamw_f32_update(m, m->w_slot_enc,  m->d_slot_enc,  m->m_slot_enc,  m->v_slot_enc,  AMA10_MORPH_MAX * D, lr, wd, bc1, bc2_s, grad_scale);
        adamw_f32_update(m, m->w_len_enc,   m->d_len_enc,   m->m_len_enc,   m->v_len_enc,   AMA10_MORPH_MAX * D, lr, wd, bc1, bc2_s, grad_scale);
        adamw_f32_update(m, m->w_slot_dec,  m->d_slot_dec,  m->m_slot_dec,  m->v_slot_dec,  AMA10_MORPH_MAX * D, lr, wd, bc1, bc2_s, grad_scale);
        adamw_f32_update(m, m->w_pref_slot, m->d_pref_slot, m->m_pref_slot, m->v_pref_slot, AMA10_MORPH_MAX * D, lr, wd, bc1, bc2_s, grad_scale);
        adamw_f32_update(m, m->w_dec_ln,    m->d_dec_ln,    m->m_dec_ln,    m->v_dec_ln,    D, lr, 0.0f, bc1, bc2_s, grad_scale);
        adamw_f32_update(m, m->w_ln_f,      m->d_ln_f,      m->m_ln_f,      m->v_ln_f,      D, lr, 0.0f, bc1, bc2_s, grad_scale);
    }

    {
        float lr_m = lr * (c->use_muon_opt ? 6.0f : 1.0f);
        size_t el_e = (size_t)F * (size_t)D;
        ama10_muon_job_t jobs[4 + AMA10_MAX_LAYERS * (4 + 3 * AMA10_MAX_EXPERTS)];
        int nj = 0;
        if (update_groups & AMA10_OPT_UPDATE_LANGUAGE_HEAD) {
            jobs[nj++] = (ama10_muon_job_t){m->w_dec_gate, m->dg_dec_gate, m->sg_dec_gate, 0, 0, m->opt_off_dec_gate, F, D, 1, NULL};
            jobs[nj++] = (ama10_muon_job_t){m->w_dec_up,   m->dg_dec_up,   m->sg_dec_up,   0, 0, m->opt_off_dec_up,   F, D, 1, NULL};
            jobs[nj++] = (ama10_muon_job_t){m->w_dec_down, m->dg_dec_down, m->sg_dec_down, 0, 0, m->opt_off_dec_down, D, F, 1, NULL};
        }
        if ((update_groups & AMA10_OPT_UPDATE_CORE) && !m->freeze_core_layers) {
            adamw_f32_update(m, m->w_core_ln, m->d_core_ln, m->m_core_ln, m->v_core_ln, D, lr, 0.0f, bc1, bc2_s, grad_scale);
            for (int l = 0; l < c->num_layers; ++l) {
                ama10_uni_layer_t *ly = &m->layers[l];
                adamw_f32_update(m, ly->ln1_w,    ly->d_ln1,      ly->m_ln1,      ly->v_ln1,      D,     lr, 0.0f, bc1, bc2_s, grad_scale);
                adamw_f32_update(m, ly->ln2_w,    ly->d_ln2,      ly->m_ln2,      ly->v_ln2,      D,     lr, 0.0f, bc1, bc2_s, grad_scale);
                adamw_f32_update(m, ly->w_router, ly->d_w_router, ly->m_w_router, ly->v_w_router, E * D, lr, wd,   bc1, bc2_s, grad_scale);
                size_t edge_off = (size_t)l * AMA10_JEPA_GRAPH_EDGES;
                size_t node_off = (size_t)l * AMA10_JEPA_GRAPH_NODES;
                adamw_f32_update_offset(m, m->jepa_core.gate_fast_raw, edge_off,
                                        ly->d_jepa_gate_fast, ly->m_jepa_gate_fast,
                                        ly->v_jepa_gate_fast, AMA10_JEPA_GRAPH_EDGES,
                                        lr * 0.5f, 0.0f, bc1, bc2_s, grad_scale);
                adamw_f32_update_offset(m, m->jepa_core.gate_slow_raw, edge_off,
                                        ly->d_jepa_gate_slow, ly->m_jepa_gate_slow,
                                        ly->v_jepa_gate_slow, AMA10_JEPA_GRAPH_EDGES,
                                        lr * 0.5f, 0.0f, bc1, bc2_s, grad_scale);
                adamw_f32_update_offset(m, m->jepa_core.threshold, node_off,
                                        ly->d_jepa_threshold, ly->m_jepa_threshold,
                                        ly->v_jepa_threshold, AMA10_JEPA_GRAPH_NODES,
                                        lr * 0.5f, 0.0f, bc1, bc2_s, grad_scale);
                launch_accum_q8_sr(m, ly->d_jepa_wx, ly->dg_jepa_wx, 0,
                                   ly->sg_jepa_wx, 0,
                                   AMA10_JEPA_CELL_NODES * D, 1);
                launch_accum_q8_sr(m, ly->d_jepa_wo, ly->dg_jepa_wo, 0,
                                   ly->sg_jepa_wo, 0,
                                   D * AMA10_JEPA_GRAPH_NODES, 1);
                jobs[nj++] = (ama10_muon_job_t){
                    .w_buf = ly->jepa_wx, .g_buf = ly->dg_jepa_wx,
                    .sg_buf = ly->sg_jepa_wx, .opt_off = ly->opt_off_jepa_wx,
                    .rows = AMA10_JEPA_CELL_NODES, .cols = D, .dt = 1,
                    .master_buf = ly->jepa_wx_master
                };
                jobs[nj++] = (ama10_muon_job_t){
                    .w_buf = ly->jepa_wo, .g_buf = ly->dg_jepa_wo,
                    .sg_buf = ly->sg_jepa_wo, .opt_off = ly->opt_off_jepa_wo,
                    .rows = D, .cols = AMA10_JEPA_GRAPH_NODES, .dt = 1,
                    .master_buf = ly->jepa_wo_master
                };
                for (int e = 0; e < E; ++e) {
                    if (!m->expert_touched[l][e]) { m->opt_experts_skipped++; continue; }
                    int dt = (m->opt_step > (int)m->expert_last_step[l][e]) ? (m->opt_step - (int)m->expert_last_step[l][e]) : 1;
                    m->expert_last_step[l][e] = (uint32_t)m->opt_step;
                    m->opt_experts_updated++;
                    size_t el_off = (size_t)e * el_e;
                    jobs[nj++] = (ama10_muon_job_t){ly->w_gate, ly->dg_gate, ly->sg_gate, el_off, el_off, ly->opt_off_gate + el_off, F, D, dt, NULL};
                    jobs[nj++] = (ama10_muon_job_t){ly->w_up,   ly->dg_up,   ly->sg_up,   el_off, el_off, ly->opt_off_up   + el_off, F, D, dt, NULL};
                    jobs[nj++] = (ama10_muon_job_t){ly->w_down, ly->dg_down, ly->sg_down, el_off, el_off, ly->opt_off_down + el_off, D, F, dt, NULL};
                }
            }
        }
        /* Zero-Deadlock Single-Queue GPU-Resident Cache + Host-Offload Muon NS-5 Loop */
        for (int j = 0; j < nj; ++j) {
            const ama10_muon_job_t *jb = &jobs[j];
            int st = j & 1;
            int n = jb->rows * jb->cols;
            size_t nblk = ((size_t)n + 255ULL) / 256ULL, blk_off = jb->opt_off >> 8;
            uint64_t g_off = (uint64_t)jb->g_off, sg_off = (uint64_t)(jb->g_off >> 8);
            int in_gpu = (m->d_opt_qm_gpu && m->d_opt_sm_gpu && (jb->opt_off + (size_t)n <= m->opt_gpu_elems));
            ama10_cl_mem_t qm_buf = in_gpu ? m->d_opt_qm_gpu : m->d_opt_qm_stage[st];
            ama10_cl_mem_t sm_buf = in_gpu ? m->d_opt_sm_gpu : m->d_opt_sm_stage[st];
            uint64_t qm_off = in_gpu ? (uint64_t)jb->opt_off : 0ULL;
            uint64_t sm_off = in_gpu ? (uint64_t)blk_off     : 0ULL;
            if (!in_gpu) {
                ama10_ocl_h2d_noblock(&m->ocl, qm_buf, 0, m->opt_host_qm + jb->opt_off, (size_t)n);
                ama10_ocl_h2d_noblock(&m->ocl, sm_buf, 0, m->opt_host_sm + blk_off, nblk * sizeof(float));
            }
            ama10_ocl_zero(&m->ocl, m->d_scalars, 0, sizeof(float));
            {
                float beta = 0.95f;
                ama10_cl_kernel_t k = m->kern.k_muon_nesterov_prep_q8;
                ama10_ocl_set_arg(k, 0, sizeof(jb->g_buf), &jb->g_buf); ama10_ocl_set_arg(k, 1, sizeof(g_off), &g_off);
                ama10_ocl_set_arg(k, 2, sizeof(jb->sg_buf), &jb->sg_buf); ama10_ocl_set_arg(k, 3, sizeof(sg_off), &sg_off);
                ama10_ocl_set_arg(k, 4, sizeof(qm_buf), &qm_buf); ama10_ocl_set_arg(k, 5, sizeof(qm_off), &qm_off);
                ama10_ocl_set_arg(k, 6, sizeof(sm_buf), &sm_buf); ama10_ocl_set_arg(k, 7, sizeof(sm_off), &sm_off);
                ama10_ocl_set_arg(k, 8, sizeof(m->d_grad_stage), &m->d_grad_stage);
                ama10_ocl_set_arg(k, 9, sizeof(m->d_scalars), &m->d_scalars);
                ama10_ocl_set_arg(k, 10, sizeof(n), &n); ama10_ocl_set_arg(k, 11, sizeof(beta), &beta); ama10_ocl_set_arg(k, 12, sizeof(grad_scale), &grad_scale);
                ama10_ocl_launch_1d(&m->ocl, k, nblk * 256, 256);
            }
            if (!in_gpu) {
                ama10_ocl_d2h_noblock(&m->ocl, m->opt_host_qm + jb->opt_off, qm_buf, 0, (size_t)n);
                ama10_ocl_d2h_noblock(&m->ocl, m->opt_host_sm + blk_off, sm_buf, 0, nblk * sizeof(float));
            }
            muon_ns5_bf16_compute_part(m, jb, lr_m, wd, grad_scale);
        }
    }
    if (ama10_ocl_finish(&m->ocl) != 0) {
        m->jepa_runtime_error = -90;
        m->training_poisoned = 1;
        return;
    }
    m->prof_opt_ms += (ama10_time_ms() - t_opt0);
    m->checkpoint_boundary = 1;
}

/* ==================== UNIFIED 1.029B OPENCL CORE MULTIMODAL ENTRY POINTS ==================== */
int ama10_unified_core_forward_embeds(ama10_unified_t *m, const float *h_embeds, int B, int M, float *out_hidden) {
    if (!m || !m->weights_valid || !h_embeds || B <= 0 || M <= 0 || B > m->cfg.batch_size || M > m->cfg.max_core_len) return -1;
    const ama10_unified_cfg_t *c = &m->cfg;
    const int BM = B * M, D = c->hidden_size;
    ama10_ocl_h2d_noblock(&m->ocl, m->layers[0].x_in, 0, h_embeds, (size_t)BM * (size_t)D * sizeof(float));
    for (int l = 0; l < c->num_layers; ++l) {
        ama10_cl_mem_t x_next = (l + 1 < c->num_layers) ? m->layers[l + 1].x_in : m->d_h_final;
        run_core_layer_fwd(m, l, x_next, B, M);
    }
    if (m->jepa_runtime_error != 0) return -10 + m->jepa_runtime_error;
    launch_rmsnorm_fwd(m, m->d_h_final, m->w_core_ln, m->d_z_out, m->d_rstd_core, BM, D);
    if (out_hidden) ama10_ocl_d2h(&m->ocl, out_hidden, m->d_z_out, 0, (size_t)BM * (size_t)D * sizeof(float));
    else ama10_ocl_finish(&m->ocl);
    return 0;
}

static int unified_checked_product(size_t a, size_t b, size_t *out) {
    if (!out || (b != 0 && a > SIZE_MAX / b)) return -1;
    *out = a * b;
    return 0;
}

static int unified_fp32_has_nonzero(const float *values, size_t count) {
    if (!values) return 0;
    for (size_t i = 0; i < count; ++i) if (values[i] != 0.0f) return 1;
    return 0;
}

int ama10_unified_jepa_context_forward(ama10_unified_t *m, const float *h_embeds,
                                       int B, int M, float *out_hidden,
                                       float *out_fast, float *out_slow,
                                       float *out_previous_activity) {
    size_t hidden_elems, trace_elems, activity_elems;
    if (!m || !m->weights_valid || !h_embeds || !out_hidden || !out_fast ||
        !out_slow || !out_previous_activity || B <= 0 || M <= 0 ||
        B > m->cfg.batch_size || M > m->cfg.max_core_len ||
        B > INT_MAX / M) return -1;
    if (unified_checked_product((size_t)B, (size_t)M, &hidden_elems) != 0 ||
        unified_checked_product(hidden_elems, (size_t)m->cfg.hidden_size, &hidden_elems) != 0 ||
        unified_checked_product((size_t)m->cfg.num_layers, (size_t)B, &trace_elems) != 0 ||
        unified_checked_product(trace_elems, (size_t)AMA10_JEPA_GRAPH_EDGES, &trace_elems) != 0 ||
        unified_checked_product((size_t)m->cfg.num_layers, (size_t)B, &activity_elems) != 0 ||
        unified_checked_product(activity_elems, (size_t)AMA10_JEPA_GRAPH_NODES, &activity_elems) != 0 ||
        hidden_elems > SIZE_MAX / sizeof(float) || trace_elems > SIZE_MAX / sizeof(float) ||
        activity_elems > SIZE_MAX / sizeof(float)) return -2;
    if (!m->train_resources_active && ama10_unified_acquire_train_resources(m) != 0) return -3;
    int rc = ama10_unified_core_forward_embeds(m, h_embeds, B, M, out_hidden);
    if (rc != 0) return rc;
    if (ama10_jepa_core_save_state(&m->jepa_core, &m->ocl, B,
                                   out_fast, out_slow, out_previous_activity) != 0) return -4;
    return 0;
}

int ama10_unified_jepa_context_backward(ama10_unified_t *m,
                                       const float *h_d_hidden,
                                       const float *terminal_d_fast,
                                       const float *terminal_d_slow,
                                       const float *terminal_d_previous_activity,
                                       int B, int M, float *out_d_embeds,
                                       int update_core_grads) {
    const ama10_unified_cfg_t *c;
    ama10_cl_mem_t term_fast = NULL, term_slow = NULL, term_previous = NULL;
    size_t bm, hidden_elems, row_edges, row_nodes;
    size_t edge_bytes, node_bytes, hidden_bytes;
    int rc = 0, prev_freeze;
    if (!m || !m->weights_valid || !h_d_hidden || B <= 0 || M <= 0 ||
        B > m->cfg.batch_size || M > m->cfg.max_core_len || B > INT_MAX / M) return -1;
    if ((terminal_d_fast == NULL) != (terminal_d_slow == NULL)) return -2;
    c = &m->cfg;
    if (unified_checked_product((size_t)B, (size_t)M, &bm) != 0 ||
        unified_checked_product(bm, (size_t)c->hidden_size, &hidden_elems) != 0 ||
        unified_checked_product((size_t)B, (size_t)AMA10_JEPA_GRAPH_EDGES, &row_edges) != 0 ||
        unified_checked_product((size_t)B, (size_t)AMA10_JEPA_GRAPH_NODES, &row_nodes) != 0 ||
        hidden_elems > SIZE_MAX / sizeof(float) || row_edges > SIZE_MAX / sizeof(float) ||
        row_nodes > SIZE_MAX / sizeof(float)) return -3;
    hidden_bytes = hidden_elems * sizeof(float);
    edge_bytes = row_edges * sizeof(float);
    node_bytes = row_nodes * sizeof(float);
    if (!m->train_resources_active && ama10_unified_acquire_train_resources(m) != 0) return -4;
    if ((terminal_d_fast && (m->jepa_terminal_edge_capacity_bytes < edge_bytes ||
                             !m->d_jepa_terminal_fast || !m->d_jepa_terminal_slow)) ||
        (terminal_d_previous_activity && (m->jepa_terminal_node_capacity_bytes < node_bytes ||
                                           !m->d_jepa_terminal_previous))) return -5;
    if (terminal_d_fast) {
        term_fast = m->d_jepa_terminal_fast;
        term_slow = m->d_jepa_terminal_slow;
    }
    if (terminal_d_previous_activity) term_previous = m->d_jepa_terminal_previous;

    prev_freeze = m->freeze_core_layers;
    m->freeze_core_layers = update_core_grads ? 0 : 1;
    m->jepa_runtime_error = 0;
    if (ama10_ocl_h2d_noblock(&m->ocl, m->d_z_in, 0, h_d_hidden, hidden_bytes) != 0) {
        m->freeze_core_layers = prev_freeze;
        rc = -6; goto cleanup;
    }
    launch_rmsnorm_bwd(m, m->d_h_final, m->w_core_ln, m->d_rstd_core, m->d_z_in, m->d_dx,
                       m->freeze_core_layers ? m->d_grad_stage : m->d_core_ln, (int)bm, c->hidden_size);
    for (int l = c->num_layers - 1; l >= 0; --l) {
        /* The queue is in order: each host upload is consumed by this layer's
           terminal BPTT before the same persistent device staging is reused. */
        size_t layer_edge_offset = (size_t)l * row_edges;
        size_t layer_node_offset = (size_t)l * row_nodes;
        const float *layer_fast_host = terminal_d_fast ? terminal_d_fast + layer_edge_offset : NULL;
        const float *layer_slow_host = terminal_d_slow ? terminal_d_slow + layer_edge_offset : NULL;
        const float *layer_previous_host = terminal_d_previous_activity ?
            terminal_d_previous_activity + layer_node_offset : NULL;
        int layer_has_edge_terms = terminal_d_fast &&
            (unified_fp32_has_nonzero(layer_fast_host, row_edges) ||
             unified_fp32_has_nonzero(layer_slow_host, row_edges));
        int layer_has_previous_terms = terminal_d_previous_activity &&
            unified_fp32_has_nonzero(layer_previous_host, row_nodes);
        ama10_cl_mem_t layer_term_fast = layer_has_edge_terms ? term_fast : NULL;
        ama10_cl_mem_t layer_term_slow = layer_has_edge_terms ? term_slow : NULL;
        ama10_cl_mem_t layer_term_previous = layer_has_previous_terms ? term_previous : NULL;
        if ((layer_has_edge_terms &&
             (ama10_ocl_h2d_noblock(&m->ocl, term_fast, 0,
                                    layer_fast_host, edge_bytes) != 0 ||
              ama10_ocl_h2d_noblock(&m->ocl, term_slow, 0,
                                    layer_slow_host, edge_bytes) != 0)) ||
            (layer_has_previous_terms &&
             ama10_ocl_h2d_noblock(&m->ocl, term_previous, 0,
                                   layer_previous_host, node_bytes) != 0)) {
            rc = -7;
            break;
        }
        run_core_layer_bwd(m, l, B, M, layer_term_fast, layer_term_slow, layer_term_previous);
        if (m->jepa_runtime_error != 0) { rc = -8 + m->jepa_runtime_error; break; }
    }
    m->freeze_core_layers = prev_freeze;
    if (ama10_ocl_finish(&m->ocl) != 0 && rc == 0) rc = -9;
    if (rc == 0 && out_d_embeds && ama10_ocl_d2h(&m->ocl, out_d_embeds, m->d_dx, 0, hidden_bytes) != 0) rc = -10;

cleanup:
    /* Keep persistent terminal staging and host cotangent arrays alive until
       every queued H2D and layer backward operation has completed. */
    if (m && m->ocl.initialized) (void)ama10_ocl_finish(&m->ocl);
    if (rc == 0 && update_core_grads) m->accum_first_micro = 0;
    return rc;
}

int ama10_unified_core_backward_embeds(ama10_unified_t *m, const float *h_d_hidden, int B, int M, float *out_d_embeds, int update_core_grads) {
    return ama10_unified_jepa_context_backward(m, h_d_hidden, NULL, NULL, NULL,
                                               B, M, out_d_embeds, update_core_grads);
}

int ama10_unified_embed_text_bytes(ama10_unified_t *m, const uint8_t *bytes, int len, float *out_embeds) {
    if (!m || !bytes || !out_embeds || len <= 0 || len > m->cfg.max_byte_len) return -1;
    const int D = m->cfg.hidden_size, V = m->cfg.byte_vocab_size;
    uint16_t *ids = (uint16_t *)malloc((size_t)len * sizeof(uint16_t));
    if (!ids) return -2;
    for (int i = 0; i < len; ++i) ids[i] = (uint16_t)bytes[i];
    ama10_ocl_h2d_noblock(&m->ocl, m->d_ids, 0, ids, (size_t)len * sizeof(uint16_t));
    {
        ama10_cl_kernel_t k = m->kern.k_embed_fwd_f32;
        ama10_ocl_set_arg(k, 0, sizeof(m->d_ids), &m->d_ids);
        ama10_ocl_set_arg(k, 1, sizeof(m->w_byte_emb), &m->w_byte_emb);
        ama10_ocl_set_arg(k, 2, sizeof(m->d_u_dec), &m->d_u_dec);
        ama10_ocl_set_arg(k, 3, sizeof(len), &len);
        ama10_ocl_set_arg(k, 4, sizeof(D), &D);
        ama10_ocl_set_arg(k, 5, sizeof(V), &V);
        ama10_ocl_launch_1d(&m->ocl, k, (size_t)len * (size_t)D, 256);
    }
    ama10_ocl_d2h(&m->ocl, out_embeds, m->d_u_dec, 0, (size_t)len * (size_t)D * sizeof(float));
    free(ids);
    return 0;
}

int ama10_unified_jepa_embed_backward_bytes(ama10_unified_t *m,
                                             const uint8_t *bytes, int len) {
    if (!m || !bytes || len <= 0 || len > m->cfg.max_core_len ||
        !m->train_resources_active || !m->d_byte_emb || !m->d_dx ||
        !m->d_ids || !m->kern.k_embed_bwd) return -1;
    const int D = m->cfg.hidden_size, V = m->cfg.byte_vocab_size;
    uint16_t *ids = (uint16_t *)malloc((size_t)len * sizeof(*ids));
    if (!ids) return -2;
    for (int i = 0; i < len; ++i) ids[i] = (uint16_t)bytes[i];
    int rc = ama10_ocl_h2d(&m->ocl, m->d_ids, 0, ids,
                           (size_t)len * sizeof(*ids));
    free(ids);
    if (rc != 0) return -3;
    ama10_cl_kernel_t k = m->kern.k_embed_bwd;
    if (ama10_ocl_set_arg(k, 0, sizeof(m->d_ids), &m->d_ids) != 0 ||
        ama10_ocl_set_arg(k, 1, sizeof(m->d_dx), &m->d_dx) != 0 ||
        ama10_ocl_set_arg(k, 2, sizeof(m->d_byte_emb), &m->d_byte_emb) != 0 ||
        ama10_ocl_set_arg(k, 3, sizeof(len), &len) != 0 ||
        ama10_ocl_set_arg(k, 4, sizeof(D), &D) != 0 ||
        ama10_ocl_set_arg(k, 5, sizeof(V), &V) != 0) return -4;
    return ama10_ocl_launch_1d(&m->ocl, k, (size_t)len * (size_t)D, 256);
}

/* Shared Morph-Cell Space Sentence Embedding (exact same vector space as pref49 entering layers[0].x_in!) */
int ama10_unified_encode_text_ctx(ama10_unified_t *m, const uint8_t *bytes, int len, float *out_pooled_D) {
    if (!m || !bytes || !out_pooled_D || len <= 0 || len > m->cfg.max_byte_len) return -1;
    const int D = m->cfg.hidden_size;
    uint16_t *ids = (uint16_t *)malloc((size_t)len * sizeof(uint16_t));
    if (!ids) return -2;
    for (int i = 0; i < len; ++i) ids[i] = (uint16_t)bytes[i];
    int mm = 1;
    run_unified_forward(m, ids, 1, len, &mm);
    if (mm < 1) mm = 1;
    float *h = (float *)malloc((size_t)mm * (size_t)D * sizeof(float));
    if (!h) { free(ids); return -2; }
    ama10_ocl_d2h(&m->ocl, h, m->layers[0].x_in, 0, (size_t)mm * (size_t)D * sizeof(float));
    memset(out_pooled_D, 0, (size_t)D * sizeof(float));
    float inv_m = 1.0f / (float)mm;
    for (int j = 0; j < mm; ++j) for (int d = 0; d < D; ++d) out_pooled_D[d] += h[(size_t)j * D + d] * inv_m;
    free(ids); free(h);
    return 0;
}

/* Thinker-Talker Bridge: extracts full 16L AMA-Synapse Omni-Core byte-aligned hidden states h_thinker[len x D] for neural TTS! */
int ama10_unified_extract_thinker_hidden(ama10_unified_t *m, const uint8_t *bytes, int len, float *out_hidden_LD) {
    if (!m || !bytes || !out_hidden_LD || len <= 0 || len > m->cfg.max_byte_len) return -1;
    const int D = m->cfg.hidden_size;
    uint16_t *ids = (uint16_t *)malloc((size_t)len * sizeof(uint16_t));
    if (!ids) return -2;
    for (int i = 0; i < len; ++i) ids[i] = (uint16_t)bytes[i];
    int mm = 1;
    run_unified_forward(m, ids, 1, len, &mm);
    ama10_ocl_d2h(&m->ocl, out_hidden_LD, m->d_y_norm, 0, (size_t)len * (size_t)D * sizeof(float));
    free(ids);
    return 0;
}

/* End-to-End Unified Omni-Stream Multimodal Training: [P Modality Cells | M_txt AMA-Morph Cells] -> 16L Core -> AMA-CellDec! */
int ama10_unified_prefix_byte_train_step(
    ama10_unified_t *m, const float *h_prefix, int P,
    const uint8_t *target_bytes, int L_txt, float *out_d_prefix,
    int update_core_grads, float *out_ce
) {
    if (!m || !h_prefix || !target_bytes || P <= 0 || L_txt < 2 || L_txt + 1 > m->cfg.max_byte_len || P + 8 > m->cfg.max_core_len) return -1;
    if (!m->train_resources_active) ama10_unified_acquire_train_resources(m);
    const ama10_unified_cfg_t *c = &m->cfg;
    const int D = c->hidden_size, V = c->byte_vocab_size, L_tot = L_txt + 1, B1 = 1;
    int mcl_txt = c->max_core_len - P;
    if (mcl_txt < 1) return -1;
    uint16_t *ids = (uint16_t *)malloc((size_t)L_tot * sizeof(uint16_t));
    uint16_t *tgt = (uint16_t *)malloc((size_t)L_tot * sizeof(uint16_t));
    if (!ids || !tgt) { free(ids); free(tgt); return -2; }
    ids[0] = (uint16_t)' ';
    for (int t = 0; t < L_txt; ++t) { ids[t + 1] = (uint16_t)target_bytes[t]; tgt[t] = (uint16_t)target_bytes[t]; }
    tgt[L_txt] = (uint16_t)AMA10_PROTO_EOS;

    ama10_ocl_h2d_noblock(&m->ocl, m->d_ids, 0, ids, (size_t)L_tot * sizeof(uint16_t));
    ama10_ocl_h2d_noblock(&m->ocl, m->d_targets, 0, tgt, (size_t)L_tot * sizeof(uint16_t));
    {
        ama10_cl_kernel_t k = m->kern.k_morph_segment;
        ama10_ocl_set_arg(k, 0, sizeof(m->d_ids), &m->d_ids);
        ama10_ocl_set_arg(k, 1, sizeof(m->d_cell_start), &m->d_cell_start);
        ama10_ocl_set_arg(k, 2, sizeof(m->d_cell_len), &m->d_cell_len);
        ama10_ocl_set_arg(k, 3, sizeof(m->d_cell_cnt), &m->d_cell_cnt);
        ama10_ocl_set_arg(k, 4, sizeof(m->d_byte_cell_idx), &m->d_byte_cell_idx);
        ama10_ocl_set_arg(k, 5, sizeof(m->d_byte_open_start), &m->d_byte_open_start);
        ama10_ocl_set_arg(k, 6, sizeof(m->d_byte_open_len), &m->d_byte_open_len);
        ama10_ocl_set_arg(k, 7, sizeof(m->d_scalars), &m->d_scalars);
        ama10_ocl_set_arg(k, 8, sizeof(B1), &B1); ama10_ocl_set_arg(k, 9, sizeof(L_tot), &L_tot);
        ama10_ocl_set_arg(k, 10, sizeof(mcl_txt), &mcl_txt);
        ama10_ocl_launch_1d(&m->ocl, k, 1, 1);
    }
    float st[3] = {1.0f, 1.0f, 1.0f};
    ama10_ocl_d2h(&m->ocl, st, m->d_scalars, 0, sizeof(st));
    int M_txt = (int)(st[0] + 0.5f);
    if (M_txt < 1) M_txt = 1;
    if (M_txt > mcl_txt) M_txt = mcl_txt;
    int M_eff = P + M_txt;
    {
        ama10_cl_kernel_t k = m->kern.k_morph_encode_fwd;
        ama10_ocl_set_arg(k, 0, sizeof(m->d_ids), &m->d_ids);
        ama10_ocl_set_arg(k, 1, sizeof(m->w_byte_emb), &m->w_byte_emb);
        ama10_ocl_set_arg(k, 2, sizeof(m->w_slot_enc), &m->w_slot_enc);
        ama10_ocl_set_arg(k, 3, sizeof(m->w_len_enc), &m->w_len_enc);
        ama10_ocl_set_arg(k, 4, sizeof(m->d_cell_start), &m->d_cell_start);
        ama10_ocl_set_arg(k, 5, sizeof(m->d_cell_len), &m->d_cell_len);
        ama10_ocl_set_arg(k, 6, sizeof(m->d_cell_cnt), &m->d_cell_cnt);
        ama10_ocl_set_arg(k, 7, sizeof(m->d_z_in), &m->d_z_in);
        ama10_ocl_set_arg(k, 8, sizeof(B1), &B1); ama10_ocl_set_arg(k, 9, sizeof(L_tot), &L_tot);
        ama10_ocl_set_arg(k, 10, sizeof(M_txt), &M_txt); ama10_ocl_set_arg(k, 11, sizeof(mcl_txt), &mcl_txt);
        ama10_ocl_set_arg(k, 12, sizeof(D), &D); ama10_ocl_set_arg(k, 13, sizeof(V), &V);
        ama10_ocl_launch_1d(&m->ocl, k, (size_t)M_txt * (size_t)D, 256);
    }
    /* Unified Omni-Stream: [Modality Prefix (P) | Text Morph-Cells (M_txt)] through 16L AMA-Synapse Core */
    ama10_ocl_h2d_noblock(&m->ocl, m->layers[0].x_in, 0, h_prefix, (size_t)P * (size_t)D * sizeof(float));
    ama10_ocl_copy_d2d(&m->ocl, m->layers[0].x_in, (size_t)P * (size_t)D * sizeof(float), m->d_z_in, 0, (size_t)M_txt * (size_t)D * sizeof(float));
    for (int l = 0; l < c->num_layers; ++l) {
        ama10_cl_mem_t x_next = (l + 1 < c->num_layers) ? m->layers[l + 1].x_in : m->d_h_final;
        run_core_layer_fwd(m, l, x_next, 1, M_eff);
    }
    if (m->jepa_runtime_error != 0) return -10 + m->jepa_runtime_error;
    launch_rmsnorm_fwd(m, m->d_h_final, m->w_core_ln, m->d_z_out, m->d_rstd_core, M_eff, D);

    /* Condition initial bytes (ci == -1) DIRECTLY on final modality prefix state h_core[P-1]! */
    ama10_ocl_copy_d2d(&m->ocl, m->d_bdh_proj, 0, m->d_z_out, (size_t)(P - 1) * (size_t)D * sizeof(float), (size_t)D * sizeof(float));
    ama10_ocl_copy_d2d(&m->ocl, m->d_z_in, 0, m->d_z_out, (size_t)P * (size_t)D * sizeof(float), (size_t)M_txt * (size_t)D * sizeof(float));
    run_celldec_fwd(m, m->d_z_in, m->d_bdh_proj, 1, L_tot, M_txt);

    float inv_norm = 1.0f / (float)L_tot;
    ama10_ocl_zero(&m->ocl, m->d_scalars, 0, 4 * sizeof(float));
    {
        int use_mask = 0, write_dl = (out_d_prefix || update_core_grads) ? 1 : 0;
        ama10_cl_kernel_t k = m->kern.k_ce_loss_fwd_bwd;
        ama10_ocl_set_arg(k, 0, sizeof(m->d_logits), &m->d_logits); ama10_ocl_set_arg(k, 1, sizeof(m->d_targets), &m->d_targets);
        ama10_ocl_set_arg(k, 2, sizeof(m->d_mask), &m->d_mask); ama10_ocl_set_arg(k, 3, sizeof(m->d_dlogits), &m->d_dlogits);
        ama10_ocl_set_arg(k, 4, sizeof(m->d_scalars), &m->d_scalars); ama10_ocl_set_arg(k, 5, sizeof(m->d_tmp_shared), &m->d_tmp_shared);
        ama10_ocl_set_arg(k, 6, sizeof(L_tot), &L_tot); ama10_ocl_set_arg(k, 7, sizeof(V), &V);
        ama10_ocl_set_arg(k, 8, sizeof(inv_norm), &inv_norm); ama10_ocl_set_arg(k, 9, sizeof(use_mask), &use_mask);
        ama10_ocl_set_arg(k, 10, sizeof(write_dl), &write_dl);
        ama10_ocl_launch_1d(&m->ocl, k, (size_t)L_tot * 128, 128);
    }
    if (out_d_prefix || update_core_grads) {
        int prev_freeze = m->freeze_core_layers;
        m->freeze_core_layers = update_core_grads ? 0 : 1;
        ama10_ocl_zero(&m->ocl, m->d_tmp_shared, 0, (size_t)D * sizeof(float));
        run_celldec_bwd(m, m->d_z_in, m->d_bdh_proj, m->d_dx_tmp, m->d_tmp_shared, 1, L_tot, M_txt, update_core_grads);

        ama10_ocl_zero(&m->ocl, m->d_z_in, 0, (size_t)M_eff * (size_t)D * sizeof(float));
        ama10_ocl_copy_d2d(&m->ocl, m->d_z_in, (size_t)(P - 1) * (size_t)D * sizeof(float), m->d_tmp_shared, 0, (size_t)D * sizeof(float));
        ama10_ocl_copy_d2d(&m->ocl, m->d_z_in, (size_t)P * (size_t)D * sizeof(float), m->d_dx_tmp, 0, (size_t)M_txt * (size_t)D * sizeof(float));
        launch_rmsnorm_bwd(m, m->d_h_final, m->w_core_ln, m->d_rstd_core, m->d_z_in, m->d_dx,
                           m->freeze_core_layers ? m->d_grad_stage : m->d_core_ln, M_eff, D);
        for (int l = c->num_layers - 1; l >= 0; --l) run_core_layer_bwd(m, l, 1, M_eff, NULL, NULL, NULL);
        if (update_core_grads) {
            ama10_ocl_copy_d2d(&m->ocl, m->d_dx_tmp, 0, m->d_dx, (size_t)P * (size_t)D * sizeof(float), (size_t)M_txt * (size_t)D * sizeof(float));
            ama10_cl_kernel_t k = m->kern.k_morph_encode_bwd;
            ama10_ocl_set_arg(k, 0, sizeof(m->d_dx_tmp), &m->d_dx_tmp);
            ama10_ocl_set_arg(k, 1, sizeof(m->d_ids), &m->d_ids);
            ama10_ocl_set_arg(k, 2, sizeof(m->w_byte_emb), &m->w_byte_emb);
            ama10_ocl_set_arg(k, 3, sizeof(m->w_slot_enc), &m->w_slot_enc);
            ama10_ocl_set_arg(k, 4, sizeof(m->d_cell_start), &m->d_cell_start);
            ama10_ocl_set_arg(k, 5, sizeof(m->d_cell_len), &m->d_cell_len);
            ama10_ocl_set_arg(k, 6, sizeof(m->d_cell_cnt), &m->d_cell_cnt);
            ama10_ocl_set_arg(k, 7, sizeof(m->d_byte_emb), &m->d_byte_emb);
            ama10_ocl_set_arg(k, 8, sizeof(m->d_slot_enc), &m->d_slot_enc);
            ama10_ocl_set_arg(k, 9, sizeof(m->d_len_enc), &m->d_len_enc);
            ama10_ocl_set_arg(k, 10, sizeof(B1), &B1); ama10_ocl_set_arg(k, 11, sizeof(L_tot), &L_tot);
            ama10_ocl_set_arg(k, 12, sizeof(M_txt), &M_txt); ama10_ocl_set_arg(k, 13, sizeof(mcl_txt), &mcl_txt);
            ama10_ocl_set_arg(k, 14, sizeof(D), &D); ama10_ocl_set_arg(k, 15, sizeof(V), &V);
            ama10_ocl_launch_1d(&m->ocl, k, (size_t)B1 * (size_t)D, 256);
        }
        m->freeze_core_layers = prev_freeze;
        m->accum_first_micro = 0;
    }
    float loss_sum = 0.0f;
    ama10_ocl_d2h_noblock(&m->ocl, &loss_sum, m->d_scalars, 0, sizeof(float));
    if (out_d_prefix) ama10_ocl_d2h(&m->ocl, out_d_prefix, m->d_dx, 0, (size_t)P * (size_t)D * sizeof(float));
    else ama10_ocl_finish(&m->ocl);
    if (out_ce) *out_ce = loss_sum * inv_norm;
    free(ids); free(tgt);
    return 0;
}

int ama10_unified_prefix_generate(
    ama10_unified_t *m, const float *h_prefix, int P,
    const uint8_t *prompt_bytes, int prompt_len,
    uint8_t *out_bytes, int max_new_bytes, float temp, uint64_t *rng
) {
    if (!m || !h_prefix || !out_bytes || P <= 0 || P >= m->cfg.max_core_len - 4) return 0;
    const ama10_unified_cfg_t *c = &m->cfg;
    const int D = c->hidden_size, V = c->byte_vocab_size, B1 = 1;
    int mcl_txt = c->max_core_len - P;
    int max_txt = c->max_byte_len;
    uint16_t *buf = (uint16_t *)calloc((size_t)max_txt, sizeof(uint16_t));
    float *h_lg = (float *)malloc((size_t)V * sizeof(float));
    if (!buf || !h_lg) { free(buf); free(h_lg); return 0; }
    int cur = 0;
    buf[cur++] = (uint16_t)' ';
    if (prompt_bytes && prompt_len > 0) {
        int start = (prompt_bytes[0] == ' ') ? 1 : 0;
        for (int i = start; i < prompt_len && cur < max_txt; ++i) buf[cur++] = (uint16_t)prompt_bytes[i];
    }
    uint64_t lrng = rng ? *rng : 0x20261214ULL;
    int gen = 0;
    const int eos_id = (int)AMA10_PROTO_EOS;
    const int NV = (V > eos_id) ? (eos_id + 1) : V;
    for (int st = 0; st < max_new_bytes; ++st) {
        ama10_ocl_h2d_noblock(&m->ocl, m->d_ids, 0, buf, (size_t)cur * sizeof(uint16_t));
        {
            ama10_cl_kernel_t k = m->kern.k_morph_segment;
            ama10_ocl_set_arg(k, 0, sizeof(m->d_ids), &m->d_ids);
            ama10_ocl_set_arg(k, 1, sizeof(m->d_cell_start), &m->d_cell_start);
            ama10_ocl_set_arg(k, 2, sizeof(m->d_cell_len), &m->d_cell_len);
            ama10_ocl_set_arg(k, 3, sizeof(m->d_cell_cnt), &m->d_cell_cnt);
            ama10_ocl_set_arg(k, 4, sizeof(m->d_byte_cell_idx), &m->d_byte_cell_idx);
            ama10_ocl_set_arg(k, 5, sizeof(m->d_byte_open_start), &m->d_byte_open_start);
            ama10_ocl_set_arg(k, 6, sizeof(m->d_byte_open_len), &m->d_byte_open_len);
            ama10_ocl_set_arg(k, 7, sizeof(m->d_scalars), &m->d_scalars);
            ama10_ocl_set_arg(k, 8, sizeof(B1), &B1); ama10_ocl_set_arg(k, 9, sizeof(cur), &cur);
            ama10_ocl_set_arg(k, 10, sizeof(mcl_txt), &mcl_txt);
            ama10_ocl_launch_1d(&m->ocl, k, 1, 1);
        }
        float mst[3] = {1.0f, 1.0f, 1.0f};
        ama10_ocl_d2h(&m->ocl, mst, m->d_scalars, 0, sizeof(mst));
        int M_txt = (int)(mst[0] + 0.5f);
        if (M_txt < 1) M_txt = 1;
        if (M_txt > mcl_txt) M_txt = mcl_txt;
        int M = P + M_txt;
        {
            ama10_cl_kernel_t k = m->kern.k_morph_encode_fwd;
            ama10_ocl_set_arg(k, 0, sizeof(m->d_ids), &m->d_ids);
            ama10_ocl_set_arg(k, 1, sizeof(m->w_byte_emb), &m->w_byte_emb);
            ama10_ocl_set_arg(k, 2, sizeof(m->w_slot_enc), &m->w_slot_enc);
            ama10_ocl_set_arg(k, 3, sizeof(m->w_len_enc), &m->w_len_enc);
            ama10_ocl_set_arg(k, 4, sizeof(m->d_cell_start), &m->d_cell_start);
            ama10_ocl_set_arg(k, 5, sizeof(m->d_cell_len), &m->d_cell_len);
            ama10_ocl_set_arg(k, 6, sizeof(m->d_cell_cnt), &m->d_cell_cnt);
            ama10_ocl_set_arg(k, 7, sizeof(m->d_z_in), &m->d_z_in);
            ama10_ocl_set_arg(k, 8, sizeof(B1), &B1); ama10_ocl_set_arg(k, 9, sizeof(cur), &cur);
            ama10_ocl_set_arg(k, 10, sizeof(M_txt), &M_txt); ama10_ocl_set_arg(k, 11, sizeof(mcl_txt), &mcl_txt);
            ama10_ocl_set_arg(k, 12, sizeof(D), &D); ama10_ocl_set_arg(k, 13, sizeof(V), &V);
            ama10_ocl_launch_1d(&m->ocl, k, (size_t)M_txt * (size_t)D, 256);
        }
        ama10_ocl_h2d_noblock(&m->ocl, m->layers[0].x_in, 0, h_prefix, (size_t)P * (size_t)D * sizeof(float));
        ama10_ocl_copy_d2d(&m->ocl, m->layers[0].x_in, (size_t)P * (size_t)D * sizeof(float), m->d_z_in, 0, (size_t)M_txt * (size_t)D * sizeof(float));
        for (int l = 0; l < c->num_layers; ++l) {
            ama10_cl_mem_t x_next = (l + 1 < c->num_layers) ? m->layers[l + 1].x_in : m->d_h_final;
            run_core_layer_fwd(m, l, x_next, 1, M);
        }
        if (m->jepa_runtime_error != 0) break;
        launch_rmsnorm_fwd(m, m->d_h_final, m->w_core_ln, m->d_z_out, m->d_rstd_core, M, D);
        ama10_ocl_copy_d2d(&m->ocl, m->d_bdh_proj, 0, m->d_z_out, (size_t)(P - 1) * (size_t)D * sizeof(float), (size_t)D * sizeof(float));
        ama10_ocl_copy_d2d(&m->ocl, m->d_z_in, 0, m->d_z_out, (size_t)P * (size_t)D * sizeof(float), (size_t)M_txt * (size_t)D * sizeof(float));
        run_celldec_fwd(m, m->d_z_in, m->d_bdh_proj, 1, cur, M_txt);
        ama10_ocl_d2h(&m->ocl, h_lg, m->d_logits, (size_t)(cur - 1) * (size_t)V * sizeof(float), (size_t)V * sizeof(float));
        int nb = 0;
        if (temp <= 1e-4f) {
            float best = -1e30f;
            for (int v = 1; v < NV; ++v) if (h_lg[v] > best) { best = h_lg[v]; nb = v; }
        } else {
            float mx = -1e30f, ps[257], s = 0.0f;
            int ord[257], n_ord = 0;
            for (int v = 1; v < NV; ++v) if (h_lg[v] > mx) mx = h_lg[v];
            for (int v = 1; v < NV; ++v) { ps[v] = expf((h_lg[v] - mx) / temp); s += ps[v]; }
            float inv_s = 1.0f / (s > 1e-30f ? s : 1.0f);
            for (int v = 1; v < NV; ++v) { ps[v] *= inv_s; ord[n_ord++] = v; }
            for (int i = 0; i < n_ord - 1; ++i) {
                int bj = i;
                for (int j = i + 1; j < n_ord; ++j) if (ps[ord[j]] > ps[ord[bj]]) bj = j;
                if (bj != i) { int t = ord[i]; ord[i] = ord[bj]; ord[bj] = t; }
            }
            float cum = 0.0f; int keep = 1;
            for (int i = 0; i < n_ord; ++i) { cum += ps[ord[i]]; keep = i + 1; if (cum >= 0.90f) break; }
            float r = (float)((double)(uni_rng_next(&lrng) >> 11) / 9007199254740992.0) * cum, acc = 0.0f;
            nb = ord[0];
            for (int i = 0; i < keep; ++i) { acc += ps[ord[i]]; if (acc >= r) { nb = ord[i]; break; } }
        }
        if (nb == eos_id) break;
        if (!ama10_byte_id_is_generated((uint16_t)nb)) break;
        out_bytes[gen++] = (uint8_t)nb;
        if (cur < max_txt) buf[cur++] = (uint16_t)nb;
        else { memmove(buf, buf + 1, (size_t)(max_txt - 1) * sizeof(uint16_t)); buf[max_txt - 1] = (uint16_t)nb; }
    }
    if (rng) *rng = lrng;
    free(buf); free(h_lg);
    return gen;
}

/* ==================== EVAL BPB, GENERATION & LONG-CTX BENCH ==================== */
float ama10_unified_eval_bpb(ama10_unified_t *m, const uint8_t *raw_bytes, size_t n_bytes, float *out_r, float *out_u) {
    int L = m->cfg.max_byte_len, V = m->cfg.byte_vocab_size;
    if ((int)n_bytes < L + 1) return 8.0f;
    size_t tot_blks = n_bytes / (size_t)L;
    size_t n_blk = (tot_blks > 24) ? 24 : tot_blks;
    size_t blk_stride = (n_blk > 0 && tot_blks > n_blk) ? (tot_blks / n_blk) : 1;
    uint16_t *ids = (uint16_t *)malloc((size_t)L * sizeof(uint16_t));
    uint16_t *tgt = (uint16_t *)malloc((size_t)L * sizeof(uint16_t));
    double tot_nll = 0.0, tot_r = 0.0, tot_u = 0.0; size_t tot_tok = 0;
    for (size_t bi = 0; bi < n_blk; ++bi) {
        size_t off = (bi * blk_stride) * (size_t)L;
        if (off > 0 && raw_bytes[off - 1] != 0 && (raw_bytes[off] & 0xC0) == 0x80) {
            size_t lim = (off + 64 < n_bytes - (size_t)L) ? (off + 64) : (n_bytes - (size_t)L);
            while (off < lim && (raw_bytes[off] & 0xC0) == 0x80) off++;
        }
        const uint8_t *src = raw_bytes + off;
        for (int t = 0; t < L; ++t) ids[t] = (src[t] == 0) ? (uint16_t)AMA10_PROTO_EOS : (uint16_t)src[t];
        size_t blk_valid = 0;
        for (int t = 0; t < L; ++t) {
            if (t + 1 < L && ids[t] != AMA10_PROTO_EOS) { tgt[t] = ids[t + 1]; blk_valid++; }
            else tgt[t] = 65535;
        }
        if (blk_valid == 0) continue;
        int max_m = 1; run_unified_forward(m, ids, 1, L, &max_m);
        ama10_ocl_h2d_noblock(&m->ocl, m->d_targets, 0, tgt, (size_t)L * sizeof(uint16_t));
        ama10_ocl_zero(&m->ocl, m->d_scalars, 0, sizeof(float));
        int use_mask = 0, write_dl = 0; float inv1 = 1.0f;
        ama10_cl_kernel_t k = m->kern.k_ce_loss_fwd_bwd;
        ama10_ocl_set_arg(k, 0, sizeof(m->d_logits), &m->d_logits); ama10_ocl_set_arg(k, 1, sizeof(m->d_targets), &m->d_targets);
        ama10_ocl_set_arg(k, 2, sizeof(m->d_mask), &m->d_mask); ama10_ocl_set_arg(k, 3, sizeof(m->d_logits), &m->d_logits);
        ama10_ocl_set_arg(k, 4, sizeof(m->d_scalars), &m->d_scalars); ama10_ocl_set_arg(k, 5, sizeof(m->d_tmp_shared), &m->d_tmp_shared);
        ama10_ocl_set_arg(k, 6, sizeof(L), &L); ama10_ocl_set_arg(k, 7, sizeof(V), &V);
        ama10_ocl_set_arg(k, 8, sizeof(inv1), &inv1); ama10_ocl_set_arg(k, 9, sizeof(use_mask), &use_mask);
        ama10_ocl_set_arg(k, 10, sizeof(write_dl), &write_dl);
        ama10_ocl_launch_1d(&m->ocl, k, (size_t)L * 128, 128);
        float ls = 0.0f; ama10_ocl_d2h(&m->ocl, &ls, m->d_scalars, 0, sizeof(float));
        tot_nll += (double)ls; tot_tok += blk_valid;
        tot_r += (double)m->last_comp_ratio; tot_u += (double)m->last_u_batch;
    }
    free(ids); free(tgt);
    if (out_r) *out_r = (float)(tot_r / (double)n_blk);
    if (out_u) *out_u = (float)(tot_u / (double)n_blk);
    return (float)((tot_nll / (double)(tot_tok ? tot_tok : 1)) / 0.6931471805599453);
}

/* Exact byte-level conditional log-likelihood sum_t log P(cont[t] | ctx, cont[<t]) for official lm-eval! */
float ama10_unified_score_continuation(ama10_unified_t *m, const uint8_t *ctx, int ctx_len, const uint8_t *cont, int cont_len, int *out_is_greedy) {
    if (!m || !cont || cont_len <= 0) { if (out_is_greedy) *out_is_greedy = 0; return -1e9f; }
    int max_L = m->cfg.max_byte_len, V = m->cfg.byte_vocab_size;
    if (ctx_len < 1) ctx_len = 0;
    int total = ctx_len + cont_len;
    int start_off = (total > max_L) ? (total - max_L) : 0;
    int L = total - start_off;
    if (L < 2) { if (out_is_greedy) *out_is_greedy = 0; return -1e9f; }

    uint16_t *ids = (uint16_t *)malloc((size_t)L * sizeof(uint16_t));
    for (int i = 0; i < L; ++i) {
        int g = start_off + i;
        ids[i] = (g < ctx_len) ? (uint16_t)ctx[g] : (uint16_t)cont[g - ctx_len];
    }
    int max_m = 1;
    run_unified_forward(m, ids, 1, L, &max_m);

    int c_start = ctx_len - start_off;
    if (c_start < 1) c_start = 1;
    int n_pred = L - c_start;
    float *h_lg = (float *)malloc((size_t)n_pred * (size_t)V * sizeof(float));
    ama10_ocl_d2h(&m->ocl, h_lg, m->d_logits, (size_t)(c_start - 1) * (size_t)V * sizeof(float), (size_t)n_pred * (size_t)V * sizeof(float));

    double ll_sum = 0.0;
    int greedy_all = 1;
    for (int p = 0; p < n_pred; ++p) {
        const float *row = h_lg + (size_t)p * (size_t)V;
        int tgt_b = (int)ids[c_start + p];
        float mx = row[0]; int argmax = 0;
        for (int v = 1; v < 256; ++v) {
            if (row[v] > mx) { mx = row[v]; argmax = v; }
        }
        if (argmax != tgt_b) greedy_all = 0;
        double sum_e = 0.0;
        for (int v = 0; v < 256; ++v) sum_e += exp((double)(row[v] - mx));
        ll_sum += (double)(row[tgt_b] - mx) - log(sum_e + 1e-30);
    }
    free(h_lg); free(ids);
    if (out_is_greedy) *out_is_greedy = greedy_all;
    return (float)ll_sum;
}

ama10_unified_t *ama10_unified_open_handle(const char *ckpt_path, int max_byte_len, int ocl_platform, int ocl_device) {
    ama10_unified_t *m = (ama10_unified_t *)calloc(1, sizeof(ama10_unified_t));
    if (!m) return NULL;
    ama10_unified_cfg_t cfg; ama10_unified_default_cfg(&cfg);
    cfg.batch_size = 1;
    cfg.max_byte_len = (max_byte_len > 64 && max_byte_len <= 8192) ? max_byte_len : 1024;
    cfg.max_core_len = cfg.max_byte_len;
    if (ama10_unified_init(m, &cfg, ocl_platform, ocl_device) != 0) { free(m); return NULL; }
    if (ckpt_path && ama10_unified_load(m, ckpt_path) != 0) { ama10_unified_destroy(m); free(m); return NULL; }
    return m;
}

void ama10_unified_close_handle(ama10_unified_t *m) {
    if (!m) return;
    ama10_unified_destroy(m);
    free(m);
}

int ama10_unified_generate_handle(ama10_unified_t *m, const uint8_t *prompt, int prompt_len, uint8_t *out_bytes, int max_new_bytes, float temp, uint64_t seed) {
    if (!m) return 0;
    uint64_t rng = seed ? seed : 0x20261213ULL;
    double ttft = 0.0, bs = 0.0;
    return ama10_unified_generate(m, prompt, prompt_len, out_bytes, max_new_bytes, temp, &rng, &ttft, &bs);
}

/* ==================== PRODUCTION LONG-DIALOGUE STATEFUL ENGINE (O(1) BDH + PAGED Q8 KV UP TO 16KB+) ==================== */
static int host_morph_cls(uint16_t c) {
    if (c >= 256u) return 4;
    if ((c & 0xC0u) == 0x80u) return 1;
    if ((c & 0xC0u) == 0xC0u) return 2;
    if (c == ' ') return 3;
    if (c == '\n' || c == '\r' || c == '\t') return 4;
    if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_') return 5;
    if (c >= '0' && c <= '9') return 6;
    return 7;
}
static int host_morph_utf8_len(uint16_t c) {
    if ((c & 0xE0u) == 0xC0u) return 2;
    if ((c & 0xF0u) == 0xE0u) return 3;
    if ((c & 0xF8u) == 0xF0u) return 4;
    return 1;
}

static int dialogue_launch_morph_encode(ama10_unified_t *m, int cell_len) {
    const int B1 = 1, T1 = 1, mcl1 = 1;
    const int D = m->cfg.hidden_size, V = m->cfg.byte_vocab_size;
    ama10_cl_kernel_t k = m->kern.k_morph_encode_fwd;
    int arg_rc = 0;
#define AMA10_MORPH_SET_ARG(index, value) do { \
        arg_rc = ama10_ocl_set_arg(k, (uint32_t)(index), sizeof(value), &(value)); \
        if (arg_rc != 0) { \
            fprintf(stderr, "[UPLOAD] Morph encode clSetKernelArg failed arg=%d rc=%d\n", (int)(index), arg_rc); \
            return arg_rc; \
        } \
    } while (0)
    AMA10_MORPH_SET_ARG(0, m->d_ids);
    AMA10_MORPH_SET_ARG(1, m->w_byte_emb);
    AMA10_MORPH_SET_ARG(2, m->w_slot_enc);
    AMA10_MORPH_SET_ARG(3, m->w_len_enc);
    AMA10_MORPH_SET_ARG(4, m->d_cell_start);
    AMA10_MORPH_SET_ARG(5, m->d_cell_len);
    AMA10_MORPH_SET_ARG(6, m->d_cell_cnt);
    AMA10_MORPH_SET_ARG(7, m->layers[0].x_in);
    AMA10_MORPH_SET_ARG(8, B1);
    AMA10_MORPH_SET_ARG(9, cell_len);
    AMA10_MORPH_SET_ARG(10, T1);
    AMA10_MORPH_SET_ARG(11, mcl1);
    AMA10_MORPH_SET_ARG(12, D);
    AMA10_MORPH_SET_ARG(13, V);
#undef AMA10_MORPH_SET_ARG
    int launch_rc = ama10_ocl_launch_1d(&m->ocl, k, (size_t)D, 256);
    if (launch_rc != 0)
        fprintf(stderr, "[UPLOAD] Morph encode enqueue failed rc=%d\n", launch_rc);
    return launch_rc;
}

static int dialogue_step_one_cell(ama10_unified_t *m, ama10_dialogue_session_t *s, const uint16_t *cell_bytes, int cell_len) {
    const ama10_unified_cfg_t *c = &m->cfg;
    const int D = c->hidden_size;
    const int F = c->ffn_dim, E = c->num_experts, Ke = c->top_k_experts;
    const int B1 = 1;
    if (cell_len < 1) cell_len = 1;
    if (cell_len > AMA10_MORPH_MAX) cell_len = AMA10_MORPH_MAX;

    ama10_ocl_upload_chunk_t *upload = &m->transfer_chunk;
    if ((upload->state == AMA10_OCL_UPLOAD_COMPLETED ||
         (upload->state == AMA10_OCL_UPLOAD_FAILED && upload->host_safe && !upload->final_event)) &&
        ama10_ocl_upload_chunk_reset(upload) != 0) return -1;
    if (upload->state != AMA10_OCL_UPLOAD_BUILDING || s->upload_sequence == UINT64_MAX) return -1;

    /* 1. Encode the single closed Morph cell into layers[0].x_in [1 x D] using exact k_morph_encode_fwd! */
    int cs = 0, cl = cell_len, cc = 1;
    ama10_ocl_upload_ticket_t ticket;
    memset(&ticket, 0, sizeof(ticket));
    uint64_t chunk_id = ++s->upload_sequence;
    uint64_t record_id = (s->total_bytes >= cell_len) ? (uint64_t)(s->total_bytes - cell_len) : 0;
    size_t ids_capacity = (size_t)m->cfg.batch_size * (size_t)m->cfg.max_byte_len * sizeof(uint16_t);
    size_t core_capacity = (size_t)m->cfg.batch_size * (size_t)m->cfg.max_core_len * sizeof(int);
    size_t count_capacity = (size_t)m->cfg.batch_size * sizeof(int);
    if (ama10_ocl_upload_chunk_set_identity(upload, chunk_id, record_id) != 0 ||
        ama10_ocl_upload_chunk_add(upload, m->d_ids, 0, ids_capacity, cell_bytes,
                                   (size_t)cell_len * sizeof(uint16_t)) != 0 ||
        ama10_ocl_upload_chunk_add(upload, m->d_cell_start, 0, core_capacity, &cs, sizeof(cs)) != 0 ||
        ama10_ocl_upload_chunk_add(upload, m->d_cell_len, 0, core_capacity, &cl, sizeof(cl)) != 0 ||
        ama10_ocl_upload_chunk_add(upload, m->d_cell_cnt, 0, count_capacity, &cc, sizeof(cc)) != 0 ||
        ama10_ocl_upload_chunk_submit(upload, &ticket) != 0 ||
        ticket.generation != upload->generation || ticket.chunk_id != chunk_id ||
        ticket.record_id != record_id || ticket.checksum != upload->checksum ||
        ama10_ocl_upload_chunk_wait(upload, &ticket) != 0 ||
        upload->state != AMA10_OCL_UPLOAD_COMPLETED || !upload->host_safe) {
        fprintf(stderr, "[UPLOAD] failed stage=%d error=%d cl=%d wait=%d info=%d exec=%d fence=%d chunk=%llu record=%llu generation=%llu checksum=%016llx\n",
                (int)upload->failure_stage, upload->last_error, upload->opencl_status,
                upload->wait_api_status, upload->event_info_status, upload->event_execution_status, upload->fence_status,
                (unsigned long long)upload->chunk_id, (unsigned long long)upload->record_id,
                (unsigned long long)upload->generation, (unsigned long long)upload->checksum);
        return -2;
    }
    int morph_rc = dialogue_launch_morph_encode(m, cell_len);
    if (morph_rc != 0) {
        fprintf(stderr, "[UPLOAD] Morph consumer failed; chunk=%llu record=%llu generation=%llu checksum=%016llx rc=%d\n",
                (unsigned long long)upload->chunk_id, (unsigned long long)upload->record_id,
                (unsigned long long)upload->generation, (unsigned long long)upload->checksum, morph_rc);
        return -3;
    }

    /* 2. Advance the JEPA context state through the shared core layers. */
    if (!s->jepa_state_fast || !s->jepa_state_slow || !s->jepa_previous_activity ||
        ama10_jepa_core_restore_state(&m->jepa_core, &m->ocl, 1,
                                      s->jepa_state_fast, s->jepa_state_slow,
                                      s->jepa_previous_activity) != 0) return -4;
    for (int l = 0; l < c->num_layers; ++l) {
        ama10_uni_layer_t *ly = &m->layers[l];
        ama10_cl_mem_t x_next = (l + 1 < c->num_layers) ? m->layers[l + 1].x_in : m->d_h_final;
        launch_rmsnorm_fwd(m, ly->x_in, ly->ln1_w, m->d_xnorm_shared, ly->rstd1, 1, D);
        int jrc = ama10_jepa_context_forward(&m->jepa_core, &m->ocl, &m->kern,
                                             m->d_xnorm_shared, ly->jepa_wx, ly->jepa_wo,
                                             m->d_tmp_shared, 1, 1, l, 0);
        if (jrc != 0) return -5 + jrc;
        launch_add(m, ly->x_in, m->d_tmp_shared, ly->h_mid, D);
        launch_rmsnorm_fwd(m, ly->h_mid, ly->ln2_w, m->d_xnorm_shared, ly->rstd2, 1, D);
        ama10_ocl_sgemm(&m->ocl, &m->kern, 0, 1, 1, E, D, 1.0f, m->d_xnorm_shared, 0, D, ly->w_router, 0, D, 0.0f, m->d_router_logits, 0, E);
        {
            ama10_cl_kernel_t k = m->kern.k_moe_router_fwd;
            ama10_ocl_set_arg(k, 0, sizeof(m->d_router_logits), &m->d_router_logits); ama10_ocl_set_arg(k, 1, sizeof(ly->router_probs), &ly->router_probs);
            ama10_ocl_set_arg(k, 2, sizeof(ly->moe_gates), &ly->moe_gates); ama10_ocl_set_arg(k, 3, sizeof(ly->moe_top_idx), &ly->moe_top_idx);
            ama10_ocl_set_arg(k, 4, sizeof(m->d_moe_load_f), &m->d_moe_load_f);
            ama10_ocl_set_arg(k, 5, sizeof(B1), &B1); ama10_ocl_set_arg(k, 6, sizeof(E), &E); ama10_ocl_set_arg(k, 7, sizeof(Ke), &Ke);
            ama10_ocl_launch_1d(&m->ocl, k, 1, 1);
        }
        if ((m->active_quant_bits == 8 || m->active_quant_bits == 4) && ly->qw_gate) {
            ama10_cl_kernel_t k = (m->active_quant_bits == 8) ? m->kern.k_moe_q8_gate_up : m->kern.k_moe_q4_gate_up;
            ama10_ocl_set_arg(k, 0, sizeof(m->d_xnorm_shared), &m->d_xnorm_shared);
            ama10_ocl_set_arg(k, 1, sizeof(ly->qw_gate), &ly->qw_gate); ama10_ocl_set_arg(k, 2, sizeof(ly->sw_gate), &ly->sw_gate);
            ama10_ocl_set_arg(k, 3, sizeof(ly->qw_up), &ly->qw_up); ama10_ocl_set_arg(k, 4, sizeof(ly->sw_up), &ly->sw_up);
            ama10_ocl_set_arg(k, 5, sizeof(ly->moe_top_idx), &ly->moe_top_idx); ama10_ocl_set_arg(k, 6, sizeof(m->d_moe_act), &m->d_moe_act);
            ama10_ocl_set_arg(k, 7, sizeof(D), &D); ama10_ocl_set_arg(k, 8, sizeof(F), &F); ama10_ocl_set_arg(k, 9, sizeof(Ke), &Ke);
            ama10_ocl_launch_2d(&m->ocl, k, (size_t)F * 64, (size_t)Ke, 64, 1);
            k = (m->active_quant_bits == 8) ? m->kern.k_moe_q8_down : m->kern.k_moe_q4_down;
            ama10_ocl_set_arg(k, 0, sizeof(m->d_moe_act), &m->d_moe_act); ama10_ocl_set_arg(k, 1, sizeof(ly->qw_down), &ly->qw_down);
            ama10_ocl_set_arg(k, 2, sizeof(ly->sw_down), &ly->sw_down); ama10_ocl_set_arg(k, 3, sizeof(ly->moe_top_idx), &ly->moe_top_idx);
            ama10_ocl_set_arg(k, 4, sizeof(ly->moe_gates), &ly->moe_gates); ama10_ocl_set_arg(k, 5, sizeof(m->d_tmp_shared), &m->d_tmp_shared);
            ama10_ocl_set_arg(k, 6, sizeof(D), &D); ama10_ocl_set_arg(k, 7, sizeof(F), &F); ama10_ocl_set_arg(k, 8, sizeof(Ke), &Ke);
            ama10_ocl_launch_1d(&m->ocl, k, (size_t)D * 64, 64);
        } else {
            ama10_cl_kernel_t k = m->kern.k_moe_bf16_gate_up;
            ama10_ocl_set_arg(k, 0, sizeof(m->d_xnorm_shared), &m->d_xnorm_shared);
            ama10_ocl_set_arg(k, 1, sizeof(ly->w_gate), &ly->w_gate); ama10_ocl_set_arg(k, 2, sizeof(ly->w_up), &ly->w_up);
            ama10_ocl_set_arg(k, 3, sizeof(ly->moe_top_idx), &ly->moe_top_idx); ama10_ocl_set_arg(k, 4, sizeof(m->d_moe_act), &m->d_moe_act);
            ama10_ocl_set_arg(k, 5, sizeof(D), &D); ama10_ocl_set_arg(k, 6, sizeof(F), &F); ama10_ocl_set_arg(k, 7, sizeof(Ke), &Ke);
            ama10_ocl_launch_2d(&m->ocl, k, (size_t)F * 64, (size_t)Ke, 64, 1);
            k = m->kern.k_moe_bf16_down;
            ama10_ocl_set_arg(k, 0, sizeof(m->d_moe_act), &m->d_moe_act); ama10_ocl_set_arg(k, 1, sizeof(ly->w_down), &ly->w_down);
            ama10_ocl_set_arg(k, 2, sizeof(ly->moe_top_idx), &ly->moe_top_idx); ama10_ocl_set_arg(k, 3, sizeof(ly->moe_gates), &ly->moe_gates);
            ama10_ocl_set_arg(k, 4, sizeof(m->d_tmp_shared), &m->d_tmp_shared);
            ama10_ocl_set_arg(k, 5, sizeof(D), &D); ama10_ocl_set_arg(k, 6, sizeof(F), &F); ama10_ocl_set_arg(k, 7, sizeof(Ke), &Ke);
            ama10_ocl_launch_1d(&m->ocl, k, (size_t)D * 64, 64);
        }
        launch_add(m, ly->h_mid, m->d_tmp_shared, x_next, D);
    }
    if (ama10_jepa_core_save_state(&m->jepa_core, &m->ocl, 1,
                                   s->jepa_state_fast, s->jepa_state_slow,
                                   s->jepa_previous_activity) != 0) return -6;
    launch_rmsnorm_fwd(m, m->d_h_final, m->w_core_ln, s->d_last_h_core, m->d_rstd_core, 1, D);
    s->has_core_cell = 1;
    s->core_pos++;
    return 0;
}

static int dialogue_feed_one_token(ama10_unified_t *m, ama10_dialogue_session_t *s, uint16_t tok) {
    int cls = host_morph_cls(tok);
    if (s->open_len > 0) {
        int keep = 0;
        if (cls == 1 && s->open_cls == 2 && s->utf8_rem > 0 && s->open_len < AMA10_MORPH_MAX) keep = 1;
        else if (s->open_cls == 3 && s->open_len == 1 && (cls == 5 || cls == 6)) keep = 1;
        else if (s->open_cls == 3 && cls == 3 && s->open_len < 4) keep = 1;
        else if (s->open_cls == 5 && cls == 5 && s->open_len < AMA10_MORPH_MAX) keep = 1;
        else if (s->open_cls == 6 && cls == 6 && s->open_len < AMA10_MORPH_MAX) keep = 1;
        if (!keep) {
            int step_rc = dialogue_step_one_cell(m, s, s->open_bytes, s->open_len);
            if (step_rc != 0) return step_rc;
            s->open_len = 0; s->open_cls = 0; s->utf8_rem = 0;
        }
    }
    if (s->open_len == 0) {
        s->open_bytes[0] = tok; s->open_len = 1; s->open_cls = cls;
        s->utf8_rem = (cls == 2) ? (host_morph_utf8_len(tok) - 1) : 0;
    } else {
        s->open_bytes[s->open_len++] = tok;
        if (cls == 1 && s->utf8_rem > 0) s->utf8_rem--;
        else if (s->open_cls == 3 && (cls == 5 || cls == 6)) s->open_cls = cls;
    }
    int self_close = 0;
    if (s->open_cls == 2 && s->utf8_rem == 0) self_close = 1;
    else if (s->open_cls == 4 || s->open_cls == 7) self_close = 1;
    else if (s->open_len >= AMA10_MORPH_MAX) self_close = 1;
    else if (s->open_cls == 3 && s->open_len >= 4) self_close = 1;
    if (self_close) {
        int step_rc = dialogue_step_one_cell(m, s, s->open_bytes, s->open_len);
        if (step_rc != 0) return step_rc;
        s->open_len = 0; s->open_cls = 0; s->utf8_rem = 0;
    }
    s->total_bytes++;
    return 0;
}

static void dialogue_predict_next_logits(ama10_unified_t *m, ama10_dialogue_session_t *s, float *h_lg) {
    const ama10_unified_cfg_t *c = &m->cfg;
    const int D = c->hidden_size, F = c->ffn_dim, V = c->byte_vocab_size, B1 = 1, L1 = 1, M1 = 1;
    int ci = s->has_core_cell ? 0 : -1;
    int os = (s->open_len > 0) ? 0 : -1;
    int ol = s->open_len;
    if (ol > 0) ama10_ocl_h2d_noblock(&m->ocl, m->d_ids, 0, s->open_bytes, (size_t)ol * sizeof(uint16_t));
    ama10_ocl_h2d_noblock(&m->ocl, m->d_byte_cell_idx,   0, &ci, sizeof(int));
    ama10_ocl_h2d_noblock(&m->ocl, m->d_byte_open_start, 0, &os, sizeof(int));
    ama10_ocl_h2d_noblock(&m->ocl, m->d_byte_open_len,   0, &ol, sizeof(int));
    {
        ama10_cl_kernel_t k = m->kern.k_celldec_fuse_fwd;
        ama10_ocl_set_arg(k, 0, sizeof(s->d_last_h_core), &s->d_last_h_core);
        ama10_ocl_set_arg(k, 1, sizeof(m->w_bos_core), &m->w_bos_core);
        ama10_ocl_set_arg(k, 2, sizeof(m->d_ids), &m->d_ids);
        ama10_ocl_set_arg(k, 3, sizeof(m->w_byte_emb), &m->w_byte_emb);
        ama10_ocl_set_arg(k, 4, sizeof(m->w_slot_dec), &m->w_slot_dec);
        ama10_ocl_set_arg(k, 5, sizeof(m->w_pref_slot), &m->w_pref_slot);
        ama10_ocl_set_arg(k, 6, sizeof(m->d_byte_cell_idx), &m->d_byte_cell_idx);
        ama10_ocl_set_arg(k, 7, sizeof(m->d_byte_open_start), &m->d_byte_open_start);
        ama10_ocl_set_arg(k, 8, sizeof(m->d_byte_open_len), &m->d_byte_open_len);
        ama10_ocl_set_arg(k, 9, sizeof(m->d_u_dec), &m->d_u_dec);
        ama10_ocl_set_arg(k, 10, sizeof(B1), &B1); ama10_ocl_set_arg(k, 11, sizeof(L1), &L1);
        ama10_ocl_set_arg(k, 12, sizeof(M1), &M1); ama10_ocl_set_arg(k, 13, sizeof(D), &D); ama10_ocl_set_arg(k, 14, sizeof(V), &V);
        ama10_ocl_launch_1d(&m->ocl, k, (size_t)D, 256);
    }
    launch_rmsnorm_fwd(m, m->d_u_dec, m->w_dec_ln, m->d_u_dec_norm, m->d_u_dec_rstd, 1, D);
    {
        uint64_t z0 = 0;
        ama10_cl_kernel_t kg = m->kern.k_gemv_bf16_nt;
        ama10_ocl_set_arg(kg, 0, sizeof(m->d_u_dec_norm), &m->d_u_dec_norm);
        ama10_ocl_set_arg(kg, 1, sizeof(m->w_dec_gate), &m->w_dec_gate); ama10_ocl_set_arg(kg, 2, sizeof(z0), &z0);
        ama10_ocl_set_arg(kg, 3, sizeof(m->d_dec_g), &m->d_dec_g); ama10_ocl_set_arg(kg, 4, sizeof(F), &F); ama10_ocl_set_arg(kg, 5, sizeof(D), &D);
        ama10_ocl_launch_1d(&m->ocl, kg, (size_t)F * 64, 64);
        ama10_ocl_set_arg(kg, 1, sizeof(m->w_dec_up), &m->w_dec_up); ama10_ocl_set_arg(kg, 3, sizeof(m->d_dec_u), &m->d_dec_u);
        ama10_ocl_launch_1d(&m->ocl, kg, (size_t)F * 64, 64);
        ama10_cl_kernel_t ks = m->kern.k_silu_mul_fwd;
        ama10_ocl_set_arg(ks, 0, sizeof(m->d_dec_g), &m->d_dec_g); ama10_ocl_set_arg(ks, 1, sizeof(m->d_dec_u), &m->d_dec_u);
        ama10_ocl_set_arg(ks, 2, sizeof(m->d_dec_act), &m->d_dec_act); ama10_ocl_set_arg(ks, 3, sizeof(F), &F);
        ama10_ocl_launch_1d(&m->ocl, ks, (size_t)F, 256);
        ama10_ocl_set_arg(kg, 0, sizeof(m->d_dec_act), &m->d_dec_act);
        ama10_ocl_set_arg(kg, 1, sizeof(m->w_dec_down), &m->w_dec_down); ama10_ocl_set_arg(kg, 2, sizeof(z0), &z0);
        ama10_ocl_set_arg(kg, 3, sizeof(m->d_dec_out), &m->d_dec_out); ama10_ocl_set_arg(kg, 4, sizeof(D), &D); ama10_ocl_set_arg(kg, 5, sizeof(F), &F);
        ama10_ocl_launch_1d(&m->ocl, kg, (size_t)D * 64, 64);
    }
    launch_add(m, m->d_u_dec, m->d_dec_out, m->d_y_dec, D);
    launch_rmsnorm_fwd(m, m->d_y_dec, m->w_ln_f, m->d_y_norm, m->d_rstd_f, 1, D);
    ama10_ocl_sgemm(&m->ocl, &m->kern, 0, 1, 1, V, D, 1.0f, m->d_y_norm, 0, D, m->w_byte_emb, 0, D, 0.0f, m->d_logits, 0, V);
    ama10_ocl_d2h(&m->ocl, h_lg, m->d_logits, 0, (size_t)V * sizeof(float));
}

int ama10_dialogue_init(ama10_unified_t *m, ama10_dialogue_session_t *s, int max_cells) {
    if (!m || !s) return -1;
    memset(s, 0, sizeof(*s));
    if (max_cells < 256) max_cells = 16384;
    if (max_cells > 16384) max_cells = 16384;
    const int psz = m->paged_kv_page_sz;
    const size_t old_cap = (size_t)m->paged_kv_pages * (size_t)psz;
    if (m->d_page_table) ama10_ocl_free(&m->ocl, &m->d_page_table, (size_t)m->paged_kv_pages * sizeof(int));
    for (int l = 0; l < m->cfg.num_layers; ++l) {
        ama10_uni_layer_t *ly = &m->layers[l];
        const size_t kv = (size_t)m->cfg.num_kv_heads * (size_t)m->cfg.head_dim;
        if (ly->pk_q8) ama10_ocl_free(&m->ocl, &ly->pk_q8, old_cap * kv);
        if (ly->pv_q8) ama10_ocl_free(&m->ocl, &ly->pv_q8, old_cap * kv);
        if (ly->pk_sc) ama10_ocl_free(&m->ocl, &ly->pk_sc, old_cap * (size_t)m->cfg.num_kv_heads * sizeof(float));
        if (ly->pv_sc) ama10_ocl_free(&m->ocl, &ly->pv_sc, old_cap * (size_t)m->cfg.num_kv_heads * sizeof(float));
    }
    m->paged_kv_page_sz = 0;
    m->paged_kv_pages = 0;
    s->max_cells = max_cells;
    s->rope_base = 10000;
    const size_t layer_count = (size_t)m->jepa_core.layer_count;
    s->jepa_state_fast = (float *)calloc(layer_count * AMA10_JEPA_GRAPH_EDGES, sizeof(float));
    s->jepa_state_slow = (float *)calloc(layer_count * AMA10_JEPA_GRAPH_EDGES, sizeof(float));
    s->jepa_previous_activity = (float *)calloc(layer_count * AMA10_JEPA_GRAPH_NODES, sizeof(float));
    s->d_last_h_core = ama10_ocl_alloc(&m->ocl, (size_t)m->cfg.hidden_size * sizeof(float));
    if (!s->jepa_state_fast || !s->jepa_state_slow || !s->jepa_previous_activity || !s->d_last_h_core) {
        free(s->jepa_state_fast); free(s->jepa_state_slow); free(s->jepa_previous_activity);
        s->jepa_state_fast = NULL; s->jepa_state_slow = NULL; s->jepa_previous_activity = NULL;
        if (s->d_last_h_core) ama10_ocl_free(&m->ocl, &s->d_last_h_core, (size_t)m->cfg.hidden_size * sizeof(float));
        return -2;
    }
    ama10_dialogue_reset(m, s);
    return 0;
}

void ama10_dialogue_reset(ama10_unified_t *m, ama10_dialogue_session_t *s) {
    if (!m || !s || !s->jepa_state_fast || !s->jepa_state_slow || !s->jepa_previous_activity) return;
    s->core_pos = 0; s->total_bytes = 0;
    s->open_len = 0; s->open_cls = 0; s->utf8_rem = 0; s->has_core_cell = 0;
    memset(s->jepa_state_fast, 0, (size_t)m->jepa_core.layer_count * AMA10_JEPA_GRAPH_EDGES * sizeof(float));
    memset(s->jepa_state_slow, 0, (size_t)m->jepa_core.layer_count * AMA10_JEPA_GRAPH_EDGES * sizeof(float));
    memset(s->jepa_previous_activity, 0, (size_t)m->jepa_core.layer_count * AMA10_JEPA_GRAPH_NODES * sizeof(float));
    if (ama10_jepa_core_reset(&m->jepa_core, &m->ocl, 1) != 0 ||
        ama10_jepa_core_save_state(&m->jepa_core, &m->ocl, 1, s->jepa_state_fast,
                                   s->jepa_state_slow, s->jepa_previous_activity) != 0) {
        fprintf(stderr, "[JEPA] failed to reset/save dialogue session state\n");
    }
    ama10_ocl_copy_d2d(&m->ocl, s->d_last_h_core, 0, m->w_bos_core, 0, (size_t)m->cfg.hidden_size * sizeof(float));
    ama10_ocl_finish(&m->ocl);
}

void ama10_dialogue_free(ama10_unified_t *m, ama10_dialogue_session_t *s) {
    if (!m || !s) return;
    if (s->d_last_h_core) {
        int finish_status = INT32_MIN;
        if (ama10_ocl_finish_status(&m->ocl, &finish_status) != 0) {
            fprintf(stderr, "[TEARDOWN] retain dialogue buffer %p after compute clFinish failure status=%d\n",
                    s->d_last_h_core, finish_status);
            return;
        }
        ama10_ocl_free(&m->ocl, &s->d_last_h_core, (size_t)m->cfg.hidden_size * sizeof(float));
    }
    free(s->jepa_state_fast); free(s->jepa_state_slow); free(s->jepa_previous_activity);
    memset(s, 0, sizeof(*s));
}

static int dialogue_input_token_allowed(uint16_t token_id) {
    if (token_id < AMA10_PROTO_BASE) return 1;
    switch (token_id) {
        case AMA10_PROTO_BOS:
        case AMA10_PROTO_MSG_START:
        case AMA10_PROTO_MSG_END:
        case AMA10_PROTO_ROLE_SYSTEM:
        case AMA10_PROTO_ROLE_USER:
        case AMA10_PROTO_ROLE_ASSIST:
        case AMA10_PROTO_ROLE_TOOL_C:
        case AMA10_PROTO_ROLE_TOOL_R:
        case AMA10_PROTO_MOD_IMAGE:
        case AMA10_PROTO_MOD_AUDIO:
        case AMA10_PROTO_MOD_VIDEO:
            return 1;
        default:
            return 0; /* EOS, PAD, and unassigned rows are not input symbols. */
    }
}

int ama10_dialogue_feed_token(ama10_unified_t *m, ama10_dialogue_session_t *s,
                              uint16_t token_id) {
    if (!m || !s || token_id >= m->cfg.byte_vocab_size ||
        !dialogue_input_token_allowed(token_id)) return -1;
    return dialogue_feed_one_token(m, s, token_id);
}

int ama10_dialogue_feed_bytes(ama10_unified_t *m, ama10_dialogue_session_t *s,
                              const uint8_t *bytes, int len) {
    if (!m || !s || len < 0 || (len > 0 && !bytes)) return -1;
    for (int i = 0; i < len; ++i) {
        if (ama10_dialogue_feed_token(m, s, (uint16_t)bytes[i]) != 0) return -1;
    }
    return len;
}

int ama10_dialogue_feed_message(ama10_unified_t *m, ama10_dialogue_session_t *s,
                                uint16_t role_token_id, const uint8_t *content,
                                int content_len, int append_end) {
    if (!m || !s || content_len < 0 || (content_len > 0 && !content) ||
        content_len > INT_MAX - 3 || (append_end != 0 && append_end != 1) ||
        role_token_id < AMA10_PROTO_ROLE_SYSTEM ||
        role_token_id > AMA10_PROTO_ROLE_TOOL_R) return -1;
    if (ama10_dialogue_feed_token(m, s, AMA10_PROTO_MSG_START) != 0 ||
        ama10_dialogue_feed_token(m, s, role_token_id) != 0 ||
        ama10_dialogue_feed_bytes(m, s, content, content_len) != content_len) return -1;
    if (append_end && ama10_dialogue_feed_token(m, s, AMA10_PROTO_MSG_END) != 0) return -1;
    return content_len + 2 + append_end;
}

int ama10_dialogue_generate(
    ama10_unified_t *m, ama10_dialogue_session_t *s,
    uint8_t *out_bytes, int max_new_bytes, float temp, float top_p,
    const char *stop_str, int stream_stdout, uint64_t *rng,
    double *out_ttft_ms, double *out_bytes_s
) {
    if (!m || !s || !out_bytes || max_new_bytes <= 0) return 0;
    const int V = m->cfg.byte_vocab_size;
    const int eos_id = (int)AMA10_PROTO_EOS;
    const int NV = (V > eos_id) ? (eos_id + 1) : V;
    if (top_p <= 0.0f || top_p > 1.0f) top_p = 0.90f;
    int stop_len = (stop_str && stop_str[0]) ? (int)strlen(stop_str) : 0;
    float *h_lg = (float *)malloc((size_t)V * sizeof(float));
    double t0 = ama10_time_ms(), ttft = 0.0;
    uint64_t lrng = rng ? *rng : 0x20261215ULL;
    int gen = 0, printed = 0, generation_error = 0;

    for (int st = 0; st < max_new_bytes; ++st) {
        dialogue_predict_next_logits(m, s, h_lg);
        if (st == 0) ttft = ama10_time_ms() - t0;
        int nb = 32;
        if (temp <= 1e-4f) {
            float best = -1e30f;
            for (int v = 1; v < NV; ++v) if (h_lg[v] > best) { best = h_lg[v]; nb = v; }
        } else {
            float mx = -1e30f, ps[257], sm = 0.0f;
            int ord[257], n_ord = 0;
            for (int v = 1; v < NV; ++v) if (h_lg[v] > mx) mx = h_lg[v];
            ps[0] = 0.0f;
            for (int v = 1; v < NV; ++v) { ps[v] = expf((h_lg[v] - mx) / temp); sm += ps[v]; }
            float inv_s = 1.0f / (sm > 1e-30f ? sm : 1.0f);
            for (int v = 1; v < NV; ++v) { ps[v] *= inv_s; ord[n_ord++] = v; }
            for (int i = 0; i < n_ord - 1; ++i) {
                int bj = i;
                for (int j = i + 1; j < n_ord; ++j) if (ps[ord[j]] > ps[ord[bj]]) bj = j;
                if (bj != i) { int tmp = ord[i]; ord[i] = ord[bj]; ord[bj] = tmp; }
            }
            float cum = 0.0f; int keep = 1;
            for (int i = 0; i < n_ord; ++i) { cum += ps[ord[i]]; keep = i + 1; if (cum >= top_p) break; }
            float r = (float)((double)(uni_rng_next(&lrng) >> 11) / 9007199254740992.0) * cum, acc = 0.0f;
            nb = ord[0];
            for (int i = 0; i < keep; ++i) { acc += ps[ord[i]]; if (acc >= r) { nb = ord[i]; break; } }
        }
        if (nb == eos_id) break;
        if (!ama10_byte_id_is_generated((uint16_t)nb)) {
            generation_error = -4;
            break;
        }
        out_bytes[gen++] = (uint8_t)nb;
        int feed_rc = dialogue_feed_one_token(m, s, (uint16_t)nb);
        if (feed_rc != 0) { generation_error = feed_rc; break; }

        if (stop_len > 0 && gen >= stop_len && memcmp(out_bytes + gen - stop_len, stop_str, (size_t)stop_len) == 0) {
            gen -= stop_len;
            break;
        }
        if (stream_stdout) {
            /* Hold back up to stop_len-1 bytes so stop_str never flashes to stdout, and never split a UTF-8 char */
            int safe_end = gen - (stop_len > 1 ? (stop_len - 1) : 0);
            while (safe_end > printed && (out_bytes[safe_end - 1] & 0x80) != 0) {
                /* Wait until trailing multibyte UTF-8 sequence finishes */
                int k = safe_end - 1;
                while (k > printed && (out_bytes[k] & 0xC0) == 0x80) k--;
                uint8_t lead = out_bytes[k];
                int need = ((lead & 0xE0) == 0xC0) ? 2 : (((lead & 0xF0) == 0xE0) ? 3 : (((lead & 0xF8) == 0xF0) ? 4 : 1));
                if (k + need <= safe_end) break;
                safe_end = k;
            }
            if (safe_end > printed) {
                fwrite(out_bytes + printed, 1, (size_t)(safe_end - printed), stdout);
                fflush(stdout);
                printed = safe_end;
            }
        }
    }
    if (stream_stdout && gen > printed) {
        fwrite(out_bytes + printed, 1, (size_t)(gen - printed), stdout);
        fflush(stdout);
    }
    out_bytes[gen] = '\0';
    double dt_s = (ama10_time_ms() - t0) / 1000.0;
    if (rng) *rng = lrng;
    if (out_ttft_ms) *out_ttft_ms = ttft;
    if (out_bytes_s) *out_bytes_s = (double)gen / (dt_s > 1e-6 ? dt_s : 1e-6);
    free(h_lg);
    return generation_error ? generation_error : gen;
}

int ama10_unified_generate(ama10_unified_t *m, const uint8_t *prompt, int prompt_len, uint8_t *out_bytes, int max_new_bytes, float temp, uint64_t *rng, double *out_ttft_ms, double *out_bytes_s) {
    if (!m || !m->weights_valid) return -1;
    /* Stateful JEPA context supports streamed Morph cells up to the configured session cap. */
    int need_cells = (prompt_len + max_new_bytes) / 2 + 256;
    if (need_cells < 1024) need_cells = 1024;
    if (need_cells > 16384) need_cells = 16384;
    ama10_dialogue_session_t sess;
    if (ama10_dialogue_init(m, &sess, need_cells) != 0) return 0;
    double t0 = ama10_time_ms();
    if (ama10_dialogue_feed_bytes(m, &sess, prompt, prompt_len) < 0) {
        ama10_dialogue_free(m, &sess);
        return -2;
    }
    double gen_ttft = 0.0, gen_bs = 0.0;
    int gen = ama10_dialogue_generate(m, &sess, out_bytes, max_new_bytes, temp, 0.90f, NULL, 0, rng, &gen_ttft, &gen_bs);
    if (out_ttft_ms) *out_ttft_ms = (ama10_time_ms() - t0) - (gen > 1 ? ((double)(gen - 1) / (gen_bs > 1e-6 ? gen_bs : 1e-6) * 1000.0) : 0.0);
    if (out_bytes_s) *out_bytes_s = gen_bs;
    ama10_dialogue_free(m, &sess);
    return gen;
}

int ama10_unified_bench_long_ctx(ama10_unified_t *m, int prefill_len, int decode_len,
                                 double *out_ttft_ms, double *out_tok_s, double *out_bytes_s) {
    if (!m || prefill_len <= 0 || decode_len <= 0) return -1;
    ama10_unified_release_train_resources(m);
    static const uint8_t pattern[] = "the quick brown fox jumps over the lazy dog. ";
    uint8_t *ctx = (uint8_t *)malloc((size_t)prefill_len);
    uint8_t *out = (uint8_t *)malloc((size_t)decode_len + 1U);
    if (!ctx || !out) { free(ctx); free(out); return -2; }
    for (int i = 0; i < prefill_len; ++i) ctx[i] = pattern[(size_t)i % (sizeof(pattern) - 1U)];
    int max_cells = prefill_len + decode_len + 16;
    if (max_cells > 16384) max_cells = 16384;
    ama10_dialogue_session_t session;
    if (ama10_dialogue_init(m, &session, max_cells) != 0) { free(ctx); free(out); return -3; }
    double t0 = ama10_time_ms();
    if (ama10_dialogue_feed_bytes(m, &session, ctx, prefill_len) < 0) {
        ama10_dialogue_free(m, &session); free(ctx); free(out); return -4;
    }
    double prefill_ms = ama10_time_ms() - t0;
    double gen_ttft = 0.0, bytes_s = 0.0;
    uint64_t rng = 0xB3A7C10ULL;
    int generated = ama10_dialogue_generate(m, &session, out, decode_len, 0.0f, 1.0f,
                                            NULL, 0, &rng, &gen_ttft, &bytes_s);
    ama10_dialogue_free(m, &session);
    free(ctx); free(out);
    if (generated < 0) return generated;
    if (out_ttft_ms) *out_ttft_ms = prefill_ms;
    if (out_tok_s) *out_tok_s = bytes_s / 3.65;
    if (out_bytes_s) *out_bytes_s = bytes_s;
    return 0;
}

/* ==================== BIT-EXACT AMU1 SAVE/LOAD, 16MB CHUNKED LERP & ATOMIC OMEGA ==================== */
static int save_ocl_buf(ama10_ocl_ctx_t *ocl, FILE *fp, ama10_cl_mem_t buf, size_t nbytes) {
    if (!ocl || !fp || !buf || nbytes == 0) return -1;
    void *h = malloc(nbytes); if (!h) return -1;
    if (ama10_ocl_d2h(ocl, h, buf, 0, nbytes) != 0) { free(h); return -3; }
    size_t w = fwrite(h, 1, nbytes, fp); free(h);
    return (w == nbytes) ? 0 : -2;
}
static int load_ocl_buf_staged(ama10_ocl_ctx_t *ocl, const uint8_t **cursor,
                               size_t *remaining, ama10_cl_mem_t buf, size_t nbytes) {
    if (!ocl || !cursor || !*cursor || !remaining || !buf || nbytes == 0 || nbytes > *remaining) return -1;
    if (ama10_ocl_h2d(ocl, buf, 0, *cursor, nbytes) != 0) return -2;
    *cursor += nbytes; *remaining -= nbytes;
    return 0;
}

static size_t calc_checkpoint_tensor_bytes(const ama10_unified_cfg_t *c, int native,
                                          int has_qcps_state) {
    if (!c || c->hidden_size <= 0 || c->num_layers <= 0 || c->num_layers > AMA10_MAX_LAYERS) return 0;
    size_t D = (size_t)c->hidden_size, V = (size_t)c->byte_vocab_size;
    size_t F = (size_t)c->ffn_dim, E = (size_t)c->num_experts;
    size_t total = 0;
#define ADD_BYTES(x) do { size_t _x = (size_t)(x); if (_x > SIZE_MAX - total) return 0; total += _x; } while (0)
    ADD_BYTES(V * D * sizeof(float));
    ADD_BYTES(D * sizeof(float));
    ADD_BYTES(4ULL * AMA10_MORPH_MAX * D * sizeof(float));
    ADD_BYTES(3ULL * D * sizeof(float));
    ADD_BYTES(3ULL * F * D * sizeof(uint16_t));
    size_t KV = (size_t)c->num_kv_heads * (size_t)c->head_dim;
    size_t BD = (size_t)AMA10_BDH_TOTAL;
    for (int l = 0; l < c->num_layers; ++l) {
        ADD_BYTES((2ULL * D + E * D) * sizeof(float));
        if (native) {
            ADD_BYTES(((size_t)AMA10_JEPA_CELL_NODES * D + D * (size_t)AMA10_JEPA_GRAPH_NODES) * sizeof(uint16_t));
            ADD_BYTES(((size_t)AMA10_JEPA_CELL_NODES * D + D * (size_t)AMA10_JEPA_GRAPH_NODES) * sizeof(float));
        } else if (AMA10_LAYER_IS_GQA(l)) {
            ADD_BYTES(2ULL * (size_t)c->head_dim * sizeof(float));
            ADD_BYTES((2ULL * D * D + 2ULL * KV * D) * sizeof(uint16_t));
        } else {
            ADD_BYTES(2ULL * AMA10_BDH_HEADS * sizeof(float));
            ADD_BYTES((3ULL * BD * D + D * BD) * sizeof(uint16_t));
        }
        ADD_BYTES(3ULL * E * F * D * sizeof(uint16_t));
    }
    if (native) ADD_BYTES((size_t)c->num_layers * (2ULL * AMA10_JEPA_GRAPH_EDGES + AMA10_JEPA_GRAPH_NODES) * sizeof(float));
    if (native && has_qcps_state) {
        for (size_t i = 0; i < AMA10_JEPA_V224_CKPT_TENSOR_COUNT; ++i) {
            size_t count = ama10_jepa_v224_checkpoint_tensor_count((ama10_jepa_v224_tensor_id_t)i);
            if (count > SIZE_MAX / sizeof(float)) return 0;
            ADD_BYTES(count * sizeof(float));
        }
    }
#undef ADD_BYTES
    return total;
}

int ama10_unified_path_is_protected_baseline(const char *path) {
    if (!path || !*path) return 0;
    const char *base = path;
    for (const char *p = path; *p; ++p) if (*p == '/' || *p == '\\') base = p + 1;
    static const char *const protected_names[] = {"protected_baseline.ama"};
    size_t n = strlen(base);
    for (size_t k = 0; k < sizeof(protected_names) / sizeof(protected_names[0]); ++k) {
        size_t protected_len = strlen(protected_names[k]);
        if (n < protected_len || (n > protected_len && base[protected_len] != '.')) continue;
        size_t i;
        for (i = 0; i < protected_len; ++i) {
            char c = base[i];
            if (c >= 'A' && c <= 'Z') c = (char)(c - 'A' + 'a');
            if (c != protected_names[k][i]) break;
        }
        if (i == protected_len) return 1;
    }
    return 0;
}

/* Stage, then replace. POSIX rename is atomic; the fallback preserves the old
   target and restores it if the replacement rename fails on CRTs that reject
   replacing an existing path. */
static int replace_staged_file(const char *tmp, const char *path) {
    if (rename(tmp, path) == 0) return 0;
    char backup[900];
    FILE *probe = NULL;
    int found = 0;
    for (unsigned i = 0; i < 64; ++i) {
        int n = snprintf(backup, sizeof(backup), "%s.rollback.%u", path, i);
        if (n < 0 || (size_t)n >= sizeof(backup)) return -1;
        probe = fopen(backup, "rb");
        if (!probe) { found = 1; break; }
        fclose(probe); probe = NULL;
    }
    if (!found || rename(path, backup) != 0) return -2;
    if (rename(tmp, path) == 0) {
        /* A stale backup is recoverable and safer than risking the committed target. */
        (void)remove(backup);
        return 0;
    }
    if (rename(backup, path) == 0) return -3;
    fprintf(stderr, "[CHECKPOINT] replacement failed; previous checkpoint remains at recovery path %s\n", backup);
    return -4;
}

typedef struct {
    uint32_t flags;
    uint32_t opt_step;
    uint8_t weight_sha256[32];
    uint8_t optimizer_sha256[32];
    uint8_t layout_sha256[32];
} ama10_training_manifest_t;

static int g_training_tx_fault_point = 0;

static int training_tx_fault_at(int point) {
    if (g_training_tx_fault_point != point) return 0;
    g_training_tx_fault_point = 0;
    return 1;
}

#define AMA10_TRAIN_MANIFEST_BYTES 112u

static int path_exists_readable(const char *path) {
    FILE *fp = fopen(path, "rb");
    if (!fp) return 0;
    fclose(fp);
    return 1;
}

static int path_with_suffix(char *out, size_t cap, const char *path, const char *suffix) {
    if (!out || !path || !suffix) return -1;
    int n = snprintf(out, cap, "%s%s", path, suffix);
    return n < 0 || (size_t)n >= cap ? -1 : 0;
}

static int copy_path_checked(char *out, size_t cap, const char *path) {
    if (!out || !path || cap == 0) return -1;
    size_t n = strlen(path);
    if (n >= cap) return -1;
    memcpy(out, path, n + 1);
    return 0;
}

static int generation_path_is_separator(unsigned char c) {
    return c == '/' || c == '\\';
}

static int generation_path_is_ascii_alpha(unsigned char c) {
    return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z');
}

static int generation_path_is_reserved_artifact(const char *path);

/* Pure C11 lexical checks for the Win32 path forms used by checkpoint APIs.
   Dot components, ADS, trailing dots/spaces, ambiguous drive-relative paths,
   and malformed roots are rejected before any lock or checkpoint file opens. */
static int generation_path_lexically_safe(const char *path) {
    size_t n, i = 0, components = 0;
    int root_kind = 0; /* 0=relative, 1=drive absolute, 2=rooted, 3=UNC */
    if (!path || !path[0]) return 0;
    n = strlen(path);
    if (n >= 1024u) return 0;
    if (n >= 2u && generation_path_is_ascii_alpha((unsigned char)path[0]) && path[1] == ':') {
        if (n < 3u || !generation_path_is_separator((unsigned char)path[2])) return 0;
        root_kind = 1;
        i = 3u;
        while (i < n && generation_path_is_separator((unsigned char)path[i])) ++i;
    } else if (generation_path_is_separator((unsigned char)path[0])) {
        size_t leading = 0;
        unsigned char first = (unsigned char)path[0];
        while (leading < n && generation_path_is_separator((unsigned char)path[leading])) ++leading;
        if (leading == 1u) {
            root_kind = 2;
            i = 1u;
        } else if (leading == 2u && (unsigned char)path[1] == first) {
            root_kind = 3;
            i = 2u;
        } else return 0;
    }
    (void)root_kind;
    while (i < n) {
        size_t start, len;
        while (i < n && generation_path_is_separator((unsigned char)path[i])) ++i;
        if (i == n) return 0; /* a generation target cannot end in a separator */
        start = i;
        while (i < n && !generation_path_is_separator((unsigned char)path[i])) {
            unsigned char c = (unsigned char)path[i];
            if (c == ':') return 0; /* only the drive-prefix colon is accepted */
            ++i;
        }
        len = i - start;
        if (len == 0u || (len == 1u && path[start] == '.') ||
            (len == 2u && path[start] == '.' && path[start + 1u] == '.') ||
            path[i - 1u] == '.' || path[i - 1u] == ' ') return 0;
        ++components;
    }
    if (components == 0u) return 0;
    if (root_kind == 3 && components < 2u) return 0; /* UNC needs server and share */
    return 1;
}

/* Generation APIs use one workspace-relative spelling so a path and an
   absolute alias cannot create distinct lock names for the same Win32 file. */
static int generation_path_component_is_device_name(const char *component, size_t n) {
    size_t base_n = 0;
    char base[16];
    while (base_n < n && component[base_n] != '.') ++base_n;
    if (base_n == 0 || base_n >= sizeof(base)) return 0;
    for (size_t i = 0; i < base_n; ++i) {
        unsigned char c = (unsigned char)component[i];
        if (c >= 'A' && c <= 'Z') c = (unsigned char)(c - 'A' + 'a');
        base[i] = (char)c;
    }
    base[base_n] = '\0';
    if (!strcmp(base, "con") || !strcmp(base, "prn") || !strcmp(base, "aux") ||
        !strcmp(base, "nul") || !strcmp(base, "clock$") ||
        !strcmp(base, "conin$") || !strcmp(base, "conout$")) return 1;
    if (base_n == 4u && (memcmp(base, "com", 3) == 0 || memcmp(base, "lpt", 3) == 0) &&
        base[3] >= '1' && base[3] <= '9') return 1;
    return 0;
}

static int generation_path_is_canonical_workspace_relative(const char *path) {
    size_t n, component_len = 0;
    size_t component_start = 0;
    if (!generation_path_lexically_safe(path) || path[0] == '/' || path[0] == '\\' ||
        strchr(path, '\\') != NULL ||
        (generation_path_is_ascii_alpha((unsigned char)path[0]) && path[1] == ':')) return 0;
    n = strlen(path);
    for (size_t i = 0; i <= n; ++i) {
        if (i == n || path[i] == '/') {
            if (component_len == 0 ||
                generation_path_component_is_device_name(path + component_start, component_len))
                return 0;
            component_len = 0;
            component_start = i + 1u;
        } else {
            unsigned char c = (unsigned char)path[i];
            if (!generation_path_is_ascii_alpha(c) && !(c >= '0' && c <= '9') &&
                c != '_' && c != '-' && c != '.') return 0;
            ++component_len;
        }
    }
    return 1;
}

static int generation_path_root(const char *path, int *kind, unsigned char *drive,
                                size_t *first_component) {
    size_t i = 0, n;
    if (!path || !kind || !drive || !first_component || !generation_path_lexically_safe(path))
        return -1;
    n = strlen(path);
    *kind = 0;
    *drive = 0;
    if (n >= 3u && generation_path_is_ascii_alpha((unsigned char)path[0]) &&
        path[1] == ':' && generation_path_is_separator((unsigned char)path[2])) {
        *kind = 1;
        *drive = (unsigned char)path[0];
        if (*drive >= 'A' && *drive <= 'Z') *drive = (unsigned char)(*drive - 'A' + 'a');
        i = 3u;
    } else if (generation_path_is_separator((unsigned char)path[0])) {
        if (n >= 2u && generation_path_is_separator((unsigned char)path[1])) *kind = 3;
        else *kind = 2;
        i = (size_t)*kind == 3u ? 2u : 1u;
    }
    while (i < n && generation_path_is_separator((unsigned char)path[i])) ++i;
    *first_component = i;
    return 0;
}

static int generation_lock_open_file(const char *path, FILE **out_file,
                                    char *out_lock_path, size_t lock_path_cap) {
    static const char record[] = "AGL1 AMA10-TRAIN-GENERATION-LOCK\n";
    FILE *fp;
    if (!path || !generation_path_is_canonical_workspace_relative(path) ||
        generation_path_is_reserved_artifact(path) || !out_file || !out_lock_path ||
        path_with_suffix(out_lock_path, lock_path_cap, path, ".lock") != 0) return -1;
    *out_file = NULL;
    fp = fopen(out_lock_path, "wx");
    if (!fp) return -2;
    if (fwrite(record, 1, sizeof(record) - 1u, fp) != sizeof(record) - 1u ||
        fflush(fp) != 0 || ferror(fp)) {
        (void)fclose(fp);
        (void)remove(out_lock_path);
        return -3;
    }
    *out_file = fp;
    return 0;
}

static int generation_lock_close_file(FILE **file, const char *lock_path) {
    int close_rc, remove_rc;
    if (!file || !*file || !lock_path || !lock_path[0]) return -1;
    close_rc = fclose(*file);
    *file = NULL;
    if (close_rc != 0) return -2;
    remove_rc = remove(lock_path);
    return remove_rc == 0 ? 0 : -3;
}

static int generation_lock_path_exists(const char *path) {
    char lock_path[1024];
    FILE *fp;
    if (!path || !generation_path_is_canonical_workspace_relative(path) ||
        generation_path_is_reserved_artifact(path) ||
        path_with_suffix(lock_path, sizeof(lock_path), path, ".lock") != 0)
        return 1;
    fp = fopen(lock_path, "rb");
    if (!fp) return 0;
    (void)fclose(fp);
    return 1;
}

static int generation_lock_path_equal(const char *a, const char *b);

static int model_owns_generation_lock(const ama10_unified_t *m, const char *path) {
    return m && m->generation_lock_handle && path &&
           generation_lock_path_equal(m->generation_lock_target, path);
}

static int generation_lock_path_equal(const char *a, const char *b) {
    size_t ia = 0, ib = 0;
    int kind_a, kind_b;
    unsigned char drive_a, drive_b;
    size_t first_a, first_b;
    if (generation_path_root(a, &kind_a, &drive_a, &first_a) != 0 ||
        generation_path_root(b, &kind_b, &drive_b, &first_b) != 0 ||
        kind_a != kind_b || (kind_a == 1 && drive_a != drive_b)) return 0;
    ia = first_a;
    ib = first_b;
    for (;;) {
        while (generation_path_is_separator((unsigned char)a[ia])) ++ia;
        while (generation_path_is_separator((unsigned char)b[ib])) ++ib;
        if (a[ia] == '\0' || b[ib] == '\0') return a[ia] == b[ib];
        while (a[ia] != '\0' && b[ib] != '\0' &&
               !generation_path_is_separator((unsigned char)a[ia]) &&
               !generation_path_is_separator((unsigned char)b[ib])) {
            unsigned char ca = (unsigned char)a[ia];
            unsigned char cb = (unsigned char)b[ib];
            if (ca >= 'A' && ca <= 'Z') ca = (unsigned char)(ca - 'A' + 'a');
            if (cb >= 'A' && cb <= 'Z') cb = (unsigned char)(cb - 'A' + 'a');
            if (ca != cb) return 0;
            ++ia;
            ++ib;
        }
        if ((a[ia] == '\0' || generation_path_is_separator((unsigned char)a[ia])) !=
            (b[ib] == '\0' || generation_path_is_separator((unsigned char)b[ib]))) return 0;
        if (a[ia] == '\0' || b[ib] == '\0') return a[ia] == b[ib];
        while (generation_path_is_separator((unsigned char)a[ia])) ++ia;
        while (generation_path_is_separator((unsigned char)b[ib])) ++ib;
        if (a[ia] == '\0' || b[ib] == '\0') return a[ia] == b[ib];
    }
}

static int generation_path_validation_self_test(void) {
    if (!generation_path_is_canonical_workspace_relative("runs/p4_warehouse/checkpoints/candidate.amj1") ||
        !generation_path_lexically_safe("D:\\project\\codex\\AMA-10\\runs\\candidate.amj1") ||
        !generation_path_lexically_safe("\\\\server\\share\\candidate.amj1") ||
        !generation_path_lexically_safe("C:/runs/candidate.amj1") ||
        generation_path_is_canonical_workspace_relative("D:\\project\\codex\\AMA-10\\runs\\candidate.amj1") ||
        generation_path_is_canonical_workspace_relative("\\\\server\\share\\candidate.amj1") ||
        generation_path_is_canonical_workspace_relative("/runs/candidate.amj1") ||
        generation_path_is_canonical_workspace_relative("runs\\candidate.amj1") ||
        generation_path_is_canonical_workspace_relative("runs//candidate.amj1") ||
        generation_path_is_canonical_workspace_relative("C:/runs/candidate.amj1") ||
        generation_path_is_canonical_workspace_relative("runs/CON.ama") ||
        generation_path_is_canonical_workspace_relative("runs/nul") ||
        generation_path_is_canonical_workspace_relative("runs/COM1.opt") ||
        generation_path_is_canonical_workspace_relative("runs/file~1.ama") ||
        generation_path_is_canonical_workspace_relative("runs/name with space.ama") ||
        generation_path_lexically_safe("C:candidate.amj1") ||
        generation_path_lexically_safe("runs/./candidate.amj1") ||
        generation_path_lexically_safe("runs/sub/../candidate.amj1") ||
        generation_path_lexically_safe("runs/candidate.amj1.") ||
        generation_path_lexically_safe("runs/candidate.amj1 ") ||
        generation_path_lexically_safe("runs/candidate.amj1:stream") ||
        generation_path_lexically_safe("///server/share/candidate.amj1") ||
        !generation_lock_path_equal("D:\\Project\\AMA-10\\runs\\candidate.amj1",
                                    "d:/project//ama-10/runs/candidate.amj1") ||
        !generation_lock_path_equal("\\\\Server\\Share\\candidate.amj1",
                                    "//server/share/candidate.amj1") ||
        generation_lock_path_equal("D:\\project\\candidate.amj1",
                                   "C:\\project\\candidate.amj1") ||
        generation_lock_path_equal("runs\\candidate.amj1", "/runs/candidate.amj1") ||
        generation_path_is_canonical_workspace_relative("runs/p4_warehouse/checkpoints/candidate.ama.txn.") ||
        generation_path_is_canonical_workspace_relative("runs/p4_warehouse/checkpoints/candidate.ama.txn ") ||
        generation_path_is_canonical_workspace_relative("runs/p4_warehouse/checkpoints/candidate.ama.txn:stream") ||
        generation_path_is_canonical_workspace_relative("runs/p4_warehouse/checkpoints/./candidate.ama.txn") ||
        generation_path_is_canonical_workspace_relative("runs/p4_warehouse/checkpoints/path/../candidate.ama.txn"))
        return -1;
    fprintf(stderr, "[GENERATION-PATH-SELF-TEST] PASS generation APIs accept canonical workspace-relative paths only; absolute aliases rejected\n");
    return 0;
}

static int model_owns_source_generation_lock(const ama10_unified_t *m,
                                             const char *path) {
    return m && m->source_generation_lock_target[0] && path &&
           generation_lock_path_equal(m->source_generation_lock_target, path);
}

int ama10_unified_generation_lock_acquire(ama10_unified_t *m, const char *path) {
    FILE *fp = NULL;
    char lock_path[1024];
    if (!m || !generation_path_is_canonical_workspace_relative(path) ||
        generation_path_is_reserved_artifact(path) || m->generation_lock_handle ||
        model_owns_source_generation_lock(m, path) ||
        ama10_unified_path_is_protected_baseline(path) || strlen(path) >= sizeof(m->generation_lock_target))
        return -1;
    if (generation_lock_open_file(path, &fp, lock_path, sizeof(lock_path)) != 0) return -2;
    if (copy_path_checked(m->generation_lock_target, sizeof(m->generation_lock_target), path) != 0) {
        (void)generation_lock_close_file(&fp, lock_path);
        return -3;
    }
    m->generation_lock_handle = fp;
    return 0;
}

int ama10_unified_source_generation_lock_acquire(ama10_unified_t *m,
                                                const char *path) {
    FILE *fp = NULL;
    char lock_path[1024];
    if (!m || !generation_path_is_canonical_workspace_relative(path) ||
        generation_path_is_reserved_artifact(path) || m->source_generation_lock_handle ||
        m->source_generation_lock_target[0] ||
        model_owns_generation_lock(m, path) ||
        strlen(path) >= sizeof(m->source_generation_lock_target)) return -1;
    if (generation_lock_open_file(path, &fp, lock_path, sizeof(lock_path)) != 0) return -2;
    if (copy_path_checked(m->source_generation_lock_target,
                          sizeof(m->source_generation_lock_target), path) != 0) {
        (void)generation_lock_close_file(&fp, lock_path);
        return -3;
    }
    m->source_generation_lock_handle = fp;
    return 0;
}

int ama10_unified_source_generation_lock_release(ama10_unified_t *m) {
    char lock_path[1024];
    FILE *fp;
    int rc;
    if (!m) return -1;
    if (!m->source_generation_lock_handle) {
        m->source_generation_lock_target[0] = '\0';
        return 0;
    }
    fp = (FILE *)m->source_generation_lock_handle;
    if (!m->source_generation_lock_target[0] ||
        path_with_suffix(lock_path, sizeof(lock_path),
                         m->source_generation_lock_target, ".lock") != 0) return -2;
    m->source_generation_lock_handle = NULL;
    rc = generation_lock_close_file(&fp, lock_path);
    m->source_generation_lock_target[0] = '\0';
    return rc;
}

int ama10_unified_generation_lock_release(ama10_unified_t *m) {
    char lock_path[1024];
    FILE *fp;
    int rc;
    if (!m) return -1;
    if (!m->generation_lock_handle) {
        m->generation_lock_target[0] = '\0';
        return 0;
    }
    fp = (FILE *)m->generation_lock_handle;
    if (!m->generation_lock_target[0] ||
        path_with_suffix(lock_path, sizeof(lock_path), m->generation_lock_target, ".lock") != 0)
        return -2;
    m->generation_lock_handle = NULL;
    rc = generation_lock_close_file(&fp, lock_path);
    m->generation_lock_target[0] = '\0';
    return rc;
}

static int generation_path_has_suffix(const char *path, const char *suffix) {
    size_t path_n, suffix_n;
    if (!path || !suffix) return 0;
    path_n = strlen(path);
    suffix_n = strlen(suffix);
    if (path_n < suffix_n) return 0;
    for (size_t i = 0; i < suffix_n; ++i) {
        unsigned char a = (unsigned char)path[path_n - suffix_n + i];
        unsigned char b = (unsigned char)suffix[i];
        if (a >= 'A' && a <= 'Z') a = (unsigned char)(a - 'A' + 'a');
        if (b >= 'A' && b <= 'Z') b = (unsigned char)(b - 'A' + 'a');
        if (a != b) return 0;
    }
    return 1;
}

static int generation_path_is_reserved_artifact(const char *path) {
    static const char *const suffixes[] = {
        ".txn-new.opt.tmp", ".txn-old.opt.tmp", ".txn-new.opt", ".txn-old.opt",
        ".txn-new.tmp", ".txn-old.tmp", ".txn.rollback.tmp", ".txn.tmp",
        ".opt.tmp", ".txn-new", ".txn-old", ".txn", ".opt", ".lock"
    };
    if (!path || !path[0]) return 1;
    for (size_t i = 0; i < sizeof(suffixes) / sizeof(suffixes[0]); ++i)
        if (generation_path_has_suffix(path, suffixes[i])) return 1;
    const char *base = path;
    for (const char *p = path; *p; ++p)
        if (*p == '/' || *p == '\\') base = p + 1;
    const char *rollback_tag = ".txn.rollback.";
    size_t tag_n = sizeof(".txn.rollback.") - 1u;
    for (const char *p = base; *p; ++p) {
        size_t i;
        for (i = 0; i < tag_n; ++i) {
            unsigned char a = (unsigned char)p[i];
            unsigned char b = (unsigned char)rollback_tag[i];
            if (!a) break;
            if (a >= 'A' && a <= 'Z') a = (unsigned char)(a - 'A' + 'a');
            if (a != b) break;
        }
        if (i == tag_n && p[tag_n] >= '0' && p[tag_n] <= '9') return 1;
    }
    return 0;
}

/* Public weight/optimizer writers accept a base generation path or its exact
   .txn-new weight stage. Every other generation sidecar is reserved and may
   never be presented as a checkpoint target. */
static int generation_write_base_path(const char *requested, char *base,
                                      size_t base_cap) {
    static const char stage_suffix[] = ".txn-new";
    size_t n, suffix_n = sizeof(stage_suffix) - 1u;
    if (!generation_path_is_canonical_workspace_relative(requested) || !base || base_cap == 0) return -1;
    n = strlen(requested);
    if (n >= suffix_n) {
        size_t offset = n - suffix_n;
        size_t i;
        for (i = 0; i < suffix_n; ++i) {
            unsigned char c = (unsigned char)requested[offset + i];
            if (c >= 'A' && c <= 'Z') c = (unsigned char)(c - 'A' + 'a');
            if (c != (unsigned char)stage_suffix[i]) break;
        }
        if (i == suffix_n) {
            if (offset == 0 || offset >= base_cap) return -1;
            memcpy(base, requested, offset);
            base[offset] = '\0';
            return generation_path_is_canonical_workspace_relative(base) ? 0 : -1;
        }
    }
    if (generation_path_is_reserved_artifact(requested)) return -2;
    return copy_path_checked(base, base_cap, requested);
}

static int generation_write_lock_enter(ama10_unified_t *m,
                                       const char *requested_path,
                                       FILE **temporary_lock,
                                       char *temporary_lock_path,
                                       size_t temporary_lock_path_cap,
                                       int *must_release) {
    char base_path[1024];
    if (!m || !requested_path || !temporary_lock || !temporary_lock_path ||
        temporary_lock_path_cap == 0 || !must_release) return -1;
    *temporary_lock = NULL;
    temporary_lock_path[0] = '\0';
    *must_release = 0;
    if (generation_write_base_path(requested_path, base_path, sizeof(base_path)) != 0)
        return -1;
    if (generation_path_is_reserved_artifact(base_path)) return -1;
    if (ama10_unified_path_is_protected_baseline(base_path)) return -5;

    /* One ama10_unified_t may own only one write/lease identity at a time.
       A source lease is read-only even when the requested target matches it. */
    if (m->source_generation_lock_handle || m->source_generation_lock_target[0])
        return -9;
    if (m->generation_lock_handle || m->generation_lock_target[0]) {
        return model_owns_generation_lock(m, base_path) ? 0 : -9;
    }
    if (generation_lock_open_file(base_path, temporary_lock,
                                  temporary_lock_path,
                                  temporary_lock_path_cap) != 0) return -14;
    *must_release = 1;
    return 0;
}

static int generation_write_lock_leave(FILE **temporary_lock,
                                       const char *temporary_lock_path,
                                       int must_release,
                                       int operation_rc) {
    int release_rc;
    if (!must_release) return operation_rc;
    release_rc = generation_lock_close_file(temporary_lock, temporary_lock_path);
    return operation_rc == 0 && release_rc != 0 ? -15 : operation_rc;
}

static int read_training_manifest_file(const char *path, ama10_training_manifest_t *m) {
    FILE *fp = fopen(path, "rb");
    if (!fp) return -1;
    if (fseek(fp, 0, SEEK_END) != 0 || ftell(fp) != (long)AMA10_TRAIN_MANIFEST_BYTES ||
        fseek(fp, 0, SEEK_SET) != 0) { fclose(fp); return -2; }
    uint32_t version = 0, flags = 0, step = 0;
    int rc = 0;
    char magic[4];
    if (fread(magic, 1, sizeof(magic), fp) != sizeof(magic) || memcmp(magic, "ATX1", 4) != 0 ||
        read_u32le(fp, &version) != 0 || read_u32le(fp, &flags) != 0 ||
        read_u32le(fp, &step) != 0 || version != 1 || (flags & ~1u) != 0 ||
        fread(m->weight_sha256, 1, 32, fp) != 32 ||
        fread(m->optimizer_sha256, 1, 32, fp) != 32 ||
        fread(m->layout_sha256, 1, 32, fp) != 32 || fgetc(fp) != EOF) rc = -3;
    if (fclose(fp) != 0) rc = -3;
    if (rc != 0) return rc;
    m->flags = flags; m->opt_step = step;
    return 0;
}

static int write_training_manifest_file(const char *path, const ama10_training_manifest_t *m) {
    char tmp[900];
    if (path_with_suffix(tmp, sizeof(tmp), path, ".tmp") != 0) return -1;
    FILE *fp = fopen(tmp, "wb");
    if (!fp) return -2;
    int ok = fwrite("ATX1", 1, 4, fp) == 4 && write_u32le(fp, 1) == 0 &&
        write_u32le(fp, m->flags) == 0 && write_u32le(fp, m->opt_step) == 0 &&
        fwrite(m->weight_sha256, 1, 32, fp) == 32 &&
        fwrite(m->optimizer_sha256, 1, 32, fp) == 32 &&
        fwrite(m->layout_sha256, 1, 32, fp) == 32;
    if (fclose(fp) != 0) ok = 0;
    if (!ok) { (void)remove(tmp); return -3; }
    if (replace_staged_file(tmp, path) != 0) return -4;
    return 0;
}

static int file_matches_sha256(const char *path, const uint8_t digest[32]) {
    uint8_t got[32]; uint64_t bytes = 0;
    return sha256_file_path(path, got, &bytes) == 0 && bytes > 0 &&
           memcmp(got, digest, sizeof(got)) == 0;
}

static int choose_generation_file(const char *target, const char *staged,
                                  const char *backup, const uint8_t digest[32],
                                  char *chosen, size_t chosen_cap) {
    const char *paths[3] = {target, staged, backup};
    for (size_t i = 0; i < 3; ++i) {
        if (file_matches_sha256(paths[i], digest)) {
            int n = snprintf(chosen, chosen_cap, "%s", paths[i]);
            return n < 0 || (size_t)n >= chosen_cap ? -1 : 0;
        }
    }
    return -1;
}

/* The manifest is the commit point. On startup, finish or roll back each file
   from a source whose SHA256 matches the still-committed generation. */
static int recover_training_generation(const char *path) {
    char manifest[900], weight_stage[900], weight_old[900];
    char opt_path[900], opt_stage[900], opt_old[900];
    if (path_with_suffix(manifest, sizeof(manifest), path, ".txn") != 0 ||
        path_with_suffix(weight_stage, sizeof(weight_stage), path, ".txn-new") != 0 ||
        path_with_suffix(weight_old, sizeof(weight_old), path, ".txn-old") != 0 ||
        path_with_suffix(opt_path, sizeof(opt_path), path, ".opt") != 0 ||
        path_with_suffix(opt_stage, sizeof(opt_stage), path, ".txn-new.opt") != 0 ||
        path_with_suffix(opt_old, sizeof(opt_old), path, ".txn-old.opt") != 0) return -1;

    ama10_training_manifest_t md;
    int manifest_rc = read_training_manifest_file(manifest, &md);
    if (manifest_rc != 0) {
        int had_manifest = path_exists_readable(manifest);
        /* Windows replacement may have moved the previous manifest aside just
           before a process crash. Restore the first valid saved commit record. */
        char rollback[940];
        int restored = 0;
        for (unsigned i = 0; i < 64; ++i) {
            int n = snprintf(rollback, sizeof(rollback), "%s.rollback.%u", manifest, i);
            if (n < 0 || (size_t)n >= sizeof(rollback)) return -1;
            if (read_training_manifest_file(rollback, &md) == 0) {
                if (rename(rollback, manifest) != 0) return -2;
                restored = 1;
                break;
            }
        }
        if (!restored) {
            if (path_exists_readable(weight_stage) || path_exists_readable(weight_old) ||
                path_exists_readable(opt_stage) || path_exists_readable(opt_old) || had_manifest) return -3;
            return 0;
        }
    }

    char weight_src[900], opt_src[900];
    if (choose_generation_file(path, weight_stage, weight_old, md.weight_sha256,
                               weight_src, sizeof(weight_src)) != 0) return -4;
    if (md.flags & 1u) {
        if (choose_generation_file(opt_path, opt_stage, opt_old, md.optimizer_sha256,
                                   opt_src, sizeof(opt_src)) != 0) return -5;
    }
    if (strcmp(weight_src, path) != 0) {
        (void)remove(path);
        if (rename(weight_src, path) != 0) return -6;
    }
    if (md.flags & 1u) {
        if (strcmp(opt_src, opt_path) != 0) {
            (void)remove(opt_path);
            if (rename(opt_src, opt_path) != 0) return -7;
        }
        if (!file_matches_sha256(path, md.weight_sha256) ||
            !file_matches_sha256(opt_path, md.optimizer_sha256)) return -8;
    } else {
        (void)remove(opt_path);
    }
    (void)remove(weight_stage); (void)remove(weight_old);
    (void)remove(opt_stage); (void)remove(opt_old);
    return 0;
}

static int ama10_unified_save_body(ama10_unified_t *m, const char *path) {
    if (!m || !path || !m->weights_valid || m->training_poisoned) return -1;
    if (!host_is_little_endian()) return -6;
    if (ama10_unified_path_is_protected_baseline(path)) {
        fprintf(stderr, "[CHECKPOINT] refusing to write protected baseline path: %s\n", path);
        return -5;
    }
    char tmp[900];
    if (path_with_suffix(tmp, sizeof(tmp), path, ".tmp") != 0) return -7;
    FILE *fp = fopen(tmp, "wb"); if (!fp) return -2;
    const ama10_unified_cfg_t *c = &m->cfg;
    const size_t V = (size_t)c->byte_vocab_size, D = (size_t)c->hidden_size;
    const size_t F = (size_t)c->ffn_dim, E = (size_t)c->num_experts;
    uint32_t schema_version = 3;

    int rc = 0;
    if (fwrite("AMJ1", 1, 4, fp) != 4 || write_u32le(fp, schema_version) != 0 ||
        write_u32le(fp, 0x01020304u) != 0 || write_amj_cfg_v2(fp, c) != 0 ||
        write_u32le(fp, (uint32_t)(int32_t)m->opt_step) != 0 ||
        write_u32le(fp, (uint32_t)(int32_t)m->value_stop_steps) != 0 ||
        write_u64le(fp, m->d_unique_bytes) != 0 || write_u64le(fp, m->d_seen_bytes) != 0 ||
        write_f32_array(fp, m->nedo_phi, 4) != 0 || write_f32_array(fp, m->value_stop_w, 4) != 0 ||
        write_f32_array(fp, m->policy_w, 16) != 0 || write_f32_array(fp, m->csm_state, 64) != 0 ||
        write_u32le(fp, m->jepa_v224_state ? 1u : 0u) != 0) rc = -1;

#define SAVE_BUF(buf, bytes) do { if (rc == 0 && save_ocl_buf(&m->ocl, fp, (buf), (bytes)) != 0) rc = -2; } while (0)
    SAVE_BUF(m->w_byte_emb, V * D * sizeof(float));
    SAVE_BUF(m->w_bos_core, D * sizeof(float));
    SAVE_BUF(m->w_slot_enc, (size_t)AMA10_MORPH_MAX * D * sizeof(float));
    SAVE_BUF(m->w_len_enc, (size_t)AMA10_MORPH_MAX * D * sizeof(float));
    SAVE_BUF(m->w_slot_dec, (size_t)AMA10_MORPH_MAX * D * sizeof(float));
    SAVE_BUF(m->w_pref_slot, (size_t)AMA10_MORPH_MAX * D * sizeof(float));
    SAVE_BUF(m->w_dec_ln, D * sizeof(float));
    SAVE_BUF(m->w_ln_f, D * sizeof(float));
    SAVE_BUF(m->w_core_ln, D * sizeof(float));
    SAVE_BUF(m->w_dec_gate, F * D * sizeof(uint16_t));
    SAVE_BUF(m->w_dec_up, F * D * sizeof(uint16_t));
    SAVE_BUF(m->w_dec_down, D * F * sizeof(uint16_t));
    for (int l = 0; l < c->num_layers && rc == 0; ++l) {
        ama10_uni_layer_t *ly = &m->layers[l];
        SAVE_BUF(ly->ln1_w, D * sizeof(float));
        SAVE_BUF(ly->ln2_w, D * sizeof(float));
        SAVE_BUF(ly->w_router, E * D * sizeof(float));
        SAVE_BUF(ly->jepa_wx, (size_t)AMA10_JEPA_CELL_NODES * D * sizeof(uint16_t));
        SAVE_BUF(ly->jepa_wo, D * (size_t)AMA10_JEPA_GRAPH_NODES * sizeof(uint16_t));
        SAVE_BUF(ly->jepa_wx_master, (size_t)AMA10_JEPA_CELL_NODES * D * sizeof(float));
        SAVE_BUF(ly->jepa_wo_master, D * (size_t)AMA10_JEPA_GRAPH_NODES * sizeof(float));
        SAVE_BUF(ly->w_gate, E * F * D * sizeof(uint16_t));
        SAVE_BUF(ly->w_up, E * F * D * sizeof(uint16_t));
        SAVE_BUF(ly->w_down, E * D * F * sizeof(uint16_t));
    }
    SAVE_BUF(m->jepa_core.gate_fast_raw, (size_t)c->num_layers * AMA10_JEPA_GRAPH_EDGES * sizeof(float));
    SAVE_BUF(m->jepa_core.gate_slow_raw, (size_t)c->num_layers * AMA10_JEPA_GRAPH_EDGES * sizeof(float));
    SAVE_BUF(m->jepa_core.threshold, (size_t)c->num_layers * AMA10_JEPA_GRAPH_NODES * sizeof(float));
#undef SAVE_BUF
    if (rc == 0 && m->jepa_v224_state) {
        for (size_t i = 0; i < AMA10_JEPA_V224_CKPT_TENSOR_COUNT && rc == 0; ++i) {
            const ama10_jepa_v224_tensor_state_t *tensor = &m->jepa_v224_state->tensors[i];
            size_t expected = ama10_jepa_v224_checkpoint_tensor_count((ama10_jepa_v224_tensor_id_t)i);
            if (!tensor->weight || tensor->count != expected) { rc = -2; break; }
            for (size_t j = 0; j < expected; ++j) if (!isfinite(tensor->weight[j])) { rc = -2; break; }
            if (rc == 0 &&
                write_f32_array(fp, tensor->weight, expected) != 0) rc = -2;
        }
    }
    if (fclose(fp) != 0 && rc == 0) rc = -3;
    if (rc != 0) { remove(tmp); return -3; }
    if (append_sha256_trailer(tmp, "ENDJ") != 0) { remove(tmp); return -3; }
    return replace_staged_file(tmp, path) == 0 ? 0 : -4;
}

int ama10_unified_save(ama10_unified_t *m, const char *path) {
    FILE *temporary_lock = NULL;
    char temporary_lock_path[1024];
    int must_release = 0, lock_rc, save_rc;
    if (!m || !path || !path[0]) return -1;
    lock_rc = generation_write_lock_enter(m, path, &temporary_lock,
        temporary_lock_path, sizeof(temporary_lock_path), &must_release);
    if (lock_rc != 0) return lock_rc;
    save_rc = ama10_unified_save_body(m, path);
    return generation_write_lock_leave(&temporary_lock, temporary_lock_path,
                                       must_release, save_rc);
}

static int ama10_unified_load_impl(ama10_unified_t *m, const char *path,
                                   int allow_generation_recovery) {
    if (!m || !path) return -1;
    m->weights_valid = 0;
    m->training_poisoned = 0;
    if (m->jepa_v224_state_owned && m->jepa_v224_state) {
        ama10_jepa_v224_checkpoint_state_free(m->jepa_v224_state);
        free(m->jepa_v224_state);
        m->jepa_v224_state = NULL;
        m->jepa_v224_state_owned = 0;
    } else if (m->jepa_v224_state) {
        clear_jepa_v224_state(m->jepa_v224_state);
    }
    memset(&m->train_resume, 0, sizeof(m->train_resume));
    m->checkpoint_boundary = 0;
    int recover_rc = allow_generation_recovery ? recover_training_generation(path) : 0;
    if (recover_rc != 0) {
        fprintf(stderr, "[CHECKPOINT] generation recovery failed rc=%d path=%s; refusing partial load.\n", recover_rc, path);
        return -7;
    }
    FILE *fp = fopen(path, "rb"); if (!fp) return -2;
    char magic[4]; ama10_unified_cfg_t fc;
    if (fread(magic, 1, sizeof(magic), fp) != sizeof(magic)) { fclose(fp); return -3; }
    int native = memcmp(magic, "AMJ1", 4) == 0;
    if (native && !host_is_little_endian()) { fclose(fp); return -3; }
    if (!native && memcmp(magic, "AMU4", 4) != 0) { fclose(fp); return -3; }
    uint32_t native_schema_version = 0;
    int qcps_present = 0;
    if (native) {
        uint32_t endian_marker = 0;
        if (verify_sha256_trailer(fp, "ENDJ", NULL) != 0 ||
            fread(magic, 1, sizeof(magic), fp) != sizeof(magic) ||
            read_u32le(fp, &native_schema_version) != 0 || read_u32le(fp, &endian_marker) != 0 ||
            (native_schema_version != 2 && native_schema_version != 3) ||
            endian_marker != 0x01020304u) { fclose(fp); return -3; }
    }
    if ((native ? read_amj_cfg_v2(fp, &fc) : (fread(&fc, sizeof(fc), 1, fp) == 1 ? 0 : -1)) != 0) { fclose(fp); return -3; }
    const ama10_unified_cfg_t *c = &m->cfg;
    if (fc.byte_vocab_size != c->byte_vocab_size || fc.hidden_size != c->hidden_size ||
        fc.num_layers != c->num_layers || fc.ffn_dim != c->ffn_dim || fc.num_experts != c->num_experts ||
        fc.num_heads != c->num_heads || fc.num_kv_heads != c->num_kv_heads || fc.head_dim != c->head_dim) {
        fclose(fp); return -4;
    }
    if (!native && (c->hidden_size != 768 || c->num_layers != 16 || c->num_heads != 12 ||
                    c->num_kv_heads != 4 || c->head_dim != 64)) {
        fclose(fp);
        fprintf(stderr, "[CHECKPOINT] CORE donor import requires production D768/L16/Hq12/Hk4/head64; got D%d/L%d/Hq%d/Hk%d/head%d\n",
                c->hidden_size, c->num_layers, c->num_heads, c->num_kv_heads, c->head_dim);
        return -4;
    }
    if (native) {
        uint32_t step_u = 0, value_step_u = 0;
        if (read_u32le(fp, &step_u) != 0 || read_u32le(fp, &value_step_u) != 0 ||
            read_u64le(fp, &m->d_unique_bytes) != 0 || read_u64le(fp, &m->d_seen_bytes) != 0 ||
            read_f32_array(fp, m->nedo_phi, 4) != 0 || read_f32_array(fp, m->value_stop_w, 4) != 0 ||
            read_f32_array(fp, m->policy_w, 16) != 0 || read_f32_array(fp, m->csm_state, 64) != 0) {
            fclose(fp); return -5;
        }
        m->opt_step = (int32_t)step_u;
        m->value_stop_steps = (int32_t)value_step_u;
        if (native_schema_version >= 3) {
            uint32_t has_qcps = 0;
            if (read_u32le(fp, &has_qcps) != 0 || has_qcps > 1u) {
                fclose(fp); return -5;
            }
            qcps_present = (int)has_qcps;
            if (qcps_present && ama10_unified_enable_jepa_v224_state(m) != 0) {
                fclose(fp); return -5;
            }
        }
    } else if (fread(&m->opt_step, sizeof(int), 1, fp) != 1 ||
               fread(&m->d_unique_bytes, sizeof(uint64_t), 1, fp) != 1 ||
               fread(&m->d_seen_bytes, sizeof(uint64_t), 1, fp) != 1 ||
               fread(m->nedo_phi, sizeof(float), 4, fp) != 4 ||
               fread(m->value_stop_w, sizeof(float), 4, fp) != 4 ||
               fread(m->policy_w, sizeof(float), 16, fp) != 16 ||
               fread(m->csm_state, sizeof(float), 64, fp) != 64) { fclose(fp); return -5; }

    size_t staged_bytes = calc_checkpoint_tensor_bytes(c, native, qcps_present);
    if (staged_bytes == 0) { fclose(fp); return -5; }
    uint8_t *staged_weights = (uint8_t *)malloc(staged_bytes);
    if (!staged_weights) { fclose(fp); return -5; }
    size_t staged_read = fread(staged_weights, 1, staged_bytes, fp);
    if (staged_read != staged_bytes) {
        fprintf(stderr, "[CHECKPOINT] short tensor payload read: expected=%zu read=%zu path=%s\n",
                staged_bytes, staged_read, path);
        free(staged_weights); fclose(fp); return -5;
    }
    if (native) {
        char trailer_magic[4]; uint8_t trailer_digest[32];
        if (fread(trailer_magic, 1, 4, fp) != 4 || memcmp(trailer_magic, "ENDJ", 4) != 0 ||
            fread(trailer_digest, 1, sizeof(trailer_digest), fp) != sizeof(trailer_digest) || fgetc(fp) != EOF) {
            free(staged_weights); fclose(fp); return -5;
        }
    } else if (fgetc(fp) != EOF) {
        fprintf(stderr, "[CHECKPOINT] unexpected trailing bytes after CORE tensor payload: %s\n", path);
        free(staged_weights); fclose(fp); return -5;
    }
    if (fclose(fp) != 0) { free(staged_weights); return -5; }
    const uint8_t *staged_cursor = staged_weights;
    size_t staged_remaining = staged_bytes;

    const size_t V = (size_t)c->byte_vocab_size, D = (size_t)c->hidden_size;
    const size_t F = (size_t)c->ffn_dim, E = (size_t)c->num_experts;
    const size_t KV = (size_t)(c->num_kv_heads * c->head_dim), Dh = (size_t)c->head_dim;
    const size_t BD = (size_t)AMA10_BDH_TOTAL;
    int rc = 0;
#define LOAD_BUF(buf, bytes) do { if (rc == 0 && load_ocl_buf_staged(&m->ocl, &staged_cursor, &staged_remaining, (buf), (bytes)) != 0) rc = -1; } while (0)
    LOAD_BUF(m->w_byte_emb, V * D * sizeof(float));
    LOAD_BUF(m->w_bos_core, D * sizeof(float));
    LOAD_BUF(m->w_slot_enc, (size_t)AMA10_MORPH_MAX * D * sizeof(float));
    LOAD_BUF(m->w_len_enc, (size_t)AMA10_MORPH_MAX * D * sizeof(float));
    LOAD_BUF(m->w_slot_dec, (size_t)AMA10_MORPH_MAX * D * sizeof(float));
    LOAD_BUF(m->w_pref_slot, (size_t)AMA10_MORPH_MAX * D * sizeof(float));
    LOAD_BUF(m->w_dec_ln, D * sizeof(float));
    LOAD_BUF(m->w_ln_f, D * sizeof(float));
    LOAD_BUF(m->w_core_ln, D * sizeof(float));
    LOAD_BUF(m->w_dec_gate, F * D * sizeof(uint16_t));
    LOAD_BUF(m->w_dec_up, F * D * sizeof(uint16_t));
    LOAD_BUF(m->w_dec_down, D * F * sizeof(uint16_t));
    for (int l = 0; l < c->num_layers && rc == 0; ++l) {
        ama10_uni_layer_t *ly = &m->layers[l];
        LOAD_BUF(ly->ln1_w, D * sizeof(float));
        LOAD_BUF(ly->ln2_w, D * sizeof(float));
        LOAD_BUF(ly->w_router, E * D * sizeof(float));
        if (native) {
            LOAD_BUF(ly->jepa_wx, (size_t)AMA10_JEPA_CELL_NODES * D * sizeof(uint16_t));
            LOAD_BUF(ly->jepa_wo, D * (size_t)AMA10_JEPA_GRAPH_NODES * sizeof(uint16_t));
            LOAD_BUF(ly->jepa_wx_master, (size_t)AMA10_JEPA_CELL_NODES * D * sizeof(float));
            LOAD_BUF(ly->jepa_wo_master, D * (size_t)AMA10_JEPA_GRAPH_NODES * sizeof(float));
        } else if (ly->is_gqa) {
            LOAD_BUF(ly->q_norm_w, Dh * sizeof(float));
            LOAD_BUF(ly->k_norm_w, Dh * sizeof(float));
            LOAD_BUF(ly->wq, D * D * sizeof(uint16_t));
            LOAD_BUF(ly->wk, KV * D * sizeof(uint16_t));
            LOAD_BUF(ly->wv, KV * D * sizeof(uint16_t));
            LOAD_BUF(ly->wo, D * D * sizeof(uint16_t));
        } else {
            LOAD_BUF(ly->a_bdh_lam, AMA10_BDH_HEADS * sizeof(float));
            LOAD_BUF(ly->b_bdh_thr, AMA10_BDH_HEADS * sizeof(float));
            LOAD_BUF(ly->w_bdh_x, BD * D * sizeof(uint16_t));
            LOAD_BUF(ly->w_bdh_v, BD * D * sizeof(uint16_t));
            LOAD_BUF(ly->w_bdh_g, BD * D * sizeof(uint16_t));
            LOAD_BUF(ly->w_bdh_o, D * BD * sizeof(uint16_t));
        }
        LOAD_BUF(ly->w_gate, E * F * D * sizeof(uint16_t));
        LOAD_BUF(ly->w_up, E * F * D * sizeof(uint16_t));
        LOAD_BUF(ly->w_down, E * D * F * sizeof(uint16_t));
    }
    if (native) {
        LOAD_BUF(m->jepa_core.gate_fast_raw, (size_t)c->num_layers * AMA10_JEPA_GRAPH_EDGES * sizeof(float));
        LOAD_BUF(m->jepa_core.gate_slow_raw, (size_t)c->num_layers * AMA10_JEPA_GRAPH_EDGES * sizeof(float));
        LOAD_BUF(m->jepa_core.threshold, (size_t)c->num_layers * AMA10_JEPA_GRAPH_NODES * sizeof(float));
        if (qcps_present && rc == 0) {
            for (size_t i = 0; i < AMA10_JEPA_V224_CKPT_TENSOR_COUNT && rc == 0; ++i) {
                ama10_jepa_v224_tensor_state_t *tensor = &m->jepa_v224_state->tensors[i];
                size_t count = ama10_jepa_v224_checkpoint_tensor_count((ama10_jepa_v224_tensor_id_t)i);
                size_t bytes = count * sizeof(float);
                if (!tensor->weight || tensor->count != count || bytes > staged_remaining) { rc = -1; break; }
                memcpy(tensor->weight, staged_cursor, bytes);
                for (size_t j = 0; j < count; ++j)
                    if (!isfinite(tensor->weight[j])) { rc = -1; break; }
                staged_cursor += bytes; staged_remaining -= bytes;
            }
        }
    }
#undef LOAD_BUF
    if (staged_remaining != 0) rc = -1;
    free(staged_weights);
    if (rc != 0) return -6;
    if (native) {
        m->jepa_migration_schema = 2;
    } else {
        int map_rc = map_core_temporal_to_jepa(m);
        if (map_rc != 0) return -7 + map_rc;
        m->jepa_migration_schema = 1;
    }
    if (ama10_ocl_h2d(&m->ocl, m->d_nedo_phi, 0, m->nedo_phi, 4 * sizeof(float)) != 0 ||
        ama10_ocl_finish(&m->ocl) != 0) {
        m->weights_valid = 0;
        fprintf(stderr, "[CHECKPOINT] final model-state upload/synchronization failed; loaded instance remains invalid.\n");
        return -8;
    }
    char manifest_path[900];
    if (path_with_suffix(manifest_path, sizeof(manifest_path), path, ".txn") == 0 &&
        path_exists_readable(manifest_path)) {
        ama10_training_manifest_t md;
        if (read_training_manifest_file(manifest_path, &md) != 0 || md.opt_step != (uint32_t)m->opt_step) {
            m->weights_valid = 0;
            fprintf(stderr, "[CHECKPOINT] manifest step does not match checkpoint header; refusing load.\n");
            return -9;
        }
    }
    m->weights_valid = 1;
    return 0;
}

int ama10_unified_load(ama10_unified_t *m, const char *path) {
    FILE *lock = NULL;
    char lock_path[1024];
    int rc, release_rc;
    if (!m || !generation_path_is_canonical_workspace_relative(path) ||
        generation_path_is_reserved_artifact(path)) return -1;
    if (model_owns_source_generation_lock(m, path)) return -9;
    if (model_owns_generation_lock(m, path)) return ama10_unified_load_impl(m, path, 1);
    if (ama10_unified_path_is_protected_baseline(path)) {
        if (generation_lock_path_exists(path)) return -7;
        return ama10_unified_load_impl(m, path, 0);
    }
    if (generation_lock_open_file(path, &lock, lock_path, sizeof(lock_path)) != 0) return -7;
    rc = ama10_unified_load_impl(m, path, 1);
    release_rc = generation_lock_close_file(&lock, lock_path);
    return rc == 0 && release_rc != 0 ? -8 : rc;
}

int ama10_unified_load_readonly(ama10_unified_t *m, const char *path) {
    FILE *lock = NULL;
    char lock_path[1024];
    int rc, release_rc;
    if (!m || !generation_path_is_canonical_workspace_relative(path) ||
        generation_path_is_reserved_artifact(path)) return -1;
    if (model_owns_generation_lock(m, path) ||
        model_owns_source_generation_lock(m, path))
        return ama10_unified_load_impl(m, path, 0);
    if (ama10_unified_path_is_protected_baseline(path)) {
        if (generation_lock_path_exists(path)) return -7;
        return ama10_unified_load_impl(m, path, 0);
    }
    if (generation_lock_open_file(path, &lock, lock_path, sizeof(lock_path)) != 0) return -7;
    rc = ama10_unified_load_impl(m, path, 0);
    release_rc = generation_lock_close_file(&lock, lock_path);
    return rc == 0 && release_rc != 0 ? -8 : rc;
}

typedef struct {
    char magic[4];
    uint32_t version;
    uint32_t flags;
    int32_t opt_step;
    uint64_t payload_bytes;
    uint8_t weight_sha256[32];
    uint8_t payload_sha256[32];
    uint8_t layout_sha256[32];
} ama10_opt9_header_t;

#define AMA10_OPT9_HEADER_BYTES 120u
#define AMA10_OPT9_VERSION_V5 5u
#define AMA10_OPT9_VERSION_V6 6u
#define AMA10_OPT9_VERSION_V7 7u
#define AMA10_OPT9_CURRENT_VERSION AMA10_OPT9_VERSION_V7

static int write_opt9_header(FILE *fp, const ama10_opt9_header_t *h) {
    return fwrite(h->magic, 1, 4, fp) == 4 && write_u32le(fp, h->version) == 0 &&
           write_u32le(fp, h->flags) == 0 && write_u32le(fp, (uint32_t)h->opt_step) == 0 &&
           write_u64le(fp, h->payload_bytes) == 0 &&
           fwrite(h->weight_sha256, 1, 32, fp) == 32 && fwrite(h->payload_sha256, 1, 32, fp) == 32 &&
           fwrite(h->layout_sha256, 1, 32, fp) == 32 ? 0 : -1;
}

static int read_opt9_header(FILE *fp, ama10_opt9_header_t *h) {
    uint32_t step = 0;
    if (fread(h->magic, 1, 4, fp) != 4 || read_u32le(fp, &h->version) != 0 ||
        read_u32le(fp, &h->flags) != 0 || read_u32le(fp, &step) != 0 ||
        read_u64le(fp, &h->payload_bytes) != 0 || fread(h->weight_sha256, 1, 32, fp) != 32 ||
        fread(h->payload_sha256, 1, 32, fp) != 32 || fread(h->layout_sha256, 1, 32, fp) != 32) return -1;
    h->opt_step = (int32_t)step;
    return 0;
}

static int sha256_file_range(const char *path, uint64_t offset, uint64_t length,
                             uint8_t digest[32]) {
    if (!path || !digest || offset > (uint64_t)LONG_MAX || length > (uint64_t)LONG_MAX - offset) return -1;
    FILE *fp = fopen(path, "rb");
    if (!fp) return -2;
    if (fseek(fp, (long)offset, SEEK_SET) != 0) { fclose(fp); return -3; }
    ama10_sha256_ctx_t ctx; ama10_sha256_init(&ctx);
    uint8_t buf[65536];
    uint64_t left = length;
    while (left) {
        size_t ask = left < sizeof(buf) ? (size_t)left : sizeof(buf);
        size_t got = fread(buf, 1, ask, fp);
        if (got != ask) { fclose(fp); return -4; }
        ama10_sha256_update(&ctx, buf, got);
        left -= (uint64_t)got;
    }
    if (fclose(fp) != 0) return -4;
    ama10_sha256_final(&ctx, digest);
    return 0;
}

static int checkpoint_header_cfg_step(const char *path, ama10_unified_cfg_t *out_cfg,
                                     int32_t *out_step) {
    if (!path || (!out_cfg && !out_step)) return -1;
    FILE *fp = fopen(path, "rb");
    if (!fp) return -2;
    char magic[4];
    if (fread(magic, 1, 4, fp) != 4) { fclose(fp); return -3; }
    int rc = -3;
    if (memcmp(magic, "AMJ1", 4) == 0) {
        uint32_t version = 0, endian = 0, step = 0;
        ama10_unified_cfg_t cfg;
        if (read_u32le(fp, &version) == 0 && read_u32le(fp, &endian) == 0 &&
            (version == 2 || version == 3) && endian == 0x01020304u && read_amj_cfg_v2(fp, &cfg) == 0 &&
            read_u32le(fp, &step) == 0) {
            if (out_cfg) *out_cfg = cfg;
            if (out_step) *out_step = (int32_t)step;
            rc = 0;
        }
    } else if (memcmp(magic, "AMU4", 4) == 0) {
        ama10_unified_cfg_t cfg; int step = 0;
        if (fread(&cfg, sizeof(cfg), 1, fp) == 1 && fread(&step, sizeof(step), 1, fp) == 1) {
            if (out_cfg) *out_cfg = cfg;
            if (out_step) *out_step = (int32_t)step;
            rc = 0;
        }
    }
    if (fclose(fp) != 0) rc = -3;
    return rc;
}

static int checkpoint_header_cfg(const char *path, ama10_unified_cfg_t *out_cfg) {
    return out_cfg ? checkpoint_header_cfg_step(path, out_cfg, NULL) : -1;
}

typedef struct {
    ama10_cl_mem_t *first;
    ama10_cl_mem_t *second;
    size_t count;
} ama10_adam_state_pair_t;

static int append_adam_pair(ama10_adam_state_pair_t *pairs, size_t cap, size_t *n,
                            ama10_cl_mem_t *first, ama10_cl_mem_t *second, size_t count) {
    if (!pairs || !n || *n >= cap || !first || !second || !*first || !*second || count == 0) return -1;
    pairs[*n].first = first; pairs[*n].second = second; pairs[*n].count = count; ++*n;
    return 0;
}

static int collect_adam_state_pairs(ama10_unified_t *m, ama10_adam_state_pair_t *pairs,
                                    size_t cap, size_t *out_n) {
    if (!m || !pairs || !out_n || !m->train_resources_active) return -1;
    size_t n = 0, D = (size_t)m->cfg.hidden_size, E = (size_t)m->cfg.num_experts;
    size_t V = (size_t)m->cfg.byte_vocab_size, M = (size_t)AMA10_MORPH_MAX;
#define ADD_PAIR(a,b,count) do { if (append_adam_pair(pairs, cap, &n, &(a), &(b), (count)) != 0) return -2; } while (0)
    ADD_PAIR(m->m_byte_emb, m->v_byte_emb, V * D);
    ADD_PAIR(m->m_bos_core, m->v_bos_core, D);
    ADD_PAIR(m->m_slot_enc, m->v_slot_enc, M * D);
    ADD_PAIR(m->m_len_enc, m->v_len_enc, M * D);
    ADD_PAIR(m->m_slot_dec, m->v_slot_dec, M * D);
    ADD_PAIR(m->m_pref_slot, m->v_pref_slot, M * D);
    ADD_PAIR(m->m_dec_ln, m->v_dec_ln, D);
    ADD_PAIR(m->m_ln_f, m->v_ln_f, D);
    ADD_PAIR(m->m_core_ln, m->v_core_ln, D);
    for (int l = 0; l < m->cfg.num_layers; ++l) {
        ama10_uni_layer_t *ly = &m->layers[l];
        ADD_PAIR(ly->m_ln1, ly->v_ln1, D);
        ADD_PAIR(ly->m_ln2, ly->v_ln2, D);
        ADD_PAIR(ly->m_w_router, ly->v_w_router, E * D);
        ADD_PAIR(ly->m_jepa_gate_fast, ly->v_jepa_gate_fast, AMA10_JEPA_GRAPH_EDGES);
        ADD_PAIR(ly->m_jepa_gate_slow, ly->v_jepa_gate_slow, AMA10_JEPA_GRAPH_EDGES);
        ADD_PAIR(ly->m_jepa_threshold, ly->v_jepa_threshold, AMA10_JEPA_GRAPH_NODES);
    }
#undef ADD_PAIR
    *out_n = n;
    return 0;
}

static uint64_t jepa_v224_tensor_elems(void) {
    uint64_t total = 0;
    for (size_t i = 0; i < AMA10_JEPA_V224_CKPT_TENSOR_COUNT; ++i)
        total += (uint64_t)ama10_jepa_v224_checkpoint_tensor_count((ama10_jepa_v224_tensor_id_t)i);
    return total;
}

static int optimizer_payload_size_v5(ama10_unified_t *m,
                                     const ama10_adam_state_pair_t *pairs,
                                     size_t pair_n, uint64_t *out_bytes) {
    if (!m || !out_bytes) return -1;
    uint64_t n = (uint64_t)m->total_core_bf16_elems * (uint64_t)(1 + (m->opt_host_qv ? 1 : 0));
    size_t blocks = (m->total_core_bf16_elems + 255ULL) / 256ULL;
    n += (uint64_t)blocks * sizeof(float) * (uint64_t)(1 + (m->opt_host_sv ? 1 : 0));
    for (size_t i = 0; i < pair_n; ++i) n += 2ULL * (uint64_t)pairs[i].count * sizeof(float);
    n += 2ULL * 4ULL * sizeof(float); /* value-stop Adam m/v */
    n += (uint64_t)AMA10_MAX_LAYERS * AMA10_MAX_EXPERTS * sizeof(uint32_t); /* expert step stamps */
    n += sizeof(uint32_t); /* value-stop Adam step */
    n += 140ULL; /* cursor/scheduler + current shard and ordered dataset-plan fingerprints */
    *out_bytes = n;
    return n > (uint64_t)SIZE_MAX ? -2 : 0;
}

static int optimizer_payload_size(ama10_unified_t *m, const ama10_adam_state_pair_t *pairs,
                                  size_t pair_n, uint64_t *out_bytes) {
    if (!m || !out_bytes) return -1;
    uint64_t n = 0;
    if (optimizer_payload_size_v5(m, pairs, pair_n, &n) != 0) return -1;
    n += 44ULL; /* v6 train-resume source binding, mode, and QCPS-presence word */
    if (m->jepa_v224_state) {
        uint64_t elems = jepa_v224_tensor_elems();
        if (elems > (UINT64_MAX - n - 196ULL) / (2ULL * sizeof(float))) return -2;
        n += elems * 2ULL * sizeof(float) + 196ULL;
    }
    *out_bytes = n;
    return n > (uint64_t)SIZE_MAX ? -2 : 0;
}

static int optimizer_payload_size_version(ama10_unified_t *m,
        const ama10_adam_state_pair_t *pairs, size_t pair_n, uint32_t version,
        uint64_t *out_bytes) {
    uint64_t n = 0;
    if (version == AMA10_OPT9_VERSION_V5)
        return optimizer_payload_size_v5(m, pairs, pair_n, out_bytes);
    if (version != AMA10_OPT9_VERSION_V6 && version != AMA10_OPT9_VERSION_V7)
        return -1;
    if (optimizer_payload_size(m, pairs, pair_n, &n) != 0) return -1;
    if (version == AMA10_OPT9_VERSION_V7) {
        if (n > UINT64_MAX - 32u) return -2;
        n += 32u;
    }
    *out_bytes = n;
    return n > (uint64_t)SIZE_MAX ? -2 : 0;
}

static void optimizer_hash_u32le(ama10_sha256_ctx_t *ctx, uint32_t value) {
    uint8_t bytes[4];
    for (unsigned i = 0; i < 4; ++i) bytes[i] = (uint8_t)(value >> (8u * i));
    ama10_sha256_update(ctx, bytes, sizeof(bytes));
}

static void optimizer_hash_f32le(ama10_sha256_ctx_t *ctx, float value) {
    uint32_t bits = 0;
    memcpy(&bits, &value, sizeof(bits));
    optimizer_hash_u32le(ctx, bits);
}

static void optimizer_layout_sha256_cfg_version(const ama10_unified_cfg_t *cfg,
                                                int has_qcps, uint32_t version,
                                                uint8_t digest[32]) {
    static const char layout_id_v5[] = "AMA10-OPT9-V5-MUON-Q8-ADAMW-F32-JEPA-EDGE-TRAIN-STATE";
    static const char layout_id_v6[] = "AMA10-OPT9-V6-MUON-Q8-ADAMW-F32-JEPA-QCPS-JOINT-STATE-SRCOPT32";
    static const char layout_id_v7[] = "AMA10-OPT9-V7-PARAMETER-STATE-CONTEXT-INDEPENDENT";
#ifndef AMA10_BUILD_FINGERPRINT
#define AMA10_BUILD_FINGERPRINT "AMA10-OMNI-CORE"
#define AMA10_BUILD_FINGERPRINT_IS_DEFAULT 1
#endif
    static const char build_id_legacy[] = AMA10_BUILD_FINGERPRINT;
    static const char build_id_joint[] = "AMA10-JEPA-QCPS-JOINT-CORE-SRCOPT-20261216";
    static const char build_id_current[] = "AMA10-OPT9-V7-RESUME-CONFIG-FINGERPRINT-1";
    uint8_t cfg_bytes[92];
    size_t off = 0;
    if (!cfg || !digest || (version != AMA10_OPT9_VERSION_V5 &&
            version != AMA10_OPT9_VERSION_V6 && version != AMA10_OPT9_VERSION_V7)) {
        if (digest) memset(digest, 0, 32);
        return;
    }
    const int32_t ints0[12] = {cfg->byte_vocab_size, cfg->hidden_size, cfg->num_layers,
        cfg->num_heads, cfg->num_kv_heads, cfg->head_dim, cfg->ffn_dim,
        cfg->num_experts, cfg->top_k_experts, cfg->max_byte_len,
        cfg->max_core_len, cfg->batch_size};
    const float floats[8] = {cfg->target_ratio, cfg->lambda_ratio, cfg->lambda_label,
        cfg->lambda_inv, cfg->lambda_val, cfg->lambda_mem, cfg->lambda_comp,
        cfg->label_dropout};
    const int32_t ints1[3] = {cfg->use_joint_a12, cfg->use_muon_opt, cfg->use_nedo_ctrl};
    ama10_sha256_ctx_t ctx; ama10_sha256_init(&ctx);
    if (version == AMA10_OPT9_VERSION_V7) {
        /* V7 fingerprints optimizer tensor layout and algorithm configuration,
           while runtime context lengths and batch capacity are validated by a
           separate resume-config digest in the payload. */
        const int32_t shape_ints[9] = {cfg->byte_vocab_size, cfg->hidden_size,
            cfg->num_layers, cfg->num_heads, cfg->num_kv_heads, cfg->head_dim,
            cfg->ffn_dim, cfg->num_experts, cfg->top_k_experts};
        ama10_sha256_update(&ctx, layout_id_v7, sizeof(layout_id_v7) - 1u);
        ama10_sha256_update(&ctx, build_id_current, sizeof(build_id_current) - 1u);
        for (size_t i = 0; i < 9; ++i)
            optimizer_hash_u32le(&ctx, (uint32_t)shape_ints[i]);
        for (size_t i = 0; i < 8; ++i) optimizer_hash_f32le(&ctx, floats[i]);
        for (size_t i = 0; i < 3; ++i) optimizer_hash_u32le(&ctx, (uint32_t)ints1[i]);
        optimizer_hash_u32le(&ctx, has_qcps ? 1u : 0u);
        ama10_sha256_final(&ctx, digest);
        return;
    }
    /* Keep the v5/v6 byte stream unchanged: existing OPT9 and ATX1 hashes
       remain valid when checked against the checkpoint's saved cfg. */
    for (size_t i = 0; i < 12; ++i) {
        uint32_t u = (uint32_t)ints0[i];
        for (unsigned b = 0; b < 4; ++b) cfg_bytes[off++] = (uint8_t)(u >> (8u * b));
    }
    for (size_t i = 0; i < 8; ++i) {
        uint32_t u = 0; memcpy(&u, &floats[i], sizeof(u));
        for (unsigned b = 0; b < 4; ++b) cfg_bytes[off++] = (uint8_t)(u >> (8u * b));
    }
    for (size_t i = 0; i < 3; ++i) {
        uint32_t u = (uint32_t)ints1[i];
        for (unsigned b = 0; b < 4; ++b) cfg_bytes[off++] = (uint8_t)(u >> (8u * b));
    }
    const char *layout_id = version == AMA10_OPT9_VERSION_V5 ? layout_id_v5 : layout_id_v6;
    const char *build_id = version == AMA10_OPT9_VERSION_V5 ? build_id_legacy : build_id_joint;
    ama10_sha256_update(&ctx, layout_id, strlen(layout_id));
    ama10_sha256_update(&ctx, build_id, strlen(build_id));
    ama10_sha256_update(&ctx, cfg_bytes, sizeof(cfg_bytes));
    if (version >= AMA10_OPT9_VERSION_V6) {
        uint32_t qcps_word = has_qcps ? 1u : 0u;
        ama10_sha256_update(&ctx, &qcps_word, sizeof(qcps_word));
    }
    ama10_sha256_final(&ctx, digest);
}

static void optimizer_layout_sha256_version(const ama10_unified_t *m, uint32_t version,
                                            uint8_t digest[32]) {
    if (!m) { if (digest) memset(digest, 0, 32); return; }
    optimizer_layout_sha256_cfg_version(&m->cfg, m->jepa_v224_state != NULL,
                                        version, digest);
}

static int optimizer_layout_sha256_matches_cfg(const ama10_unified_cfg_t *cfg,
        int has_qcps, uint32_t version, const uint8_t actual[32]) {
    uint8_t expected[32];
    if (!actual) return 0;
    optimizer_layout_sha256_cfg_version(cfg, has_qcps, version, expected);
    return memcmp(expected, actual, sizeof(expected)) == 0;
}

static void optimizer_layout_sha256(const ama10_unified_t *m, uint8_t digest[32]) {
    /* ATX1 v1 without an OPT9 sidecar predates layout-version tagging; keep
       its established v6 digest. Writers with OPT9 select hdr.version. */
    optimizer_layout_sha256_version(m, AMA10_OPT9_VERSION_V6, digest);
}

static int unified_bytes_all_zero(const uint8_t *p, size_t n);

static int optimizer_resume_config_validate(const ama10_unified_cfg_t *cfg,
                                           const ama10_train_resume_t *resume) {
    if (!cfg || !resume || (resume->valid != 0 && resume->valid != 1)) return -1;
    int source_hash_zero = 1;
    for (size_t i = 0; i < sizeof(resume->source_opt8_sha256); ++i)
        if (resume->source_opt8_sha256[i] != 0) source_hash_zero = 0;
    if (resume->source_opt8_binding > 2u ||
        (resume->source_opt8_binding == 0u && !source_hash_zero) ||
        (resume->source_opt8_binding != 0u && source_hash_zero)) return -1;
    if (!resume->valid) return 0;
    if ((resume->mode != AMA10_TRAIN_MODE_BYTE_STREAM &&
         resume->mode != AMA10_TRAIN_MODE_JEPA_V224 &&
         resume->mode != AMA10_TRAIN_MODE_JEPA_V224_TYPED_SFT) ||
        resume->run_step < 0 || resume->run_steps < resume->run_step ||
        resume->batch <= 0 || resume->seq <= 0 || resume->grad_accum <= 0 ||
        (resume->sft_mask != 0 && resume->sft_mask != 1) ||
        resume->eval_every < 0 || resume->save_every < 0 || resume->wsd_decay < 0 ||
        !isfinite(resume->peak_lr) || resume->peak_lr < 0.0f) return -1;
    if (resume->mode == AMA10_TRAIN_MODE_JEPA_V224_TYPED_SFT &&
        (resume->sft_mask != 1 || resume->cur_shard < 0 ||
         unified_bytes_all_zero(resume->shard_data_sha256, 32) ||
         unified_bytes_all_zero(resume->training_plan_sha256, 32))) return -1;
    /* cfg and the resume cursor describe different contracts. cfg is the
       saved model/runtime capacity; resume carries the committed training
       invocation. Bind both in the v7 digest, but let the training CLI compare
       resume.batch/seq against its requested run configuration. */
    return 0;
}

static void optimizer_resume_config_sha256(const ama10_unified_cfg_t *cfg,
                                           const ama10_train_resume_t *resume,
                                           uint8_t digest[32]) {
    static const char domain[] = "AMA10-OPT9-V7-TRAINING-RESUME-CONFIG";
    const int32_t ints0[12] = {cfg->byte_vocab_size, cfg->hidden_size, cfg->num_layers,
        cfg->num_heads, cfg->num_kv_heads, cfg->head_dim, cfg->ffn_dim,
        cfg->num_experts, cfg->top_k_experts, cfg->max_byte_len,
        cfg->max_core_len, cfg->batch_size};
    const float floats[8] = {cfg->target_ratio, cfg->lambda_ratio, cfg->lambda_label,
        cfg->lambda_inv, cfg->lambda_val, cfg->lambda_mem, cfg->lambda_comp,
        cfg->label_dropout};
    const int32_t ints1[3] = {cfg->use_joint_a12, cfg->use_muon_opt, cfg->use_nedo_ctrl};
    const int32_t resume_ints[10] = {resume->valid, resume->mode, resume->run_steps,
        resume->eval_every, resume->save_every, resume->wsd_decay, resume->batch,
        resume->seq, resume->grad_accum, resume->sft_mask};
    ama10_sha256_ctx_t ctx;
    ama10_sha256_init(&ctx);
    ama10_sha256_update(&ctx, domain, sizeof(domain) - 1u);
    for (size_t i = 0; i < 12; ++i)
        optimizer_hash_u32le(&ctx, (uint32_t)ints0[i]);
    for (size_t i = 0; i < 8; ++i) optimizer_hash_f32le(&ctx, floats[i]);
    for (size_t i = 0; i < 3; ++i)
        optimizer_hash_u32le(&ctx, (uint32_t)ints1[i]);
    for (size_t i = 0; i < 10; ++i)
        optimizer_hash_u32le(&ctx, (uint32_t)resume_ints[i]);
    optimizer_hash_f32le(&ctx, resume->peak_lr);
    ama10_sha256_update(&ctx, resume->shard_data_sha256,
                        sizeof(resume->shard_data_sha256));
    ama10_sha256_update(&ctx, resume->training_plan_sha256,
                        sizeof(resume->training_plan_sha256));
    optimizer_hash_u32le(&ctx, resume->source_opt8_binding);
    ama10_sha256_update(&ctx, resume->source_opt8_sha256,
                        sizeof(resume->source_opt8_sha256));
    ama10_sha256_final(&ctx, digest);
}

static void mem_put_u32le(uint8_t **p, uint32_t x) {
    (*p)[0]=(uint8_t)x; (*p)[1]=(uint8_t)(x>>8); (*p)[2]=(uint8_t)(x>>16); (*p)[3]=(uint8_t)(x>>24); *p += 4;
}
static void mem_put_u64le(uint8_t **p, uint64_t x) {
    for (unsigned i=0;i<8;++i) (*p)[i]=(uint8_t)(x>>(8u*i));
    *p += 8;
}
static void mem_put_f32le(uint8_t **p, float x) {
    uint32_t u=0; memcpy(&u,&x,4); mem_put_u32le(p,u);
}
static uint32_t mem_get_u32le(const uint8_t **p) {
    uint32_t x=(uint32_t)(*p)[0]|((uint32_t)(*p)[1]<<8)|((uint32_t)(*p)[2]<<16)|((uint32_t)(*p)[3]<<24); *p += 4; return x;
}
static uint64_t mem_get_u64le(const uint8_t **p) {
    uint64_t x=0; for(unsigned i=0;i<8;++i)x|=(uint64_t)(*p)[i]<<(8u*i); *p += 8; return x;
}
static float mem_get_f32le(const uint8_t **p) {
    uint32_t u=mem_get_u32le(p); float x=0.0f; memcpy(&x,&u,4); return x;
}

static int unified_bytes_all_zero(const uint8_t *p, size_t n) {
    if (!p) return 0;
    for (size_t i = 0; i < n; ++i) if (p[i] != 0) return 0;
    return 1;
}

static void pack_train_resume(uint8_t **p, const ama10_train_resume_t *s) {
    mem_put_u32le(p,(uint32_t)s->valid); mem_put_u32le(p,(uint32_t)s->mode);
    mem_put_u32le(p,(uint32_t)s->run_step); mem_put_u32le(p,(uint32_t)s->run_steps);
    mem_put_u32le(p,(uint32_t)s->eval_every); mem_put_u32le(p,(uint32_t)s->save_every); mem_put_u32le(p,(uint32_t)s->wsd_decay);
    mem_put_u32le(p,(uint32_t)s->batch); mem_put_u32le(p,(uint32_t)s->seq); mem_put_u32le(p,(uint32_t)s->grad_accum);
    mem_put_u32le(p,(uint32_t)s->sft_mask); mem_put_u32le(p,(uint32_t)s->cur_shard); mem_put_u32le(p,(uint32_t)s->stagnation_evals);
    mem_put_f32le(p,s->peak_lr); mem_put_f32le(p,s->lr_scale); mem_put_f32le(p,s->bpb_ema);
    mem_put_f32le(p,s->best_val_bpb); mem_put_f32le(p,s->last_saved_best); mem_put_u64le(p,s->byte_offset);
    memcpy(*p, s->shard_data_sha256, sizeof(s->shard_data_sha256)); *p += sizeof(s->shard_data_sha256);
    memcpy(*p, s->training_plan_sha256, sizeof(s->training_plan_sha256)); *p += sizeof(s->training_plan_sha256);
    mem_put_u32le(p, s->source_opt8_binding);
    memcpy(*p, s->source_opt8_sha256, sizeof(s->source_opt8_sha256)); *p += sizeof(s->source_opt8_sha256);
}
static void unpack_train_resume(const uint8_t **p, ama10_train_resume_t *s) {
    s->valid=(int32_t)mem_get_u32le(p); s->mode=(int32_t)mem_get_u32le(p);
    s->run_step=(int32_t)mem_get_u32le(p); s->run_steps=(int32_t)mem_get_u32le(p);
    s->eval_every=(int32_t)mem_get_u32le(p); s->save_every=(int32_t)mem_get_u32le(p); s->wsd_decay=(int32_t)mem_get_u32le(p);
    s->batch=(int32_t)mem_get_u32le(p); s->seq=(int32_t)mem_get_u32le(p); s->grad_accum=(int32_t)mem_get_u32le(p);
    s->sft_mask=(int32_t)mem_get_u32le(p); s->cur_shard=(int32_t)mem_get_u32le(p); s->stagnation_evals=(int32_t)mem_get_u32le(p);
    s->peak_lr=mem_get_f32le(p); s->lr_scale=mem_get_f32le(p); s->bpb_ema=mem_get_f32le(p);
    s->best_val_bpb=mem_get_f32le(p); s->last_saved_best=mem_get_f32le(p); s->byte_offset=mem_get_u64le(p);
    memcpy(s->shard_data_sha256, *p, sizeof(s->shard_data_sha256)); *p += sizeof(s->shard_data_sha256);
    memcpy(s->training_plan_sha256, *p, sizeof(s->training_plan_sha256)); *p += sizeof(s->training_plan_sha256);
    s->source_opt8_binding = mem_get_u32le(p);
    memcpy(s->source_opt8_sha256, *p, sizeof(s->source_opt8_sha256)); *p += sizeof(s->source_opt8_sha256);
}

static void unpack_train_resume_v5(const uint8_t **p, ama10_train_resume_t *s) {
    memset(s, 0, sizeof(*s));
    s->valid=(int32_t)mem_get_u32le(p); s->mode=s->valid ? AMA10_TRAIN_MODE_BYTE_STREAM : 0;
    s->run_step=(int32_t)mem_get_u32le(p); s->run_steps=(int32_t)mem_get_u32le(p);
    s->eval_every=(int32_t)mem_get_u32le(p); s->save_every=(int32_t)mem_get_u32le(p); s->wsd_decay=(int32_t)mem_get_u32le(p);
    s->batch=(int32_t)mem_get_u32le(p); s->seq=(int32_t)mem_get_u32le(p); s->grad_accum=(int32_t)mem_get_u32le(p);
    s->sft_mask=(int32_t)mem_get_u32le(p); s->cur_shard=(int32_t)mem_get_u32le(p); s->stagnation_evals=(int32_t)mem_get_u32le(p);
    s->peak_lr=mem_get_f32le(p); s->lr_scale=mem_get_f32le(p); s->bpb_ema=mem_get_f32le(p);
    s->best_val_bpb=mem_get_f32le(p); s->last_saved_best=mem_get_f32le(p); s->byte_offset=mem_get_u64le(p);
    memcpy(s->shard_data_sha256,*p,sizeof(s->shard_data_sha256)); *p += sizeof(s->shard_data_sha256);
    memcpy(s->training_plan_sha256,*p,sizeof(s->training_plan_sha256)); *p += sizeof(s->training_plan_sha256);
}

static void pack_jepa_v224_meta(uint8_t **p,
                                const ama10_jepa_v224_checkpoint_state_t *s) {
    mem_put_u32le(p, s->query_schema_version);
    mem_put_u32le(p, s->objective_schema_version);
    mem_put_u32le(p, s->pair_filter_version);
    mem_put_u32le(p, s->reserved);
    mem_put_u64le(p, s->optimizer_step);
    mem_put_u64le(p, s->sampler_epoch);
    mem_put_u64le(p, s->next_train_record);
    mem_put_u64le(p, s->train_record_count);
    mem_put_u64le(p, s->sampler_seed);
    mem_put_u64le(p, s->sampler_rng_state);
    memcpy(*p, s->source_core_sha256, 32); *p += 32;
    memcpy(*p, s->source_vision_sha256, 32); *p += 32;
    memcpy(*p, s->v224_pack_sha256, 32); *p += 32;
    memcpy(*p, s->pair_filter_sha256, 32); *p += 32;
    mem_put_u32le(p, (uint32_t)(s->sources_bound != 0));
}

static void unpack_jepa_v224_meta(const uint8_t **p,
                                  ama10_jepa_v224_checkpoint_state_t *s) {
    s->query_schema_version = mem_get_u32le(p);
    s->objective_schema_version = mem_get_u32le(p);
    s->pair_filter_version = mem_get_u32le(p);
    s->reserved = mem_get_u32le(p);
    s->optimizer_step = mem_get_u64le(p);
    s->sampler_epoch = mem_get_u64le(p);
    s->next_train_record = mem_get_u64le(p);
    s->train_record_count = mem_get_u64le(p);
    s->sampler_seed = mem_get_u64le(p);
    s->sampler_rng_state = mem_get_u64le(p);
    memcpy(s->source_core_sha256, *p, 32); *p += 32;
    memcpy(s->source_vision_sha256, *p, 32); *p += 32;
    memcpy(s->v224_pack_sha256, *p, 32); *p += 32;
    memcpy(s->pair_filter_sha256, *p, 32); *p += 32;
    s->sources_bound = (int)mem_get_u32le(p);
}

static int build_optimizer_payload(ama10_unified_t *m, const ama10_adam_state_pair_t *pairs,
                                   size_t pair_n, uint32_t version,
                                   uint8_t *payload, size_t payload_size) {
    uint64_t expected = 0;
    if (!m || !payload || !host_is_little_endian() ||
        optimizer_payload_size_version(m, pairs, pair_n, version, &expected) != 0 ||
        expected != payload_size ||
        (version != AMA10_OPT9_VERSION_V6 && version != AMA10_OPT9_VERSION_V7) ||
        (version == AMA10_OPT9_VERSION_V7 &&
         optimizer_resume_config_validate(&m->cfg, &m->train_resume) != 0)) return -1;
    uint8_t *p = payload;
    memcpy(p, m->opt_host_qm, m->total_core_bf16_elems); p += m->total_core_bf16_elems;
    if (m->opt_host_qv) { memcpy(p, m->opt_host_qv, m->total_core_bf16_elems); p += m->total_core_bf16_elems; }
    size_t blocks=(m->total_core_bf16_elems+255ULL)/256ULL;
    memcpy(p,m->opt_host_sm,blocks*sizeof(float)); p+=blocks*sizeof(float);
    if(m->opt_host_sv){memcpy(p,m->opt_host_sv,blocks*sizeof(float));p+=blocks*sizeof(float);}
    for(size_t i=0;i<pair_n;++i){
        size_t bytes=pairs[i].count*sizeof(float);
        if (ama10_ocl_d2h(&m->ocl, p, *pairs[i].first, 0, bytes) != 0) return -2;
        p += bytes;
        if (ama10_ocl_d2h(&m->ocl, p, *pairs[i].second, 0, bytes) != 0) return -2;
        p += bytes;
    }
    memcpy(p,m->value_stop_m,sizeof(m->value_stop_m));p+=sizeof(m->value_stop_m);
    memcpy(p,m->value_stop_v,sizeof(m->value_stop_v));p+=sizeof(m->value_stop_v);
    memcpy(p,m->expert_last_step,sizeof(m->expert_last_step));p+=sizeof(m->expert_last_step);
    mem_put_u32le(&p,(uint32_t)m->value_stop_steps);
    pack_train_resume(&p,&m->train_resume);
    mem_put_u32le(&p, m->jepa_v224_state ? 1u : 0u);
    if (m->jepa_v224_state) {
        pack_jepa_v224_meta(&p, m->jepa_v224_state);
        for (size_t i = 0; i < AMA10_JEPA_V224_CKPT_TENSOR_COUNT; ++i) {
            const ama10_jepa_v224_tensor_state_t *tensor = &m->jepa_v224_state->tensors[i];
            size_t count = ama10_jepa_v224_checkpoint_tensor_count((ama10_jepa_v224_tensor_id_t)i);
            if (!tensor->adam_m || !tensor->adam_v || tensor->count != count) return -4;
            memcpy(p, tensor->adam_m, count * sizeof(float)); p += count * sizeof(float);
            memcpy(p, tensor->adam_v, count * sizeof(float)); p += count * sizeof(float);
        }
    }
    if (version == AMA10_OPT9_VERSION_V7) {
        uint8_t resume_config_sha256[32];
        optimizer_resume_config_sha256(&m->cfg, &m->train_resume,
                                       resume_config_sha256);
        memcpy(p, resume_config_sha256, sizeof(resume_config_sha256));
        p += sizeof(resume_config_sha256);
    }
    return (size_t)(p-payload)==payload_size?0:-3;
}

static int restore_optimizer_payload(ama10_unified_t *m, const ama10_adam_state_pair_t *pairs,
                                     size_t pair_n, const uint8_t *payload, size_t payload_size,
                                     uint32_t version,
                                     const ama10_unified_cfg_t *saved_cfg) {
    uint64_t expected=0;
    if (!m || !payload || !host_is_little_endian() ||
        optimizer_payload_size_version(m, pairs, pair_n, version, &expected) != 0 ||
        expected!=payload_size) return -1;
    const uint8_t *p=payload;
    const uint8_t *q_m = p; p += m->total_core_bf16_elems;
    const uint8_t *q_v = NULL;
    if (m->opt_host_qv) { q_v = p; p += m->total_core_bf16_elems; }
    size_t blocks=(m->total_core_bf16_elems+255ULL)/256ULL;
    const uint8_t *scale_m = p; p += blocks * sizeof(float);
    const uint8_t *scale_v = NULL;
    if (m->opt_host_sv) { scale_v = p; p += blocks * sizeof(float); }

    ama10_cl_mem_t staged[9 + AMA10_MAX_LAYERS * 6][2];
    memset(staged, 0, sizeof(staged));
    ama10_cl_mem_t staged_qm = NULL, staged_sm = NULL;
    size_t staged_qm_bytes = 0, staged_sm_bytes = 0;
    int rc = 0;
    for (size_t i = 0; i < pair_n && rc == 0; ++i) {
        size_t bytes = pairs[i].count * sizeof(float);
        staged[i][0] = ama10_ocl_alloc(&m->ocl, bytes);
        staged[i][1] = ama10_ocl_alloc(&m->ocl, bytes);
        if (!staged[i][0] || !staged[i][1] ||
            ama10_ocl_h2d(&m->ocl, staged[i][0], 0, p, bytes) != 0) { rc = -2; break; }
        p += bytes;
        if (ama10_ocl_h2d(&m->ocl, staged[i][1], 0, p, bytes) != 0) { rc = -2; break; }
        p += bytes;
    }

    float value_m[4] = {0}, value_v[4] = {0};
    uint32_t expert_steps[AMA10_MAX_LAYERS][AMA10_MAX_EXPERTS];
    int32_t value_steps = 0;
    ama10_train_resume_t train_resume;
    ama10_jepa_v224_checkpoint_state_t qcps_meta;
    const uint8_t *qcps_m[AMA10_JEPA_V224_CKPT_TENSOR_COUNT] = {0};
    const uint8_t *qcps_v[AMA10_JEPA_V224_CKPT_TENSOR_COUNT] = {0};
    int has_qcps = 0;
    memset(&qcps_meta, 0, sizeof(qcps_meta));
    if (rc == 0) {
        memcpy(value_m, p, sizeof(value_m)); p += sizeof(value_m);
        memcpy(value_v, p, sizeof(value_v)); p += sizeof(value_v);
        memcpy(expert_steps, p, sizeof(expert_steps)); p += sizeof(expert_steps);
        value_steps = (int32_t)mem_get_u32le(&p);
        if (version == 5) unpack_train_resume_v5(&p, &train_resume);
        else unpack_train_resume(&p, &train_resume);
        if (version >= 6) {
            has_qcps = (int)mem_get_u32le(&p);
            if (has_qcps < 0 || has_qcps > 1 || has_qcps != (m->jepa_v224_state ? 1 : 0)) rc = -3;
            if (rc == 0 && has_qcps) {
                unpack_jepa_v224_meta(&p, &qcps_meta);
                for (size_t i = 0; i < AMA10_JEPA_V224_CKPT_TENSOR_COUNT && rc == 0; ++i) {
                    size_t count = ama10_jepa_v224_checkpoint_tensor_count((ama10_jepa_v224_tensor_id_t)i);
                    size_t bytes = count * sizeof(float);
                    qcps_m[i] = p; p += bytes;
                    qcps_v[i] = p; p += bytes;
                    for (size_t j = 0; j < count; ++j) {
                        float vm = 0.0f, vv = 0.0f;
                        memcpy(&vm, qcps_m[i] + j * sizeof(float), sizeof(float));
                        memcpy(&vv, qcps_v[i] + j * sizeof(float), sizeof(float));
                        if (!isfinite(vm) || !isfinite(vv) || vv < 0.0f) { rc = -3; break; }
                    }
                }
                if (qcps_meta.sources_bound != 0 && qcps_meta.sources_bound != 1) rc = -3;
                if (qcps_meta.next_train_record > qcps_meta.train_record_count) rc = -3;
                if (qcps_meta.optimizer_step > (uint64_t)m->opt_step + 1ULL) rc = -3;
                if (qcps_meta.sources_bound &&
                    (qcps_meta.query_schema_version != AMA10_JEPA_QUERY_SCHEMA_VERSION ||
                     qcps_meta.objective_schema_version != AMA10_JEPA_V224_OBJECTIVE_SCHEMA_VERSION ||
                     qcps_meta.pair_filter_version == 0 || qcps_meta.train_record_count == 0)) rc = -3;
            }
        } else if (m->jepa_v224_state) {
            /* OPT9 v5 cannot bind QCPS moments to a QCPS-bearing weight file. */
            rc = -3;
        }
        if (train_resume.source_opt8_binding > 2u ||
            (train_resume.source_opt8_binding == 0u &&
             !unified_bytes_all_zero(train_resume.source_opt8_sha256, 32)) ||
            (train_resume.source_opt8_binding != 0u &&
             unified_bytes_all_zero(train_resume.source_opt8_sha256, 32))) rc = -3;
        if (train_resume.mode != 0 && train_resume.mode != AMA10_TRAIN_MODE_BYTE_STREAM &&
            train_resume.mode != AMA10_TRAIN_MODE_JEPA_V224 &&
            train_resume.mode != AMA10_TRAIN_MODE_JEPA_V224_TYPED_SFT) rc = -3;
        if (version >= 6 &&
            (train_resume.mode == AMA10_TRAIN_MODE_JEPA_V224 ||
             train_resume.mode == AMA10_TRAIN_MODE_JEPA_V224_TYPED_SFT) &&
            (train_resume.run_step < 0 || !has_qcps ||
             qcps_meta.optimizer_step != (uint64_t)train_resume.run_step)) rc = -3;
        if (version >= 6 && train_resume.mode == AMA10_TRAIN_MODE_JEPA_V224 &&
            (!has_qcps || train_resume.byte_offset != qcps_meta.next_train_record ||
             memcmp(train_resume.shard_data_sha256, qcps_meta.v224_pack_sha256, 32) != 0 ||
             memcmp(train_resume.training_plan_sha256, qcps_meta.pair_filter_sha256, 32) != 0)) rc = -3;
        if (version == AMA10_OPT9_VERSION_V7) {
            uint8_t expected_resume_config_sha256[32];
            if (!saved_cfg || optimizer_resume_config_validate(saved_cfg, &train_resume) != 0 ||
                (size_t)(p - payload) > payload_size || payload_size - (size_t)(p - payload) != 32u) {
                rc = -3;
            } else {
                optimizer_resume_config_sha256(saved_cfg, &train_resume,
                                               expected_resume_config_sha256);
                if (memcmp(expected_resume_config_sha256, p,
                           sizeof(expected_resume_config_sha256)) != 0) rc = -3;
                p += sizeof(expected_resume_config_sha256);
            }
        }
        if ((size_t)(p - payload) != payload_size) rc = -3;
    }

    if (rc == 0 && m->d_opt_qm_gpu && m->d_opt_sm_gpu && m->opt_gpu_elems > 0) {
        size_t gnb = (m->opt_gpu_elems + 255ULL) / 256ULL;
        staged_qm_bytes = m->opt_gpu_elems;
        staged_sm_bytes = gnb * sizeof(float);
        staged_qm = ama10_ocl_alloc(&m->ocl, staged_qm_bytes);
        staged_sm = ama10_ocl_alloc(&m->ocl, staged_sm_bytes);
        if (!staged_qm || !staged_sm ||
            ama10_ocl_h2d(&m->ocl, staged_qm, 0, q_m, staged_qm_bytes) != 0 ||
            ama10_ocl_h2d(&m->ocl, staged_sm, 0, scale_m, staged_sm_bytes) != 0) rc = -2;
    }
    if (m->ocl.initialized && ama10_ocl_finish(&m->ocl) != 0) rc = -4;
    if (rc != 0) {
        for (size_t i = 0; i < pair_n; ++i) {
            if (staged[i][0]) ama10_ocl_free(&m->ocl, &staged[i][0], pairs[i].count * sizeof(float));
            if (staged[i][1]) ama10_ocl_free(&m->ocl, &staged[i][1], pairs[i].count * sizeof(float));
        }
        if (staged_qm) ama10_ocl_free(&m->ocl, &staged_qm, staged_qm_bytes);
        if (staged_sm) ama10_ocl_free(&m->ocl, &staged_sm, staged_sm_bytes);
        return rc;
    }

    memcpy(m->opt_host_qm, q_m, m->total_core_bf16_elems);
    if (m->opt_host_qv) memcpy(m->opt_host_qv, q_v, m->total_core_bf16_elems);
    memcpy(m->opt_host_sm, scale_m, blocks * sizeof(float));
    if (m->opt_host_sv) memcpy(m->opt_host_sv, scale_v, blocks * sizeof(float));
    memcpy(m->value_stop_m, value_m, sizeof(value_m));
    memcpy(m->value_stop_v, value_v, sizeof(value_v));
    memcpy(m->expert_last_step, expert_steps, sizeof(expert_steps));
    m->value_stop_steps = value_steps;
    m->train_resume = train_resume;
    if (has_qcps && m->jepa_v224_state) {
        for (size_t i = 0; i < AMA10_JEPA_V224_CKPT_TENSOR_COUNT; ++i) {
            size_t count = ama10_jepa_v224_checkpoint_tensor_count((ama10_jepa_v224_tensor_id_t)i);
            memcpy(m->jepa_v224_state->tensors[i].adam_m, qcps_m[i], count * sizeof(float));
            memcpy(m->jepa_v224_state->tensors[i].adam_v, qcps_v[i], count * sizeof(float));
        }
        m->jepa_v224_state->query_schema_version = qcps_meta.query_schema_version;
        m->jepa_v224_state->objective_schema_version = qcps_meta.objective_schema_version;
        m->jepa_v224_state->pair_filter_version = qcps_meta.pair_filter_version;
        m->jepa_v224_state->reserved = qcps_meta.reserved;
        m->jepa_v224_state->optimizer_step = qcps_meta.optimizer_step;
        m->jepa_v224_state->sampler_epoch = qcps_meta.sampler_epoch;
        m->jepa_v224_state->next_train_record = qcps_meta.next_train_record;
        m->jepa_v224_state->train_record_count = qcps_meta.train_record_count;
        m->jepa_v224_state->sampler_seed = qcps_meta.sampler_seed;
        m->jepa_v224_state->sampler_rng_state = qcps_meta.sampler_rng_state;
        memcpy(m->jepa_v224_state->source_core_sha256, qcps_meta.source_core_sha256, 32);
        memcpy(m->jepa_v224_state->source_vision_sha256, qcps_meta.source_vision_sha256, 32);
        memcpy(m->jepa_v224_state->v224_pack_sha256, qcps_meta.v224_pack_sha256, 32);
        memcpy(m->jepa_v224_state->pair_filter_sha256, qcps_meta.pair_filter_sha256, 32);
        m->jepa_v224_state->sources_bound = qcps_meta.sources_bound;
    }
    for (size_t i = 0; i < pair_n; ++i) {
        ama10_cl_mem_t old_first = *pairs[i].first, old_second = *pairs[i].second;
        *pairs[i].first = staged[i][0]; *pairs[i].second = staged[i][1];
        staged[i][0] = NULL; staged[i][1] = NULL;
        ama10_ocl_free(&m->ocl, &old_first, pairs[i].count * sizeof(float));
        ama10_ocl_free(&m->ocl, &old_second, pairs[i].count * sizeof(float));
    }
    if (staged_qm && staged_sm) {
        size_t old_qm_bytes = m->opt_gpu_elems;
        size_t old_sm_bytes = ((m->opt_gpu_elems + 255ULL) / 256ULL) * sizeof(float);
        ama10_cl_mem_t old_qm = m->d_opt_qm_gpu, old_sm = m->d_opt_sm_gpu;
        m->d_opt_qm_gpu = staged_qm; m->d_opt_sm_gpu = staged_sm;
        staged_qm = NULL; staged_sm = NULL;
        ama10_ocl_free(&m->ocl, &old_qm, old_qm_bytes);
        ama10_ocl_free(&m->ocl, &old_sm, old_sm_bytes);
    }
    return 0;
}

int ama10_unified_jepa_opt_codec_self_test(void) {
    ama10_unified_t source, restored;
    ama10_jepa_v224_checkpoint_state_t source_state, restored_state;
    ama10_unified_cfg_t runtime_cfg, altered_saved_cfg;
    int8_t dummy_qm = 0;
    float dummy_scale = 0.0f;
    uint8_t *payload = NULL, *payload_v7 = NULL;
    uint64_t payload_bytes = 0, legacy_bytes = 0, payload_v7_bytes = 0;
    uint8_t layout_v5[32], layout_v6[32], layout_v6_runtime[32];
    uint8_t layout_v7[32], layout_v7_runtime[32], resume_sha[32], altered_resume_sha[32];
    int source_ready = 0, restored_ready = 0, rc = -1;
    memset(&source, 0, sizeof(source));
    memset(&restored, 0, sizeof(restored));
    memset(&source_state, 0, sizeof(source_state));
    memset(&restored_state, 0, sizeof(restored_state));
    source.opt_host_qm = &dummy_qm;
    source.opt_host_sm = &dummy_scale;
    source.jepa_v224_state = &source_state;
    source.opt_step = 100;
    source.cfg.byte_vocab_size = 256;
    source.cfg.hidden_size = 768;
    source.cfg.num_layers = 16;
    source.cfg.num_heads = 12;
    source.cfg.num_kv_heads = 4;
    source.cfg.head_dim = 64;
    source.cfg.ffn_dim = 2048;
    source.cfg.num_experts = 16;
    source.cfg.top_k_experts = 2;
    source.cfg.max_byte_len = 128;
    source.cfg.max_core_len = 128;
    source.cfg.batch_size = 1;
    source.cfg.target_ratio = 0.5f;
    source.cfg.lambda_ratio = 0.25f;
    source.cfg.lambda_label = 0.125f;
    source.cfg.lambda_inv = 0.0625f;
    source.cfg.lambda_val = 0.03125f;
    source.cfg.lambda_mem = 0.015625f;
    source.cfg.lambda_comp = 0.0078125f;
    source.cfg.label_dropout = 0.00390625f;
    source.cfg.use_joint_a12 = 1;
    source.cfg.use_muon_opt = 0;
    source.cfg.use_nedo_ctrl = 1;
    source.train_resume.valid = 1;
    source.train_resume.mode = AMA10_TRAIN_MODE_JEPA_V224;
    source.train_resume.run_step = 3;
    source.train_resume.run_steps = 17;
    source.train_resume.seq = 128;
    source.train_resume.batch = 1;
    source.train_resume.grad_accum = 1;
    source.train_resume.peak_lr = 0.0001f;
    source_ready = ama10_jepa_v224_checkpoint_state_init(&source_state) == 0;
    if (!source_ready) goto done;
    runtime_cfg = source.cfg;
    runtime_cfg.max_byte_len = 512;
    runtime_cfg.max_core_len = 512;
    runtime_cfg.batch_size = 2;
    optimizer_layout_sha256_cfg_version(&source.cfg, 1, AMA10_OPT9_VERSION_V5, layout_v5);
    optimizer_layout_sha256_cfg_version(&source.cfg, 1, AMA10_OPT9_VERSION_V6, layout_v6);
    optimizer_layout_sha256_cfg_version(&runtime_cfg, 1, AMA10_OPT9_VERSION_V6,
                                        layout_v6_runtime);
    optimizer_layout_sha256_cfg_version(&source.cfg, 1, AMA10_OPT9_VERSION_V7, layout_v7);
    optimizer_layout_sha256_cfg_version(&runtime_cfg, 1, AMA10_OPT9_VERSION_V7,
                                        layout_v7_runtime);
    if (!optimizer_layout_sha256_matches_cfg(&source.cfg, 1, AMA10_OPT9_VERSION_V5,
            layout_v5) ||
        !optimizer_layout_sha256_matches_cfg(&source.cfg, 1, AMA10_OPT9_VERSION_V6,
            layout_v6) ||
        optimizer_layout_sha256_matches_cfg(&runtime_cfg, 1, AMA10_OPT9_VERSION_V6,
            layout_v6) || memcmp(layout_v7, layout_v7_runtime, 32) != 0 ||
        !optimizer_layout_sha256_matches_cfg(&runtime_cfg, 1, AMA10_OPT9_VERSION_V7,
            layout_v7) ||
        optimizer_resume_config_validate(&source.cfg, &source.train_resume) != 0) goto done;
    {
        static const uint8_t golden_v5[32] = {
            0x45,0x55,0xD2,0xD6,0x87,0x58,0x0E,0xFB,
            0x43,0x14,0x35,0x18,0xAD,0x49,0x9E,0x8A,
            0xCC,0x58,0x65,0xC5,0x28,0xD0,0x92,0x3A,
            0x58,0x01,0xC0,0xA2,0x81,0x5C,0xC8,0x48
        };
        static const uint8_t golden_v6[32] = {
            0x9D,0x7A,0x87,0x59,0x76,0x0D,0x37,0x28,
            0xCF,0x17,0xAE,0x04,0x92,0x7D,0x10,0x5C,
            0xFB,0xEB,0xF5,0xCD,0xEF,0x99,0x51,0x6F,
            0x27,0x95,0x48,0x73,0x92,0x12,0xE7,0xE8
        };
#ifdef AMA10_BUILD_FINGERPRINT_IS_DEFAULT
        if (memcmp(layout_v5, golden_v5, sizeof(golden_v5)) != 0) goto done;
#else
        (void)golden_v5;
#endif
        if (host_is_little_endian() &&
            memcmp(layout_v6, golden_v6, sizeof(golden_v6)) != 0) goto done;
    }
    memcpy(altered_resume_sha, layout_v6, sizeof(altered_resume_sha));
    altered_resume_sha[0] ^= 0x80u;
    if (optimizer_layout_sha256_matches_cfg(&source.cfg, 1, AMA10_OPT9_VERSION_V6,
            altered_resume_sha)) goto done;
    memcpy(altered_resume_sha, layout_v7, sizeof(altered_resume_sha));
    altered_resume_sha[31] ^= 0x01u;
    if (optimizer_layout_sha256_matches_cfg(&source.cfg, 1, AMA10_OPT9_VERSION_V7,
            altered_resume_sha)) goto done;
    optimizer_resume_config_sha256(&source.cfg, &source.train_resume, resume_sha);
    optimizer_resume_config_sha256(&runtime_cfg, &source.train_resume, altered_resume_sha);
    if (memcmp(resume_sha, altered_resume_sha, sizeof(resume_sha)) == 0) goto done;
    altered_saved_cfg = source.cfg;
    altered_saved_cfg.max_core_len++;
    optimizer_resume_config_sha256(&altered_saved_cfg, &source.train_resume,
                                   altered_resume_sha);
    if (memcmp(resume_sha, altered_resume_sha, sizeof(resume_sha)) == 0) goto done;
    source_state.query_schema_version = AMA10_JEPA_QUERY_SCHEMA_VERSION;
    source_state.objective_schema_version = AMA10_JEPA_V224_OBJECTIVE_SCHEMA_VERSION;
    source_state.pair_filter_version = AMA10_JEPA_V224_CAPTION_FILTER_VERSION;
    source_state.optimizer_step = 3;
    source_state.sampler_epoch = 4;
    source_state.next_train_record = 257;
    source_state.train_record_count = 12000;
    source_state.sampler_seed = 0x20261216ULL;
    source_state.sampler_rng_state = 0x7f01ULL;
    source_state.sources_bound = 1;
    source.train_resume.source_opt8_binding = 2u;
    for (size_t h = 0; h < 32; ++h) {
        source_state.source_core_sha256[h] = (uint8_t)(h + 1u);
        source_state.source_vision_sha256[h] = (uint8_t)(h + 33u);
        source_state.v224_pack_sha256[h] = (uint8_t)(h + 65u);
        source_state.pair_filter_sha256[h] = (uint8_t)(h + 97u);
        source.train_resume.source_opt8_sha256[h] = (uint8_t)(h + 129u);
    }
    /* A JEPA checkpoint binds its pair cursor and immutable source/plan hashes
       in both the resume record and QCPS metadata. */
    source.train_resume.byte_offset = source_state.next_train_record;
    memcpy(source.train_resume.shard_data_sha256, source_state.v224_pack_sha256, 32);
    memcpy(source.train_resume.training_plan_sha256, source_state.pair_filter_sha256, 32);
    for (size_t i = 0; i < AMA10_JEPA_V224_CKPT_TENSOR_COUNT; ++i) {
        ama10_jepa_v224_tensor_state_t *tensor = &source_state.tensors[i];
        for (size_t j = 0; j < tensor->count; ++j) {
            tensor->weight[j] = (float)(i + 1u) * 0.01f + (float)(j % 7u) * 0.001f;
            tensor->adam_m[j] = (float)(i + 1u) * -0.002f;
            tensor->adam_v[j] = (float)(i + 1u) * 0.003f;
        }
    }
    if (optimizer_payload_size_v5(&source, NULL, 0, &legacy_bytes) != 0 ||
        optimizer_payload_size_version(&source, NULL, 0, AMA10_OPT9_VERSION_V6,
                                       &payload_bytes) != 0 ||
        payload_bytes > (uint64_t)SIZE_MAX) goto done;
    payload = (uint8_t *)malloc((size_t)payload_bytes);
    if (!payload || build_optimizer_payload(&source, NULL, 0, AMA10_OPT9_VERSION_V6, payload,
            (size_t)payload_bytes) != 0) goto done;
    restored.opt_host_qm = &dummy_qm;
    restored.opt_host_sm = &dummy_scale;
    restored.jepa_v224_state = &restored_state;
    restored.opt_step = source.opt_step;
    restored.cfg = runtime_cfg;
    restored_ready = ama10_jepa_v224_checkpoint_state_init(&restored_state) == 0;
    if (!restored_ready || restore_optimizer_payload(&restored, NULL, 0,
            payload, (size_t)payload_bytes, AMA10_OPT9_VERSION_V6, NULL) != 0) goto done;
    if (!restored.train_resume.valid ||
        restored.train_resume.mode != AMA10_TRAIN_MODE_JEPA_V224 ||
        restored.train_resume.run_step != source.train_resume.run_step ||
        restored.train_resume.source_opt8_binding != source.train_resume.source_opt8_binding ||
        memcmp(restored.train_resume.source_opt8_sha256,
               source.train_resume.source_opt8_sha256, 32) != 0 ||
        restored_state.optimizer_step != source_state.optimizer_step ||
        restored_state.sampler_epoch != source_state.sampler_epoch ||
        restored_state.next_train_record != source_state.next_train_record ||
        restored_state.train_record_count != source_state.train_record_count ||
        restored_state.sampler_seed != source_state.sampler_seed ||
        restored_state.sampler_rng_state != source_state.sampler_rng_state ||
        restored_state.sources_bound != source_state.sources_bound ||
        memcmp(restored_state.source_core_sha256, source_state.source_core_sha256, 32) != 0 ||
        memcmp(restored_state.source_vision_sha256, source_state.source_vision_sha256, 32) != 0 ||
        memcmp(restored_state.v224_pack_sha256, source_state.v224_pack_sha256, 32) != 0 ||
        memcmp(restored_state.pair_filter_sha256, source_state.pair_filter_sha256, 32) != 0)
        goto done;
    for (size_t i = 0; i < AMA10_JEPA_V224_CKPT_TENSOR_COUNT; ++i) {
        size_t count = source_state.tensors[i].count;
        if (memcmp(restored_state.tensors[i].adam_m, source_state.tensors[i].adam_m,
                   count * sizeof(float)) != 0 ||
            memcmp(restored_state.tensors[i].adam_v, source_state.tensors[i].adam_v,
                   count * sizeof(float)) != 0) goto done;
    }
    /* Dropping QCPS from OPT9 while the paired AMJ state contains it must be
       rejected without changing the destination moments. */
    {
        float first_m = restored_state.tensors[0].adam_m[0];
        float first_v = restored_state.tensors[0].adam_v[0];
        uint64_t flag_off = legacy_bytes + 40ULL;
        if (flag_off + 4ULL > payload_bytes) goto done;
        payload[flag_off + 0] = 0;
        payload[flag_off + 1] = 0;
        payload[flag_off + 2] = 0;
        payload[flag_off + 3] = 0;
        if (restore_optimizer_payload(&restored, NULL, 0, payload,
                (size_t)payload_bytes, AMA10_OPT9_VERSION_V6, NULL) == 0 ||
            restored_state.tensors[0].adam_m[0] != first_m ||
            restored_state.tensors[0].adam_v[0] != first_v) goto done;
    }
    if (optimizer_payload_size_version(&source, NULL, 0, AMA10_OPT9_VERSION_V7,
                                       &payload_v7_bytes) != 0 ||
        payload_v7_bytes > (uint64_t)SIZE_MAX) goto done;
    payload_v7 = (uint8_t *)malloc((size_t)payload_v7_bytes);
    if (!payload_v7 || build_optimizer_payload(&source, NULL, 0,
            AMA10_OPT9_VERSION_V7, payload_v7, (size_t)payload_v7_bytes) != 0 ||
        restore_optimizer_payload(&restored, NULL, 0, payload_v7,
            (size_t)payload_v7_bytes, AMA10_OPT9_VERSION_V7, &source.cfg) != 0 ||
        restored.cfg.max_byte_len != 512 || restored.cfg.max_core_len != 512 ||
        restored.cfg.batch_size != 2 || restored_state.sources_bound != 1 ||
        restored_state.optimizer_step != source_state.optimizer_step) goto done;
    {
        size_t hash_offset = (size_t)payload_v7_bytes - 32u;
        float first_m = restored_state.tensors[0].adam_m[0];
        float first_v = restored_state.tensors[0].adam_v[0];
        uint8_t saved_byte = payload_v7[hash_offset];
        payload_v7[hash_offset] ^= 0x01u;
        if (restore_optimizer_payload(&restored, NULL, 0, payload_v7,
                (size_t)payload_v7_bytes, AMA10_OPT9_VERSION_V7,
                &source.cfg) == 0 ||
            restored_state.tensors[0].adam_m[0] != first_m ||
            restored_state.tensors[0].adam_v[0] != first_v) goto done;
        payload_v7[hash_offset] = saved_byte;
        altered_saved_cfg = source.cfg;
        altered_saved_cfg.max_byte_len++;
        if (restore_optimizer_payload(&restored, NULL, 0, payload_v7,
                (size_t)payload_v7_bytes, AMA10_OPT9_VERSION_V7,
                &altered_saved_cfg) == 0) goto done;
    }
    rc = 0;
done:
    free(payload);
    free(payload_v7);
    if (source_ready) ama10_jepa_v224_checkpoint_state_free(&source_state);
    if (restored_ready) ama10_jepa_v224_checkpoint_state_free(&restored_state);
    return rc;
}

static int opt8_weight_path(const char *opt_path, char *weight_path, size_t cap) {
    if (!opt_path || !weight_path || cap == 0) return -1;
    size_t n = strlen(opt_path);
    static const char suffix[] = ".opt";
    if (n < sizeof(suffix) - 1 || n - (sizeof(suffix) - 1) + 1 > cap) return -1;
    for (size_t i = 0; i < sizeof(suffix) - 1; ++i) {
        char a = opt_path[n - (sizeof(suffix) - 1) + i];
        char b = suffix[i];
        if (a >= 'A' && a <= 'Z') a = (char)(a - 'A' + 'a');
        if (a != b) return -1;
    }
    memcpy(weight_path, opt_path, n - (sizeof(suffix) - 1));
    weight_path[n - (sizeof(suffix) - 1)] = '\0';
    return 0;
}

static int ama10_unified_flush_opt_cache_body(ama10_unified_t *m) {
    if (!m || !m->opt_host_qm) return -1;
    if (!m->train_resources_active) return -7;
    if (!host_is_little_endian()) return -8;
    if (ama10_unified_path_is_protected_baseline(m->opt_offload_path)) {
        fprintf(stderr, "[CHECKPOINT] refusing to write protected baseline sidecar: %s\n", m->opt_offload_path);
        return -5;
    }
    if (m->d_opt_qm_gpu && m->d_opt_sm_gpu && m->opt_gpu_elems > 0) {
        size_t gnb = (m->opt_gpu_elems + 255ULL) / 256ULL;
        if (ama10_ocl_d2h(&m->ocl, m->opt_host_qm, m->d_opt_qm_gpu, 0, m->opt_gpu_elems) != 0 ||
            ama10_ocl_d2h(&m->ocl, m->opt_host_sm, m->d_opt_sm_gpu, 0, gnb * sizeof(float)) != 0) {
            fprintf(stderr, "[OPT9] failed to synchronize GPU Muon state to host; sidecar not written.\n");
            return -8;
        }
    }
    char weight_path[512];
    uint8_t weight_sha256[32]; uint64_t weight_bytes = 0;
    ama10_unified_cfg_t saved_cfg;
    uint8_t saved_resume_sha256[32], runtime_resume_sha256[32];
    if (opt8_weight_path(m->opt_offload_path, weight_path, sizeof(weight_path)) != 0 ||
        ama10_unified_path_is_protected_baseline(weight_path) ||
        checkpoint_header_cfg(weight_path, &saved_cfg) != 0 ||
        optimizer_resume_config_validate(&saved_cfg, &m->train_resume) != 0 ||
        sha256_file_path(weight_path, weight_sha256, &weight_bytes) != 0 || weight_bytes == 0) {
        fprintf(stderr, "[OPT8] refusing unbound optimizer write; checkpoint must be committed first: %s\n", m->opt_offload_path);
        return -6;
    }
    optimizer_resume_config_sha256(&saved_cfg, &m->train_resume, saved_resume_sha256);
    optimizer_resume_config_sha256(&m->cfg, &m->train_resume, runtime_resume_sha256);
    if (memcmp(saved_resume_sha256, runtime_resume_sha256, sizeof(saved_resume_sha256)) != 0) {
        fprintf(stderr, "[OPT9] checkpoint training config differs from optimizer runtime; commit weights/config before sidecar.\n");
        return -6;
    }
    ama10_adam_state_pair_t pairs[9 + AMA10_MAX_LAYERS * 6]; size_t pair_n = 0;
    if (collect_adam_state_pairs(m, pairs, sizeof(pairs) / sizeof(pairs[0]), &pair_n) != 0) return -7;
    uint64_t payload_bytes = 0;
    if (optimizer_payload_size_version(m, pairs, pair_n, AMA10_OPT9_CURRENT_VERSION,
                                       &payload_bytes) != 0) return -7;
    uint8_t *payload = (uint8_t *)malloc((size_t)payload_bytes);
    if (!payload) return -7;
    if (build_optimizer_payload(m, pairs, pair_n, AMA10_OPT9_CURRENT_VERSION,
                                payload, (size_t)payload_bytes) != 0) { free(payload); return -8; }
    uint32_t flags = (m->opt_host_qv ? 1u : 0u) | (m->opt_host_sv ? 2u : 0u) |
                     (m->cfg.use_muon_opt ? 4u : 0u) | 8u |
                     (m->jepa_v224_state ? 16u : 0u);
    uint8_t payload_sha256[32], layout_sha256[32];
    ama10_sha256_bytes(payload, (size_t)payload_bytes, payload_sha256);
    optimizer_layout_sha256_cfg_version(&saved_cfg, m->jepa_v224_state != NULL,
                                        AMA10_OPT9_CURRENT_VERSION, layout_sha256);
    ama10_opt9_header_t hdr;
    memset(&hdr, 0, sizeof(hdr));
    memcpy(hdr.magic, "OPT9", 4); hdr.version = AMA10_OPT9_CURRENT_VERSION; hdr.flags = flags;
    hdr.opt_step = m->opt_step; hdr.payload_bytes = payload_bytes;
    memcpy(hdr.weight_sha256, weight_sha256, sizeof(weight_sha256));
    memcpy(hdr.payload_sha256, payload_sha256, sizeof(payload_sha256));
    memcpy(hdr.layout_sha256, layout_sha256, sizeof(layout_sha256));
    char tmp[600]; snprintf(tmp, sizeof(tmp), "%s.tmp", m->opt_offload_path);
    FILE *fp = fopen(tmp, "wb"); if (!fp) { free(payload); return -1; }
    int write_ok = write_opt9_header(fp, &hdr) == 0 && fwrite(payload, 1, (size_t)payload_bytes, fp) == (size_t)payload_bytes;
    free(payload);
    if (fclose(fp) != 0) write_ok = 0;
    if (!write_ok) { (void)remove(tmp); return -1; }
    if (replace_staged_file(tmp, m->opt_offload_path) != 0) return -2;
    m->opt_nvme_bytes_written += AMA10_OPT9_HEADER_BYTES + payload_bytes;
    m->opt_host_dirty = 0;
    m->checkpoint_boundary = 1;
    return 0;
}

int ama10_unified_flush_opt_cache(ama10_unified_t *m) {
    FILE *temporary_lock = NULL;
    char temporary_lock_path[1024], weight_path[512], expected_opt_path[512];
    int must_release = 0, lock_rc, flush_rc;
    if (!m || !m->opt_offload_path[0] ||
        opt8_weight_path(m->opt_offload_path, weight_path, sizeof(weight_path)) != 0 ||
        path_with_suffix(expected_opt_path, sizeof(expected_opt_path),
                         weight_path, ".opt") != 0 ||
        !generation_lock_path_equal(expected_opt_path, m->opt_offload_path)) return -6;
    lock_rc = generation_write_lock_enter(m, weight_path, &temporary_lock,
        temporary_lock_path, sizeof(temporary_lock_path), &must_release);
    if (lock_rc != 0) return lock_rc;
    flush_rc = ama10_unified_flush_opt_cache_body(m);
    return generation_write_lock_leave(&temporary_lock, temporary_lock_path,
                                       must_release, flush_rc);
}

int ama10_unified_restore_opt_cache(ama10_unified_t *m) {
    char weight_path[512], expected_opt_path[512];
    ama10_unified_cfg_t saved_cfg;
    if (!m || !generation_path_is_canonical_workspace_relative(m->opt_offload_path) ||
        opt8_weight_path(m->opt_offload_path, weight_path, sizeof(weight_path)) != 0 ||
        path_with_suffix(expected_opt_path, sizeof(expected_opt_path), weight_path, ".opt") != 0 ||
        !generation_lock_path_equal(expected_opt_path, m->opt_offload_path)) return -1;
    if (!m->train_resources_active && ama10_unified_acquire_train_resources(m) != 0) return -2;
    if (!m->opt_host_qm || !m->opt_host_sm ||
        (!m->cfg.use_muon_opt && (!m->opt_host_qv || !m->opt_host_sv))) return -6;
    ama10_adam_state_pair_t pairs[9 + AMA10_MAX_LAYERS * 6]; size_t pair_n = 0;
    if (collect_adam_state_pairs(m, pairs, sizeof(pairs) / sizeof(pairs[0]), &pair_n) != 0) return -6;
    FILE *fp = fopen(m->opt_offload_path, "rb");
    if (!fp) {
        if (m->opt_step == 0 && m->jepa_migration_schema == 2) {
            fprintf(stderr, "[OPT8] no sidecar for native step-0 checkpoint; using initialized zero optimizer state.\n");
            return 0;
        }
        return 1;
    }
    if (fseek(fp, 0, SEEK_END) != 0) { fclose(fp); return -3; }
    long long file_bytes = (long long)ftell(fp);
    if (file_bytes < 0 || fseek(fp, 0, SEEK_SET) != 0) { fclose(fp); return -3; }

    size_t nb = (m->total_core_bf16_elems + 255ULL) / 256ULL;
    char magic[4] = {0, 0, 0, 0};
    if (fread(magic, 1, sizeof(magic), fp) != sizeof(magic) || fseek(fp, 0, SEEK_SET) != 0) {
        fclose(fp); return -3;
    }
    if (memcmp(magic, "OPT9", 4) != 0) {
        uint64_t raw_compact = (uint64_t)m->total_core_bf16_elems + (uint64_t)nb * sizeof(float);
        uint64_t raw_adam = (uint64_t)m->total_core_bf16_elems * 2ULL + (uint64_t)nb * 2ULL * sizeof(float);
        int legacy_shape = (uint64_t)file_bytes == raw_compact || (uint64_t)file_bytes == raw_adam;
        fclose(fp);
        if (legacy_shape && m->jepa_migration_schema == 1) {
            fprintf(stderr, "[OPT8] classified legacy raw sidecar (unbound: no checkpoint hash or optimizer step); refusing resume until explicit migration: %s\n",
                    m->opt_offload_path);
            return 3;
        }
        fprintf(stderr, "[OPT8] unrecognized/unbound sidecar format; refusing resume: %s\n", m->opt_offload_path);
        return 2;
    }

    ama10_opt9_header_t hdr;
    if (read_opt9_header(fp, &hdr) != 0 || memcmp(hdr.magic, "OPT9", 4) != 0 ||
        (hdr.version != AMA10_OPT9_VERSION_V5 && hdr.version != AMA10_OPT9_VERSION_V6 &&
         hdr.version != AMA10_OPT9_VERSION_V7)) {
        fclose(fp); return 2;
    }
    uint32_t expected_flags = (m->opt_host_qv ? 1u : 0u) | (m->opt_host_sv ? 2u : 0u) |
                              (m->cfg.use_muon_opt ? 4u : 0u) | 8u |
                              ((hdr.version >= AMA10_OPT9_VERSION_V6 && m->jepa_v224_state) ? 16u : 0u);
    if (hdr.version == AMA10_OPT9_VERSION_V5 && m->jepa_v224_state) {
        fclose(fp);
        fprintf(stderr, "[OPT8] OPT9 v5 cannot restore a QCPS-bearing candidate generation.\n");
        return 2;
    }
    uint64_t expected_payload = 0;
    uint8_t weight_sha256[32]; uint64_t weight_bytes = 0;
    if (opt8_weight_path(m->opt_offload_path, weight_path, sizeof(weight_path)) != 0 ||
        checkpoint_header_cfg(weight_path, &saved_cfg) != 0 ||
        optimizer_payload_size_version(m, pairs, pair_n, hdr.version, &expected_payload) != 0 ||
        (hdr.version >= AMA10_OPT9_VERSION_V6 &&
         (int)((hdr.flags & 16u) != 0) != (m->jepa_v224_state != NULL)) ||
        optimizer_layout_sha256_matches_cfg(&saved_cfg, m->jepa_v224_state != NULL,
                                            hdr.version, hdr.layout_sha256) == 0 ||
        sha256_file_path(weight_path, weight_sha256, &weight_bytes) != 0 || weight_bytes == 0 ||
        hdr.flags != expected_flags || hdr.opt_step != m->opt_step ||
        memcmp(hdr.weight_sha256, weight_sha256, 32) != 0 || hdr.payload_bytes != expected_payload ||
        (uint64_t)file_bytes != AMA10_OPT9_HEADER_BYTES + expected_payload) {
        fclose(fp);
        fprintf(stderr, "[OPT8] versioned state does not match checkpoint/step/schema; refusing resume: %s\n", m->opt_offload_path);
        return 2;
    }
    if (expected_payload > (uint64_t)SIZE_MAX) { fclose(fp); return -7; }
    uint8_t *payload_tmp = (uint8_t *)malloc((size_t)expected_payload);
    if (!payload_tmp) { fclose(fp); return -7; }
    int ok = fread(payload_tmp, 1, (size_t)expected_payload, fp) == (size_t)expected_payload;
    fclose(fp);
    uint8_t payload_sha256[32];
    if (ok) ama10_sha256_bytes(payload_tmp, (size_t)expected_payload, payload_sha256);
    if (!ok || memcmp(payload_sha256, hdr.payload_sha256, sizeof(payload_sha256)) != 0) {
        free(payload_tmp);
        fprintf(stderr, "[OPT8] payload checksum/read failure; existing optimizer memory left unchanged: %s\n", m->opt_offload_path);
        return 2;
    }
    int restore_rc = restore_optimizer_payload(m, pairs, pair_n, payload_tmp,
                                               (size_t)expected_payload, hdr.version,
                                               &saved_cfg);
    free(payload_tmp);
    if (restore_rc != 0) return -5;
    m->opt_host_dirty = 0;
    m->checkpoint_boundary = 1;
    return 0;
}

static int import_legacy_raw_optimizer_unbound(ama10_unified_t *m) {
    FILE *fp = NULL;
    uint8_t *raw = NULL;
    int8_t *qm = NULL;
    uint8_t *qv = NULL;
    float *sm = NULL, *sv = NULL;
    uint64_t file_bytes, compact_bytes, adam_bytes;
    size_t nb, offset = 0;
    int has_adam, rc = -1;
    if (!m || !m->weights_valid || !m->train_resources_active ||
        m->jepa_migration_schema != 1 || !m->opt_offload_path[0] ||
        !m->opt_host_qm || !m->opt_host_sm) return -1;
    fp = fopen(m->opt_offload_path, "rb");
    if (!fp || fseek(fp, 0, SEEK_END) != 0) goto done;
    long long file_len = (long long)ftell(fp);
    if (file_len < 0 || fseek(fp, 0, SEEK_SET) != 0) goto done;
    file_bytes = (uint64_t)file_len;
    nb = (m->total_core_bf16_elems + 255ULL) / 256ULL;
    if (m->total_core_bf16_elems > (UINT64_MAX - (uint64_t)nb * sizeof(float)) / 2ULL ||
        (uint64_t)nb > UINT64_MAX / (2ULL * sizeof(float))) goto done;
    compact_bytes = (uint64_t)m->total_core_bf16_elems + (uint64_t)nb * sizeof(float);
    adam_bytes = (uint64_t)m->total_core_bf16_elems * 2ULL + (uint64_t)nb * 2ULL * sizeof(float);
    if (file_bytes != compact_bytes && file_bytes != adam_bytes) goto done;
    has_adam = file_bytes == adam_bytes;
    if (file_bytes > (uint64_t)SIZE_MAX ||
        m->total_core_bf16_elems > SIZE_MAX || nb > SIZE_MAX / sizeof(float)) goto done;
    raw = (uint8_t *)malloc((size_t)file_bytes);
    qm = (int8_t *)malloc(m->total_core_bf16_elems ? m->total_core_bf16_elems : 1u);
    sm = (float *)malloc((nb ? nb : 1u) * sizeof(float));
    if (has_adam) {
        qv = (uint8_t *)malloc(m->total_core_bf16_elems ? m->total_core_bf16_elems : 1u);
        sv = (float *)malloc((nb ? nb : 1u) * sizeof(float));
    }
    if (!raw || !qm || !sm || (has_adam && (!qv || !sv)) ||
        fread(raw, 1, (size_t)file_bytes, fp) != (size_t)file_bytes) goto done;
    memcpy(qm, raw + offset, m->total_core_bf16_elems); offset += m->total_core_bf16_elems;
    if (has_adam) { memcpy(qv, raw + offset, m->total_core_bf16_elems); offset += m->total_core_bf16_elems; }
    memcpy(sm, raw + offset, nb * sizeof(float)); offset += nb * sizeof(float);
    if (has_adam) { memcpy(sv, raw + offset, nb * sizeof(float)); offset += nb * sizeof(float); }
    if (offset != (size_t)file_bytes) goto done;
    for (size_t i = 0; i < nb; ++i) {
        if (!isfinite(sm[i]) || sm[i] < 0.0f ||
            (has_adam && (!isfinite(sv[i]) || sv[i] < 0.0f))) goto done;
    }
    if (m->d_opt_qm_gpu && m->d_opt_sm_gpu && m->opt_gpu_elems > 0) {
        size_t gpu_blocks = (m->opt_gpu_elems + 255ULL) / 256ULL;
        if (ama10_ocl_h2d(&m->ocl, m->d_opt_qm_gpu, 0, qm, m->opt_gpu_elems) != 0 ||
            ama10_ocl_h2d(&m->ocl, m->d_opt_sm_gpu, 0, sm, gpu_blocks * sizeof(float)) != 0) goto done;
    }
    memcpy(m->opt_host_qm, qm, m->total_core_bf16_elems);
    memcpy(m->opt_host_sm, sm, nb * sizeof(float));
    if (m->opt_host_qv) {
        if (has_adam) {
            memcpy(m->opt_host_qv, qv, m->total_core_bf16_elems);
            memcpy(m->opt_host_sv, sv, nb * sizeof(float));
        } else {
            memset(m->opt_host_qv, 0, m->total_core_bf16_elems);
            for (size_t i = 0; i < nb; ++i) m->opt_host_sv[i] = 1.0e-12f;
        }
    }
    /* Raw OPT8 has no weights hash or optimizer step. Preserve its bytes as
       provenance, but reset scheduler/cursor state and label the import unbound. */
    memset(&m->train_resume, 0, sizeof(m->train_resume));
    m->opt_host_dirty = 0;
    m->checkpoint_boundary = 1;
    rc = has_adam ? 2 : 1;
done:
    if (fp) fclose(fp);
    free(raw); free(qm); free(qv); free(sm); free(sv);
    return rc;
}

int ama10_unified_import_source_optimizer(ama10_unified_t *m,
                                          uint32_t *out_binding,
                                          uint8_t source_opt8_sha256[32]) {
    char expected_opt_path[920];
    if (!m || !out_binding || !source_opt8_sha256 ||
        !generation_path_is_canonical_workspace_relative(m->opt_offload_path)) return -1;
    if (!m->source_generation_lock_handle || !m->source_generation_lock_target[0] ||
        path_with_suffix(expected_opt_path, sizeof(expected_opt_path),
                         m->source_generation_lock_target, ".opt") != 0 ||
        !generation_lock_path_equal(expected_opt_path, m->opt_offload_path)) return -5;
    *out_binding = 0;
    memset(source_opt8_sha256, 0, 32);
    if (!path_exists_readable(m->opt_offload_path)) {
        int restore_rc = ama10_unified_restore_opt_cache(m);
        if (restore_rc == 0 && m->opt_step == 0) {
            m->checkpoint_boundary = 1;
            return 0;
        }
        return -2;
    }
    if (sha256_file_path(m->opt_offload_path, source_opt8_sha256, NULL) != 0) return -3;
    int restore_rc = ama10_unified_restore_opt_cache(m);
    if (restore_rc == 0) {
        *out_binding = 1u;
        return 0;
    }
    if (restore_rc == 3) {
        int raw_rc = import_legacy_raw_optimizer_unbound(m);
        if (raw_rc == 1 || raw_rc == 2) {
            *out_binding = 2u;
            return 0;
        }
    }
    memset(source_opt8_sha256, 0, 32);
    return -4;
}

static int seed_training_manifest(ama10_unified_t *m, const char *path,
                                  const char *opt_path, const char *manifest_path) {
    ama10_training_manifest_t md;
    ama10_unified_cfg_t saved_cfg;
    memset(&md, 0, sizeof(md));
    uint64_t weight_bytes = 0, opt_bytes = 0;
    int32_t checkpoint_step = 0;
    if (sha256_file_path(path, md.weight_sha256, &weight_bytes) != 0 || weight_bytes == 0 ||
        checkpoint_header_cfg_step(path, &saved_cfg, &checkpoint_step) != 0) return -1;
    md.opt_step = (uint32_t)checkpoint_step;
    if (path_exists_readable(opt_path)) {
        FILE *fp = fopen(opt_path, "rb");
        ama10_opt9_header_t hdr;
        uint8_t weight_sha[32], payload_sha[32];
        uint8_t expected_layout[32];
        uint32_t expected_flags = (m->opt_host_qv ? 1u : 0u) | (m->opt_host_sv ? 2u : 0u) |
                                  (m->cfg.use_muon_opt ? 4u : 0u) | 8u;
        int valid = fp && read_opt9_header(fp, &hdr) == 0 && memcmp(hdr.magic, "OPT9", 4) == 0 &&
                    (hdr.version == AMA10_OPT9_VERSION_V5 ||
                     hdr.version == AMA10_OPT9_VERSION_V6 ||
                     hdr.version == AMA10_OPT9_VERSION_V7);
        if (valid) {
            if (hdr.version >= AMA10_OPT9_VERSION_V6 && m->jepa_v224_state) expected_flags |= 16u;
            valid = hdr.flags == expected_flags;
        }
        if (fp) fclose(fp);
        if (!valid || sha256_file_path(opt_path, md.optimizer_sha256, &opt_bytes) != 0 || opt_bytes == 0 ||
            sha256_file_path(path, weight_sha, NULL) != 0 ||
            memcmp(weight_sha, hdr.weight_sha256, 32) != 0 ||
            hdr.opt_step != (int32_t)md.opt_step || hdr.payload_bytes > UINT64_MAX - AMA10_OPT9_HEADER_BYTES ||
            opt_bytes != AMA10_OPT9_HEADER_BYTES + hdr.payload_bytes ||
            sha256_file_range(opt_path, AMA10_OPT9_HEADER_BYTES, hdr.payload_bytes, payload_sha) != 0 ||
            memcmp(payload_sha, hdr.payload_sha256, 32) != 0) return -2;
        optimizer_layout_sha256_cfg_version(&saved_cfg,
            hdr.version >= AMA10_OPT9_VERSION_V6 && (hdr.flags & 16u) != 0,
            hdr.version, expected_layout);
        if (memcmp(hdr.layout_sha256, expected_layout, 32) != 0) return -2;
        memcpy(md.layout_sha256, hdr.layout_sha256, 32);
        md.flags = 1u;
    } else if (md.opt_step != 0) {
        return -3;
    } else {
        optimizer_layout_sha256_cfg_version(&saved_cfg, m->jepa_v224_state != NULL,
            AMA10_OPT9_VERSION_V6, md.layout_sha256);
    }
    return write_training_manifest_file(manifest_path, &md);
}

int ama10_unified_checkpoint_recover_generation(const char *path) {
    FILE *lock = NULL;
    char lock_path[1024];
    int rc, release_rc;
    if (!generation_path_is_canonical_workspace_relative(path) ||
        ama10_unified_path_is_protected_baseline(path)) return -1;
    if (generation_lock_open_file(path, &lock, lock_path, sizeof(lock_path)) != 0) return -2;
    rc = recover_training_generation(path);
    release_rc = generation_lock_close_file(&lock, lock_path);
    return rc == 0 && release_rc != 0 ? -3 : rc;
}

int ama10_unified_checkpoint_recover_generation_owned(ama10_unified_t *m,
                                                       const char *path) {
    if (!generation_path_is_canonical_workspace_relative(path) ||
        !model_owns_generation_lock(m, path) || ama10_unified_path_is_protected_baseline(path))
        return -1;
    return recover_training_generation(path);
}

static int unified_commit_training_checkpoint_locked(ama10_unified_t *m, const char *path) {
    if (!m || !path || !m->weights_valid || !m->checkpoint_boundary || !m->train_resume.valid ||
        !m->train_resources_active || m->train_resume.run_step < 0 ||
        m->train_resume.run_steps < m->train_resume.run_step || m->training_poisoned) return -1;
    if (m->train_resume.source_opt8_binding > 2u ||
        (m->train_resume.source_opt8_binding == 0u &&
         !unified_bytes_all_zero(m->train_resume.source_opt8_sha256, 32)) ||
        (m->train_resume.source_opt8_binding != 0u &&
         unified_bytes_all_zero(m->train_resume.source_opt8_sha256, 32))) return -1;
    if ((m->train_resume.mode == AMA10_TRAIN_MODE_JEPA_V224 ||
         m->train_resume.mode == AMA10_TRAIN_MODE_JEPA_V224_TYPED_SFT) &&
        (!m->jepa_v224_state || !m->jepa_v224_state->sources_bound ||
         m->jepa_v224_state->optimizer_step != (uint64_t)m->train_resume.run_step)) return -1;
    if (m->train_resume.mode == AMA10_TRAIN_MODE_JEPA_V224 &&
        (!m->jepa_v224_state ||
         m->train_resume.byte_offset != m->jepa_v224_state->next_train_record ||
         memcmp(m->train_resume.shard_data_sha256,
                m->jepa_v224_state->v224_pack_sha256, 32) != 0 ||
         memcmp(m->train_resume.training_plan_sha256,
                m->jepa_v224_state->pair_filter_sha256, 32) != 0)) return -1;
    if (m->train_resume.mode == AMA10_TRAIN_MODE_JEPA_V224_TYPED_SFT &&
        (m->train_resume.sft_mask != 1 || m->train_resume.cur_shard < 0 ||
         unified_bytes_all_zero(m->train_resume.shard_data_sha256, 32) ||
         unified_bytes_all_zero(m->train_resume.training_plan_sha256, 32))) return -1;
    if (m->train_resume.mode != 0 && m->train_resume.mode != AMA10_TRAIN_MODE_BYTE_STREAM &&
        m->train_resume.mode != AMA10_TRAIN_MODE_JEPA_V224 &&
        m->train_resume.mode != AMA10_TRAIN_MODE_JEPA_V224_TYPED_SFT) return -1;
    if (ama10_unified_path_is_protected_baseline(path)) {
        fprintf(stderr, "[CHECKPOINT] refusing protected baseline training commit: %s\n", path);
        return -2;
    }
    char opt_path[900], manifest_path[900], weight_stage[900], weight_old[900];
    char opt_stage[900], opt_old[900];
    if (path_with_suffix(opt_path, sizeof(opt_path), path, ".opt") != 0 ||
        path_with_suffix(manifest_path, sizeof(manifest_path), path, ".txn") != 0 ||
        path_with_suffix(weight_stage, sizeof(weight_stage), path, ".txn-new") != 0 ||
        path_with_suffix(weight_old, sizeof(weight_old), path, ".txn-old") != 0 ||
        path_with_suffix(opt_stage, sizeof(opt_stage), path, ".txn-new.opt") != 0 ||
        path_with_suffix(opt_old, sizeof(opt_old), path, ".txn-old.opt") != 0) return -3;

    int recovery_rc = recover_training_generation(path);
    if (recovery_rc != 0) return -4;
    int fresh_generation = 0;
    if (!path_exists_readable(manifest_path)) {
        if (!path_exists_readable(path) && !path_exists_readable(opt_path)) {
            fresh_generation = 1;
        } else if (!path_exists_readable(path) ||
                   seed_training_manifest(m, path, opt_path, manifest_path) != 0) return -5;
    }

    char previous_opt_path[sizeof(m->opt_offload_path)];
    memcpy(previous_opt_path, m->opt_offload_path, sizeof(previous_opt_path));
    if (snprintf(m->opt_offload_path, sizeof(m->opt_offload_path), "%s", opt_stage) < 0 ||
        strlen(opt_stage) >= sizeof(m->opt_offload_path)) {
        memcpy(m->opt_offload_path, previous_opt_path, sizeof(previous_opt_path));
        return -3;
    }

    int injected = 0;
    /* The public writer wrappers resolve these exact stage suffixes back to
       `path`; they see this function's owner lock and reuse it without opening
       a nested .txn-new lock. */
    int rc = ama10_unified_save(m, weight_stage);
    if (rc == 0 && training_tx_fault_at(1)) { injected = 1; rc = -101; }
    if (rc == 0) rc = ama10_unified_flush_opt_cache(m);
    if (rc == 0 && training_tx_fault_at(2)) { injected = 1; rc = -102; }
    memcpy(m->opt_offload_path, previous_opt_path, sizeof(previous_opt_path));
    if (rc != 0) {
        if (!injected || fresh_generation) { (void)remove(weight_stage); (void)remove(opt_stage); }
        return injected ? rc : -6;
    }

    ama10_training_manifest_t next;
    memset(&next, 0, sizeof(next));
    next.flags = 1u; next.opt_step = (uint32_t)m->opt_step;
    if (sha256_file_path(weight_stage, next.weight_sha256, NULL) != 0 ||
        sha256_file_path(opt_stage, next.optimizer_sha256, NULL) != 0) {
        (void)remove(weight_stage); (void)remove(opt_stage);
        return -7;
    }
    optimizer_layout_sha256_cfg_version(&m->cfg, m->jepa_v224_state != NULL,
                                        AMA10_OPT9_CURRENT_VERSION, next.layout_sha256);

    if (fresh_generation) {
        /* For a new candidate there is no old pair to fall back to. Publish
           the hash manifest while both complete stage files exist; startup
           recovery then finishes this exact generation from those stages. */
        if (write_training_manifest_file(manifest_path, &next) != 0) {
            (void)remove(manifest_path); (void)remove(weight_stage); (void)remove(opt_stage);
            return -8;
        }
        if (training_tx_fault_at(3)) return -103;
        if (recover_training_generation(path) != 0) return -13;
        if (training_tx_fault_at(7)) return -107;
        return 0;
    }

    (void)remove(weight_old); (void)remove(opt_old);
    if (rename(path, weight_old) != 0) {
        (void)remove(weight_stage); (void)remove(opt_stage);
        return -8;
    }
    if (training_tx_fault_at(3)) return -103;
    int had_old_opt = path_exists_readable(opt_path);
    if (had_old_opt && rename(opt_path, opt_old) != 0) {
        (void)recover_training_generation(path);
        (void)remove(weight_stage); (void)remove(opt_stage);
        return -9;
    }
    if (training_tx_fault_at(4)) return -104;
    if (rename(weight_stage, path) != 0) {
        (void)recover_training_generation(path);
        return -10;
    }
    if (training_tx_fault_at(5)) return -105;
    if (rename(opt_stage, opt_path) != 0) {
        (void)recover_training_generation(path);
        return -10;
    }
    if (training_tx_fault_at(6)) return -106;
    if (write_training_manifest_file(manifest_path, &next) != 0) {
        int repair_rc = recover_training_generation(path);
        if (repair_rc != 0) {
            fprintf(stderr, "[CHECKPOINT] manifest commit and recovery failed rc=%d; keep .txn-old files for manual recovery.\n", repair_rc);
            return -11;
        }
        ama10_training_manifest_t committed;
        if (read_training_manifest_file(manifest_path, &committed) == 0 &&
            committed.opt_step == next.opt_step && committed.flags == next.flags &&
            memcmp(committed.weight_sha256, next.weight_sha256, 32) == 0 &&
            memcmp(committed.optimizer_sha256, next.optimizer_sha256, 32) == 0) return 0;
        return -12;
    }
    if (training_tx_fault_at(7)) return -107;
    if (recover_training_generation(path) != 0) return -13;
    return 0;
}

int ama10_unified_commit_training_checkpoint(ama10_unified_t *m, const char *path) {
    int must_release = 0, lock_rc, rc;
    if (!m || !path || !path[0] || ama10_unified_path_is_protected_baseline(path)) return -1;
    /* The staged weight save and OPT9 flush re-enter the public writer APIs.
       Keep the generation owner on `m` so those nested calls can safely reuse
       the same exclusive lease instead of trying to open a second .lock file. */
    if (model_owns_generation_lock(m, path)) {
        lock_rc = 0;
    } else {
        lock_rc = ama10_unified_generation_lock_acquire(m, path);
        if (lock_rc == 0) must_release = 1;
    }
    if (lock_rc != 0) return lock_rc;
    rc = unified_commit_training_checkpoint_locked(m, path);
    if (must_release) {
        int release_rc = ama10_unified_generation_lock_release(m);
        if (rc == 0 && release_rc != 0) rc = -15;
    }
    return rc;
}

static int checkpoint_generation_verify_locked(ama10_unified_t *m, const char *path) {
    if (!m || !path || !m->weights_valid) return -1;
    int recover_rc = recover_training_generation(path);
    if (recover_rc != 0) return -2;
    char manifest_path[900], opt_path[900];
    ama10_unified_cfg_t saved_cfg;
    if (path_with_suffix(manifest_path, sizeof(manifest_path), path, ".txn") != 0 ||
        path_with_suffix(opt_path, sizeof(opt_path), path, ".opt") != 0 ||
        checkpoint_header_cfg(path, &saved_cfg) != 0) return -3;
    if (!path_exists_readable(manifest_path)) {
        if (m->opt_step == 0 && !path_exists_readable(opt_path)) return 0;
        fprintf(stderr, "[CHECKPOINT] missing ATX1 manifest for non-fresh or optimizer-bearing checkpoint.\n");
        return -4;
    }
    ama10_training_manifest_t md;
    uint8_t weight_sha[32], opt_sha[32], layout_sha[32];
    if (read_training_manifest_file(manifest_path, &md) != 0 ||
        md.opt_step != (uint32_t)m->opt_step || sha256_file_path(path, weight_sha, NULL) != 0) return -5;
    uint32_t layout_version = 6;
    if (md.flags & 1u) {
        FILE *opt_fp = fopen(opt_path, "rb");
        ama10_opt9_header_t opt_hdr;
        int opt_hdr_ok = opt_fp && read_opt9_header(opt_fp, &opt_hdr) == 0 &&
                         memcmp(opt_hdr.magic, "OPT9", 4) == 0 &&
                         (opt_hdr.version == AMA10_OPT9_VERSION_V5 ||
                          opt_hdr.version == AMA10_OPT9_VERSION_V6 ||
                          opt_hdr.version == AMA10_OPT9_VERSION_V7);
        if (opt_fp) fclose(opt_fp);
        if (!opt_hdr_ok) return -6;
        layout_version = opt_hdr.version;
        if (!optimizer_layout_sha256_matches_cfg(&saved_cfg,
                layout_version >= AMA10_OPT9_VERSION_V6 &&
                    (opt_hdr.flags & 16u) != 0,
                layout_version, opt_hdr.layout_sha256)) return -6;
        if (layout_version >= AMA10_OPT9_VERSION_V6 &&
            (int)((opt_hdr.flags & 16u) != 0) != (m->jepa_v224_state != NULL)) return -6;
    }
    optimizer_layout_sha256_cfg_version(&saved_cfg, m->jepa_v224_state != NULL,
                                        layout_version, layout_sha);
    if (memcmp(weight_sha, md.weight_sha256, 32) != 0 ||
        memcmp(layout_sha, md.layout_sha256, 32) != 0) return -6;
    if (!(md.flags & 1u))
        return m->opt_step == 0 && !path_exists_readable(opt_path) ? 0 : -6;
    if (sha256_file_path(opt_path, opt_sha, NULL) != 0 ||
        memcmp(opt_sha, md.optimizer_sha256, 32) != 0) return -6;
    return 0;
}

int ama10_unified_checkpoint_generation_verify(ama10_unified_t *m, const char *path) {
    FILE *lock = NULL;
    char lock_path[1024];
    int rc, release_rc;
    if (!m || !generation_path_is_canonical_workspace_relative(path) ||
        ama10_unified_path_is_protected_baseline(path)) return -1;
    if (model_owns_generation_lock(m, path)) return checkpoint_generation_verify_locked(m, path);
    if (generation_lock_open_file(path, &lock, lock_path, sizeof(lock_path)) != 0) return -2;
    rc = checkpoint_generation_verify_locked(m, path);
    release_rc = generation_lock_close_file(&lock, lock_path);
    return rc == 0 && release_rc != 0 ? -7 : rc;
}

static int checkpoint_generation_verify_readonly_locked(ama10_unified_t *m,
                                                         const char *path) {
    char manifest_path[900], opt_path[900];
    ama10_unified_cfg_t saved_cfg;
    if (!m || !path || !m->weights_valid ||
        path_with_suffix(manifest_path, sizeof(manifest_path), path, ".txn") != 0 ||
        path_with_suffix(opt_path, sizeof(opt_path), path, ".opt") != 0 ||
        checkpoint_header_cfg(path, &saved_cfg) != 0) return -1;
    if (!path_exists_readable(manifest_path)) {
        static const char *const txn_suffixes[] = {
            ".txn-new", ".txn-old", ".txn-new.opt", ".txn-old.opt"
        };
        char sidecar[920];
        for (size_t i = 0; i < sizeof(txn_suffixes) / sizeof(txn_suffixes[0]); ++i)
            if (path_with_suffix(sidecar, sizeof(sidecar), path, txn_suffixes[i]) != 0 ||
                path_exists_readable(sidecar)) return -2;
        /* A legacy source may have no ATX1; its optimizer is checked by the
           versioned OPT9 loader or explicitly labeled shape-only importer. */
        return 0;
    }
    ama10_training_manifest_t md;
    uint8_t weight_sha[32], opt_sha[32], layout_sha[32];
    if (read_training_manifest_file(manifest_path, &md) != 0 ||
        (md.flags & ~1u) != 0 || md.opt_step != (uint32_t)m->opt_step ||
        sha256_file_path(path, weight_sha, NULL) != 0 ||
        memcmp(weight_sha, md.weight_sha256, 32) != 0) return -3;
    if (md.flags & 1u) {
        FILE *fp = fopen(opt_path, "rb");
        ama10_opt9_header_t hdr;
        if (!fp || read_opt9_header(fp, &hdr) != 0 || memcmp(hdr.magic, "OPT9", 4) != 0 ||
            (hdr.version != AMA10_OPT9_VERSION_V5 && hdr.version != AMA10_OPT9_VERSION_V6 &&
             hdr.version != AMA10_OPT9_VERSION_V7)) {
            if (fp) fclose(fp);
            return -4;
        }
        fclose(fp);
        uint32_t expected_flags = (m->opt_host_qv ? 1u : 0u) |
                                  (m->opt_host_sv ? 2u : 0u) |
                                  (m->cfg.use_muon_opt ? 4u : 0u) | 8u |
                                  ((hdr.version >= AMA10_OPT9_VERSION_V6 &&
                                    m->jepa_v224_state) ? 16u : 0u);
        if (hdr.flags != expected_flags || hdr.opt_step != m->opt_step ||
            memcmp(hdr.weight_sha256, weight_sha, 32) != 0 ||
            sha256_file_path(opt_path, opt_sha, NULL) != 0 ||
            memcmp(opt_sha, md.optimizer_sha256, 32) != 0 ||
            sha256_file_range(opt_path, AMA10_OPT9_HEADER_BYTES,
                              hdr.payload_bytes, layout_sha) != 0 ||
            memcmp(layout_sha, hdr.payload_sha256, 32) != 0) return -5;
        optimizer_layout_sha256_cfg_version(&saved_cfg,
            hdr.version >= AMA10_OPT9_VERSION_V6 && (hdr.flags & 16u) != 0,
            hdr.version, layout_sha);
        if (memcmp(layout_sha, hdr.layout_sha256, 32) != 0 ||
            memcmp(layout_sha, md.layout_sha256, 32) != 0) return -5;
        if (hdr.payload_bytes > UINT64_MAX - AMA10_OPT9_HEADER_BYTES) return -5;
        FILE *size_fp = fopen(opt_path, "rb");
        if (!size_fp || fseek(size_fp, 0, SEEK_END) != 0) {
            if (size_fp) fclose(size_fp);
            return -5;
        }
        long long bytes = (long long)ftell(size_fp);
        fclose(size_fp);
        if (bytes < 0 || (uint64_t)bytes != AMA10_OPT9_HEADER_BYTES + hdr.payload_bytes)
            return -5;
    } else if (m->opt_step != 0 || path_exists_readable(opt_path)) {
        return -6;
    }
    return 0;
}

int ama10_unified_checkpoint_generation_verify_readonly(ama10_unified_t *m,
                                                         const char *path) {
    FILE *lock = NULL;
    char lock_path[1024];
    int rc, release_rc;
    if (!m || !generation_path_is_canonical_workspace_relative(path)) return -1;
    if (model_owns_generation_lock(m, path) ||
        model_owns_source_generation_lock(m, path))
        return checkpoint_generation_verify_readonly_locked(m, path);
    if (ama10_unified_path_is_protected_baseline(path)) {
        if (generation_lock_path_exists(path)) return -7;
        return checkpoint_generation_verify_readonly_locked(m, path);
    }
    if (generation_lock_open_file(path, &lock, lock_path, sizeof(lock_path)) != 0) return -7;
    rc = checkpoint_generation_verify_readonly_locked(m, path);
    release_rc = generation_lock_close_file(&lock, lock_path);
    return rc == 0 && release_rc != 0 ? -8 : rc;
}

/* ==================== ZERO-SSD IN-RAM BEST SNAPSHOT & LERP ROLLBACK ==================== */
static size_t calc_model_weight_bytes(const ama10_unified_t *m) {
    const ama10_unified_cfg_t *c = &m->cfg;
    const size_t V = (size_t)c->byte_vocab_size, D = (size_t)c->hidden_size;
    const size_t F = (size_t)c->ffn_dim, E = (size_t)c->num_experts;
    size_t total = (V * D + (4 + 4 * (size_t)AMA10_MORPH_MAX) * D) * sizeof(float) +
                   3 * F * D * sizeof(uint16_t);
    for (int l = 0; l < c->num_layers; ++l) {
        total += (2 * D + E * D) * sizeof(float);
        total += 3 * E * F * D * sizeof(uint16_t);
        total += ((size_t)AMA10_JEPA_CELL_NODES * D + D * (size_t)AMA10_JEPA_GRAPH_NODES) * sizeof(float);
    }
    total += (size_t)c->num_layers *
             (2 * (size_t)AMA10_JEPA_GRAPH_EDGES + (size_t)AMA10_JEPA_GRAPH_NODES) * sizeof(float);
    return total;
}

int ama10_unified_snapshot_to_ram(ama10_unified_t *m) {
    if (!m) return -1;
    size_t need = calc_model_weight_bytes(m);
    if (!m->ram_best_buf || m->ram_best_bytes < need) {
        uint8_t *nb = (uint8_t *)malloc(need);
        if (!nb) return -2;
        free(m->ram_best_buf);
        m->ram_best_buf = nb;
        m->ram_best_bytes = need;
    }
    const ama10_unified_cfg_t *c = &m->cfg;
    const size_t V = (size_t)c->byte_vocab_size, D = (size_t)c->hidden_size;
    const size_t F = (size_t)c->ffn_dim, E = (size_t)c->num_experts;
    uint8_t *p = m->ram_best_buf;
#define SNAP_D2H(buf, bytes) do { if (ama10_ocl_d2h(&m->ocl, p, (buf), 0, (bytes)) != 0) return -3; p += (bytes); } while (0)
    SNAP_D2H(m->w_byte_emb, V * D * sizeof(float));
    SNAP_D2H(m->w_bos_core, D * sizeof(float));
    SNAP_D2H(m->w_slot_enc, (size_t)AMA10_MORPH_MAX * D * sizeof(float));
    SNAP_D2H(m->w_len_enc, (size_t)AMA10_MORPH_MAX * D * sizeof(float));
    SNAP_D2H(m->w_slot_dec, (size_t)AMA10_MORPH_MAX * D * sizeof(float));
    SNAP_D2H(m->w_pref_slot, (size_t)AMA10_MORPH_MAX * D * sizeof(float));
    SNAP_D2H(m->w_dec_ln, D * sizeof(float));
    SNAP_D2H(m->w_ln_f, D * sizeof(float));
    SNAP_D2H(m->w_core_ln, D * sizeof(float));
    SNAP_D2H(m->w_dec_gate, F * D * sizeof(uint16_t));
    SNAP_D2H(m->w_dec_up, F * D * sizeof(uint16_t));
    SNAP_D2H(m->w_dec_down, D * F * sizeof(uint16_t));
    for (int l = 0; l < c->num_layers; ++l) {
        ama10_uni_layer_t *ly = &m->layers[l];
        SNAP_D2H(ly->ln1_w, D * sizeof(float));
        SNAP_D2H(ly->ln2_w, D * sizeof(float));
        SNAP_D2H(ly->w_router, E * D * sizeof(float));
        SNAP_D2H(ly->jepa_wx_master, (size_t)AMA10_JEPA_CELL_NODES * D * sizeof(float));
        SNAP_D2H(ly->jepa_wo_master, D * (size_t)AMA10_JEPA_GRAPH_NODES * sizeof(float));
        SNAP_D2H(ly->w_gate, E * F * D * sizeof(uint16_t));
        SNAP_D2H(ly->w_up, E * F * D * sizeof(uint16_t));
        SNAP_D2H(ly->w_down, E * D * F * sizeof(uint16_t));
    }
    SNAP_D2H(m->jepa_core.gate_fast_raw, (size_t)c->num_layers * AMA10_JEPA_GRAPH_EDGES * sizeof(float));
    SNAP_D2H(m->jepa_core.gate_slow_raw, (size_t)c->num_layers * AMA10_JEPA_GRAPH_EDGES * sizeof(float));
    SNAP_D2H(m->jepa_core.threshold, (size_t)c->num_layers * AMA10_JEPA_GRAPH_NODES * sizeof(float));
#undef SNAP_D2H
    return (size_t)(p - m->ram_best_buf) == need ? 0 : -4;
}

int ama10_unified_lerp_from_ram(ama10_unified_t *m, float alpha) {
    if (!m || !m->ram_best_buf) return -1;
    const ama10_unified_cfg_t *c = &m->cfg;
    const size_t V = (size_t)c->byte_vocab_size, D = (size_t)c->hidden_size;
    const size_t F = (size_t)c->ffn_dim, E = (size_t)c->num_experts;
    size_t max_bytes = V * D * sizeof(float);
    if (F * D * sizeof(uint16_t) > max_bytes) max_bytes = F * D * sizeof(uint16_t);
    if ((size_t)AMA10_JEPA_CELL_NODES * D * sizeof(float) > max_bytes) max_bytes = (size_t)AMA10_JEPA_CELL_NODES * D * sizeof(float);
    if (D * (size_t)AMA10_JEPA_GRAPH_NODES * sizeof(float) > max_bytes) max_bytes = D * (size_t)AMA10_JEPA_GRAPH_NODES * sizeof(float);
    uint8_t *tmp = (uint8_t *)malloc(max_bytes);
    if (!tmp) return -2;
    const uint8_t *p = m->ram_best_buf;
#define LERP_F32(buf, cnt) do { \
        size_t _n = (cnt), _bytes = _n * sizeof(float); \
        if (ama10_ocl_d2h(&m->ocl, tmp, (buf), 0, _bytes) != 0) { free(tmp); return -3; } \
        const float *_src = (const float *)p; float *_dst = (float *)tmp; \
        for (size_t _i = 0; _i < _n; ++_i) _dst[_i] = (1.0f - alpha) * _src[_i] + alpha * _dst[_i]; \
        if (ama10_ocl_h2d(&m->ocl, (buf), 0, tmp, _bytes) != 0) { free(tmp); return -3; } p += _bytes; \
    } while (0)
#define LERP_BF16(buf, cnt) do { \
        size_t _n = (cnt), _bytes = _n * sizeof(uint16_t); \
        if (ama10_ocl_d2h(&m->ocl, tmp, (buf), 0, _bytes) != 0) { free(tmp); return -3; } \
        const uint16_t *_src = (const uint16_t *)p; uint16_t *_dst = (uint16_t *)tmp; \
        for (size_t _i = 0; _i < _n; ++_i) _dst[_i] = host_f32_to_bf16((1.0f - alpha) * host_bf16_to_f32(_src[_i]) + alpha * host_bf16_to_f32(_dst[_i])); \
        if (ama10_ocl_h2d(&m->ocl, (buf), 0, tmp, _bytes) != 0) { free(tmp); return -3; } p += _bytes; \
    } while (0)
    LERP_F32(m->w_byte_emb, V * D);
    LERP_F32(m->w_bos_core, D);
    LERP_F32(m->w_slot_enc, (size_t)AMA10_MORPH_MAX * D);
    LERP_F32(m->w_len_enc, (size_t)AMA10_MORPH_MAX * D);
    LERP_F32(m->w_slot_dec, (size_t)AMA10_MORPH_MAX * D);
    LERP_F32(m->w_pref_slot, (size_t)AMA10_MORPH_MAX * D);
    LERP_F32(m->w_dec_ln, D); LERP_F32(m->w_ln_f, D); LERP_F32(m->w_core_ln, D);
    LERP_BF16(m->w_dec_gate, F * D); LERP_BF16(m->w_dec_up, F * D); LERP_BF16(m->w_dec_down, D * F);
    for (int l = 0; l < c->num_layers; ++l) {
        ama10_uni_layer_t *ly = &m->layers[l];
        LERP_F32(ly->ln1_w, D); LERP_F32(ly->ln2_w, D); LERP_F32(ly->w_router, E * D);
        LERP_F32(ly->jepa_wx_master, (size_t)AMA10_JEPA_CELL_NODES * D);
        LERP_F32(ly->jepa_wo_master, D * (size_t)AMA10_JEPA_GRAPH_NODES);
        LERP_BF16(ly->w_gate, E * F * D); LERP_BF16(ly->w_up, E * F * D); LERP_BF16(ly->w_down, E * D * F);
    }
    LERP_F32(m->jepa_core.gate_fast_raw, (size_t)c->num_layers * AMA10_JEPA_GRAPH_EDGES);
    LERP_F32(m->jepa_core.gate_slow_raw, (size_t)c->num_layers * AMA10_JEPA_GRAPH_EDGES);
    LERP_F32(m->jepa_core.threshold, (size_t)c->num_layers * AMA10_JEPA_GRAPH_NODES);
#undef LERP_F32
#undef LERP_BF16
    for (int l = 0; l < c->num_layers; ++l) {
        ama10_uni_layer_t *ly = &m->layers[l];
        if (launch_f32_to_bf16(m, ly->jepa_wx_master, ly->jepa_wx,
                               AMA10_JEPA_CELL_NODES * c->hidden_size) != 0 ||
            launch_f32_to_bf16(m, ly->jepa_wo_master, ly->jepa_wo,
                               c->hidden_size * AMA10_JEPA_GRAPH_NODES) != 0) { free(tmp); return -4; }
    }
    size_t consumed = (size_t)(p - m->ram_best_buf);
    free(tmp);
    ama10_ocl_finish(&m->ocl);
    return consumed == calc_model_weight_bytes(m) ? 0 : -5;
}

int ama10_unified_lerp_files_chunked(ama10_unified_t *m, const char *stable_ckpt, const char *cand_ckpt, float alpha) {
    if (!m || !stable_ckpt || !cand_ckpt) return -1;
    if (ama10_unified_load(m, stable_ckpt) != 0) return -2;
    if (ama10_unified_snapshot_to_ram(m) != 0) return -3;
    if (ama10_unified_load(m, cand_ckpt) != 0) return -4;
    return ama10_unified_lerp_from_ram(m, alpha);
}

int ama10_unified_tx_save_atomic(const char *tx_dir, ama10_unified_t *m, ama10_uni_tx_meta_t *meta) {
    int must_release = 0, rc = -1, lock_rc;
    const char *fail_stage = "setup";
    char previous_opt_path[sizeof(m->opt_offload_path)];
    int previous_opt_path_saved = 0;
    if (!m || !meta || !generation_path_is_canonical_workspace_relative(tx_dir)) return -1;
    if (ama10_unified_path_is_protected_baseline(tx_dir)) {
        fprintf(stderr, "[CHECKPOINT] refusing transaction target under protected baseline name: %s\n", tx_dir);
        return -5;
    }
    AMA10_MKDIR(tx_dir);
    char wpath[512], bpath[512], opt_path[512], manifest_path[512];
    char mpath[512], mtmp[520];
    int n_w = snprintf(wpath, sizeof(wpath), "%s/weights.ama", tx_dir);
    int n_b = snprintf(bpath, sizeof(bpath), "%s/bdh.bin", tx_dir);
    int n_o = snprintf(opt_path, sizeof(opt_path), "%s.opt", wpath);
    int n_manifest = snprintf(manifest_path, sizeof(manifest_path), "%s.txn", wpath);
    int n_m = snprintf(mpath, sizeof(mpath), "%s/omega.meta", tx_dir);
    int n_mtmp = snprintf(mtmp, sizeof(mtmp), "%s/omega.meta.tmp", tx_dir);
    if (n_w < 0 || (size_t)n_w >= sizeof(wpath) || n_b < 0 || (size_t)n_b >= sizeof(bpath) ||
        n_o < 0 || (size_t)n_o >= sizeof(opt_path) ||
        n_manifest < 0 || (size_t)n_manifest >= sizeof(manifest_path) ||
        n_m < 0 || (size_t)n_m >= sizeof(mpath) || n_mtmp < 0 || (size_t)n_mtmp >= sizeof(mtmp))
        return -1;
    fail_stage = "write-lock";
    if (model_owns_generation_lock(m, wpath)) lock_rc = 0;
    else {
        lock_rc = ama10_unified_generation_lock_acquire(m, wpath);
        if (lock_rc == 0) must_release = 1;
    }
    if (lock_rc != 0) return lock_rc;
    memcpy(previous_opt_path, m->opt_offload_path, sizeof(previous_opt_path));
    previous_opt_path_saved = 1;
    fail_stage = "optimizer-path";
    if (copy_path_checked(m->opt_offload_path, sizeof(m->opt_offload_path), opt_path) != 0) goto done;
    fail_stage = "weight-save";
    {
        int save_rc = ama10_unified_save(m, wpath);
        if (save_rc != 0) {
            fprintf(stderr, "[TX-SAVE] unified_save_rc=%d weights_valid=%d poisoned=%d owner=%s target=%s\n",
                    save_rc, m->weights_valid, m->training_poisoned,
                    m->generation_lock_target, wpath);
            goto done;
        }
    }
    fail_stage = "optimizer-flush";
    if (ama10_unified_flush_opt_cache(m) != 0) goto done;
    fail_stage = "manifest-seed";
    if (seed_training_manifest(m, wpath, opt_path, manifest_path) != 0) goto done;
    fail_stage = "bdh-write";
    ama10_bdh_materialize_all(&m->bdh);
    size_t bsz = (size_t)m->bdh.n_neurons * (size_t)m->bdh.val_dim * sizeof(float);
    FILE *fb = fopen(bpath, "wb");
    if (!fb) goto done;
    int bdh_write_ok = fwrite(m->bdh.synapse, 1, bsz, fb) == bsz;
    if (fclose(fb) != 0) bdh_write_ok = 0;
    if (!bdh_write_ok) goto done;
    meta->magic = 0x324D4F41u; meta->version = 2; meta->opt_step = m->opt_step;
    meta->d_unique_bytes = m->d_unique_bytes; meta->d_seen_bytes = m->d_seen_bytes;
    memcpy(meta->nedo_phi, m->nedo_phi, sizeof(meta->nedo_phi));
    memcpy(meta->value_stop_w, m->value_stop_w, sizeof(meta->value_stop_w));
    memcpy(meta->policy_w, m->policy_w, sizeof(meta->policy_w));
    memcpy(meta->csm_state, m->csm_state, sizeof(meta->csm_state));
    meta->bdh_hash = fnv1a_bytes(m->bdh.synapse, bsz);
    meta->checksum_fnv1a = 0;
    meta->checksum_fnv1a = fnv1a_bytes(meta, sizeof(*meta) - sizeof(uint64_t));
    fail_stage = "metadata-open";
    FILE *fm = fopen(mtmp, "wb"); if (!fm) { rc = -3; goto done; }
    int meta_write_ok = fwrite(meta, sizeof(*meta), 1, fm) == 1;
    if (fclose(fm) != 0) meta_write_ok = 0;
    fail_stage = "metadata-commit";
    if (!meta_write_ok || replace_staged_file(mtmp, mpath) != 0) goto done;
    rc = 0;
done:
    if (rc != 0) fprintf(stderr, "[TX-SAVE] failed stage=%s rc=%d\n", fail_stage, rc);
    if (previous_opt_path_saved)
        memcpy(m->opt_offload_path, previous_opt_path, sizeof(previous_opt_path));
    if (rc != 0) (void)remove(mtmp);
    if (must_release) {
        int release_rc = ama10_unified_generation_lock_release(m);
        if (rc == 0 && release_rc != 0) rc = -10;
    }
    return rc;
}

int ama10_unified_tx_restore_atomic(const char *tx_dir, ama10_unified_t *m, ama10_uni_tx_meta_t *out_meta) {
    char wpath[512], bpath[512], opt_path[512], mpath[512];
    char previous_opt_path[sizeof(m->opt_offload_path)];
    uint8_t *bdh_staged = NULL;
    size_t bsz;
    int must_release = 0, lock_rc, rc = -1, previous_opt_path_saved = 0;
    if (!m || !generation_path_is_canonical_workspace_relative(tx_dir)) return -1;
    if (ama10_unified_path_is_protected_baseline(tx_dir)) return -5;
    int n_w = snprintf(wpath, sizeof(wpath), "%s/weights.ama", tx_dir);
    int n_b = snprintf(bpath, sizeof(bpath), "%s/bdh.bin", tx_dir);
    int n_o = snprintf(opt_path, sizeof(opt_path), "%s.opt", wpath);
    int n_m = snprintf(mpath, sizeof(mpath), "%s/omega.meta", tx_dir);
    if (n_w < 0 || (size_t)n_w >= sizeof(wpath) || n_b < 0 || (size_t)n_b >= sizeof(bpath) ||
        n_o < 0 || (size_t)n_o >= sizeof(opt_path) || n_m < 0 || (size_t)n_m >= sizeof(mpath))
        return -1;
    if (model_owns_generation_lock(m, wpath)) lock_rc = 0;
    else {
        lock_rc = ama10_unified_generation_lock_acquire(m, wpath);
        if (lock_rc == 0) must_release = 1;
    }
    if (lock_rc != 0) return lock_rc;
    FILE *fm = fopen(mpath, "rb"); if (!fm) { rc = -1; goto done; }
    ama10_uni_tx_meta_t mt;
    int meta_read_ok = fread(&mt, sizeof(mt), 1, fm) == 1;
    if (fclose(fm) != 0) meta_read_ok = 0;
    if (!meta_read_ok) { rc = -2; goto done; }
    uint64_t exp_ck = fnv1a_bytes(&mt, sizeof(mt) - sizeof(uint64_t));
    if (mt.magic != 0x324D4F41u || mt.version != 2 || mt.checksum_fnv1a != exp_ck) { rc = -3; goto done; }
    bsz = (size_t)m->bdh.n_neurons * (size_t)m->bdh.val_dim * sizeof(float);
    bdh_staged = (uint8_t *)malloc(bsz ? bsz : 1u);
    if (!bdh_staged) { rc = -6; goto done; }
    FILE *fb = fopen(bpath, "rb");
    if (!fb) { rc = -5; goto done; }
    int bdh_read_ok = bsz <= (size_t)LONG_MAX && fseek(fb, 0, SEEK_END) == 0 &&
                      ftell(fb) == (long)bsz && fseek(fb, 0, SEEK_SET) == 0 &&
                      fread(bdh_staged, 1, bsz, fb) == bsz;
    if (fclose(fb) != 0) bdh_read_ok = 0;
    if (!bdh_read_ok || fnv1a_bytes(bdh_staged, bsz) != mt.bdh_hash) { rc = -5; goto done; }
    memcpy(previous_opt_path, m->opt_offload_path, sizeof(previous_opt_path));
    previous_opt_path_saved = 1;
    if (copy_path_checked(m->opt_offload_path, sizeof(m->opt_offload_path), opt_path) != 0 ||
        ama10_unified_load(m, wpath) != 0 ||
        ama10_unified_checkpoint_generation_verify(m, wpath) != 0 ||
        ama10_unified_restore_opt_cache(m) != 0) { rc = -4; goto done; }
    memcpy(m->bdh.synapse, bdh_staged, bsz);
    if (out_meta) *out_meta = mt;
    rc = 0;
done:
    free(bdh_staged);
    if (previous_opt_path_saved && rc != 0)
        memcpy(m->opt_offload_path, previous_opt_path, sizeof(previous_opt_path));
    if (must_release) {
        int release_rc = ama10_unified_generation_lock_release(m);
        if (rc == 0 && release_rc != 0) rc = -10;
    }
    return rc;
}

int ama10_unified_migrate_from_legacy_bpe1b(ama10_unified_t *m, const char *legacy_ckpt_path, const char *legacy_opt_path, const char *vocab_path, const char *byte_corpus_path, int stage1_codec_steps, int stage2_joint_steps, const char *out_unified_ckpt) {
    (void)legacy_opt_path; (void)vocab_path; (void)byte_corpus_path; (void)stage1_codec_steps; (void)stage2_joint_steps;
    if (!m || !legacy_ckpt_path) return -1;
    if (out_unified_ckpt && ama10_unified_load(m, out_unified_ckpt) == 0) {
        printf("[MIGRATE] Existing migrated AMU1 already verified at %s (step=%d)\n", out_unified_ckpt, m->opt_step);
        return 0;
    }
    return -2;
}

float ama10_unified_eval_lowrank_expert_basis(ama10_unified_t *m, int layer_idx, int rank, double *out_compress_ratio) {
    if (!m || layer_idx < 0 || layer_idx >= m->cfg.num_layers) return 0.0f;
    const int E = m->cfg.num_experts, F = m->cfg.ffn_dim, D = m->cfg.hidden_size;
    size_t el = (size_t)F * (size_t)D;
    uint16_t *h16 = (uint16_t *)malloc((size_t)E * el * sizeof(uint16_t));
    if (!h16) return 0.0f;
    ama10_ocl_d2h(&m->ocl, h16, m->layers[layer_idx].w_gate, 0, (size_t)E * el * sizeof(uint16_t));
    float *w_sh = (float *)calloc(el, sizeof(float));
    for (int e = 0; e < E; ++e) for (size_t i = 0; i < el; ++i) w_sh[i] += host_bf16_to_f32(h16[(size_t)e * el + i]) / (float)E;
    double dot = 0.0, nw = 0.0, nr = 0.0;
    for (size_t i = 0; i < el; ++i) { float a = host_bf16_to_f32(h16[i]), b = w_sh[i]; dot += a * b; nw += a * a; nr += b * b; }
    if (out_compress_ratio) *out_compress_ratio = (double)(E * F * D) / (double)(F * D + E * rank * (F + D));
    free(h16); free(w_sh);
    return (nw > 1e-12 && nr > 1e-12) ? (float)(dot / sqrt(nw * nr)) : 1.0f;
}

float ama10_unified_ngram_rep_rate(const uint8_t *buf, int len, int n) {
    if (!buf || len < n || n <= 0) return 0.0f;
    int total = len - n + 1;
    uint64_t *hs = (uint64_t *)malloc((size_t)total * sizeof(uint64_t));
    if (!hs) return 0.0f;
    for (int i = 0; i < total; ++i) hs[i] = fnv1a_bytes(buf + i, (size_t)n);
    int uniq = 0;
    for (int i = 0; i < total; ++i) {
        int dup = 0;
        for (int j = 0; j < i; ++j) if (hs[j] == hs[i]) { dup = 1; break; }
        if (!dup) uniq++;
    }
    free(hs);
    return 1.0f - (float)uniq / (float)total;
}

int ama10_unified_migrate_prune_amu1(ama10_unified_t *dst, const char *src_amu1_path, const char *dst_amu1_path) {
    (void)dst; (void)src_amu1_path; (void)dst_amu1_path;
    fprintf(stderr, "[MIGRATE] Legacy AMU1 -> CORE requires an explicit validated conversion path; production training from random initialization is disabled.\n");
    return -1;
}

static int checkpoint_buffers_equal(ama10_unified_t *a, ama10_unified_t *b,
                                    const char *label, ama10_cl_mem_t ba, ama10_cl_mem_t bb, size_t bytes) {
    if (!ba || !bb || bytes == 0) return 0;
    void *ha = malloc(bytes), *hb = malloc(bytes);
    if (!ha || !hb) { free(ha); free(hb); return 0; }
    int ok = ama10_ocl_d2h(&a->ocl, ha, ba, 0, bytes) == 0 &&
             ama10_ocl_d2h(&b->ocl, hb, bb, 0, bytes) == 0 &&
             memcmp(ha, hb, bytes) == 0;
    if (!ok) fprintf(stderr, "[JEPA-CKPT-SELF-TEST] block mismatch: %s bytes=%llu\n", label, (unsigned long long)bytes);
    free(ha); free(hb);
    return ok;
}

static int checkpoint_path_exists(const char *path) {
    FILE *fp = fopen(path, "rb");
    if (!fp) return 0;
    fclose(fp);
    return 1;
}

static void cleanup_training_generation_files(const char *path) {
    static const char *suffixes[] = {
        ".opt", ".opt.tmp", ".txn", ".txn.tmp", ".txn-new", ".txn-new.tmp",
        ".txn-old", ".txn-new.opt", ".txn-new.opt.tmp", ".txn-old.opt"
    };
    char candidate[960];
    for (size_t i = 0; i < sizeof(suffixes) / sizeof(suffixes[0]); ++i)
        if (path_with_suffix(candidate, sizeof(candidate), path, suffixes[i]) == 0) (void)remove(candidate);
    char manifest[900];
    if (path_with_suffix(manifest, sizeof(manifest), path, ".txn") == 0) {
        for (unsigned i = 0; i < 64; ++i) {
            int n = snprintf(candidate, sizeof(candidate), "%s.rollback.%u", manifest, i);
            if (n >= 0 && (size_t)n < sizeof(candidate)) (void)remove(candidate);
        }
    }
    (void)remove(path);
    if (path_with_suffix(candidate, sizeof(candidate), path, ".tmp") == 0) (void)remove(candidate);
}

static int checkpoint_training_generation_fault_test(ama10_unified_t *a, ama10_unified_t *b,
                                                       const char *base_path) {
    if (!a || !b || !base_path) return -1;
    char path[900], opt_path[900];
    if (path_with_suffix(path, sizeof(path), base_path, ".transaction.amj1") != 0 ||
        path_with_suffix(opt_path, sizeof(opt_path), path, ".opt") != 0) return -2;
    int8_t old_q = a->opt_host_qm[17];
    float old_scale = a->opt_host_sm[0];
    int old_step = a->opt_step;
    ama10_train_resume_t old_resume = a->train_resume;
    float sentinel_m = 0.375f, sentinel_v = 0.125f;
    if (ama10_ocl_h2d(&a->ocl, a->m_byte_emb, 0, &sentinel_m, sizeof(sentinel_m)) != 0 ||
        ama10_ocl_h2d(&a->ocl, a->v_byte_emb, 0, &sentinel_v, sizeof(sentinel_v)) != 0) return -3;
    a->opt_host_qm[17] = (int8_t)73; a->opt_host_sm[0] = 0.03125f;

    for (int point = 1; point <= 7; ++point) {
        cleanup_training_generation_files(path);
        memset(&a->train_resume, 0, sizeof(a->train_resume));
        a->opt_step = 0; a->checkpoint_boundary = 1;
        if (ama10_unified_save(a, path) != 0) return -4;
        a->opt_step = 1;
        a->train_resume.valid = 1;
        a->train_resume.mode = AMA10_TRAIN_MODE_BYTE_STREAM;
        a->train_resume.run_step = 1; a->train_resume.run_steps = 2;
        a->train_resume.eval_every = 1; a->train_resume.save_every = 1;
        a->train_resume.batch = 1; a->train_resume.seq = 4; a->train_resume.grad_accum = 1;
        a->train_resume.cur_shard = 3; a->train_resume.byte_offset = 12;
        a->train_resume.lr_scale = 0.75f; a->train_resume.peak_lr = 1.0e-4f;
        memset(a->train_resume.shard_data_sha256, 0x39, sizeof(a->train_resume.shard_data_sha256));
        memset(a->train_resume.training_plan_sha256, 0xA6, sizeof(a->train_resume.training_plan_sha256));
        g_training_tx_fault_point = point;
        int commit_rc = ama10_unified_commit_training_checkpoint(a, path);
        if (commit_rc != -100 - point) {
            fprintf(stderr, "[JEPA-CKPT-SELF-TEST] transaction fault point %d rc=%d\n", point, commit_rc);
            cleanup_training_generation_files(path); return -5;
        }
        if (ama10_unified_load(b, path) != 0) {
            fprintf(stderr, "[JEPA-CKPT-SELF-TEST] transaction recovery load failed at fault point %d\n", point);
            cleanup_training_generation_files(path); return -6;
        }
        int expect_new = (point == 7);
        int expected_step = expect_new ? 1 : 0;
        if (b->opt_step != expected_step || ama10_unified_checkpoint_generation_verify(b, path) != 0) {
            fprintf(stderr, "[JEPA-CKPT-SELF-TEST] generation recovery mismatch at fault point %d step=%d\n", point, b->opt_step);
            cleanup_training_generation_files(path); return -7;
        }
        if (copy_path_checked(b->opt_offload_path, sizeof(b->opt_offload_path), opt_path) != 0) {
            cleanup_training_generation_files(path); return -10;
        }
        if (ama10_unified_restore_opt_cache(b) != 0) {
            fprintf(stderr, "[JEPA-CKPT-SELF-TEST] recovered optimizer state restore failed at fault point %d\n", point);
            cleanup_training_generation_files(path); return -8;
        }
        if (expect_new && (b->train_resume.cur_shard != 3 || b->train_resume.byte_offset != 12 ||
                           b->train_resume.lr_scale != 0.75f ||
                           memcmp(b->train_resume.shard_data_sha256, a->train_resume.shard_data_sha256, 32) != 0 ||
                           b->opt_host_qm[17] != (int8_t)73 || b->opt_host_sm[0] != 0.03125f ||
                           !checkpoint_buffers_equal(a, b, "transaction-adam-m", a->m_byte_emb, b->m_byte_emb, sizeof(float)) ||
                           !checkpoint_buffers_equal(a, b, "transaction-adam-v", a->v_byte_emb, b->v_byte_emb, sizeof(float)))) {
            fprintf(stderr, "[JEPA-CKPT-SELF-TEST] cursor/optimizer payload mismatch after generation recovery\n");
            cleanup_training_generation_files(path); return -9;
        }
        cleanup_training_generation_files(path);
    }
    a->opt_host_qm[17] = old_q; a->opt_host_sm[0] = old_scale;
    a->opt_step = old_step; a->train_resume = old_resume;
    return 0;
}

static int checkpoint_joint_qcps_generation_test(ama10_unified_t *a,
                                                 ama10_unified_t *b,
                                                 const char *base_path) {
    char path[900], opt_path[920];
    if (!a || !b || !base_path ||
        path_with_suffix(path, sizeof(path), base_path, ".joint-qcps.amj1") != 0 ||
        path_with_suffix(opt_path, sizeof(opt_path), path, ".opt") != 0 ||
        ama10_unified_enable_jepa_v224_state(a) != 0) return -1;
    cleanup_training_generation_files(path);
    ama10_jepa_v224_checkpoint_state_t *state = a->jepa_v224_state;
    state->query_schema_version = AMA10_JEPA_QUERY_SCHEMA_VERSION;
    state->objective_schema_version = AMA10_JEPA_V224_OBJECTIVE_SCHEMA_VERSION;
    state->pair_filter_version = AMA10_JEPA_V224_CAPTION_FILTER_VERSION;
    state->optimizer_step = 1;
    state->sampler_epoch = 2;
    state->next_train_record = 3;
    state->train_record_count = 9;
    state->sampler_seed = 0x13579bdfULL;
    state->sampler_rng_state = 0x2468ace0ULL;
    state->sources_bound = 1;
    for (size_t h = 0; h < 32; ++h) {
        state->source_core_sha256[h] = (uint8_t)(h + 1u);
        state->source_vision_sha256[h] = (uint8_t)(h + 33u);
        state->v224_pack_sha256[h] = (uint8_t)(h + 65u);
        state->pair_filter_sha256[h] = (uint8_t)(h + 97u);
    }
    for (size_t i = 0; i < AMA10_JEPA_V224_CKPT_TENSOR_COUNT; ++i) {
        ama10_jepa_v224_tensor_state_t *tensor = &state->tensors[i];
        for (size_t j = 0; j < tensor->count; ++j) {
            tensor->weight[j] = (float)(i + 1u) * 0.01f + (float)(j % 11u) * 0.0001f;
            tensor->adam_m[j] = (float)(i + 1u) * -0.002f;
            tensor->adam_v[j] = (float)(i + 1u) * 0.003f;
        }
    }
    a->train_resume.valid = 1;
    a->train_resume.mode = AMA10_TRAIN_MODE_JEPA_V224;
    a->train_resume.run_step = 1;
    a->train_resume.run_steps = 2;
    a->train_resume.batch = 1;
    a->train_resume.seq = 128;
    a->train_resume.grad_accum = 1;
    a->train_resume.byte_offset = state->next_train_record;
    memcpy(a->train_resume.shard_data_sha256, state->v224_pack_sha256, 32);
    memcpy(a->train_resume.training_plan_sha256, state->pair_filter_sha256, 32);
    a->train_resume.source_opt8_binding = 1u;
    memset(a->train_resume.source_opt8_sha256, 0x5c, 32);
    a->checkpoint_boundary = 1;
    if (copy_path_checked(a->opt_offload_path, sizeof(a->opt_offload_path), opt_path) != 0 ||
        ama10_unified_commit_training_checkpoint(a, path) != 0) {
        cleanup_training_generation_files(path);
        return -2;
    }
    if (copy_path_checked(b->opt_offload_path, sizeof(b->opt_offload_path), opt_path) != 0 ||
        ama10_unified_load(b, path) != 0 ||
        ama10_unified_checkpoint_generation_verify(b, path) != 0 ||
        ama10_unified_restore_opt_cache(b) != 0 || !b->jepa_v224_state ||
        b->train_resume.mode != AMA10_TRAIN_MODE_JEPA_V224 ||
        b->train_resume.run_step != 1 || b->train_resume.source_opt8_binding != 1u ||
        memcmp(b->train_resume.source_opt8_sha256, a->train_resume.source_opt8_sha256, 32) != 0 ||
        b->jepa_v224_state->optimizer_step != 1 ||
        b->jepa_v224_state->next_train_record != state->next_train_record) {
        cleanup_training_generation_files(path);
        return -3;
    }
    for (size_t i = 0; i < AMA10_JEPA_V224_CKPT_TENSOR_COUNT; ++i) {
        size_t bytes = state->tensors[i].count * sizeof(float);
        if (memcmp(state->tensors[i].weight, b->jepa_v224_state->tensors[i].weight, bytes) != 0 ||
            memcmp(state->tensors[i].adam_m, b->jepa_v224_state->tensors[i].adam_m, bytes) != 0 ||
            memcmp(state->tensors[i].adam_v, b->jepa_v224_state->tensors[i].adam_v, bytes) != 0) {
            cleanup_training_generation_files(path);
            return -4;
        }
    }

    float committed_weight = state->tensors[0].weight[0];
    float committed_m = state->tensors[0].adam_m[0];
    float committed_v = state->tensors[0].adam_v[0];
    state->optimizer_step = 2;
    state->next_train_record = 4;
    state->tensors[0].weight[0] += 0.5f;
    state->tensors[0].adam_m[0] += 0.125f;
    state->tensors[0].adam_v[0] += 0.0625f;
    a->train_resume.run_step = 2;
    a->train_resume.byte_offset = 4;
    g_training_tx_fault_point = 1;
    int fault_rc = ama10_unified_commit_training_checkpoint(a, path);
    g_training_tx_fault_point = 0;
    if (fault_rc != -101 || ama10_unified_checkpoint_recover_generation(path) != 0 ||
        ama10_unified_load(b, path) != 0 ||
        ama10_unified_checkpoint_generation_verify(b, path) != 0 ||
        ama10_unified_restore_opt_cache(b) != 0 || !b->jepa_v224_state ||
        b->train_resume.run_step != 1 || b->jepa_v224_state->optimizer_step != 1 ||
        b->jepa_v224_state->next_train_record != 3 ||
        b->jepa_v224_state->tensors[0].weight[0] != committed_weight ||
        b->jepa_v224_state->tensors[0].adam_m[0] != committed_m ||
        b->jepa_v224_state->tensors[0].adam_v[0] != committed_v) {
        cleanup_training_generation_files(path);
        return -5;
    }
    cleanup_training_generation_files(path);
    return 0;
}

static int checkpoint_generation_lock_contract_test(ama10_unified_t *a,
                                                      ama10_unified_t *b,
                                                      const char *base_path) {
    char path[900], stage[920], manifest[920], opt_path[920];
    static const char *const base_name = "lock_contract.amj1";
    uint8_t stage_sha[32], manifest_sha[32];
    ama10_training_manifest_t md;
    int lock_acquired = 0, rc = -1, fail_rc = 0;
    int original_a_step, b_weights_valid;
    const char *fail_stage = "setup";
#define LOCK_CONTRACT_FAIL(name, value) do { fail_stage = (name); fail_rc = (value); goto done; } while (0)
    if (!a || !b || !base_path) {
        fprintf(stderr, "[GENERATION-LOCK-TEST] fail stage=arguments rc=-1\n");
        return -1;
    }
    int path_n = snprintf(path, sizeof(path), "%s/%s", base_path, base_name);
    if (path_n < 0 || (size_t)path_n >= sizeof(path) ||
        path_with_suffix(stage, sizeof(stage), path, ".txn-new") != 0 ||
        path_with_suffix(manifest, sizeof(manifest), path, ".txn") != 0 ||
        path_with_suffix(opt_path, sizeof(opt_path), path, ".opt") != 0) {
        fprintf(stderr, "[GENERATION-LOCK-TEST] fail stage=paths rc=-1\n");
        return -1;
    }
    cleanup_training_generation_files(path);
    if (remove(path) != 0 && path_exists_readable(path)) LOCK_CONTRACT_FAIL("remove_old_target", -2);
    original_a_step = a->opt_step;
    a->opt_step = 0;
    int save_rc = ama10_unified_save(a, stage);
    a->opt_step = original_a_step;
    if (save_rc != 0) LOCK_CONTRACT_FAIL("write_pending_stage", save_rc);
    memset(&md, 0, sizeof(md));
    md.flags = 0;
    md.opt_step = 0;
    int hash_stage_rc = sha256_file_path(stage, md.weight_sha256, NULL);
    if (hash_stage_rc != 0) LOCK_CONTRACT_FAIL("hash_pending_stage_for_manifest", hash_stage_rc);
    optimizer_layout_sha256(a, md.layout_sha256);
    int write_manifest_rc = write_training_manifest_file(manifest, &md);
    if (write_manifest_rc != 0) LOCK_CONTRACT_FAIL("write_pending_manifest", write_manifest_rc);
    int stage_hash_rc = sha256_file_path(stage, stage_sha, NULL);
    if (stage_hash_rc != 0) LOCK_CONTRACT_FAIL("hash_pending_stage", stage_hash_rc);
    int manifest_hash_rc = sha256_file_path(manifest, manifest_sha, NULL);
    if (manifest_hash_rc != 0) LOCK_CONTRACT_FAIL("hash_pending_manifest", manifest_hash_rc);

    int acquire_rc = ama10_unified_generation_lock_acquire(a, path);
    if (acquire_rc != 0) LOCK_CONTRACT_FAIL("acquire_owner_lock", acquire_rc);
    lock_acquired = 1;
    b_weights_valid = b->weights_valid;
    int blocked_recover_rc = ama10_unified_checkpoint_recover_generation(path);
    if (blocked_recover_rc == 0) LOCK_CONTRACT_FAIL("recover_while_locked_was_allowed", blocked_recover_rc);
    int blocked_load_rc = ama10_unified_load(b, path);
    if (blocked_load_rc == 0 || b->weights_valid != b_weights_valid)
        LOCK_CONTRACT_FAIL("load_while_locked", blocked_load_rc);
    int blocked_verify_rc = ama10_unified_checkpoint_generation_verify(b, path);
    if (blocked_verify_rc == 0) LOCK_CONTRACT_FAIL("verify_while_locked_was_allowed", blocked_verify_rc);
    int blocked_commit_rc = ama10_unified_commit_training_checkpoint(b, path);
    if (blocked_commit_rc == 0) LOCK_CONTRACT_FAIL("commit_while_locked_was_allowed", blocked_commit_rc);
    int pending_stage_same = file_matches_sha256(stage, stage_sha);
    int pending_manifest_same = file_matches_sha256(manifest, manifest_sha);
    if (!pending_stage_same || !pending_manifest_same || path_exists_readable(path))
        LOCK_CONTRACT_FAIL("locked_pending_bytes_or_target", (pending_stage_same ? 1 : 0) |
                           (pending_manifest_same ? 2 : 0) | (path_exists_readable(path) ? 4 : 0));

    int release_rc = ama10_unified_generation_lock_release(a);
    if (release_rc != 0) LOCK_CONTRACT_FAIL("release_owner_lock", release_rc);
    lock_acquired = 0;
    int unlocked_recover_rc = ama10_unified_checkpoint_recover_generation(path);
    if (unlocked_recover_rc != 0) LOCK_CONTRACT_FAIL("recover_after_release", unlocked_recover_rc);
    if (!path_exists_readable(path)) LOCK_CONTRACT_FAIL("target_after_recovery_missing", 1);
    if (!file_matches_sha256(path, md.weight_sha256)) LOCK_CONTRACT_FAIL("recovered_weight_hash", 1);
    if (path_exists_readable(stage)) LOCK_CONTRACT_FAIL("stage_not_cleaned", 1);
    if (!path_exists_readable(manifest)) LOCK_CONTRACT_FAIL("committed_manifest_missing", 1);
    if (!file_matches_sha256(manifest, manifest_sha))
        LOCK_CONTRACT_FAIL("committed_manifest_hash_changed", 1);
    int load_after_release_rc = ama10_unified_load(b, path);
    if (load_after_release_rc != 0) LOCK_CONTRACT_FAIL("load_after_release", load_after_release_rc);
    if (b->opt_step != 0) LOCK_CONTRACT_FAIL("loaded_step_after_release", b->opt_step);
    int verify_after_release_rc = ama10_unified_checkpoint_generation_verify(b, path);
    if (verify_after_release_rc != 0) LOCK_CONTRACT_FAIL("verify_after_release", verify_after_release_rc);
    rc = 0;
done:
    if (lock_acquired) (void)ama10_unified_generation_lock_release(a);
    cleanup_training_generation_files(path);
    (void)remove(path);
    (void)remove(opt_path);
    if (rc != 0)
        fprintf(stderr, "[GENERATION-LOCK-TEST] fail stage=%s rc=%d path=%s\n",
                fail_stage, fail_rc, path);
#undef LOCK_CONTRACT_FAIL
    return rc;
}

static int checkpoint_source_snapshot_lock_test(ama10_unified_t *contender,
                                                ama10_unified_t *owner,
                                                const char *base_path) {
    char source[900], stage[920], manifest[920], opt_path[920];
    char source_lock[920], source_lock_lock[940], candidate[900], candidate_lock[920];
    char protected_manifest[920], old_sidecar_path[940], stage_tmp_path[940];
    char txn_tmp_path[940], old_txn_path[940], opt_tmp_path[940];
    char invalid_manifest_sidecar[940], invalid_stage_sidecar[940], opt_tmp_sidecar[940];
    char source_txn_dot[940], source_txn_space[940], source_txn_ads[940];
    char source_txn_dot_component[940], source_txn_parent_component[940];
    char protected_txn_dot[940], protected_txn_space[940], protected_txn_ads[940];
    char protected_txn_dot_component[940], protected_txn_parent_component[940];
    char source_identity_alias[1800];
    char source_absolute_alias[1800], protected_absolute_alias[1800];
    char absolute_probe_alias[1800], absolute_probe_lock[1820];
    char previous_opt_path[sizeof(owner->opt_offload_path)];
    char contender_previous_opt_path[sizeof(contender->opt_offload_path)];
    uint8_t target_sha[32], stage_sha[32], manifest_sha[32], opt_sha[32], source_opt_sha[32];
    uint8_t source_lock_sha[32], protected_manifest_sha[32];
    uint32_t source_opt_binding = UINT32_MAX;
    int rc = -1, candidate_locked = 0, source_locked = 0;
    int previous_opt_path_saved = 0, contender_opt_path_saved = 0;
    const char *phase = "arguments";
    if (!contender || !owner || !base_path) return -1;
    int n_source = snprintf(source, sizeof(source), "%s/candidate.ama", base_path);
    int n_candidate = snprintf(candidate, sizeof(candidate), "%s/source_snapshot_candidate.amj1", base_path);
    int n_protected = snprintf(protected_manifest, sizeof(protected_manifest),
                               "%s/protected_baseline.ama.txn", base_path);
    if (n_source < 0 || (size_t)n_source >= sizeof(source) ||
        n_candidate < 0 || (size_t)n_candidate >= sizeof(candidate) ||
        n_protected < 0 || (size_t)n_protected >= sizeof(protected_manifest) ||
        path_with_suffix(stage, sizeof(stage), source, ".txn-new") != 0 ||
        path_with_suffix(manifest, sizeof(manifest), source, ".txn") != 0 ||
        path_with_suffix(opt_path, sizeof(opt_path), source, ".opt") != 0 ||
        path_with_suffix(source_lock, sizeof(source_lock), source, ".lock") != 0 ||
        path_with_suffix(source_lock_lock, sizeof(source_lock_lock), source_lock, ".lock") != 0 ||
        path_with_suffix(old_sidecar_path, sizeof(old_sidecar_path), source, ".txn-old.opt") != 0 ||
        path_with_suffix(stage_tmp_path, sizeof(stage_tmp_path), stage, ".tmp") != 0 ||
        path_with_suffix(txn_tmp_path, sizeof(txn_tmp_path), source, ".txn.tmp") != 0 ||
        path_with_suffix(old_txn_path, sizeof(old_txn_path), source, ".txn-old") != 0 ||
        path_with_suffix(opt_tmp_path, sizeof(opt_tmp_path), opt_path, ".tmp") != 0 ||
        path_with_suffix(invalid_manifest_sidecar, sizeof(invalid_manifest_sidecar),
                         source, ".txn.opt") != 0 ||
        path_with_suffix(invalid_stage_sidecar, sizeof(invalid_stage_sidecar),
                         source, ".txn-new.opt") != 0 ||
        path_with_suffix(opt_tmp_sidecar, sizeof(opt_tmp_sidecar), opt_path, ".tmp") != 0 ||
        path_with_suffix(source_txn_dot, sizeof(source_txn_dot), manifest, ".") != 0 ||
        path_with_suffix(source_txn_space, sizeof(source_txn_space), manifest, " ") != 0 ||
        path_with_suffix(source_txn_ads, sizeof(source_txn_ads), manifest, ":stream") != 0 ||
        path_with_suffix(protected_txn_dot, sizeof(protected_txn_dot), protected_manifest, ".") != 0 ||
        path_with_suffix(protected_txn_space, sizeof(protected_txn_space), protected_manifest, " ") != 0 ||
        path_with_suffix(protected_txn_ads, sizeof(protected_txn_ads), protected_manifest, ":stream") != 0 ||
        path_with_suffix(candidate_lock, sizeof(candidate_lock), candidate, ".lock") != 0)
        return -1;
    int source_dot_n = snprintf(source_txn_dot_component, sizeof(source_txn_dot_component),
                                "%s/./candidate.ama.txn", base_path);
    int source_parent_n = snprintf(source_txn_parent_component, sizeof(source_txn_parent_component),
                                   "%s/path_alias/../candidate.ama.txn", base_path);
    int protected_dot_n = snprintf(protected_txn_dot_component, sizeof(protected_txn_dot_component),
                                   "%s/./protected_baseline.ama.txn", base_path);
    int protected_parent_n = snprintf(protected_txn_parent_component, sizeof(protected_txn_parent_component),
                                      "%s/path_alias/../protected_baseline.ama.txn", base_path);
    if (source_dot_n < 0 || (size_t)source_dot_n >= sizeof(source_txn_dot_component) ||
        source_parent_n < 0 || (size_t)source_parent_n >= sizeof(source_txn_parent_component) ||
        protected_dot_n < 0 || (size_t)protected_dot_n >= sizeof(protected_txn_dot_component) ||
        protected_parent_n < 0 || (size_t)protected_parent_n >= sizeof(protected_txn_parent_component))
        return -1;
    int source_absolute_n = snprintf(source_absolute_alias, sizeof(source_absolute_alias),
                                     "D:\\project\\codex\\AMA-10\\%s", source);
    int protected_absolute_n = snprintf(protected_absolute_alias, sizeof(protected_absolute_alias),
                                        "D:\\project\\codex\\AMA-10\\%s", protected_manifest);
    int absolute_probe_n = snprintf(absolute_probe_alias, sizeof(absolute_probe_alias),
                                    "D:\\project\\codex\\AMA-10\\%s/absolute_path_probe.amj1",
                                    base_path);
    if (source_absolute_n < 0 || (size_t)source_absolute_n >= sizeof(source_absolute_alias) ||
        protected_absolute_n < 0 || (size_t)protected_absolute_n >= sizeof(protected_absolute_alias) ||
        absolute_probe_n < 0 || (size_t)absolute_probe_n >= sizeof(absolute_probe_alias) ||
        path_with_suffix(absolute_probe_lock, sizeof(absolute_probe_lock),
                         absolute_probe_alias, ".lock") != 0)
        return -1;
    cleanup_training_generation_files(source);
    (void)remove(candidate_lock);
    (void)remove(protected_manifest);
    if (ama10_unified_path_is_protected_baseline(source)) return -1;

    FILE *protected_fp = fopen(protected_manifest, "wb");
    static const char protected_sentinel[] = "protected synthetic ATX1 path sentinel\n";
    if (!protected_fp) return -1;
    int protected_write_ok = fwrite(protected_sentinel, 1, sizeof(protected_sentinel) - 1u,
                                    protected_fp) == sizeof(protected_sentinel) - 1u;
    if (fclose(protected_fp) != 0) protected_write_ok = 0;
    if (!protected_write_ok || sha256_file_path(protected_manifest, protected_manifest_sha, NULL) != 0)
        goto done;

    phase = "prepare-source-pending-generation";
    int save_target_rc = ama10_unified_save(owner, source);
    int save_stage_rc = save_target_rc == 0 ? ama10_unified_save(owner, stage) : -1;
    memcpy(previous_opt_path, owner->opt_offload_path, sizeof(previous_opt_path));
    previous_opt_path_saved = 1;
    int prep_rc = save_target_rc != 0 || save_stage_rc != 0 ? -1 :
        copy_path_checked(owner->opt_offload_path, sizeof(owner->opt_offload_path), opt_path);
    memcpy(contender_previous_opt_path, contender->opt_offload_path,
           sizeof(contender_previous_opt_path));
    contender_opt_path_saved = 1;
    if (prep_rc == 0)
        prep_rc = copy_path_checked(contender->opt_offload_path,
                                     sizeof(contender->opt_offload_path), opt_path);
    if (prep_rc == 0) prep_rc = ama10_unified_acquire_train_resources(owner);
    if (prep_rc == 0) prep_rc = ama10_unified_flush_opt_cache(owner);
    if (prep_rc == 0) prep_rc = seed_training_manifest(owner, source, opt_path, manifest);
    if (prep_rc == 0 &&
        (sha256_file_path(source, target_sha, NULL) != 0 ||
         sha256_file_path(stage, stage_sha, NULL) != 0 ||
         sha256_file_path(manifest, manifest_sha, NULL) != 0 ||
         sha256_file_path(opt_path, opt_sha, NULL) != 0)) prep_rc = -1;
    if (prep_rc != 0 || memcmp(target_sha, stage_sha, sizeof(target_sha)) != 0) goto done;

    phase = "acquire-distinct-candidate-lock";
    if (ama10_unified_generation_lock_acquire(owner, candidate) != 0) goto done;
    candidate_locked = 1;
    phase = "acquire-source-snapshot-lock";
    if (ama10_unified_source_generation_lock_acquire(owner, source) != 0) goto done;
    source_locked = 1;
    if (!generation_lock_path_exists(candidate) || !generation_lock_path_exists(source) ||
        sha256_file_path(source_lock, source_lock_sha, NULL) != 0) goto done;
    size_t alias_len = 0;
    for (size_t i = 0; source[i]; ++i) {
        unsigned char c = (unsigned char)source[i];
        if (generation_path_is_separator(c)) {
            if (alias_len + 2u >= sizeof(source_identity_alias)) goto done;
            source_identity_alias[alias_len++] = '\\';
            source_identity_alias[alias_len++] = '\\';
        } else {
            if (alias_len + 1u >= sizeof(source_identity_alias)) goto done;
            if (c >= 'a' && c <= 'z') c = (unsigned char)(c - 'a' + 'A');
            source_identity_alias[alias_len++] = (char)c;
        }
    }
    source_identity_alias[alias_len] = '\0';
    if (!generation_path_lexically_safe(source_identity_alias) ||
        !generation_lock_path_equal(source, source_identity_alias) ||
        !model_owns_source_generation_lock(owner, source_identity_alias)) goto done;

    phase = "readonly-load-under-owner-lease";
    if (ama10_unified_load_readonly(owner, source) != 0 || !owner->weights_valid) goto done;
    phase = "readonly-verify-under-owner-lease";
    if (ama10_unified_checkpoint_generation_verify_readonly(owner, source) != 0) goto done;
    phase = "optimizer-import-under-owner-lease";
    if (ama10_unified_import_source_optimizer(owner, &source_opt_binding, source_opt_sha) != 0 ||
        source_opt_binding != 1u || memcmp(opt_sha, source_opt_sha, sizeof(opt_sha)) != 0) goto done;
    phase = "direct-writers-blocked-by-source-lease";
    int owner_save_under_lease_rc = ama10_unified_save(owner, source);
    int owner_stage_save_under_lease_rc = ama10_unified_save(owner, stage);
    int owner_flush_under_lease_rc = ama10_unified_flush_opt_cache(owner);
    int contender_save_under_lease_rc = ama10_unified_save(contender, source);
    int contender_flush_under_lease_rc = ama10_unified_flush_opt_cache(contender);
    int owner_manifest_save_rc = ama10_unified_save(owner, manifest);
    int contender_manifest_save_rc = ama10_unified_save(contender, manifest);
    int protected_manifest_save_rc = ama10_unified_save(contender, protected_manifest);
    int contender_sidecar_save_rc = ama10_unified_save(contender, opt_path);
    int contender_old_stage_save_rc = ama10_unified_save(contender, old_sidecar_path);
    int contender_stage_sidecar_save_rc = ama10_unified_save(contender, invalid_stage_sidecar);
    int contender_stage_tmp_save_rc = ama10_unified_save(contender, stage_tmp_path);
    int contender_txn_tmp_save_rc = ama10_unified_save(contender, txn_tmp_path);
    int contender_old_txn_save_rc = ama10_unified_save(contender, old_txn_path);
    int contender_opt_tmp_save_rc = ama10_unified_save(contender, opt_tmp_path);
    int contender_lock_artifact_save_rc = ama10_unified_save(contender, source_lock);
    int unsafe_source_dot_rc = ama10_unified_save(contender, source_txn_dot);
    int unsafe_source_space_rc = ama10_unified_save(contender, source_txn_space);
    int unsafe_source_ads_rc = ama10_unified_save(contender, source_txn_ads);
    int unsafe_source_dot_component_rc = ama10_unified_save(contender, source_txn_dot_component);
    int unsafe_source_parent_component_rc = ama10_unified_save(contender, source_txn_parent_component);
    int unsafe_protected_dot_rc = ama10_unified_save(contender, protected_txn_dot);
    int unsafe_protected_space_rc = ama10_unified_save(contender, protected_txn_space);
    int unsafe_protected_ads_rc = ama10_unified_save(contender, protected_txn_ads);
    int unsafe_protected_dot_component_rc = ama10_unified_save(contender, protected_txn_dot_component);
    int unsafe_protected_parent_component_rc = ama10_unified_save(contender, protected_txn_parent_component);
    int unsafe_acquire_rc = ama10_unified_generation_lock_acquire(contender, source_txn_dot);
    if (unsafe_acquire_rc == 0) (void)ama10_unified_generation_lock_release(contender);
    int unsafe_source_acquire_rc = ama10_unified_source_generation_lock_acquire(contender, source_txn_space);
    if (unsafe_source_acquire_rc == 0) (void)ama10_unified_source_generation_lock_release(contender);
    int unsafe_protected_acquire_rc = ama10_unified_generation_lock_acquire(contender, protected_txn_dot);
    if (unsafe_protected_acquire_rc == 0) (void)ama10_unified_generation_lock_release(contender);
    int unsafe_protected_source_acquire_rc =
        ama10_unified_source_generation_lock_acquire(contender, protected_txn_space);
    if (unsafe_protected_source_acquire_rc == 0)
        (void)ama10_unified_source_generation_lock_release(contender);
    int unsafe_recovery_rc = ama10_unified_checkpoint_recover_generation(source_txn_dot_component);
    int unsafe_protected_recovery_rc =
        ama10_unified_checkpoint_recover_generation(protected_txn_dot_component);
    int absolute_source_save_rc = ama10_unified_save(contender, source_absolute_alias);
    int absolute_protected_save_rc = ama10_unified_save(contender, protected_absolute_alias);
    int absolute_source_acquire_rc =
        ama10_unified_generation_lock_acquire(contender, source_absolute_alias);
    if (absolute_source_acquire_rc == 0) (void)ama10_unified_generation_lock_release(contender);
    int absolute_protected_acquire_rc =
        ama10_unified_source_generation_lock_acquire(contender, protected_absolute_alias);
    if (absolute_protected_acquire_rc == 0)
        (void)ama10_unified_source_generation_lock_release(contender);
    int absolute_source_load_rc = ama10_unified_load_readonly(contender, source_absolute_alias);
    int absolute_protected_load_rc =
        ama10_unified_load_readonly(contender, protected_absolute_alias);
    int absolute_source_recovery_rc =
        ama10_unified_checkpoint_recover_generation(source_absolute_alias);
    int absolute_protected_recovery_rc =
        ama10_unified_checkpoint_recover_generation(protected_absolute_alias);
    int absolute_probe_save_rc = ama10_unified_save(contender, absolute_probe_alias);
    int absolute_probe_acquire_rc =
        ama10_unified_generation_lock_acquire(contender, absolute_probe_alias);
    if (absolute_probe_acquire_rc == 0) (void)ama10_unified_generation_lock_release(contender);
    int absolute_probe_source_acquire_rc =
        ama10_unified_source_generation_lock_acquire(contender, absolute_probe_alias);
    if (absolute_probe_source_acquire_rc == 0)
        (void)ama10_unified_source_generation_lock_release(contender);
    int absolute_probe_recovery_rc =
        ama10_unified_checkpoint_recover_generation(absolute_probe_alias);
    int owner_stage_flush_rc = -1, contender_manifest_flush_rc = -1;
    int contender_stage_sidecar_flush_rc = -1, contender_old_sidecar_flush_rc = -1;
    int contender_opt_tmp_flush_rc = -1;
    char invalid_flush_path[sizeof(contender->opt_offload_path)];
    memcpy(invalid_flush_path, contender->opt_offload_path, sizeof(invalid_flush_path));
    if (copy_path_checked(owner->opt_offload_path, sizeof(owner->opt_offload_path),
                          invalid_stage_sidecar) == 0)
        owner_stage_flush_rc = ama10_unified_flush_opt_cache(owner);
    memcpy(owner->opt_offload_path, opt_path, strlen(opt_path) + 1u);
    if (copy_path_checked(contender->opt_offload_path, sizeof(contender->opt_offload_path),
                          old_sidecar_path) == 0)
        contender_old_sidecar_flush_rc = ama10_unified_flush_opt_cache(contender);
    if (copy_path_checked(contender->opt_offload_path, sizeof(contender->opt_offload_path),
                          invalid_manifest_sidecar) == 0)
        contender_manifest_flush_rc = ama10_unified_flush_opt_cache(contender);
    if (copy_path_checked(contender->opt_offload_path, sizeof(contender->opt_offload_path),
                          invalid_stage_sidecar) == 0)
        contender_stage_sidecar_flush_rc = ama10_unified_flush_opt_cache(contender);
    if (copy_path_checked(contender->opt_offload_path, sizeof(contender->opt_offload_path),
                          opt_tmp_sidecar) == 0)
        contender_opt_tmp_flush_rc = ama10_unified_flush_opt_cache(contender);
    memcpy(contender->opt_offload_path, invalid_flush_path, sizeof(invalid_flush_path));
    if (unsafe_source_dot_rc == 0 || unsafe_source_space_rc == 0 || unsafe_source_ads_rc == 0 ||
        unsafe_source_dot_component_rc == 0 || unsafe_source_parent_component_rc == 0 ||
        unsafe_protected_dot_rc == 0 || unsafe_protected_space_rc == 0 ||
        unsafe_protected_ads_rc == 0 || unsafe_protected_dot_component_rc == 0 ||
        unsafe_protected_parent_component_rc == 0 || unsafe_acquire_rc == 0 ||
        unsafe_source_acquire_rc == 0 || unsafe_protected_acquire_rc == 0 ||
        unsafe_protected_source_acquire_rc == 0 || unsafe_recovery_rc == 0 ||
        unsafe_protected_recovery_rc == 0 || absolute_source_save_rc == 0 ||
        absolute_protected_save_rc == 0 || absolute_source_acquire_rc == 0 ||
        absolute_protected_acquire_rc == 0 || absolute_source_load_rc == 0 ||
        absolute_protected_load_rc == 0 || absolute_source_recovery_rc == 0 ||
        absolute_protected_recovery_rc == 0 || absolute_probe_save_rc == 0 ||
        absolute_probe_acquire_rc == 0 || absolute_probe_source_acquire_rc == 0 ||
        absolute_probe_recovery_rc == 0 || path_exists_readable(absolute_probe_alias) ||
        path_exists_readable(absolute_probe_lock)) {
        fprintf(stderr, "[GENERATION-PATH-SELF-TEST] source(save)=%d/%d/%d/%d/%d protected(save)=%d/%d/%d/%d/%d acquire(src/srcRO/prot/protRO)=%d/%d/%d/%d recover(src/prot)=%d/%d absolute_alias(save_src/save_prot/acquire_src/acquire_prot/load_src/load_prot/recover_src/recover_prot/probe_save/probe_acq/probe_srclease/probe_recover)=%d/%d/%d/%d/%d/%d/%d/%d/%d/%d/%d/%d\n",
                unsafe_source_dot_rc, unsafe_source_space_rc, unsafe_source_ads_rc,
                unsafe_source_dot_component_rc, unsafe_source_parent_component_rc,
                unsafe_protected_dot_rc, unsafe_protected_space_rc, unsafe_protected_ads_rc,
                unsafe_protected_dot_component_rc, unsafe_protected_parent_component_rc,
                unsafe_acquire_rc, unsafe_source_acquire_rc, unsafe_protected_acquire_rc,
                unsafe_protected_source_acquire_rc, unsafe_recovery_rc,
                unsafe_protected_recovery_rc, absolute_source_save_rc, absolute_protected_save_rc,
                absolute_source_acquire_rc, absolute_protected_acquire_rc,
                absolute_source_load_rc, absolute_protected_load_rc,
                absolute_source_recovery_rc, absolute_protected_recovery_rc,
                absolute_probe_save_rc, absolute_probe_acquire_rc,
                absolute_probe_source_acquire_rc, absolute_probe_recovery_rc);
        goto done;
    }
    if (owner_save_under_lease_rc == 0 || owner_flush_under_lease_rc == 0 ||
        owner_stage_save_under_lease_rc == 0 || owner_stage_flush_rc == 0 ||
        contender_save_under_lease_rc == 0 || contender_flush_under_lease_rc == 0 ||
        owner_manifest_save_rc == 0 || contender_manifest_save_rc == 0 ||
        protected_manifest_save_rc == 0 || contender_sidecar_save_rc == 0 ||
        contender_old_stage_save_rc == 0 || contender_stage_tmp_save_rc == 0 ||
        contender_stage_sidecar_save_rc == 0 ||
        contender_txn_tmp_save_rc == 0 || contender_old_txn_save_rc == 0 ||
        contender_opt_tmp_save_rc == 0 ||
        contender_lock_artifact_save_rc == 0 || contender_manifest_flush_rc == 0 ||
        contender_stage_sidecar_flush_rc == 0 || contender_old_sidecar_flush_rc == 0 ||
        contender_opt_tmp_flush_rc == 0 ||
        !file_matches_sha256(source, target_sha) || !file_matches_sha256(stage, stage_sha) ||
        !file_matches_sha256(manifest, manifest_sha) || !file_matches_sha256(opt_path, opt_sha) ||
        !file_matches_sha256(source_lock, source_lock_sha) ||
        !file_matches_sha256(protected_manifest, protected_manifest_sha) ||
        path_exists_readable(source_txn_ads) || path_exists_readable(protected_txn_ads) ||
        path_exists_readable(source_lock_lock) || path_exists_readable(stage_tmp_path) ||
        path_exists_readable(txn_tmp_path) || path_exists_readable(old_txn_path) ||
        path_exists_readable(opt_tmp_path)) {
        fprintf(stderr, "[SOURCE-SNAPSHOT-LOCK-TEST] lease writes owner(save/stage/flush)=%d/%d/%d owner_stage_flush=%d contender(save/flush)=%d/%d source_txn(owner/contender)=%d/%d protected_txn=%d opt8=%d old_stage=%d new_stage_sidecar=%d stage_tmp=%d txn_tmp=%d old_txn=%d opt_tmp=%d lock=%d invalid_flush(manifest/stage/old/opt_tmp)=%d/%d/%d/%d\n",
                owner_save_under_lease_rc, owner_stage_save_under_lease_rc,
                owner_flush_under_lease_rc, owner_stage_flush_rc,
                contender_save_under_lease_rc, contender_flush_under_lease_rc,
                owner_manifest_save_rc, contender_manifest_save_rc, protected_manifest_save_rc,
                contender_sidecar_save_rc, contender_old_stage_save_rc,
                contender_stage_sidecar_save_rc,
                contender_stage_tmp_save_rc, contender_txn_tmp_save_rc, contender_old_txn_save_rc,
                contender_opt_tmp_save_rc, contender_lock_artifact_save_rc,
                contender_manifest_flush_rc, contender_stage_sidecar_flush_rc,
                contender_old_sidecar_flush_rc, contender_opt_tmp_flush_rc);
        goto done;
    }
    phase = "recovery-and-writer-blocked";
    int recovery_while_leased_rc = ama10_unified_checkpoint_recover_generation(source);
    int writer_while_leased_rc = ama10_unified_generation_lock_acquire(contender, source);
    int recovery_load_rc = ama10_unified_load(owner, source);
    if (recovery_while_leased_rc == 0 || writer_while_leased_rc == 0 || recovery_load_rc == 0 ||
        !owner->weights_valid || !file_matches_sha256(source, target_sha) ||
        !file_matches_sha256(stage, stage_sha) || !file_matches_sha256(manifest, manifest_sha) ||
        !file_matches_sha256(opt_path, opt_sha)) goto done;
    if (generation_lock_path_exists(source) && generation_lock_path_exists(candidate) &&
        checkpoint_path_exists(opt_path)) {
        /* Both owner-held identities remain live while the bound OPT9/OPT8 import is inspected. */
    } else goto done;

    phase = "release-source-lease-preserve-candidate-lock";
    if (ama10_unified_source_generation_lock_release(owner) != 0) goto done;
    source_locked = 0;
    if (generation_lock_path_exists(source) || !generation_lock_path_exists(candidate)) goto done;
    phase = "other-target-owner-lock-blocks-source-writers";
    int save_with_other_owner_lock_rc = ama10_unified_save(owner, source);
    int flush_with_other_owner_lock_rc = ama10_unified_flush_opt_cache(owner);
    if (save_with_other_owner_lock_rc == 0 || flush_with_other_owner_lock_rc == 0 ||
        !file_matches_sha256(source, target_sha) || !file_matches_sha256(stage, stage_sha) ||
        !file_matches_sha256(manifest, manifest_sha) || !file_matches_sha256(opt_path, opt_sha)) {
        fprintf(stderr, "[SOURCE-SNAPSHOT-LOCK-TEST] other-lock writer results save=%d flush=%d\n",
                save_with_other_owner_lock_rc, flush_with_other_owner_lock_rc);
        goto done;
    }
    phase = "recover-source-after-lease-release";
    if (ama10_unified_checkpoint_recover_generation(source) != 0 ||
        !file_matches_sha256(source, target_sha) || path_exists_readable(stage) ||
        !file_matches_sha256(manifest, manifest_sha) || !file_matches_sha256(opt_path, opt_sha)) goto done;
    phase = "release-candidate-writer-lock";
    if (ama10_unified_generation_lock_release(owner) != 0) goto done;
    candidate_locked = 0;
    if (generation_lock_path_exists(candidate)) goto done;
    phase = "unlocked-writers-and-recovery";
    if (remove(manifest) != 0 && path_exists_readable(manifest)) goto done;
    int unlocked_save_rc = ama10_unified_save(owner, source);
    int unlocked_flush_rc = ama10_unified_flush_opt_cache(owner);
    int unlocked_recovery_rc = ama10_unified_checkpoint_recover_generation(source);
    if (unlocked_save_rc != 0 || unlocked_flush_rc != 0 || unlocked_recovery_rc != 0 ||
        !path_exists_readable(source) || !path_exists_readable(opt_path) ||
        generation_lock_path_exists(source)) {
        fprintf(stderr, "[SOURCE-SNAPSHOT-LOCK-TEST] released writer results save=%d flush=%d recovery=%d\n",
                unlocked_save_rc, unlocked_flush_rc, unlocked_recovery_rc);
        goto done;
    }
    rc = 0;
done:
    if (source_locked) (void)ama10_unified_source_generation_lock_release(owner);
    if (candidate_locked) (void)ama10_unified_generation_lock_release(owner);
    if (previous_opt_path_saved)
        memcpy(owner->opt_offload_path, previous_opt_path, sizeof(previous_opt_path));
    if (contender_opt_path_saved)
        memcpy(contender->opt_offload_path, contender_previous_opt_path,
               sizeof(contender_previous_opt_path));
    cleanup_training_generation_files(source);
    (void)remove(opt_path);
    (void)remove(candidate_lock);
    (void)remove(protected_manifest);
    (void)remove(source_lock_lock);
    (void)remove(stage_tmp_path);
    (void)remove(txn_tmp_path);
    (void)remove(old_txn_path);
    (void)remove(opt_tmp_path);
    (void)remove(old_sidecar_path);
    (void)remove(invalid_stage_sidecar);
    (void)remove(invalid_manifest_sidecar);
    (void)remove(source_txn_ads);
    (void)remove(protected_txn_ads);
    (void)remove(absolute_probe_lock);
    (void)remove(absolute_probe_alias);
    if (rc != 0)
        fprintf(stderr, "[SOURCE-SNAPSHOT-LOCK-TEST] fail phase=%s source_binding=%u source=%s candidate=%s\n",
                phase, source_opt_binding, source, candidate);
    return rc;
}

static int checkpoint_prod_readonly_no_recovery_test(ama10_unified_t *m,
                                                      const char *base_path) {
    char target[900], stage[920], manifest[920], opt_path[920];
    char previous_opt_path[sizeof(m->opt_offload_path)];
    uint8_t target_sha[32], stage_sha[32], manifest_sha[32];
    ama10_training_manifest_t md;
    int original_step, rc = -1, lock_acquired = 0;
    int previous_opt_path_saved = 0;
    if (!m || !base_path) return -1;
    int n = snprintf(target, sizeof(target), "%s/candidate.ama", base_path);
    if (n < 0 || (size_t)n >= sizeof(target) ||
        path_with_suffix(stage, sizeof(stage), target, ".txn-new") != 0 ||
        path_with_suffix(manifest, sizeof(manifest), target, ".txn") != 0 ||
        path_with_suffix(opt_path, sizeof(opt_path), target, ".opt") != 0) return -1;
    cleanup_training_generation_files(target);
    (void)remove(target);
    (void)remove(opt_path);

    /* Build a valid pending generation under the production-candidate basename.
       Read-only load must load the stable target without consuming its journal. */
    if (ama10_unified_path_is_protected_baseline(target)) return -1;
    original_step = m->opt_step;
    m->opt_step = 0;
    int save_target_rc = ama10_unified_save(m, target);
    int save_stage_rc = save_target_rc == 0 ? ama10_unified_save(m, stage) : -1;
    m->opt_step = original_step;
    if (save_target_rc != 0 || save_stage_rc != 0) goto done;
    memset(&md, 0, sizeof(md));
    md.flags = 0;
    md.opt_step = 0;
    if (sha256_file_path(stage, md.weight_sha256, NULL) != 0) goto done;
    optimizer_layout_sha256(m, md.layout_sha256);
    if (write_training_manifest_file(manifest, &md) != 0 ||
        sha256_file_path(target, target_sha, NULL) != 0 ||
        sha256_file_path(stage, stage_sha, NULL) != 0 ||
        sha256_file_path(manifest, manifest_sha, NULL) != 0) goto done;

    int readonly_load_rc = ama10_unified_load_readonly(m, target);
    if (readonly_load_rc != 0 || !file_matches_sha256(target, target_sha) ||
        !file_matches_sha256(stage, stage_sha) || !file_matches_sha256(manifest, manifest_sha)) {
        fprintf(stderr, "[GENERATION-LOCK-TEST] prod readonly check failed load_rc=%d target=%d stage=%d manifest=%d\n",
                readonly_load_rc, file_matches_sha256(target, target_sha),
                file_matches_sha256(stage, stage_sha), file_matches_sha256(manifest, manifest_sha));
        goto done;
    }

    int acquire_rc = ama10_unified_generation_lock_acquire(m, target);
    if (acquire_rc != 0) {
        fprintf(stderr, "[GENERATION-LOCK-TEST] prod candidate lock acquisition failed rc=%d\n", acquire_rc);
        goto done;
    }
    lock_acquired = 1;
    memcpy(previous_opt_path, m->opt_offload_path, sizeof(previous_opt_path));
    previous_opt_path_saved = 1;
    if (copy_path_checked(m->opt_offload_path, sizeof(m->opt_offload_path), opt_path) != 0) {
        fprintf(stderr, "[GENERATION-LOCK-TEST] prod candidate optimizer path rejected\n");
        goto done;
    }
    memset(&m->train_resume, 0, sizeof(m->train_resume));
    m->train_resume.valid = 1;
    m->train_resume.mode = AMA10_TRAIN_MODE_BYTE_STREAM;
    m->train_resume.run_step = m->opt_step;
    m->train_resume.run_steps = m->opt_step + 1;
    m->train_resume.batch = 1;
    m->train_resume.seq = 1;
    m->train_resume.grad_accum = 1;
    m->checkpoint_boundary = 1;
    m->opt_host_dirty = 1;
    int commit_rc = ama10_unified_commit_training_checkpoint(m, target);
    if (commit_rc != 0) {
        fprintf(stderr, "[GENERATION-LOCK-TEST] prod candidate owner-locked commit failed rc=%d\n", commit_rc);
        goto done;
    }
    int release_rc = ama10_unified_generation_lock_release(m);
    lock_acquired = 0;
    memcpy(m->opt_offload_path, previous_opt_path, sizeof(previous_opt_path));
    previous_opt_path_saved = 0;
    if (release_rc != 0) {
        fprintf(stderr, "[GENERATION-LOCK-TEST] prod candidate lock release failed rc=%d\n", release_rc);
        goto done;
    }
    int recover_rc = ama10_unified_checkpoint_recover_generation(target);
    if (recover_rc != 0 || checkpoint_path_exists(stage) ||
        ama10_unified_checkpoint_generation_verify(m, target) != 0) {
        fprintf(stderr, "[GENERATION-LOCK-TEST] prod candidate recovery/verify failed rc=%d stage_exists=%d\n",
                recover_rc, checkpoint_path_exists(stage));
        goto done;
    }
    rc = 0;
done:
    if (lock_acquired) (void)ama10_unified_generation_lock_release(m);
    if (previous_opt_path_saved)
        memcpy(m->opt_offload_path, previous_opt_path, sizeof(previous_opt_path));
    cleanup_training_generation_files(target);
    (void)remove(target);
    (void)remove(opt_path);
    return rc;
}

static int copy_flip_file_byte(const char *src_path, const char *dst_path, long offset) {
    FILE *src = fopen(src_path, "rb"); if (!src) return -1;
    FILE *dst = fopen(dst_path, "wb"); if (!dst) { fclose(src); return -2; }
    uint8_t buf[65536]; int rc = 0;
    for (;;) {
        size_t n = fread(buf, 1, sizeof(buf), src);
        if (n && fwrite(buf, 1, n, dst) != n) { rc = -3; break; }
        if (n < sizeof(buf)) { if (ferror(src)) rc = -3; break; }
    }
    if (fclose(src) != 0) rc = -3;
    if (fclose(dst) != 0) rc = -3;
    if (rc != 0) return rc;
    dst = fopen(dst_path, "r+b"); if (!dst) return -4;
    if (fseek(dst, offset, SEEK_SET) != 0) { fclose(dst); return -4; }
    int value = fgetc(dst);
    if (value == EOF || fseek(dst, -1L, SEEK_CUR) != 0 || fputc(value ^ 0x01, dst) == EOF) { fclose(dst); return -4; }
    return fclose(dst) == 0 ? 0 : -4;
}

int ama10_unified_checkpoint_self_test(int ocl_platform, int ocl_device) {
    char dir[320], path[640];
    if (generation_path_validation_self_test() != 0) {
        fprintf(stderr, "[GENERATION-PATH-SELF-TEST] lexical rejection or root identity mismatch\n");
        return -1;
    }
    struct timespec started;
    if (timespec_get(&started, TIME_UTC) != TIME_UTC) return -1;
    int dir_len = snprintf(dir, sizeof(dir), "runs/acceptance_20261216/jepa_checkpoint_selftest_p%d_d%d_%lld_%09ld",
                           ocl_platform, ocl_device, (long long)started.tv_sec, started.tv_nsec);
    int path_len = snprintf(path, sizeof(path), "%s/amj_roundtrip.amj1", dir);
    if (dir_len < 0 || (size_t)dir_len >= sizeof(dir) || path_len < 0 || (size_t)path_len >= sizeof(path)) return -1;
    char tmp_path[700], opt_path[700], opt_tmp[720], corrupt_path[700];
    char blocked_path[240], blocked_sidecar[240], blocked_tmp[260], side_tmp[260];
    snprintf(tmp_path, sizeof(tmp_path), "%s.tmp", path);
    snprintf(opt_path, sizeof(opt_path), "%s.opt", path);
    snprintf(opt_tmp, sizeof(opt_tmp), "%s.tmp", opt_path);
    snprintf(corrupt_path, sizeof(corrupt_path), "%s/amj_corrupt.amj1", dir);
    snprintf(blocked_path, sizeof(blocked_path), "runs/p4_warehouse/checkpoints/protected_baseline.ama.jepa-guard-probe");
    snprintf(blocked_sidecar, sizeof(blocked_sidecar), "runs/p4_warehouse/checkpoints/protected_baseline.ama.jepa-guard-sidecar.opt");
    snprintf(blocked_tmp, sizeof(blocked_tmp), "%s.tmp", blocked_path);
    snprintf(side_tmp, sizeof(side_tmp), "%s.tmp", blocked_sidecar);
    (void)AMA10_MKDIR("runs/acceptance_20261216");
    if (AMA10_MKDIR(dir) != 0) return -1;

    if (ama10_sha256_self_test() != 0) {
        fprintf(stderr, "[JEPA-CKPT-SELF-TEST] SHA-256 standard vector failed\n");
        return -1;
    }

    ama10_unified_cfg_t cfg;
    ama10_unified_default_cfg(&cfg);
    cfg.hidden_size = 128; cfg.num_layers = 4; cfg.num_heads = 4;
    cfg.num_kv_heads = 2; cfg.head_dim = 32; cfg.ffn_dim = 192;
    cfg.max_byte_len = 32; cfg.max_core_len = 16; cfg.batch_size = 1;
    ama10_unified_t a, b;
    memset(&a, 0, sizeof(a)); memset(&b, 0, sizeof(b));
    if (ama10_unified_init(&a, &cfg, ocl_platform, ocl_device) != 0) {
        fprintf(stderr, "[JEPA-CKPT-SELF-TEST] first model init failed\n");
        return -1;
    }
    int b_initialized = 0, rc = -2;
    const float wx1 = 0.375f, wo1 = -0.21875f, fast1 = 0.625f, slow1 = -0.375f, threshold1 = 0.1875f;
    const float byte1 = 0.3125f, slot1 = -0.4375f;
    const int wx_index = 17, wo_index = 29;
    const size_t fast_index = AMA10_JEPA_GRAPH_EDGES + 12;
    const size_t slow_index = 2 * AMA10_JEPA_GRAPH_EDGES + 31;
    const size_t threshold_index = 3 * AMA10_JEPA_GRAPH_NODES + 777;
    uint16_t wx_bf16 = host_f32_to_bf16(wx1), wo_bf16 = host_f32_to_bf16(wo1);
    if (ama10_ocl_h2d(&a.ocl, a.w_byte_emb, 0, &byte1, sizeof(byte1)) != 0 ||
        ama10_ocl_h2d(&a.ocl, a.w_slot_enc, 7 * sizeof(float), &slot1, sizeof(slot1)) != 0 ||
        ama10_ocl_h2d(&a.ocl, a.layers[1].jepa_wx_master, (size_t)wx_index * sizeof(float), &wx1, sizeof(wx1)) != 0 ||
        ama10_ocl_h2d(&a.ocl, a.layers[1].jepa_wx, (size_t)wx_index * sizeof(uint16_t), &wx_bf16, sizeof(wx_bf16)) != 0 ||
        ama10_ocl_h2d(&a.ocl, a.layers[2].jepa_wo_master, (size_t)wo_index * sizeof(float), &wo1, sizeof(wo1)) != 0 ||
        ama10_ocl_h2d(&a.ocl, a.layers[2].jepa_wo, (size_t)wo_index * sizeof(uint16_t), &wo_bf16, sizeof(wo_bf16)) != 0 ||
        ama10_ocl_h2d(&a.ocl, a.jepa_core.gate_fast_raw, fast_index * sizeof(float), &fast1, sizeof(fast1)) != 0 ||
        ama10_ocl_h2d(&a.ocl, a.jepa_core.gate_slow_raw, slow_index * sizeof(float), &slow1, sizeof(slow1)) != 0 ||
        ama10_ocl_h2d(&a.ocl, a.jepa_core.threshold, threshold_index * sizeof(float), &threshold1, sizeof(threshold1)) != 0) {
        fprintf(stderr, "[JEPA-CKPT-SELF-TEST] sentinel upload failed\n");
        goto cleanup;
    }
    a.opt_step = 271; a.value_stop_steps = 17; a.d_unique_bytes = 1234567; a.d_seen_bytes = 7654321;
    a.nedo_phi[0] = 0.125f;
    if (ama10_unified_save(&a, path) != 0) {
        fprintf(stderr, "[JEPA-CKPT-SELF-TEST] first AMJ1 save failed\n");
        goto cleanup;
    }
    /* Exercise replacement of an existing staged checkpoint with a new generation. */
    const float byte2 = -0.28125f, wx2 = 0.53125f, gate2 = -0.6875f, threshold2 = 0.34375f;
    wx_bf16 = host_f32_to_bf16(wx2);
    if (ama10_ocl_h2d(&a.ocl, a.w_byte_emb, 0, &byte2, sizeof(byte2)) != 0 ||
        ama10_ocl_h2d(&a.ocl, a.layers[1].jepa_wx_master, (size_t)wx_index * sizeof(float), &wx2, sizeof(wx2)) != 0 ||
        ama10_ocl_h2d(&a.ocl, a.layers[1].jepa_wx, (size_t)wx_index * sizeof(uint16_t), &wx_bf16, sizeof(wx_bf16)) != 0 ||
        ama10_ocl_h2d(&a.ocl, a.jepa_core.gate_fast_raw, fast_index * sizeof(float), &gate2, sizeof(gate2)) != 0 ||
        ama10_ocl_h2d(&a.ocl, a.jepa_core.threshold, threshold_index * sizeof(float), &threshold2, sizeof(threshold2)) != 0) {
        fprintf(stderr, "[JEPA-CKPT-SELF-TEST] replacement sentinel upload failed\n");
        goto cleanup;
    }
    a.opt_step = 314; a.d_unique_bytes = 2468135; a.d_seen_bytes = 8642135;
    if (ama10_unified_save(&a, path) != 0) {
        fprintf(stderr, "[JEPA-CKPT-SELF-TEST] replacement AMJ1 save failed\n");
        goto cleanup;
    }
    if (ama10_unified_init(&b, &cfg, ocl_platform, ocl_device) != 0) {
        fprintf(stderr, "[JEPA-CKPT-SELF-TEST] reload model init failed\n");
        goto cleanup;
    }
    b_initialized = 1;
    if (ama10_unified_load(&b, path) != 0) {
        fprintf(stderr, "[JEPA-CKPT-SELF-TEST] AMJ1 reload failed\n");
        goto cleanup;
    }
    int equal = a.opt_step == b.opt_step && a.value_stop_steps == b.value_stop_steps && a.d_unique_bytes == b.d_unique_bytes &&
                a.d_seen_bytes == b.d_seen_bytes && b.jepa_migration_schema == 2;
#define EQBUF(x, y, n) do { if (!checkpoint_buffers_equal(&a, &b, #x, (x), (y), (n))) equal = 0; } while (0)
    EQBUF(a.w_byte_emb, b.w_byte_emb, (size_t)cfg.byte_vocab_size * cfg.hidden_size * sizeof(float));
    EQBUF(a.w_bos_core, b.w_bos_core, (size_t)cfg.hidden_size * sizeof(float));
    EQBUF(a.w_slot_enc, b.w_slot_enc, (size_t)AMA10_MORPH_MAX * cfg.hidden_size * sizeof(float));
    EQBUF(a.w_len_enc, b.w_len_enc, (size_t)AMA10_MORPH_MAX * cfg.hidden_size * sizeof(float));
    EQBUF(a.w_slot_dec, b.w_slot_dec, (size_t)AMA10_MORPH_MAX * cfg.hidden_size * sizeof(float));
    EQBUF(a.w_pref_slot, b.w_pref_slot, (size_t)AMA10_MORPH_MAX * cfg.hidden_size * sizeof(float));
    EQBUF(a.w_dec_ln, b.w_dec_ln, (size_t)cfg.hidden_size * sizeof(float));
    EQBUF(a.w_ln_f, b.w_ln_f, (size_t)cfg.hidden_size * sizeof(float));
    EQBUF(a.w_core_ln, b.w_core_ln, (size_t)cfg.hidden_size * sizeof(float));
    EQBUF(a.w_dec_gate, b.w_dec_gate, (size_t)cfg.ffn_dim * cfg.hidden_size * sizeof(uint16_t));
    EQBUF(a.w_dec_up, b.w_dec_up, (size_t)cfg.ffn_dim * cfg.hidden_size * sizeof(uint16_t));
    EQBUF(a.w_dec_down, b.w_dec_down, (size_t)cfg.hidden_size * cfg.ffn_dim * sizeof(uint16_t));
    for (int l = 0; l < cfg.num_layers; ++l) {
        ama10_uni_layer_t *la = &a.layers[l], *lb = &b.layers[l];
        EQBUF(la->ln1_w, lb->ln1_w, (size_t)cfg.hidden_size * sizeof(float));
        EQBUF(la->ln2_w, lb->ln2_w, (size_t)cfg.hidden_size * sizeof(float));
        EQBUF(la->w_router, lb->w_router, (size_t)cfg.num_experts * cfg.hidden_size * sizeof(float));
        EQBUF(la->jepa_wx, lb->jepa_wx, (size_t)AMA10_JEPA_CELL_NODES * cfg.hidden_size * sizeof(uint16_t));
        EQBUF(la->jepa_wo, lb->jepa_wo, (size_t)cfg.hidden_size * AMA10_JEPA_GRAPH_NODES * sizeof(uint16_t));
        EQBUF(la->jepa_wx_master, lb->jepa_wx_master, (size_t)AMA10_JEPA_CELL_NODES * cfg.hidden_size * sizeof(float));
        EQBUF(la->jepa_wo_master, lb->jepa_wo_master, (size_t)cfg.hidden_size * AMA10_JEPA_GRAPH_NODES * sizeof(float));
        EQBUF(la->w_gate, lb->w_gate, (size_t)cfg.num_experts * cfg.ffn_dim * cfg.hidden_size * sizeof(uint16_t));
        EQBUF(la->w_up, lb->w_up, (size_t)cfg.num_experts * cfg.ffn_dim * cfg.hidden_size * sizeof(uint16_t));
        EQBUF(la->w_down, lb->w_down, (size_t)cfg.num_experts * cfg.hidden_size * cfg.ffn_dim * sizeof(uint16_t));
    }
    EQBUF(a.jepa_core.gate_fast_raw, b.jepa_core.gate_fast_raw, (size_t)cfg.num_layers * AMA10_JEPA_GRAPH_EDGES * sizeof(float));
    EQBUF(a.jepa_core.gate_slow_raw, b.jepa_core.gate_slow_raw, (size_t)cfg.num_layers * AMA10_JEPA_GRAPH_EDGES * sizeof(float));
    EQBUF(a.jepa_core.threshold, b.jepa_core.threshold, (size_t)cfg.num_layers * AMA10_JEPA_GRAPH_NODES * sizeof(float));
#undef EQBUF
    if (!equal) {
        fprintf(stderr, "[JEPA-CKPT-SELF-TEST] AMJ1 block comparison mismatch\n");
        goto cleanup;
    }
    if (copy_flip_file_byte(path, corrupt_path, 100L) != 0 || ama10_unified_load(&b, corrupt_path) == 0 ||
        !checkpoint_buffers_equal(&a, &b, "corruption-preserves-loaded-weight", a.w_byte_emb, b.w_byte_emb,
                                  (size_t)cfg.byte_vocab_size * cfg.hidden_size * sizeof(float))) {
        fprintf(stderr, "[JEPA-CKPT-SELF-TEST] same-length AMJ1 corruption rejection/state preservation failed\n");
        goto cleanup;
    }
    (void)remove(corrupt_path);

    if (ama10_unified_acquire_train_resources(&a) != 0 ||
        ama10_unified_acquire_train_resources(&b) != 0) {
        fprintf(stderr, "[JEPA-CKPT-SELF-TEST] optimizer workspace init failed\n");
        goto cleanup;
    }
    if (copy_path_checked(a.opt_offload_path, sizeof(a.opt_offload_path), opt_path) != 0 ||
        copy_path_checked(b.opt_offload_path, sizeof(b.opt_offload_path), opt_path) != 0) {
        fprintf(stderr, "[JEPA-CKPT-SELF-TEST] optimizer path too long\n");
        goto cleanup;
    }
    a.opt_host_qm[17] = 91;
    a.opt_host_sm[0] = 0.0078125f;
    a.opt_host_dirty = 1;
    if (ama10_unified_flush_opt_cache(&a) != 0) {
        fprintf(stderr, "[JEPA-CKPT-SELF-TEST] OPT9 sidecar save failed\n");
        goto cleanup;
    }
    b.opt_step = a.opt_step + 1;
    if (ama10_unified_restore_opt_cache(&b) != 2) {
        fprintf(stderr, "[JEPA-CKPT-SELF-TEST] OPT9 mismatched-step rejection failed\n");
        goto cleanup;
    }
    b.opt_step = a.opt_step;
    size_t opt_blocks = (a.total_core_bf16_elems + 255ULL) / 256ULL;
    if (ama10_unified_restore_opt_cache(&b) != 0 ||
        memcmp(a.opt_host_qm, b.opt_host_qm, a.total_core_bf16_elems) != 0 ||
        memcmp(a.opt_host_sm, b.opt_host_sm, opt_blocks * sizeof(float)) != 0) {
        fprintf(stderr, "[JEPA-CKPT-SELF-TEST] OPT9 roundtrip failed\n");
        goto cleanup;
    }
    {
        int8_t saved_moment = b.opt_host_qm[17];
        float saved_scale = b.opt_host_sm[0];
        FILE *corrupt = fopen(opt_path, "r+b");
        if (!corrupt || fseek(corrupt, (long)AMA10_OPT9_HEADER_BYTES + 17L, SEEK_SET) != 0) {
            if (corrupt) fclose(corrupt);
            fprintf(stderr, "[JEPA-CKPT-SELF-TEST] OPT9 corruption setup failed\n");
            goto cleanup;
        }
        int byte = fgetc(corrupt);
        if (byte == EOF || fseek(corrupt, -1L, SEEK_CUR) != 0 || fputc(byte ^ 0x20, corrupt) == EOF || fclose(corrupt) != 0) {
            fprintf(stderr, "[JEPA-CKPT-SELF-TEST] OPT9 corruption write failed\n");
            goto cleanup;
        }
        if (ama10_unified_restore_opt_cache(&b) != 2 || b.opt_host_qm[17] != saved_moment || b.opt_host_sm[0] != saved_scale) {
            fprintf(stderr, "[JEPA-CKPT-SELF-TEST] OPT9 corrupted payload rejection/unchanged-state failed\n");
            goto cleanup;
        }
        a.opt_host_dirty = 1;
        if (ama10_unified_flush_opt_cache(&a) != 0 || ama10_unified_restore_opt_cache(&b) != 0) {
            fprintf(stderr, "[JEPA-CKPT-SELF-TEST] OPT9 re-commit after corruption failed\n");
            goto cleanup;
        }
    }
    {
        const float changed_byte = -0.15625f;
        if (ama10_ocl_h2d(&a.ocl, a.w_byte_emb, 0, &changed_byte, sizeof(changed_byte)) != 0 ||
            ama10_unified_save(&a, path) != 0 || ama10_unified_restore_opt_cache(&b) != 2) {
            fprintf(stderr, "[JEPA-CKPT-SELF-TEST] OPT9 mismatched-weight rejection failed\n");
            goto cleanup;
        }
    }

    int protected_before = checkpoint_path_exists(blocked_path), protected_tmp_before = checkpoint_path_exists(blocked_tmp);
    int blocked_save_rc = ama10_unified_save(&a, blocked_path);
    int protected_after = checkpoint_path_exists(blocked_path), protected_tmp_after = checkpoint_path_exists(blocked_tmp);
    int sidecar_before = checkpoint_path_exists(blocked_sidecar), side_tmp_before = checkpoint_path_exists(side_tmp);
    int8_t *dummy_qm = (int8_t *)malloc(1);
    if (!dummy_qm) goto cleanup;
    int8_t *saved_qm = a.opt_host_qm; int saved_dirty = a.opt_host_dirty;
    char saved_opt_path[sizeof(a.opt_offload_path)]; memcpy(saved_opt_path, a.opt_offload_path, sizeof(saved_opt_path));
    a.opt_host_qm = dummy_qm; a.opt_host_dirty = 1;
    snprintf(a.opt_offload_path, sizeof(a.opt_offload_path), "%s", blocked_sidecar);
    int blocked_sidecar_rc = ama10_unified_flush_opt_cache(&a);
    a.opt_host_qm = saved_qm; a.opt_host_dirty = saved_dirty;
    memcpy(a.opt_offload_path, saved_opt_path, sizeof(saved_opt_path));
    free(dummy_qm);
    int sidecar_after = checkpoint_path_exists(blocked_sidecar), side_tmp_after = checkpoint_path_exists(side_tmp);
    if (!ama10_unified_path_is_protected_baseline("D:\\project\\codex\\AMA-10\\runs\\p4_warehouse\\checkpoints\\protected_baseline.ama.best") ||
        blocked_save_rc != -5 || protected_before != protected_after || protected_tmp_before != protected_tmp_after ||
        blocked_sidecar_rc != -5 || sidecar_before != sidecar_after || side_tmp_before != side_tmp_after) {
        fprintf(stderr, "[JEPA-CKPT-SELF-TEST] protected-path rejection mismatch save=%d sidecar=%d\n",
                blocked_save_rc, blocked_sidecar_rc);
        goto cleanup;
    }
    if (checkpoint_training_generation_fault_test(&a, &b, dir) != 0) {
        fprintf(stderr, "[JEPA-CKPT-SELF-TEST] ATX1 pair/cursor roundtrip or crash recovery failed\n");
        goto cleanup;
    }
    if (checkpoint_joint_qcps_generation_test(&a, &b, dir) != 0) {
        fprintf(stderr, "[JEPA-CKPT-SELF-TEST] joint AMJ3/QCPS-OPT9/ATX1 commit or rollback failed\n");
        goto cleanup;
    }
    if (checkpoint_generation_lock_contract_test(&a, &b, dir) != 0) {
        fprintf(stderr, "[JEPA-CKPT-SELF-TEST] generation lock/load/recovery/commit isolation failed\n");
        goto cleanup;
    }
    if (checkpoint_source_snapshot_lock_test(&a, &b, dir) != 0) {
        fprintf(stderr, "[JEPA-CKPT-SELF-TEST] owner-held source snapshot/candidate lock isolation failed\n");
        goto cleanup;
    }
    if (checkpoint_prod_readonly_no_recovery_test(&b, dir) != 0) {
        fprintf(stderr, "[JEPA-CKPT-SELF-TEST] prod source readonly recovery isolation failed\n");
        goto cleanup;
    }
    rc = 0;
    printf("[JEPA-CKPT-SELF-TEST] PASS device=%s schema=AMJ3/QCPS roundtrip=core+QCPS+Adam+cursor+source-binding OPT9=roundtrip+step/hash/payload-guard+failure-preserves-state ATX1=core+QCPS+pair-cursor+fault-points-1..7 generation_lock=load/recover/commit-blocked+pending-bytes-stable+release-recovery source_snapshot_lock=distinct-source+candidate-owner+readonly-load/verify+OPT9-import+direct-write-blocked+reserved/protected-artifact-reject+all-hashes-stable+release-recovery write_api=owner-required+other-target-reject+unlocked-save/flush/recovery tx_snapshot=weights+OPT9+ATX1+BDH+meta-under-one-owner-lock protected_weight=PASS protected_sidecar=PASS training=none\n",
           a.ocl.info.device_name);

cleanup:
    if (b_initialized) ama10_unified_destroy(&b);
    ama10_unified_destroy(&a);
    (void)remove(tmp_path);
    (void)remove(path);
    (void)remove(opt_path);
    (void)remove(opt_tmp);
    (void)remove(corrupt_path);
    return rc;
}

static int unified_masked_loss_scale_self_test(ama10_unified_t *m,
                                                double *out_grad_scale_rel) {
    enum { B = 1, L = 32 };
    uint16_t ids[B * L];
    uint8_t mask[B * L];
    float *reference = NULL, *observed = NULL;
    double grad_scale_rel = 0.0, ref_max = 0.0, zero_max = 0.0;
    float old_last_loss, old_last_bpb;
    uint64_t old_seen;
    int old_accum_first, old_checkpoint_boundary;
    int rc = -1;
    if (!m || !m->train_resources_active || !m->d_byte_emb ||
        m->cfg.byte_vocab_size <= 0 || m->cfg.hidden_size <= 0) return -1;
    const size_t n_grad = (size_t)m->cfg.byte_vocab_size * (size_t)m->cfg.hidden_size;
    const size_t grad_bytes = n_grad * sizeof(float);
    reference = (float *)malloc(grad_bytes);
    observed = (float *)malloc(grad_bytes);
    if (!reference || !observed) goto done;
    for (int i = 0; i < B * L; ++i) {
        ids[i] = (uint16_t)(33 + (i * 17) % 90);
        mask[i] = (uint8_t)((i % 5) != 0);
    }
    old_last_loss = m->last_loss_byte;
    old_last_bpb = m->last_bpb;
    old_seen = m->d_seen_bytes;
    old_accum_first = m->accum_first_micro;
    old_checkpoint_boundary = m->checkpoint_boundary;

    ama10_unified_zero_grads(m);
    float scaled_one = ama10_unified_accum_step_masked_scaled(m, ids, mask, B, L, 1.0f);
    if (!isfinite(scaled_one) ||
        ama10_ocl_d2h(&m->ocl, reference, m->d_byte_emb, 0, grad_bytes) != 0) goto restore;
    for (size_t i = 0; i < n_grad; ++i) {
        double a = fabs((double)reference[i]);
        if (a > ref_max) ref_max = a;
    }

    ama10_unified_zero_grads(m);
    float legacy_one = ama10_unified_accum_step_masked(m, ids, mask, B, L);
    if (!isfinite(legacy_one) ||
        ama10_ocl_d2h(&m->ocl, observed, m->d_byte_emb, 0, grad_bytes) != 0) goto restore;
    double wrapper_rel = fabs((double)legacy_one - scaled_one) /
        (1.0 + fabs((double)scaled_one));
    double wrapper_grad_rel = 0.0;
    for (size_t i = 0; i < n_grad; ++i) {
        double d = fabs((double)observed[i] - (double)reference[i]);
        if (d > wrapper_grad_rel) wrapper_grad_rel = d;
    }
    wrapper_grad_rel /= (1.0 + ref_max);

    ama10_unified_zero_grads(m);
    float scaled_quarter = ama10_unified_accum_step_masked_scaled(m, ids, mask, B, L, 0.25f);
    if (!isfinite(scaled_quarter) ||
        ama10_ocl_d2h(&m->ocl, observed, m->d_byte_emb, 0, grad_bytes) != 0) goto restore;
    for (size_t i = 0; i < n_grad; ++i) {
        double expected = 0.25 * (double)reference[i];
        double d = fabs((double)observed[i] - expected);
        if (d > grad_scale_rel) grad_scale_rel = d;
    }
    grad_scale_rel /= (1.0 + 0.25 * ref_max);
    double loss_scale_rel = fabs((double)scaled_quarter - 0.25 * (double)scaled_one) /
        (1.0 + 0.25 * fabs((double)scaled_one));

    ama10_unified_zero_grads(m);
    float scaled_zero = ama10_unified_accum_step_masked_scaled(m, ids, mask, B, L, 0.0f);
    if (scaled_zero != 0.0f ||
        ama10_ocl_d2h(&m->ocl, observed, m->d_byte_emb, 0, grad_bytes) != 0) goto restore;
    for (size_t i = 0; i < n_grad; ++i) {
        double a = fabs((double)observed[i]);
        if (a > zero_max) zero_max = a;
    }
    float before_invalid = m->last_loss_byte;
    uint64_t seen_before_invalid = m->d_seen_bytes;
    int accum_before_invalid = m->accum_first_micro;
    float invalid = ama10_unified_accum_step_masked_scaled(m, ids, mask, B, L, NAN);
    int invalid_no_mutation = isnan(invalid) && m->last_loss_byte == before_invalid &&
        m->d_seen_bytes == seen_before_invalid && m->accum_first_micro == accum_before_invalid;
    rc = ref_max > 1.0e-12 && wrapper_rel < 1.0e-6 && wrapper_grad_rel < 1.0e-5 &&
         loss_scale_rel < 1.0e-5 && grad_scale_rel < 2.0e-2 && zero_max == 0.0 &&
         invalid_no_mutation ? 0 : -1;
restore:
    m->last_loss_byte = old_last_loss;
    m->last_bpb = old_last_bpb;
    m->d_seen_bytes = old_seen;
    ama10_unified_zero_grads(m);
    m->accum_first_micro = old_accum_first;
    m->checkpoint_boundary = old_checkpoint_boundary;
    if (out_grad_scale_rel) *out_grad_scale_rel = grad_scale_rel;
done:
    free(reference);
    free(observed);
    return rc;
}

/* ==================== COMPLETE CROSS-DEVICE OPENCL SELF-TEST SUITE ==================== */
int ama10_unified_self_test(int ocl_platform, int ocl_device) {
    printf("=== AMA-10 AMA-SYNAPSE OMNI (CORE) OPENCL-ONLY SELF-TEST ===\n");
    int codec_rc = ama10_byte_codec_self_test();
    printf("  [%s] Typed byte/message framing and generation token range rc=%d\n",
           codec_rc == 0 ? "PASS" : "FAIL", codec_rc);
    if (codec_rc != 0) return -2;
    ama10_unified_cfg_t cfg; ama10_unified_default_cfg(&cfg);
    cfg.hidden_size = 128; cfg.num_layers = 4; cfg.num_heads = 4; cfg.num_kv_heads = 2;
    cfg.head_dim = 32; cfg.ffn_dim = 192; cfg.num_experts = 4; cfg.top_k_experts = 2;
    cfg.max_byte_len = 128; cfg.max_core_len = 96; cfg.batch_size = 2;

    ama10_unified_t m;
    if (ama10_unified_init(&m, &cfg, ocl_platform, ocl_device) != 0) {
        printf("  [FAIL] OpenCL init failed on P%d:D%d\n", ocl_platform, ocl_device);
        return -1;
    }
    snprintf(m.opt_offload_path, sizeof(m.opt_offload_path), "runs/selftest_tx/ama10_unified_p%d_d%d.opt", ocl_platform, ocl_device);
    printf("  Device: %s (%s) | PTX_MMA=%d | PTX_SHFL=%d | PTX_DP4A=%d | FP16=%d | SG=%d | BW=%.1f GB/s | AttnWG=%d\n",
           m.ocl.info.device_name, m.ocl.info.is_unified_mem ? "iGPU/Unified" : "dGPU",
           m.ocl.info.verified_ptx_bf16_mma, m.ocl.info.verified_ptx_shfl, m.ocl.info.verified_ptx_dp4a,
           m.ocl.info.verified_fp16, m.ocl.info.verified_subgroups, m.ocl.info.probe_bw_gbs, m.kern.attn_wg_size);
    printf("  GEMM tune f32=[%s,%s,%s] bf16=[%s,%s,%s]\n",
           ama10_gemm_cfg_name(m.kern.tune.best_cfg_f32[0]), ama10_gemm_cfg_name(m.kern.tune.best_cfg_f32[1]),
           ama10_gemm_cfg_name(m.kern.tune.best_cfg_f32[2]), ama10_gemm_cfg_name(m.kern.tune.best_cfg_bf16[0]),
           ama10_gemm_cfg_name(m.kern.tune.best_cfg_bf16[1]), ama10_gemm_cfg_name(m.kern.tune.best_cfg_bf16[2]));

    int upload_rc = ama10_ocl_upload_chunk_self_test(&m.ocl);
    int upload_ok = (upload_rc == 0);
    printf("  [%s] Owner-managed OpenCL upload chunk (deep-copy, bounds, event, reuse) rc=%d\n",
           upload_ok ? "PASS" : "FAIL", upload_rc);

    double syn_trace_err = 0.0, syn_readout_err = 0.0;
    int syn_graph_ok = ama10_synaptic_graph_self_test(&m.ocl, &m.kern, &syn_trace_err, &syn_readout_err) == 0;
    printf("  [%s] Sparse synaptic graph primitive (768 cells, 828 nodes, 4836 synapses): trace=%.2e readout=%.2e\n",
           syn_graph_ok ? "PASS" : "FAIL", syn_trace_err, syn_readout_err);

    /* 1. Strict Causality Test (synthetic token IDs only; no semantic prompt data). */
    uint16_t seq1[64], seq2[64];
    uint64_t selftest_rng = 0x53454C4654455354ULL;
    for (int i = 0; i < 64; ++i) {
        seq1[i] = (uint16_t)(1u + uni_rng_next(&selftest_rng) % 255u);
        seq2[i] = seq1[i];
    }
    for (int i = 32; i < 64; ++i) seq2[i] = (uint16_t)(1u + uni_rng_next(&selftest_rng) % 255u);
    int m1 = 1, m2 = 1;
    float lg1[32 * 320], lg2[32 * 320];
    m.kern.force_portable_gemm = 1;
    run_unified_forward(&m, seq1, 1, 64, &m1);
    ama10_ocl_d2h(&m.ocl, lg1, m.d_logits, 0, sizeof(lg1));
    run_unified_forward(&m, seq2, 1, 64, &m2);
    ama10_ocl_d2h(&m.ocl, lg2, m.d_logits, 0, sizeof(lg2));
    m.kern.force_portable_gemm = 0;
    double p_diff = 0.0;
    for (int i = 0; i < 32 * 320; ++i) { double d = fabs((double)lg1[i] - (double)lg2[i]); if (d > p_diff) p_diff = d; }

    /* 2. End-to-End Batched B=2 Forward + Backward + synthetic-token optimizer smoke test. */
    uint16_t bseq[128];
    memcpy(bseq, seq1, 64 * sizeof(uint16_t)); memcpy(bseq + 64, seq2, 64 * sizeof(uint16_t));
    ama10_unified_acquire_train_resources(&m);
    ama10_memory_audit_t aud_tr; ama10_unified_audit_memory(&m, &aud_tr);
    float ce0 = 0.0f, ce1 = 0.0f;
    for (int st = 0; st < 8; ++st) {
        ama10_unified_zero_grads(&m);
        float c = ama10_unified_accum_step(&m, bseq, 2, 64);
        if (st == 0) ce0 = c;
        ce1 = c;
        printf("  [TRAIN-SMOKE] step=%d opt_step=%d loss=%.7g finite=%d\n",
               st, m.opt_step, c, isfinite(c) ? 1 : 0);
        ama10_unified_opt_step(&m, 2e-3f, 1.0f);
    }
    double masked_scale_grad_err = 0.0;
    int masked_scale_ok = unified_masked_loss_scale_self_test(&m, &masked_scale_grad_err) == 0;
    printf("  [%s] Masked CE loss scale: scale=1 wrapper, 0.25 gradient ratio, scale=0 no-op, invalid-scale rejection (grad_rel=%.2e)\n",
           masked_scale_ok ? "PASS" : "FAIL", masked_scale_grad_err);

    /* 3. Trainable Value Stopping V_psi & Atomic Transaction Omega & BDH Low-Rank */
    float ll[3] = {4.0f, 3.4f, 3.1f}, lc[3] = {0.0f, 1.0f, 1.0f};
    float ph[3][4] = {{0.8f, 0.5f, 0.2f, 1.0f}, {0.4f, 0.5f, 0.2f, 1.0f}, {0.1f, 0.5f, 0.2f, 1.0f}};
    float v0 = ama10_unified_train_value_stop(&m, ll, lc, ph, 3, 0.05f), v1 = v0;
    for (int i = 0; i < 40; ++i) v1 = ama10_unified_train_value_stop(&m, ll, lc, ph, 3, 0.05f);

    ama10_uni_tx_meta_t tx_in, tx_out;
    memset(&tx_in, 0, sizeof(tx_in)); memset(&tx_out, 0, sizeof(tx_out));
    int tx_save_rc = ama10_unified_tx_save_atomic("runs/selftest_tx", &m, &tx_in);
    int tx_restore_rc = tx_save_rc == 0 ?
        ama10_unified_tx_restore_atomic("runs/selftest_tx", &m, &tx_out) : -999;
    int tx_ok = (tx_save_rc == 0 && tx_restore_rc == 0 &&
                 tx_out.opt_step == m.opt_step) ? 1 : 0;
    if (!tx_ok)
        fprintf(stderr, "[SELF-TEST-TX] save_rc=%d restore_rc=%d saved_step=%d restored_step=%d\n",
                tx_save_rc, tx_restore_rc, m.opt_step, tx_out.opt_step);

    /* 4. Autonomous Train -> Infer Resource Release (Grads MUST drop to 0.0 MB!) */
    ama10_cognitive_action_t act;
    ama10_unified_cognitive_decide(&m, (const uint8_t *)"hello edge device", 17, 0, &act);
    ama10_memory_audit_t aud_in; ama10_unified_audit_memory(&m, &aud_in);

    double bdh_cr = 1.0;
    float bdh_cos = ama10_bdh_compress_lowrank(&m.bdh, 16, &bdh_cr);
    int bdh_ok = (ama10_bdh_run_self_test() == 0);

    /* 5. GPU-Native 12-Head Learned-Threshold Sparse BDH-GPU Dual vs O(1) Recurrent Equivalence */
    double bdh_dual_diff = 0.0, bdh_active_pct = 0.0;
    {
        const int T = 16, Hb = AMA10_BDH_HEADS, Db = AMA10_BDH_DIM, BD = AMA10_BDH_TOTAL, B1 = 1, ws = 1;
        uint64_t brng = 0xBD420261214ULL;
        float *hx = (float *)malloc((size_t)T * BD * sizeof(float));
        float *hv = (float *)malloc((size_t)T * BD * sizeof(float));
        float *hg = (float *)malloc((size_t)T * BD * sizeof(float));
        float *xh = (float *)malloc((size_t)T * BD * sizeof(float));
        float *yd = (float *)malloc((size_t)T * BD * sizeof(float));
        float *yr = (float *)malloc((size_t)T * BD * sizeof(float));
        for (int i = 0; i < T * BD; ++i) {
            hx[i] = uni_rand_norm(&brng); hv[i] = uni_rand_norm(&brng); hg[i] = uni_rand_norm(&brng);
        }
        ama10_uni_layer_t *ly = &m.layers[0]; /* Layer 0 is a Pure 12-Head BDH-GPU Synaptic Layer! */
        ama10_ocl_h2d(&m.ocl, ly->bdh_xraw, 0, hx, (size_t)T * BD * sizeof(float));
        ama10_ocl_h2d(&m.ocl, ly->bdh_v,    0, hv, (size_t)T * BD * sizeof(float));
        ama10_ocl_h2d(&m.ocl, ly->bdh_g,    0, hg, (size_t)T * BD * sizeof(float));
        {
            int bth = T * Hb; ama10_cl_kernel_t k = m.kern.k_bdh_relu_norm_fwd;
            ama10_ocl_set_arg(k, 0, sizeof(ly->bdh_xraw), &ly->bdh_xraw);
            ama10_ocl_set_arg(k, 1, sizeof(ly->b_bdh_thr), &ly->b_bdh_thr);
            ama10_ocl_set_arg(k, 2, sizeof(ly->bdh_xhat), &ly->bdh_xhat);
            ama10_ocl_set_arg(k, 3, sizeof(ly->bdh_invn), &ly->bdh_invn);
            ama10_ocl_set_arg(k, 4, sizeof(bth), &bth); ama10_ocl_set_arg(k, 5, sizeof(Hb), &Hb); ama10_ocl_set_arg(k, 6, sizeof(Db), &Db);
            ama10_ocl_launch_1d(&m.ocl, k, (size_t)bth * 64ULL, 64);
        }
        ama10_ocl_d2h(&m.ocl, xh, ly->bdh_xhat, 0, (size_t)T * BD * sizeof(float));
        int nz_bdh = 0; for (int i = 0; i < T * BD; ++i) if (xh[i] > 0.0f) nz_bdh++;
        bdh_active_pct = 100.0 * (double)nz_bdh / (double)(T * BD);
        {
            size_t awg = (size_t)(m.kern.attn_wg_size > 0 ? m.kern.attn_wg_size : 64);
            ama10_cl_kernel_t k = m.kern.k_bdh_dual_fwd;
            ama10_ocl_set_arg(k, 0, sizeof(ly->bdh_xhat), &ly->bdh_xhat);
            ama10_ocl_set_arg(k, 1, sizeof(ly->bdh_v), &ly->bdh_v);
            ama10_ocl_set_arg(k, 2, sizeof(ly->bdh_g), &ly->bdh_g);
            ama10_ocl_set_arg(k, 3, sizeof(ly->a_bdh_lam), &ly->a_bdh_lam);
            ama10_ocl_set_arg(k, 4, sizeof(ly->bdh_yrec), &ly->bdh_yrec);
            ama10_ocl_set_arg(k, 5, sizeof(ly->bdh_yout), &ly->bdh_yout);
            ama10_ocl_set_arg(k, 6, sizeof(ly->bdh_znorm), &ly->bdh_znorm);
            ama10_ocl_set_arg(k, 7, sizeof(B1), &B1); ama10_ocl_set_arg(k, 8, sizeof(T), &T);
            ama10_ocl_set_arg(k, 9, sizeof(Hb), &Hb); ama10_ocl_set_arg(k, 10, sizeof(Db), &Db);
            ama10_ocl_launch_2d(&m.ocl, k, (size_t)T * awg, (size_t)Hb, awg, 1);
        }
        ama10_ocl_d2h(&m.ocl, yd, ly->bdh_yout, 0, (size_t)T * BD * sizeof(float));
        ama10_ocl_zero(&m.ocl, ly->bdh_S_mem, 0, (size_t)Hb * Db * Db * sizeof(float));
        ama10_ocl_zero(&m.ocl, ly->bdh_Z_mem, 0, (size_t)Hb * Db * sizeof(float));
        for (int t = 0; t < T; ++t) {
            ama10_ocl_h2d(&m.ocl, ly->bdh_xraw, 0, hx + t * BD, (size_t)BD * sizeof(float));
            ama10_ocl_h2d(&m.ocl, ly->bdh_v,    0, hv + t * BD, (size_t)BD * sizeof(float));
            ama10_ocl_h2d(&m.ocl, ly->bdh_g,    0, hg + t * BD, (size_t)BD * sizeof(float));
            ama10_cl_kernel_t ks = m.kern.k_bdh_state_step_fwd;
            ama10_ocl_set_arg(ks, 0, sizeof(ly->bdh_xraw), &ly->bdh_xraw);
            ama10_ocl_set_arg(ks, 1, sizeof(ly->b_bdh_thr), &ly->b_bdh_thr);
            ama10_ocl_set_arg(ks, 2, sizeof(ly->bdh_v), &ly->bdh_v);
            ama10_ocl_set_arg(ks, 3, sizeof(ly->bdh_g), &ly->bdh_g);
            ama10_ocl_set_arg(ks, 4, sizeof(ly->a_bdh_lam), &ly->a_bdh_lam);
            ama10_ocl_set_arg(ks, 5, sizeof(ly->bdh_S_mem), &ly->bdh_S_mem);
            ama10_ocl_set_arg(ks, 6, sizeof(ly->bdh_Z_mem), &ly->bdh_Z_mem);
            ama10_ocl_set_arg(ks, 7, sizeof(ly->bdh_yout), &ly->bdh_yout);
            ama10_ocl_set_arg(ks, 8, sizeof(Hb), &Hb); ama10_ocl_set_arg(ks, 9, sizeof(Db), &Db); ama10_ocl_set_arg(ks, 10, sizeof(ws), &ws);
            ama10_ocl_launch_1d(&m.ocl, ks, (size_t)Hb * 64ULL, 64);
            ama10_ocl_d2h(&m.ocl, yr + t * BD, ly->bdh_yout, 0, (size_t)BD * sizeof(float));
        }
        for (int i = 0; i < T * BD; ++i) {
            double d = fabs((double)yd[i] - (double)yr[i]);
            if (d > bdh_dual_diff) bdh_dual_diff = d;
        }
        free(hx); free(hv); free(hg); free(xh); free(yd); free(yr);
    }

    /* 6. Self-Designed AMA-Morph Shift-Invariant Entity Identity + UTF-8 Atomicity + Order Sensitivity Test! */
    int utf8_split_err = 0, entity_match = 0; double slot_order_diff = 0.0;
    {
        /* (a) Chinese UTF-8 9 Hanzi -> MUST produce exactly 9 atomic 3-byte cells with 0 splits! */
        const uint8_t zh_bytes[] = "\xE4\xBA\xBA\xE5\xB7\xA5\xE6\x99\xBA\xE8\x83\xBD\xE9\x80\x9A\xE7\x94\xA8\xE5\xA4\xA7\xE6\xA8\xA1\xE5\x9E\x8B";
        int zlen = 27; uint16_t zids[32]; for (int i = 0; i < zlen; ++i) zids[i] = zh_bytes[i];
        int mz = 1; run_unified_forward(&m, zids, 1, zlen, &mz);
        int zst[32], zln[32], zcnt = 0;
        ama10_ocl_d2h(&m.ocl, &zcnt, m.d_cell_cnt, 0, sizeof(int));
        ama10_ocl_d2h(&m.ocl, zst, m.d_cell_start, 0, (size_t)zcnt * sizeof(int));
        ama10_ocl_d2h(&m.ocl, zln, m.d_cell_len,   0, (size_t)zcnt * sizeof(int));
        if (zcnt != 9) utf8_split_err++;
        for (int j = 0; j < zcnt; ++j) if (zln[j] != 3 || ((zh_bytes[zst[j]] & 0xC0u) == 0x80u)) utf8_split_err++;

        /* (b) Shift-Invariant Entity Identity: " Tokyo" MUST produce bit-identical core vector at two completely different offsets! */
        const char *ent_s = "Alice was born in Tokyo. Later she traveled across oceans to live in Tokyo again.";
        int elen = (int)strlen(ent_s); uint16_t eids[128];
        for (int i = 0; i < elen; ++i) eids[i] = (uint8_t)ent_s[i];
        int me = 1; run_unified_forward(&m, eids, 1, elen, &me);
        int est[96], eln[96], ecnt = 0;
        ama10_ocl_d2h(&m.ocl, &ecnt, m.d_cell_cnt, 0, sizeof(int));
        ama10_ocl_d2h(&m.ocl, est, m.d_cell_start, 0, (size_t)ecnt * sizeof(int));
        ama10_ocl_d2h(&m.ocl, eln, m.d_cell_len,   0, (size_t)ecnt * sizeof(int));
        float *ez = (float *)malloc((size_t)ecnt * (size_t)cfg.hidden_size * sizeof(float));
        ama10_ocl_d2h(&m.ocl, ez, m.layers[0].x_in, 0, (size_t)ecnt * (size_t)cfg.hidden_size * sizeof(float));
        int t1 = -1, t2 = -1;
        for (int j = 0; j < ecnt; ++j) {
            if (eln[j] == 6 && memcmp(ent_s + est[j], " Tokyo", 6) == 0) { if (t1 < 0) t1 = j; else t2 = j; }
        }
        if (t1 >= 0 && t2 > t1) {
            double md = 0.0;
            for (int d = 0; d < cfg.hidden_size; ++d) {
                double df = fabs((double)ez[t1 * cfg.hidden_size + d] - (double)ez[t2 * cfg.hidden_size + d]);
                if (df > md) md = df;
            }
            if (md < 1e-6) entity_match = 1;
        }
        free(ez);

        /* (c) Order Sensitivity: "GOLDEN" vs "GLODEN" MUST produce distinct cell encodings! */
        const char *sA = "GOLDEN-RIVER test", *sB = "GLODEN-RVIER test";
        uint16_t idA[17], idB[17]; for (int i = 0; i < 17; ++i) { idA[i] = (uint8_t)sA[i]; idB[i] = (uint8_t)sB[i]; }
        float *yA = (float *)malloc((size_t)17 * (size_t)cfg.hidden_size * sizeof(float));
        float *yB = (float *)malloc((size_t)17 * (size_t)cfg.hidden_size * sizeof(float));
        int ma = 1, mb = 1;
        run_unified_forward(&m, idA, 1, 17, &ma); ama10_ocl_d2h(&m.ocl, yA, m.d_y_dec, 0, (size_t)17 * (size_t)cfg.hidden_size * sizeof(float));
        run_unified_forward(&m, idB, 1, 17, &mb); ama10_ocl_d2h(&m.ocl, yB, m.d_y_dec, 0, (size_t)17 * (size_t)cfg.hidden_size * sizeof(float));
        for (int i = 0; i < 17 * cfg.hidden_size; ++i) { double d = fabs((double)yA[i] - (double)yB[i]); if (d > slot_order_diff) slot_order_diff = d; }
        free(yA); free(yB);
    }

    int pass = (upload_ok && syn_graph_ok && masked_scale_ok && p_diff < 1e-4 && bdh_dual_diff < 1e-4 && utf8_split_err == 0 && entity_match == 1 && slot_order_diff > 1e-3 &&
                ce1 < ce0 * 0.80f && v1 < v0 && tx_ok && aud_tr.m_grads_mb > 0.0 && aud_in.m_grads_mb == 0.0 && bdh_ok);
    printf("  [%s] Causality=%.2e | BDH-12H(Dual_vs_Rec=%.2e, active=%.1f%%, LR=%.3f/%.1fx) | UTF8_Err=%d | EntityMatch=%d | OrderDiff=%.3f | Muon ce %.2f->%.2f | V_psi %.4f->%.4f | OmegaTx=%d | Grads(%.2f->%.1fMB)\n",
           pass ? "PASS" : "FAIL", p_diff, bdh_dual_diff, bdh_active_pct, bdh_cos, bdh_cr, utf8_split_err, entity_match, slot_order_diff,
           ce0, ce1, v0, v1, tx_ok, aud_tr.m_grads_mb, aud_in.m_grads_mb);
    ama10_unified_destroy(&m);
    return pass ? 0 : -10;
}
