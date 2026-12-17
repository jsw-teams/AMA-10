#include "ama10_sha256.h"

#include <string.h>

static const uint32_t k256[64] = {
    0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
    0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
    0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
    0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
    0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
    0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
    0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
    0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u
};

static uint32_t rotr32(uint32_t x, unsigned n) { return (x >> n) | (x << (32u - n)); }
static uint32_t load_be32(const uint8_t *p) {
    return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) | ((uint32_t)p[2] << 8) | (uint32_t)p[3];
}
static void store_be32(uint8_t *p, uint32_t x) {
    p[0] = (uint8_t)(x >> 24); p[1] = (uint8_t)(x >> 16); p[2] = (uint8_t)(x >> 8); p[3] = (uint8_t)x;
}
static void store_be64(uint8_t *p, uint64_t x) {
    for (unsigned i = 0; i < 8; ++i) p[i] = (uint8_t)(x >> (56u - 8u * i));
}

static void sha256_transform(ama10_sha256_ctx_t *ctx, const uint8_t block[64]) {
    uint32_t w[64];
    for (unsigned i = 0; i < 16; ++i) w[i] = load_be32(block + 4u * i);
    for (unsigned i = 16; i < 64; ++i) {
        uint32_t s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
        uint32_t s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a=ctx->state[0], b=ctx->state[1], c=ctx->state[2], d=ctx->state[3];
    uint32_t e=ctx->state[4], f=ctx->state[5], g=ctx->state[6], h=ctx->state[7];
    for (unsigned i = 0; i < 64; ++i) {
        uint32_t s1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
        uint32_t ch = (e & f) ^ (~e & g);
        uint32_t t1 = h + s1 + ch + k256[i] + w[i];
        uint32_t s0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t t2 = s0 + maj;
        h=g; g=f; f=e; e=d+t1; d=c; c=b; b=a; a=t1+t2;
    }
    ctx->state[0]+=a; ctx->state[1]+=b; ctx->state[2]+=c; ctx->state[3]+=d;
    ctx->state[4]+=e; ctx->state[5]+=f; ctx->state[6]+=g; ctx->state[7]+=h;
}

void ama10_sha256_init(ama10_sha256_ctx_t *ctx) {
    static const uint32_t init[8] = {
        0x6a09e667u,0xbb67ae85u,0x3c6ef372u,0xa54ff53au,
        0x510e527fu,0x9b05688cu,0x1f83d9abu,0x5be0cd19u
    };
    if (!ctx) return;
    memcpy(ctx->state, init, sizeof(init)); ctx->bit_count = 0; ctx->block_len = 0;
}

void ama10_sha256_update(ama10_sha256_ctx_t *ctx, const void *data, size_t len) {
    if (!ctx || (!data && len)) return;
    const uint8_t *p = (const uint8_t *)data;
    ctx->bit_count += (uint64_t)len * 8u;
    while (len) {
        size_t take = 64u - ctx->block_len;
        if (take > len) take = len;
        memcpy(ctx->block + ctx->block_len, p, take);
        ctx->block_len += take; p += take; len -= take;
        if (ctx->block_len == 64u) { sha256_transform(ctx, ctx->block); ctx->block_len = 0; }
    }
}

void ama10_sha256_final(ama10_sha256_ctx_t *ctx, uint8_t digest[32]) {
    if (!ctx || !digest) return;
    uint64_t bits = ctx->bit_count;
    ctx->block[ctx->block_len++] = 0x80u;
    if (ctx->block_len > 56u) {
        memset(ctx->block + ctx->block_len, 0, 64u - ctx->block_len);
        sha256_transform(ctx, ctx->block); ctx->block_len = 0;
    }
    memset(ctx->block + ctx->block_len, 0, 56u - ctx->block_len);
    store_be64(ctx->block + 56, bits);
    sha256_transform(ctx, ctx->block);
    for (unsigned i = 0; i < 8; ++i) store_be32(digest + 4u * i, ctx->state[i]);
    memset(ctx, 0, sizeof(*ctx));
}

void ama10_sha256_bytes(const void *data, size_t len, uint8_t digest[32]) {
    ama10_sha256_ctx_t ctx; ama10_sha256_init(&ctx); ama10_sha256_update(&ctx, data, len); ama10_sha256_final(&ctx, digest);
}

int ama10_sha256_self_test(void) {
    static const uint8_t expected[32] = {
        0xbau,0x78u,0x16u,0xbfu,0x8fu,0x01u,0xcfu,0xeau,0x41u,0x41u,0x40u,0xdeu,0x5du,0xaeu,0x22u,0x23u,
        0xb0u,0x03u,0x61u,0xa3u,0x96u,0x17u,0x7au,0x9cu,0xb4u,0x10u,0xffu,0x61u,0xf2u,0x00u,0x15u,0xadu
    };
    uint8_t digest[32]; ama10_sha256_bytes("abc", 3, digest);
    return memcmp(digest, expected, sizeof(expected)) == 0 ? 0 : -1;
}
