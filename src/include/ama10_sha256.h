#ifndef AMA10_SHA256_H
#define AMA10_SHA256_H

#include <stddef.h>
#include <stdint.h>

typedef struct {
    uint32_t state[8];
    uint64_t bit_count;
    uint8_t block[64];
    size_t block_len;
} ama10_sha256_ctx_t;

void ama10_sha256_init(ama10_sha256_ctx_t *ctx);
void ama10_sha256_update(ama10_sha256_ctx_t *ctx, const void *data, size_t len);
void ama10_sha256_final(ama10_sha256_ctx_t *ctx, uint8_t digest[32]);
void ama10_sha256_bytes(const void *data, size_t len, uint8_t digest[32]);
int ama10_sha256_self_test(void);

#endif
