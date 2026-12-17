#include "ama10_core.h"

#include "ama10_sha256.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void loader_put_u32le(uint8_t *p, uint32_t v) {
    for (unsigned i = 0; i < 4u; ++i) p[i] = (uint8_t)(v >> (i * 8u));
}

static void loader_put_u64le(uint8_t *p, uint64_t v) {
    for (unsigned i = 0; i < 8u; ++i) p[i] = (uint8_t)(v >> (i * 8u));
}

static uint64_t loader_get_u64le(const uint8_t *p) {
    uint64_t v = 0;
    for (unsigned i = 0; i < 8u; ++i) v |= (uint64_t)p[i] << (i * 8u);
    return v;
}

static void loader_encode_header(const ama10_core_manifest_t *m, uint64_t seed,
                                 uint8_t out[AMA10_CORE_HEADER_BYTES]) {
    memset(out, 0, AMA10_CORE_HEADER_BYTES);
    memcpy(out, "AMU5", 4u);
    loader_put_u32le(out + 4, AMA10_CORE_FORMAT_VERSION);
    loader_put_u32le(out + 8, AMA10_CORE_ARCH_SCHEMA);
    loader_put_u32le(out + 12, m->tensor_count);
    loader_put_u32le(out + 16, AMA10_CORE_HEADER_BYTES);
    loader_put_u32le(out + 20, AMA10_CORE_ENTRY_BYTES);
    loader_put_u32le(out + 24, AMA10_CORE_WIDTH);
    loader_put_u32le(out + 28, AMA10_CORE_NODES);
    loader_put_u32le(out + 32, AMA10_CORE_EDGES);
    loader_put_u32le(out + 36, AMA10_CORE_LAYERS);
    loader_put_u32le(out + 40, AMA10_CORE_FFN);
    loader_put_u32le(out + 44, AMA10_CORE_QUERY);
    loader_put_u32le(out + 48, AMA10_CORE_VOCAB);
    loader_put_u32le(out + 52, AMA10_CORE_GLOBAL_TENSORS);
    loader_put_u32le(out + 56, AMA10_CORE_LAYER_TENSORS);
    loader_put_u32le(out + 60, AMA10_CORE_DTYPE_BF16);
    loader_put_u64le(out + 64, m->parameter_count);
    loader_put_u64le(out + 72, m->payload_bytes);
    loader_put_u64le(out + 80, m->metadata_bytes);
    loader_put_u64le(out + 88, m->file_bytes);
    memcpy(out + 96, m->topology_sha256, 32u);
    memcpy(out + 128, m->table_sha256, 32u);
    loader_put_u64le(out + 160, seed);
}

static int loader_position_basis_is_canonical(
    const ama10_core_manifest_t *manifest) {
    if (!manifest) return 0;
    for (uint32_t i = 0u; i < manifest->tensor_count; ++i) {
        const ama10_core_tensor_desc_t *d = &manifest->tensors[i];
        if (d->tensor_id == AMA10_CORE_T_POSITION_BASIS &&
            d->layer == UINT16_MAX && d->rank == 2u &&
            d->dims[0] == AMA10_CORE_POSITION_BASIS_WIDTH &&
            d->dims[1] == AMA10_CORE_WIDTH) return 1;
    }
    return 0;
}

void ama10_core_device_weights_release(ama10_ocl_ctx_t *ctx,
                                       ama10_core_device_weights_t *weights) {
    if (!weights) return;
    if (weights->bf16_weights && ctx) {
        /* Ensure every queued upload completed before its backing allocation is released. */
        (void)ama10_ocl_finish(ctx);
        ama10_ocl_free(ctx, &weights->bf16_weights,
                       (size_t)weights->payload_bytes);
    }
    memset(weights, 0, sizeof(*weights));
}

int ama10_core_checkpoint_load_device(ama10_ocl_ctx_t *ctx, const char *path,
                                      ama10_core_device_weights_t *out) {
    uint8_t header[AMA10_CORE_HEADER_BYTES];
    uint8_t expected_header[AMA10_CORE_HEADER_BYTES];
    uint8_t table[(size_t)AMA10_CORE_TENSOR_COUNT * AMA10_CORE_ENTRY_BYTES];
    uint8_t expected_table[(size_t)AMA10_CORE_TENSOR_COUNT * AMA10_CORE_ENTRY_BYTES];
    uint8_t buffer[1u << 20];
    uint8_t footer[AMA10_CORE_FOOTER_BYTES], digest[32], table_digest[32];
    ama10_core_manifest_t manifest;
    ama10_cl_mem_t device_weights = NULL;
    ama10_sha256_ctx_t sha;
    FILE *fp = NULL;
    long end;
    uint64_t seed, remaining;
    size_t uploaded = 0;
    int rc = -1;

    if (!ctx || !ctx->initialized || !path || !out) return -1;
    memset(out, 0, sizeof(*out));
    if (ama10_core_manifest_build(&manifest) != 0 ||
        ama10_core_manifest_validate(&manifest) != 0 ||
        !loader_position_basis_is_canonical(&manifest) ||
        ama10_core_manifest_encode_table(&manifest, expected_table,
                                          sizeof(expected_table)) != 0) return -2;
    ama10_sha256_bytes(expected_table, sizeof(expected_table), table_digest);
    if (memcmp(table_digest, manifest.table_sha256, 32u) != 0) return -3;

    fp = fopen(path, "rb");
    if (!fp) return -4;
    if (fseek(fp, 0, SEEK_END) != 0 || (end = ftell(fp)) < 0 ||
        (uint64_t)end != AMA10_CORE_FILE_BYTES || fseek(fp, 0, SEEK_SET) != 0 ||
        fread(header, 1u, sizeof(header), fp) != sizeof(header) ||
        fread(table, 1u, sizeof(table), fp) != sizeof(table)) {
        rc = -5;
        goto cleanup;
    }
    if (memcmp(header, "AMU5", 4u) != 0 ||
        memcmp(table, expected_table, sizeof(table)) != 0) {
        rc = -6;
        goto cleanup;
    }
    seed = loader_get_u64le(header + 160u);
    loader_encode_header(&manifest, seed, expected_header);
    if (memcmp(header, expected_header, sizeof(header)) != 0) {
        rc = -7;
        goto cleanup;
    }

    if (manifest.payload_bytes > SIZE_MAX ||
        (ctx->info.max_mem_alloc_bytes != 0u &&
         manifest.payload_bytes > ctx->info.max_mem_alloc_bytes)) {
        rc = -8;
        goto cleanup;
    }
    device_weights = ama10_ocl_alloc(ctx, (size_t)manifest.payload_bytes);
    if (!device_weights) {
        rc = -9;
        goto cleanup;
    }

    ama10_sha256_init(&sha);
    ama10_sha256_update(&sha, header, sizeof(header));
    ama10_sha256_update(&sha, table, sizeof(table));
    remaining = manifest.payload_bytes;
    while (remaining > 0u) {
        size_t n = (size_t)(remaining < sizeof(buffer) ? remaining : sizeof(buffer));
        if (fread(buffer, 1u, n, fp) != n ||
            ama10_ocl_h2d(ctx, device_weights, uploaded, buffer, n) != 0) {
            rc = -10;
            goto cleanup;
        }
        ama10_sha256_update(&sha, buffer, n);
        remaining -= n;
        uploaded += n;
    }
    if (fread(footer, 1u, sizeof(footer), fp) != sizeof(footer) || fgetc(fp) != EOF ||
        ferror(fp)) {
        rc = -11;
        goto cleanup;
    }
    ama10_sha256_final(&sha, digest);
    if (memcmp(digest, footer, sizeof(footer)) != 0) {
        rc = -12;
        goto cleanup;
    }
    if (ama10_ocl_finish(ctx) != 0) {
        rc = -13;
        goto cleanup;
    }
    if (fclose(fp) != 0) {
        fp = NULL;
        rc = -14;
        goto cleanup;
    }
    fp = NULL;
    out->bf16_weights = device_weights;
    out->payload_bytes = manifest.payload_bytes;
    out->seed = seed;
    out->manifest = manifest;
    return 0;

cleanup:
    if (fp) fclose(fp);
    if (device_weights) {
        (void)ama10_ocl_finish(ctx);
        ama10_ocl_free(ctx, &device_weights, (size_t)manifest.payload_bytes);
    }
    return rc;
}
