#include "ama10_core_candidate.h"

#include "ama10_sha256.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define CORE_CANDIDATE_PATH_CAP 4096u
#define CORE_CANDIDATE_IO_CHUNK (1024u * 1024u)

static void candidate_put_u32le(uint8_t *out, uint32_t value) {
    out[0] = (uint8_t)value;
    out[1] = (uint8_t)(value >> 8);
    out[2] = (uint8_t)(value >> 16);
    out[3] = (uint8_t)(value >> 24);
}

static void candidate_put_u64le(uint8_t *out, uint64_t value) {
    for (unsigned i = 0; i < 8u; ++i) out[i] = (uint8_t)(value >> (8u * i));
}

static int candidate_encode_header(const ama10_core_manifest_t *manifest,
                                   uint64_t seed,
                                   uint8_t header[AMA10_CORE_HEADER_BYTES]) {
    if (!manifest || !header) return -1;
    memset(header, 0, AMA10_CORE_HEADER_BYTES);
    memcpy(header, "AMU5", 4u);
    candidate_put_u32le(header + 4u, AMA10_CORE_FORMAT_VERSION);
    candidate_put_u32le(header + 8u, AMA10_CORE_ARCH_SCHEMA);
    candidate_put_u32le(header + 12u, manifest->tensor_count);
    candidate_put_u32le(header + 16u, AMA10_CORE_HEADER_BYTES);
    candidate_put_u32le(header + 20u, AMA10_CORE_ENTRY_BYTES);
    candidate_put_u32le(header + 24u, AMA10_CORE_WIDTH);
    candidate_put_u32le(header + 28u, AMA10_CORE_NODES);
    candidate_put_u32le(header + 32u, AMA10_CORE_EDGES);
    candidate_put_u32le(header + 36u, AMA10_CORE_LAYERS);
    candidate_put_u32le(header + 40u, AMA10_CORE_FFN);
    candidate_put_u32le(header + 44u, AMA10_CORE_QUERY);
    candidate_put_u32le(header + 48u, AMA10_CORE_VOCAB);
    candidate_put_u32le(header + 52u, AMA10_CORE_GLOBAL_TENSORS);
    candidate_put_u32le(header + 56u, AMA10_CORE_LAYER_TENSORS);
    candidate_put_u32le(header + 60u, AMA10_CORE_DTYPE_BF16);
    candidate_put_u64le(header + 64u, manifest->parameter_count);
    candidate_put_u64le(header + 72u, manifest->payload_bytes);
    candidate_put_u64le(header + 80u, manifest->metadata_bytes);
    candidate_put_u64le(header + 88u, manifest->file_bytes);
    memcpy(header + 96u, manifest->topology_sha256, 32u);
    memcpy(header + 128u, manifest->table_sha256, 32u);
    candidate_put_u64le(header + 160u, seed);
    return 0;
}

static int candidate_has_suffix(const char *path, const char *suffix) {
    size_t path_len, suffix_len;
    if (!path || !suffix) return 0;
    path_len = strlen(path);
    suffix_len = strlen(suffix);
    return path_len >= suffix_len &&
           memcmp(path + path_len - suffix_len, suffix, suffix_len) == 0;
}

static int candidate_path_exists(const char *path) {
    FILE *fp;
    if (!path) return 0;
    fp = fopen(path, "rb");
    if (!fp) return 0;
    (void)fclose(fp);
    return 1;
}

static int candidate_write_hashed(FILE *fp, ama10_sha256_ctx_t *sha,
                                  const void *bytes, size_t length) {
    if (!fp || !sha || (!bytes && length != 0u) ||
        fwrite(bytes, 1u, length, fp) != length) return -1;
    ama10_sha256_update(sha, bytes, length);
    return 0;
}

int ama10_core_candidate_write_atomic(
    const char *target_path,
    const ama10_core_manifest_t *manifest,
    uint64_t seed,
    const uint8_t *bf16_payload,
    size_t payload_bytes) {
    uint8_t header[AMA10_CORE_HEADER_BYTES];
    uint8_t table[(size_t)AMA10_CORE_TENSOR_COUNT * AMA10_CORE_ENTRY_BYTES];
    uint8_t footer[AMA10_CORE_FOOTER_BYTES];
    char temporary_path[CORE_CANDIDATE_PATH_CAP];
    ama10_sha256_ctx_t sha;
    ama10_core_manifest_t verified_manifest;
    FILE *fp = NULL;
    size_t path_len;
    size_t offset;
    int temporary_owned = 0;
    int target_installed = 0;
    int rc = -1;
    uint64_t verified_seed = 0;

    if (!target_path || !manifest || !bf16_payload) return -1;
    path_len = strlen(target_path);
    if (path_len == 0u || path_len + sizeof(".tmp") > sizeof(temporary_path) ||
        !candidate_has_suffix(target_path, ".ama")) return -2;
    if (ama10_core_manifest_validate(manifest) != 0 ||
        manifest->payload_bytes > (uint64_t)SIZE_MAX ||
        payload_bytes != (size_t)manifest->payload_bytes ||
        manifest->file_bytes != AMA10_CORE_FILE_BYTES) return -3;

    if (snprintf(temporary_path, sizeof(temporary_path), "%s.tmp", target_path) < 0 ||
        strlen(temporary_path) >= sizeof(temporary_path)) return -2;
    if (candidate_path_exists(target_path)) return -4;
    if (candidate_path_exists(temporary_path)) return -5;

    if (ama10_core_manifest_encode_table(manifest, table, sizeof(table)) != 0 ||
        candidate_encode_header(manifest, seed, header) != 0) return -3;
    fp = fopen(temporary_path, "wbx");
    if (!fp) return -5;
    temporary_owned = 1;
    ama10_sha256_init(&sha);
    if (candidate_write_hashed(fp, &sha, header, sizeof(header)) != 0 ||
        candidate_write_hashed(fp, &sha, table, sizeof(table)) != 0) goto cleanup;
    offset = 0u;
    while (offset < payload_bytes) {
        size_t remaining = payload_bytes - offset;
        size_t chunk = remaining < CORE_CANDIDATE_IO_CHUNK ?
                       remaining : CORE_CANDIDATE_IO_CHUNK;
        if (candidate_write_hashed(fp, &sha, bf16_payload + offset, chunk) != 0) goto cleanup;
        offset += chunk;
    }
    ama10_sha256_final(&sha, footer);
    if (fwrite(footer, 1u, sizeof(footer), fp) != sizeof(footer) || fflush(fp) != 0) goto cleanup;
    if (fclose(fp) != 0) { fp = NULL; goto cleanup; }
    fp = NULL;

    /* Recheck immediately before the same-directory rename. The temporary
       itself was created with C11 exclusive-create mode "x". */
    if (candidate_path_exists(target_path)) { rc = -4; goto cleanup; }
    if (rename(temporary_path, target_path) != 0) goto cleanup;
    temporary_owned = 0;
    target_installed = 1;

    if (ama10_core_checkpoint_verify(target_path, &verified_seed,
                                     &verified_manifest) != 0 ||
        verified_seed != seed ||
        memcmp(verified_manifest.topology_sha256, manifest->topology_sha256, 32u) != 0 ||
        memcmp(verified_manifest.table_sha256, manifest->table_sha256, 32u) != 0) {
        rc = -6;
        goto cleanup;
    }
    rc = 0;

cleanup:
    if (fp && fclose(fp) != 0 && rc == 0) rc = -7;
    if (temporary_owned) (void)remove(temporary_path);
    if (target_installed && rc != 0) (void)remove(target_path);
    return rc;
}

static int candidate_build_temp_path(char *out, size_t capacity) {
    const char *directory = getenv("TEMP");
    struct timespec now;
    char separator;
    size_t dir_len;
    if (!directory || !directory[0]) directory = getenv("TMPDIR");
    if (!directory || !directory[0]) directory = getenv("TMP");
    if (!directory || !directory[0] || !out || capacity == 0u ||
        timespec_get(&now, TIME_UTC) != TIME_UTC) return -1;
    dir_len = strlen(directory);
#if defined(_WIN32)
    separator = '\\';
#else
    separator = '/';
#endif
    for (unsigned attempt = 0; attempt < 128u; ++attempt) {
        int written;
        if (directory[dir_len - 1u] == '/' || directory[dir_len - 1u] == '\\')
            written = snprintf(out, capacity,
                "%sama10_core_candidate_%lld_%09ld_%u.ama", directory,
                (long long)now.tv_sec, now.tv_nsec, attempt);
        else
            written = snprintf(out, capacity,
                "%s%cama10_core_candidate_%lld_%09ld_%u.ama", directory, separator,
                (long long)now.tv_sec, now.tv_nsec, attempt);
        if (written < 0 || (size_t)written >= capacity) return -2;
        char temporary[CORE_CANDIDATE_PATH_CAP];
        if (snprintf(temporary, sizeof(temporary), "%s.tmp", out) < 0 ||
            strlen(temporary) >= sizeof(temporary)) return -2;
        if (!candidate_path_exists(out) && !candidate_path_exists(temporary)) return 0;
    }
    return -3;
}

int ama10_core_candidate_self_test(void) {
    ama10_core_manifest_t manifest, bad_manifest, verified_manifest;
    uint64_t verified_seed = 0;
    uint8_t *payload = NULL;
    char target[CORE_CANDIDATE_PATH_CAP];
    char blocked_target[CORE_CANDIDATE_PATH_CAP];
    char blocked_tmp[CORE_CANDIDATE_PATH_CAP];
    static const uint8_t marker[4] = {0x41u, 0x4du, 0x55u, 0x35u};
    uint64_t seed;
    FILE *fp = NULL;
    int rc = -1;

    if (ama10_core_manifest_build(&manifest) != 0 ||
        ama10_core_manifest_validate(&manifest) != 0 ||
        candidate_build_temp_path(target, sizeof(target)) != 0 ||
        manifest.payload_bytes > (uint64_t)SIZE_MAX) return -1;
    seed = UINT64_C(0x414d553543414e44);
    payload = (uint8_t *)malloc((size_t)manifest.payload_bytes);
    if (!payload) return -2;
    for (size_t i = 0; i < (size_t)manifest.payload_bytes; i += 2u) {
        payload[i] = 0x80u;      /* little-endian BF16 1.0 */
        payload[i + 1u] = 0x3fu;
    }

    if (ama10_core_candidate_write_atomic(target, &manifest, seed, payload,
            (size_t)manifest.payload_bytes - 2u) == 0 || candidate_path_exists(target)) {
        rc = -3;
        goto cleanup;
    }
    bad_manifest = manifest;
    bad_manifest.file_bytes -= 1u;
    if (ama10_core_candidate_write_atomic(target, &bad_manifest, seed, payload,
            (size_t)manifest.payload_bytes) == 0 || candidate_path_exists(target)) {
        rc = -4;
        goto cleanup;
    }

    if (ama10_core_candidate_write_atomic(target, &manifest, seed, payload,
            (size_t)manifest.payload_bytes) != 0 ||
        ama10_core_checkpoint_verify(target, &verified_seed, &verified_manifest) != 0 ||
        verified_seed != seed || verified_manifest.file_bytes != manifest.file_bytes ||
        memcmp(verified_manifest.topology_sha256, manifest.topology_sha256, 32u) != 0 ||
        memcmp(verified_manifest.table_sha256, manifest.table_sha256, 32u) != 0) {
        rc = -5;
        goto cleanup;
    }
    payload[0] = 0x00u;
    payload[1] = 0x00u;
    if (ama10_core_candidate_write_atomic(target, &manifest, seed + 1u, payload,
            (size_t)manifest.payload_bytes) == 0 ||
        ama10_core_checkpoint_verify(target, &verified_seed, &verified_manifest) != 0 ||
        verified_seed != seed) {
        rc = -6;
        goto cleanup;
    }
    payload[0] = 0x80u;
    payload[1] = 0x3fu;

    if (snprintf(blocked_target, sizeof(blocked_target), "%s.blocked.ama", target) < 0 ||
        strlen(blocked_target) >= sizeof(blocked_target) ||
        snprintf(blocked_tmp, sizeof(blocked_tmp), "%s.tmp", blocked_target) < 0 ||
        strlen(blocked_tmp) >= sizeof(blocked_tmp)) {
        rc = -7;
        goto cleanup;
    }
    fp = fopen(blocked_tmp, "wbx");
    if (!fp) {
        rc = -8;
        goto cleanup;
    }
    if (fwrite(marker, 1u, sizeof(marker), fp) != sizeof(marker)) {
        fclose(fp);
        fp = NULL;
        rc = -8;
        goto cleanup;
    }
    if (fclose(fp) != 0) {
        fp = NULL;
        rc = -8;
        goto cleanup;
    }
    fp = NULL;
    if (ama10_core_candidate_write_atomic(blocked_target, &manifest, seed,
            payload, (size_t)manifest.payload_bytes) == 0 || candidate_path_exists(blocked_target)) {
        rc = -9;
        goto cleanup;
    }
    fp = fopen(blocked_tmp, "rb");
    {
        uint8_t observed[sizeof(marker)];
        if (!fp || fread(observed, 1u, sizeof(observed), fp) != sizeof(observed) ||
            memcmp(observed, marker, sizeof(marker)) != 0) {
            if (fp) fclose(fp);
            fp = NULL;
            rc = -10;
            goto cleanup;
        }
    }
    if (fclose(fp) != 0) { fp = NULL; rc = -10; goto cleanup; }
    fp = NULL;
    rc = 0;

cleanup:
    if (fp) fclose(fp);
    (void)remove(blocked_tmp);
    (void)remove(blocked_target);
    if (remove(target) != 0 && candidate_path_exists(target) && rc == 0) rc = -11;
    free(payload);
    return rc;
}
