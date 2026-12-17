#ifndef AMA10_CORE_CANDIDATE_H
#define AMA10_CORE_CANDIDATE_H

#include "ama10_core.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Creates a new CORE candidate from a complete BF16 payload. The target and
   target.tmp must not already exist. The candidate is written and SHA-256
   verified in the same directory before the final rename. */
int ama10_core_candidate_write_atomic(
    const char *target_path,
    const ama10_core_manifest_t *manifest,
    uint64_t seed,
    const uint8_t *bf16_payload,
    size_t payload_bytes);

/* CPU-only round-trip and no-overwrite self-test. Writes only to the process
   temporary directory and removes all files it creates. */
int ama10_core_candidate_self_test(void);

#ifdef __cplusplus
}
#endif

#endif /* AMA10_CORE_CANDIDATE_H */
