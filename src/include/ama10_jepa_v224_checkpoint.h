#ifndef AMA10_JEPA_V224_CHECKPOINT_H
#define AMA10_JEPA_V224_CHECKPOINT_H

#include "ama10_jepa_qcps.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define AMA10_JEPA_V224_CKPT_VERSION 2u
#define AMA10_JEPA_V224_CKPT_HASH_BYTES 32u
#define AMA10_JEPA_V224_CKPT_TENSOR_COUNT 13u
#define AMA10_JEPA_V224_OBJECTIVE_SCHEMA_VERSION 3u

/* Writer exclusion is non-blocking. A stale .lock is never removed
 * automatically; first verify that no writer process is alive, then remove
 * the lock file and call recover(). */
#define AMA10_JEPA_V224_CKPT_ERR_LOCKED (-1001)
#define AMA10_JEPA_V224_CKPT_ERR_STALE (-1002)

typedef enum {
    AMA10_JEPA_V224_T_W_SEED = 0,
    AMA10_JEPA_V224_T_W_QUERY_SEED,
    AMA10_JEPA_V224_T_W_READ,
    AMA10_JEPA_V224_T_EDGE_R,
    AMA10_JEPA_V224_T_EDGE_B,
    AMA10_JEPA_V224_T_EDGE_AF,
    AMA10_JEPA_V224_T_EDGE_AS,
    AMA10_JEPA_V224_T_EDGE_U,
    AMA10_JEPA_V224_T_EDGE_V,
    AMA10_JEPA_V224_T_EDGE_W,
    AMA10_JEPA_V224_T_NODE_ALPHA,
    AMA10_JEPA_V224_T_NODE_BIAS,
    AMA10_JEPA_V224_T_NODE_TAU
} ama10_jepa_v224_tensor_id_t;

typedef struct {
    size_t count;
    float *weight;
    float *adam_m;
    float *adam_v;
} ama10_jepa_v224_tensor_state_t;

/* Host-owned candidate training state. Tensor buffers are allocated by init/free.
 * Source and pair digests are bound from the actual local files by bind_sources(). */
typedef struct {
    uint32_t query_schema_version;
    uint32_t objective_schema_version;
    uint32_t pair_filter_version;
    uint32_t reserved;
    uint64_t optimizer_step;
    uint64_t sampler_epoch;
    uint64_t next_train_record;
    uint64_t train_record_count;
    uint64_t sampler_seed;
    uint64_t sampler_rng_state;
    uint8_t source_core_sha256[AMA10_JEPA_V224_CKPT_HASH_BYTES];
    uint8_t source_vision_sha256[AMA10_JEPA_V224_CKPT_HASH_BYTES];
    uint8_t v224_pack_sha256[AMA10_JEPA_V224_CKPT_HASH_BYTES];
    uint8_t pair_filter_sha256[AMA10_JEPA_V224_CKPT_HASH_BYTES];
    ama10_jepa_v224_tensor_state_t tensors[AMA10_JEPA_V224_CKPT_TENSOR_COUNT];
    int sources_bound;
} ama10_jepa_v224_checkpoint_state_t;

/* Allocate the fixed QCPS Q64 tensor set. Call free() for every successful init. */
int ama10_jepa_v224_checkpoint_state_init(ama10_jepa_v224_checkpoint_state_t *state);
void ama10_jepa_v224_checkpoint_state_free(ama10_jepa_v224_checkpoint_state_t *state);

/* Hashes the core CORE, vision MMB2, V224 pack, and pair-filter descriptor file.
 * This is intentionally a local-file operation and never writes these inputs. */
int ama10_jepa_v224_checkpoint_bind_sources(
    ama10_jepa_v224_checkpoint_state_t *state,
    const char *source_core_core_path,
    const char *source_vision_mmb2_path,
    const char *v224_pack_path,
    const char *pair_filter_descriptor_path,
    uint32_t query_schema_version,
    uint32_t objective_schema_version,
    uint32_t pair_filter_version,
    uint64_t train_record_count);

/* Validates a JVC1 import/candidate path. The .jvc path and all JVC1
 * transaction sidecars (.new, .old, .txn, .txn.new, .txn.old, .lock) must
 * be distinct from every bound source. Parent components are rejected. */
int ama10_jepa_v224_checkpoint_paths_valid(
    const char *candidate_path,
    const char *source_core_core_path,
    const char *source_vision_mmb2_path,
    const char *v224_pack_path,
    const char *pair_filter_descriptor_path);

/* Validates the AMJ1/OPT9/ATX1 joint-generation destination. It accepts only
 * .amj1, rejects protected baselines and parent components, and proves that
 * every generation sidecar is distinct from all bound source files. */
int ama10_jepa_v224_checkpoint_generation_paths_valid(
    const char *generation_path,
    const char *source_core_core_path,
    const char *source_vision_mmb2_path,
    const char *v224_pack_path,
    const char *pair_filter_descriptor_path);

/* Save/load recompute every source and pair fingerprint from the supplied local
 * inputs on each call. save_atomic creates a new candidate and refuses to
 * replace one that already exists. load stages into temporary host arrays and
 * changes state only after every structural, digest, source and schema check
 * succeeds. Both hold the candidate's exclusive .lock for the full operation. */
int ama10_jepa_v224_checkpoint_save_atomic(
    const char *candidate_path,
    const ama10_jepa_v224_checkpoint_state_t *state,
    const char *source_core_core_path,
    const char *source_vision_mmb2_path,
    const char *v224_pack_path,
    const char *pair_filter_descriptor_path);

/* Compare-and-swap save for optimizer commits. expected_sha256 must be the
 * current complete JVC file digest; the check and commit are serialized under
 * the same exclusive lock. Returns ERR_STALE if another writer changed the
 * candidate since the caller read it. out_sha256 receives the committed file
 * digest on success. */
int ama10_jepa_v224_checkpoint_save_atomic_if_unchanged(
    const char *candidate_path,
    const ama10_jepa_v224_checkpoint_state_t *state,
    const char *source_core_core_path,
    const char *source_vision_mmb2_path,
    const char *v224_pack_path,
    const char *pair_filter_descriptor_path,
    const uint8_t expected_sha256[AMA10_JEPA_V224_CKPT_HASH_BYTES],
    uint8_t out_sha256[AMA10_JEPA_V224_CKPT_HASH_BYTES]);

/* Return the complete file digest after journal recovery under the writer
 * lock. The caller can pass this revision to save_atomic_if_unchanged. */
int ama10_jepa_v224_checkpoint_revision(
    const char *candidate_path,
    const char *source_core_core_path,
    const char *source_vision_mmb2_path,
    const char *v224_pack_path,
    const char *pair_filter_descriptor_path,
    uint8_t out_sha256[AMA10_JEPA_V224_CKPT_HASH_BYTES]);

int ama10_jepa_v224_checkpoint_load(
    const char *candidate_path,
    ama10_jepa_v224_checkpoint_state_t *state,
    const char *source_core_core_path,
    const char *source_vision_mmb2_path,
    const char *v224_pack_path,
    const char *pair_filter_descriptor_path);

/* Load the state and its complete-file revision while holding one lock. */
int ama10_jepa_v224_checkpoint_load_with_revision(
    const char *candidate_path,
    ama10_jepa_v224_checkpoint_state_t *state,
    const char *source_core_core_path,
    const char *source_vision_mmb2_path,
    const char *v224_pack_path,
    const char *pair_filter_descriptor_path,
    uint8_t out_sha256[AMA10_JEPA_V224_CKPT_HASH_BYTES]);

/* Recovery accepts only a .jvc candidate path and serializes through its
 * exclusive .lock. A process crash leaves the lock in place intentionally;
 * after verifying the writer is dead, remove candidate.jvc.lock manually, then
 * call recover(). Recovery touches only valid JVC1/JTX1 artifacts and preserves
 * unknown files that may be source-path collisions. */
int ama10_jepa_v224_checkpoint_recover(const char *candidate_path);

size_t ama10_jepa_v224_checkpoint_tensor_count(ama10_jepa_v224_tensor_id_t id);
int ama10_jepa_v224_checkpoint_self_test(void);

#ifdef __cplusplus
}
#endif

#endif
