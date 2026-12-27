#ifndef AMA10_DATA_H
#define AMA10_DATA_H

#include "ama10_config.h"
#include "ama10_omni.h"

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * AMA-10 Streaming Omni-Dataset Binary Format (.ama10d)
 *
 * File Layout:
 *   [Header: 64 bytes]
 *     magic[8]        = "AMA10DS1"
 *     version         = 1 (uint32)
 *     n_records       = total interleaved omni records (uint32)
 *     vision_patch_dim= P_v (uint32)
 *     audio_frame_dim = P_a (uint32)
 *     n_languages     = distinct ISO language count present in shard (uint32)
 *     reserved[36]    = 0
 *   [Record Table: n_records * uint64_t byte offsets]
 *   [Records]:
 *     Each record:
 *       lang_id     (uint16)
 *       text_len    (uint32) + text_bytes[text_len] (raw UTF-8)
 *       n_vis       (uint16) + vis_patches[n_vis * P_v] (float32 in [-1, 1])
 *       n_aud       (uint16) + aud_frames[n_aud * P_a]  (float32 in [-1, 1])
 */

typedef struct {
    uint16_t lang_id;
    uint32_t text_len;
    uint8_t *text_bytes;
    uint16_t n_vis;
    float   *vis_patches;
    uint16_t n_aud;
    float   *aud_frames;
    uint16_t n_3d;
    float   *geo3d_patches;
} AMA10DataRecord;

typedef struct {
    uint32_t         n_records;
    uint32_t         vision_patch_dim;
    uint32_t         audio_frame_dim;
    uint32_t         geo3d_patch_dim;
    uint32_t         n_languages;
    AMA10DataRecord *records;
} AMA10Dataset;

/* Load an entire .ama10d binary shard into compact RAM buffers for zero-overhead C streaming */
int  ama10_dataset_load(AMA10Dataset *ds, const char *path);
void ama10_dataset_free(AMA10Dataset *ds);

/* Write a dataset to .ama10d binary shard */
int  ama10_dataset_save(const AMA10Dataset *ds, const char *path);

/* Materialize record `rec_idx` into an interleaved AMA10BatchItem (text + vision + audio + 3D).
   force_order: <0 = 50/50 bidirectional alternation, 0 = Text->Media (gen), 1 = Media->Text (recog/ASR). */
void ama10_dataset_make_batch_item_ex(const AMA10Dataset *ds, uint32_t rec_idx,
                                      const AMA10Config *cfg, int force_order,
                                      int *mod, int *toks, int *tgts,
                                      float *vis_in, float *vis_tgt, int *vis_has,
                                      float *aud_in, float *aud_tgt, int *aud_has,
                                      float *geo3d_in, float *geo3d_tgt, int *geo3d_has,
                                      AMA10BatchItem *out_item);

void ama10_dataset_make_batch_item(const AMA10Dataset *ds, uint32_t rec_idx,
                                   const AMA10Config *cfg,
                                   int *mod, int *toks, int *tgts,
                                   float *vis_in, float *vis_tgt, int *vis_has,
                                   float *aud_in, float *aud_tgt, int *aud_has,
                                   float *geo3d_in, float *geo3d_tgt, int *geo3d_has,
                                   AMA10BatchItem *out_item);

/*
 * AMA-10 Sparse Top-K Byte-Level Knowledge Distillation Shard (.ama10k)
 * Stores Exact Token-to-Byte Prefix Marginalization (T2B-KD) soft targets aligned to .ama10d records.
 */
typedef struct {
    uint32_t  n_records;
    uint32_t  top_k;
    uint64_t *offsets;   /* [n_records] byte offset into blob (UINT64_MAX if none) */
    uint8_t  *blob;      /* packed payloads: [uint16 n_pos][toks[n_pos*K]][probs[n_pos*K]] */
    size_t    blob_size;
} AMA10KDShard;

int  ama10_kd_load(AMA10KDShard *kd, const char *path);
void ama10_kd_free(AMA10KDShard *kd);
void ama10_kd_attach_item(const AMA10KDShard *kd, uint32_t rec_idx, float alpha, AMA10BatchItem *item);

#ifdef __cplusplus
}
#endif

#endif /* AMA10_DATA_H */
