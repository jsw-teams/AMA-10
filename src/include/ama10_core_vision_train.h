#ifndef AMA10_CORE_VISION_TRAIN_H
#define AMA10_CORE_VISION_TRAIN_H

#include "ama10_core_candidate.h"
#include "ama10_core_model.h"
#include "ama10_core_vision_pairs.h"

typedef struct {
    double context_rms;
    double target_rms;
    double context_active_fraction;
    double visible_event_rms_mean;
    double visible_event_rms_max;
    double visible_layer_rms_max[AMA10_CORE_LAYERS];
    uint32_t records;
    uint32_t patch_events;
} ama10_core_vision_batch_stats_t;

typedef struct ama10_core_vision_encoder ama10_core_vision_encoder_t;

/* Caller-owned destination for the complete variable-length visible-event
   tape. Device shapes are hidden [B,4,16,1024], activity [B,4,16,1024],
   fast/slow trace [B,4,16,8192], and query [B,4,32], all FP32. Unused event
   slots are zero-filled. event_counts[batch] and visible_patch_ids[batch,4]
   are host arrays; event slots follow the exact sorted visible-patch order.
   record_ids remains the separate output of next_batch_event_taped(). */
typedef struct {
    uint32_t batch_capacity;
    ama10_cl_mem_t hidden_inputs;
    ama10_cl_mem_t activities;
    ama10_cl_mem_t fast_traces;
    ama10_cl_mem_t slow_traces;
    ama10_cl_mem_t queries;
    uint32_t *event_counts;
    uint16_t *visible_patch_ids;
} ama10_core_vision_event_tape_t;

/* Opens one source-bound V224 TRAIN sampler and keeps the 16-layer visual
   encoder, dynamics projection, and temporary device buffers alive. The
   weights/context/kernels are borrowed and must outlive the encoder. The
   out-parameter is initialized to NULL; each output array passed to
   next_batch must hold at least batch_size rows. */
int ama10_core_vision_encoder_open(
    ama10_core_vision_encoder_t **out_encoder,
    ama10_ocl_ctx_t *ctx,
    ama10_ocl_kernels_t *gemm,
    const ama10_core_device_weights_t *weights,
    const char *train_pack_path,
    uint64_t sampler_seed,
    uint32_t max_batch_size);

/* Opens a paired JEPA encoder. Online and target weights are borrowed and
   must share one validated CORE topology. Either object may alias the other;
   the legacy open() API supplies the same object for both roles. */
int ama10_core_vision_encoder_open_dual(
    ama10_core_vision_encoder_t **out_encoder,
    ama10_ocl_ctx_t *ctx,
    ama10_ocl_kernels_t *gemm,
    const ama10_core_device_weights_t *online_weights,
    const ama10_core_device_weights_t *target_weights,
    const char *train_pack_path,
    uint64_t sampler_seed,
    uint32_t max_batch_size);

/* Resets the train-only sampler permutation and patch augmentation epoch.
   next_batch advances its cursor; pre-commit failures restore the cursor. */
int ama10_core_vision_encoder_reset_epoch(
    ama10_core_vision_encoder_t *encoder, uint64_t epoch);
int ama10_core_vision_encoder_get_info(
    const ama10_core_vision_encoder_t *encoder,
    ama10_jepa_v224_info_t *out_info);
/* Returns 0 for a full batch, +1 when fewer than batch_size TRAIN records
   remain in the current epoch, and a negative value for an error. */
int ama10_core_vision_encoder_next_batch(
    ama10_core_vision_encoder_t *encoder,
    uint32_t batch_size,
    ama10_cl_mem_t contexts,
    ama10_cl_mem_t targets,
    ama10_cl_mem_t queries,
    uint64_t *record_ids,
    ama10_core_vision_batch_stats_t *out_stats);

/* Taped training batch. In addition to the ordinary outputs, returns caller-
   owned device FP32 tapes in [batch,layer,width] and [batch,layer,nodes]
   order. Each row records the online context encoder's final visible-event
   layer inputs and post-synaptic activities. Targets are encoded with the
   separate target weights and zero query. All outputs are staged internally
   until the complete batch has encoded successfully. */
int ama10_core_vision_encoder_next_batch_taped(
    ama10_core_vision_encoder_t *encoder,
    uint32_t batch_size,
    ama10_cl_mem_t contexts,
    ama10_cl_mem_t targets,
    ama10_cl_mem_t queries,
    ama10_cl_mem_t context_hidden_inputs,
    ama10_cl_mem_t context_activities,
    uint64_t *record_ids,
    ama10_core_vision_batch_stats_t *out_stats);

/* Full visible-event tape for reverse replay. This is separate from the
   legacy final-event tape above. The tape must have batch_capacity >= batch;
   fixed event capacity is AMA10_CORE_VISION_MAX_VISIBLE_PATCHES (4). For a
   successful return, all tensors and metadata are populated for every record;
   unused slots are zero. On errors the tape contents are unspecified and the
   sampler cursor is restored. Existing model parameters and data are read only. */
int ama10_core_vision_encoder_next_batch_event_taped(
    ama10_core_vision_encoder_t *encoder,
    uint32_t batch_size,
    ama10_cl_mem_t contexts,
    ama10_cl_mem_t targets,
    ama10_cl_mem_t queries,
    ama10_core_vision_event_tape_t *event_tape,
    uint64_t *record_ids,
    ama10_core_vision_batch_stats_t *out_stats);

/* API qualification against the legacy taped batch using two identically
   seeded train samplers. Exercises actual variable-length visible events. */
int ama10_core_vision_encoder_event_tape_self_test(
    ama10_ocl_ctx_t *ctx,
    ama10_ocl_kernels_t *gemm,
    const ama10_core_device_weights_t *weights,
    const char *train_pack_path,
    uint64_t sampler_seed,
    uint32_t batch_size,
    double *out_max_abs_error);
void ama10_core_vision_encoder_close(
    ama10_core_vision_encoder_t **encoder);

/* Encodes distinct V224 train records into query-conditioned online context
   states and zero-query frozen-target states. Outputs are caller-owned device
   FP32 buffers [B,1024] and queries [B,32]. */
int ama10_core_vision_batch_encode(ama10_ocl_ctx_t *ctx,
                                   ama10_ocl_kernels_t *gemm,
                                   const ama10_core_device_weights_t *weights,
                                   const char *pack_path,
                                   uint64_t sampler_seed,
                                   uint64_t epoch,
                                   uint32_t batch_size,
                                   ama10_cl_mem_t contexts,
                                   ama10_cl_mem_t targets,
                                   ama10_cl_mem_t queries,
                                   uint64_t *record_ids,
                                   ama10_core_vision_batch_stats_t *out_stats);

#endif
