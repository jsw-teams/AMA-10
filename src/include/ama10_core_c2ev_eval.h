#ifndef AMA10_CORE_C2EV_EVAL_H
#define AMA10_CORE_C2EV_EVAL_H

#include "ama10_core_model.h"
#include "ama10_core_predictor.h"
#include "ama10_core_vision_pairs.h"
#include "ama10_jepa_v224_eval.h"

#ifdef __cplusplus
extern "C" {
#endif

#define AMA10_CORE_C2EV_DEV_RECORDS 2000u
#define AMA10_CORE_C2EV_MIN_SAMPLE 32u

typedef struct {
    uint32_t dev_records_validated;
    uint32_t inference_records;
    uint64_t sample_seed;
    double predictor_mse;
    double mean_paired_cosine;
    double top1_accuracy;
    double top5_accuracy;
    uint32_t top1_hits;
    uint32_t top5_hits;
    uint32_t zero_norm_predictions;
    double target_rms;
    double prediction_rms;
    double target_feature_variance_mean;
    double prediction_feature_variance_mean;
    char ordered_record_ids_sha256[65];
    char dev_payload_sha256[65];
} ama10_core_c2ev_eval_report_t;

/* C2EV v3 DEV-only CORE patch-JEPA evaluation. sample_count==0 evaluates all
   2,000 DEV images; otherwise it must be in [32,2,000]. A deterministic
   sample is selected from record IDs using sample_seed. The complete DEV
   block is streamed and hash-validated twice even for a smaller diagnostic
   sample. inference_records and ordered_record_ids_sha256 describe the exact
   selected inference IDs in source order (LE64 ID serialization);
   dev_records_validated and
   dev_payload_sha256 describe the complete split.

   The caller owns an initialized
   OpenCL context and GEMM suite plus validated online/target device weights.
   The target branch is frozen and always uses zero query. The visitor receives
   only DEV record IDs and RGB bytes; the canonical footer-bound prompt is used
   for split validation. No captions, FINAL body/marker bytes, or output files
   are accessed. The report is committed only after visitor hash validation,
   scoring, and OpenCL allocation accounting all succeed. */
int ama10_core_c2ev_eval_dev(
    ama10_ocl_ctx_t *ctx,
    ama10_ocl_kernels_t *gemm,
    const char *c2ev_pack_path,
    const ama10_core_device_weights_t *online_weights,
    const ama10_core_device_weights_t *frozen_target_weights,
    uint64_t sample_seed,
    uint32_t sample_count,
    ama10_core_c2ev_eval_report_t *out_report);

#ifdef __cplusplus
}
#endif

#endif /* AMA10_CORE_C2EV_EVAL_H */
