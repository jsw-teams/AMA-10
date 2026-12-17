#ifndef AMA10_CORE_VISION_EVAL_H
#define AMA10_CORE_VISION_EVAL_H

#include "ama10_core.h"
#include "ama10_jepa_v224_pairs.h"
#include "ama10_ocl_kernels.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    uint32_t records;
    uint32_t top1_hits;
    uint32_t top5_hits;
    uint32_t zero_norm_predictions;
    uint64_t sample_seed;
    double predictor_mse;
    double target_prediction_rms;
    double mean_paired_cosine;
    double target_rms;
    double prediction_rms;
    double context_population_variance;
    double target_population_variance;
    double prediction_population_variance;
    /* Mean across latent features of each feature's population variance over
       the evaluated records. These distinguish cross-record feature spread
       from the aggregate variance over all record-feature values above. */
    double target_feature_variance_mean;
    double prediction_feature_variance_mean;
    double top1_accuracy;
    double top5_accuracy;
    uint8_t ordered_record_ids_sha256[32];
    uint8_t topology_sha256[32];
} ama10_core_vision_eval_report_t;

/*
 * Read-only controlled comparison over every HELDOUT image. The reference
 * weights encode image context/target latents exactly once; reference and
 * candidate T_PREDICTOR heads then score those same latents. This isolates
 * predictor-head changes and is not a full-trunk candidate score. Both weight
 * manifests must describe the same schema/topology. `reader` must be a fresh,
 * verified 400-record HELDOUT reader at its first record. It is consumed once.
 * Neither candidate payload nor checkpoints are modified. Both reports are
 * committed only after all images, metrics, and retrieval ranks succeed.
 */
int ama10_core_vision_eval_compare_predictors(
    ama10_ocl_ctx_t *ctx,
    ama10_ocl_kernels_t *gemm,
    const ama10_core_device_weights_t *reference_weights,
    const ama10_core_device_weights_t *candidate_weights,
    ama10_jepa_v224_heldout_reader_t *reader,
    uint64_t sample_seed,
    ama10_core_vision_eval_report_t *out_reference,
    ama10_core_vision_eval_report_t *out_candidate);

#ifdef __cplusplus
}
#endif

#endif /* AMA10_CORE_VISION_EVAL_H */
