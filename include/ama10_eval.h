#ifndef AMA10_EVAL_H
#define AMA10_EVAL_H

#include "ama10_omni.h"
#include "ama10_data.h"

#ifdef __cplusplus
extern "C" {
#endif

/*
 * AMA-10 Quantitative Production-Readiness Audit Suite
 *
 * Strictly distinguishes:
 *   1. Engineering / Framework Gate (Pure-C11 runtime, SIMD, quantization, stability)
 *   2. Production Model Weight Gate (Held-out Multilingual BPB, Vision PSNR, Audio SNR, RLVR)
 */

typedef struct {
    /* Multilingual Text (Raw UTF-8) */
    float val_text_ce;
    float val_utf8_bpb;         /* Bits per UTF-8 byte = CE / ln(2) */
    int   eval_languages;

    /* Continuous Vision & Audio Flow Reconstruction */
    float val_vision_flow_mse;
    float val_vision_psnr_db;   /* Estimated PSNR from ODE reconstruction */
    float val_audio_flow_mse;
    float val_audio_snr_db;     /* Estimated SNR from ODE reconstruction */

    /* H-Net Dynamic Chunking Health */
    float mean_chunk_ratio;
    int   chunker_healthy;      /* 1 if ratio in [0.15, 0.70] without collapse */

    /* RLVR Verifiable Accuracy */
    float rlvr_pass_rate;       /* Fraction [0, 1] of verifiable tasks passing */

    /* Edge Systems Efficiency */
    double throughput_bytes_per_sec;
    double fp32_mb;
    double edge_b158_mb;
    int    avx2_enabled;
    int    openmp_enabled;

    /* Final Release Gate Verdicts */
    int framework_ready;        /* Engineering release readiness (v0.1.0-framework) */
    int weights_prod_ready;     /* Frontier production weights readiness (v1.0)     */
} AMA10AuditReport;

AMA10AuditReport ama10_run_production_audit(AMA10Model *m, const AMA10Dataset *val_ds,
                                            int max_eval_records, int recurrent_steps);

void ama10_print_audit_report(const AMA10AuditReport *rep);
int  ama10_write_audit_markdown(const AMA10AuditReport *rep, const AMA10Model *m,
                                const char *md_path);

#ifdef __cplusplus
}
#endif

#endif /* AMA10_EVAL_H */
