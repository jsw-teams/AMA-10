#ifndef AMA10_EVAL_H
#define AMA10_EVAL_H

#include "ama10_omni.h"
#include "ama10_data.h"

#ifdef __cplusplus
extern "C" {
#endif

/*
 * AMA-10 (2026.12.6) Non-Repeating Randomized Multimodal Live Test & Hard Release Gate
 *
 * Strictly enforces: NO UNQUALIFIED MODEL MAY BE RELEASED.
 * Every invocation uses fresh runtime entropy to draw brand-new tests across:
 *   1. Out-of-Band Role Isolation (Anti-Prompt-Injection Security Test)
 *   2. Randomized Open-Ended Multilingual Natural Generation (ZH/EN/JA/FR/ES/RU/AR/DE)
 *   3. Randomized Held-Out Real Vision Task + Live .ppm Synthesis & Quality Check
 *   4. Randomized Held-Out Real Audio Task + Live .wav Synthesis & Quality Check
 *   5. Held-Out Multilingual BPB, JEPA Alignment & Dynamic Chunk Health
 */

typedef struct {
    uint64_t run_seed;

    /* Core Held-Out Metrics */
    float val_text_ce;
    float val_utf8_bpb;
    float val_jepa_loss;
    int   eval_languages;
    float mean_chunk_ratio;
    int   chunker_healthy;

    /* Vision, Audio & 3D Real-World Metrics */
    float val_vision_psnr_db;
    float live_vision_std;
    float val_audio_snr_db;
    float live_audio_rms;
    float val_3d_psnr_db;
    float live_3d_std;

    /* Security & Live Generation Quality */
    float role_isolation_delta;  /* > 0 proves non-spoofable role channel */
    float live_mean_entropy_bpb; /* Low = confident coherent language     */
    float live_mean_distinct2;   /* High = non-repetitive rich expression */
    float live_utf8_valid_rate;  /* Must be 1.0 (100% valid UTF-8)        */

    /* Systems */
    double throughput_bytes_per_sec;
    double fp32_mb;
    double edge_b158_mb;
    int    avx2_enabled;
    int    openmp_enabled;

    /* Hard Binary Release Gate: 1 ONLY if ALL real usability criteria pass! */
    int release_approved;
} AMA10AuditReport;

AMA10AuditReport ama10_run_live_multimodal_gate(AMA10Model *m, const AMA10Dataset *val_ds,
                                                int max_eval_records, int recurrent_steps,
                                                uint64_t entropy_seed,
                                                const char *out_ppm_path,
                                                const char *out_wav_path,
                                                const char *out_ply_path);

void ama10_print_audit_report(const AMA10AuditReport *rep);
int  ama10_write_audit_markdown(const AMA10AuditReport *rep, const AMA10Model *m,
                                const char *md_path);

#ifdef __cplusplus
}
#endif

#endif /* AMA10_EVAL_H */
