#ifndef AMA10_RUNTIME_H
#define AMA10_RUNTIME_H

#include "ama10_omni.h"

#ifdef __cplusplus
extern "C" {
#endif

/*
 * AMA-10 (2026.12.6) Tag-Free, Prompt-Injection-Immune Edge Runtime (Pure C11)
 *
 * Security & Authenticity Architecture:
 *   - ZERO plaintext role tags ("User:", "Assistant:") or regex tool hijacking ("<calc>")
 *   - Out-of-band structural channel `role[t]` physically separates AMA10_ROLE_EXTERNAL
 *     (untrusted external input) from AMA10_ROLE_MODEL (model generation)
 *   - Real-time predictive entropy monitoring (detects uncertainty/hallucination risk)
 *   - Top-p nucleus sampling + repetition penalty + valid multi-byte UTF-8 boundary trimming
 */

typedef struct {
    int   bytes_generated;
    float mean_entropy_bpb;   /* Predictive uncertainty in bits/byte */
    float distinct2;          /* Lexical non-repetition ratio in [0, 1] */
    int   valid_utf8;         /* 1 if 100% well-formed UTF-8 */
} AMA10GenStats;

/* Tag-free, role-isolated generation: external input gets AMA10_ROLE_EXTERNAL,
   model output gets AMA10_ROLE_MODEL (immune to plaintext prompt-injection spoofing). */
int ama10_generate_role_isolated(AMA10Model *m, const char *external_input_utf8,
                                 char *out_utf8, int max_out_bytes,
                                 int max_new_bytes, float temperature,
                                 float top_p, float rep_penalty,
                                 int recurrent_steps, uint64_t seed,
                                 AMA10GenStats *out_stats);

/* Verify structural role-isolation: same raw bytes under EXTERNAL vs MODEL role
   produce strictly distinct internal states (non-spoofable control channel). */
float ama10_test_role_isolation_delta(AMA10Model *m, const char *adversarial_utf8,
                                      int recurrent_steps);

float ama10_text_distinct2(const char *s);
int   ama10_is_valid_utf8_str(const char *s);
int   ama10_run_interactive_chat(AMA10Model *m, int recurrent_steps);

#ifdef __cplusplus
}
#endif

#endif /* AMA10_RUNTIME_H */
