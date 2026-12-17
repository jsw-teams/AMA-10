#ifndef AMA10_CORE_GENERATION_H
#define AMA10_CORE_GENERATION_H

#include "ama10_core.h"

#include <stdio.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    uint32_t prompt_events;
    uint32_t generated_events;
    uint32_t final_position;
    int ended_by_control_token;
} ama10_core_generation_report_t;

/* Stateful byte-native causal generation from a prompt and a local CORE
 * checkpoint. Output bytes are streamed to `output`; control IDs are rendered
 * explicitly so an audit cannot silently discard generated structure. */
int ama10_core_generate_text(
    const char *checkpoint_path,
    const uint8_t *prompt_utf8,
    size_t prompt_bytes,
    uint32_t max_new_tokens,
    int32_t platform_index,
    int32_t device_index,
    FILE *output,
    ama10_core_generation_report_t *out_report);

#ifdef __cplusplus
}
#endif

#endif /* AMA10_CORE_GENERATION_H */
