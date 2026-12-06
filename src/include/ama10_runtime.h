/*
 * AMA-10 Pure C11 Runtime: Binary BPE Vocab, Binary Datasets, External {{AGENT_MD_PATH}},
 * & Out-of-Band Deterministic Verifiers (Zero Python!).
 */
#ifndef AMA10_RUNTIME_H
#define AMA10_RUNTIME_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    uint32_t key;    /* (a << 16) | b */
    uint32_t rank;   /* 1-based rank (0 = empty slot) */
    uint16_t new_id;
    uint16_t _pad;
} ama10_bpe_slot_t;

typedef struct {
    uint32_t vocab_size;
    uint32_t bos_id;
    uint32_t eos_id;
    uint32_t pad_id;
    uint32_t turn_end_id;
    char **tokens;
    uint16_t *lens;
    /* Optional exact BPE merge hash table (loaded from merges_32k.bin!) */
    int has_merges;
    uint16_t byte_to_id[256];
    uint32_t merge_ht_mask;
    ama10_bpe_slot_t *merge_ht;
} ama10_vocab_t;

typedef struct {
    uint32_t n_samples;
    uint32_t seq_len;
    uint16_t *input_ids;   /* [n_samples, seq_len] */
    uint8_t *loss_mask;    /* [n_samples, seq_len] */
} ama10_token_dataset_t;

typedef struct {
    uint32_t n_samples;
    uint32_t img_size;
    uint32_t seq_len;
    uint8_t *images;       /* [n_samples, 3, img_size, img_size] */
    uint16_t *input_ids;   /* [n_samples, seq_len] */
    uint8_t *loss_mask;    /* [n_samples, seq_len] */
} ama10_vision_dataset_t;

int ama10_vocab_load(ama10_vocab_t *v, const char *path);
int ama10_vocab_load_merges(ama10_vocab_t *v, const char *merges_path);
void ama10_vocab_free(ama10_vocab_t *v);
int ama10_vocab_encode_greedy(const ama10_vocab_t *v, const char *utf8_text, uint16_t *out_ids, int max_ids);
void ama10_vocab_decode(const ama10_vocab_t *v, const uint16_t *ids, int n_ids, char *out_buf, size_t out_cap);

int ama10_token_dataset_load(ama10_token_dataset_t *ds, const char *path);
void ama10_token_dataset_free(ama10_token_dataset_t *ds);

int ama10_vision_dataset_load(ama10_vision_dataset_t *ds, const char *path);
void ama10_vision_dataset_free(ama10_vision_dataset_t *ds);

/* External {{AGENT_MD_PATH}} loader (enforces NO repo-root agent.md!) */
int ama10_load_external_agent_md(const char *external_path, char *out_buf, size_t cap, int *root_agent_md_exists);

/* Out-of-band deterministic arithmetic verifier in pure C11 */
int ama10_verify_math_answer(const char *generated, int expected_val);

/* High-resolution monotonic wall-clock timer in milliseconds */
double ama10_time_ms(void);

#ifdef __cplusplus
}
#endif

#endif /* AMA10_RUNTIME_H */
