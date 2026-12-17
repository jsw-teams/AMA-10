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

/* ============================================================================
 * LA-AHE Lossless Byte-Level + Typed Protocol Codec
 *  - Raw bytes:        0 .. 255 (including NUL, invalid UTF-8, HTML, and literal control spellings)
 *  - Model end:        256 (current trained generation stop ID; input NUL remains raw ID 0)
 *  - Typed controls:   257 .. 318; PAD: 319
 *  - Generation emits only byte IDs 1 .. 255 or the end ID 256.
 *  - Raw message content never gains protocol privileges from its byte spelling.
 * ============================================================================ */
#define AMA10_BYTE_VOCAB_SIZE     320u
#define AMA10_PROTO_BASE          256u
#define AMA10_PROTO_EOS           256u
#define AMA10_PROTO_BOS           257u
#define AMA10_PROTO_MSG_START     258u
#define AMA10_PROTO_MSG_END       259u
#define AMA10_PROTO_ROLE_SYSTEM   260u
#define AMA10_PROTO_ROLE_USER     261u
#define AMA10_PROTO_ROLE_ASSIST   262u
#define AMA10_PROTO_ROLE_TOOL_C   263u
#define AMA10_PROTO_ROLE_TOOL_R   264u
#define AMA10_PROTO_MOD_IMAGE     265u
#define AMA10_PROTO_MOD_AUDIO     266u
#define AMA10_PROTO_MOD_VIDEO     267u
#define AMA10_PROTO_PAD           319u

typedef struct {
    uint8_t buf[4];
    int     len;
    int     expected;
    uint64_t valid_codepoints;
    uint64_t invalid_bytes;
} ama10_utf8_stream_t;

/* Lossless raw-byte encode: maps bytes[0..n_bytes-1] strictly to IDs 0..255 (NUL-safe, NEVER elevates "<|...|>") */
size_t ama10_byte_encode_raw(const uint8_t *bytes, size_t n_bytes, uint16_t *out_ids, size_t max_ids);

/* Trusted structured message framing: emits [MSG_START, role_id, raw bytes 0..255..., MSG_END].
 * Content bytes NEVER gain protocol privileges even if content contains "<|sys|>"!
 * Returns 0 without modifying out_ids if the complete frame does not fit. */
size_t ama10_byte_encode_message(uint16_t role_proto_id, const uint8_t *content, size_t content_len, uint16_t *out_ids, size_t max_ids);

/* Lossless decode: extracts raw content bytes (IDs 0..255), stopping at EOS/MSG_END if stop_on_msg_end!=0.
 * Returns exact byte count written (NUL-safe; does NOT truncate on 0x00!). */
size_t ama10_byte_decode_raw(const uint16_t *ids, size_t n_ids, uint8_t *out_bytes, size_t max_bytes, int stop_on_msg_end);

/* True only for bytes the current production sampler is permitted to emit (1..255). */
int ama10_byte_id_is_generated(uint16_t id);

/* Streaming UTF-8 decoder & validator (distinguishes raw bytes, Unicode code points, and invalid octets) */
void ama10_utf8_stream_init(ama10_utf8_stream_t *st);
/* Push 1 raw byte; writes 0..4 validated UTF-8 bytes (or U+FFFD replacement if invalid) into out_utf8, returns byte count */
int ama10_utf8_stream_push(ama10_utf8_stream_t *st, uint8_t byte, char *out_utf8);
/* Flush any trailing incomplete UTF-8 sequence at stream end (emits U+FFFD if incomplete) */
int ama10_utf8_stream_flush(ama10_utf8_stream_t *st, char *out_utf8);

/* Pure C11 self-test: lossless round-trip (NUL/UTF-8/emoji/HTML/invalid bytes) + protocol spoof isolation! */
int ama10_byte_codec_self_test(void);

#ifdef __cplusplus
}
#endif

#endif /* AMA10_RUNTIME_H */
