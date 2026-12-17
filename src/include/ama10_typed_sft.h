#ifndef AMA10_TYPED_SFT_H
#define AMA10_TYPED_SFT_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* CORE byte-native typed protocol IDs. Content bytes remain literal 0..255. */
enum {
    AMA10_TOK_EOS = 256,
    AMA10_TOK_BOS = 257,
    AMA10_TOK_MSG_START = 258,
    AMA10_TOK_MSG_END = 259,
    AMA10_TOK_ROLE_SYSTEM = 260,
    AMA10_TOK_ROLE_USER = 261,
    AMA10_TOK_ROLE_ASSIST = 262,
    AMA10_TOK_ROLE_TOOL_C = 263,
    AMA10_TOK_ROLE_TOOL_R = 264,
    AMA10_TOK_IMAGE = 265,
    AMA10_TOK_AUDIO = 266,
    AMA10_TOK_VIDEO = 267,
    AMA10_TOK_PAD = 319
};

enum {
    AMA10_TYPED_SFT_OK = 0,
    AMA10_TYPED_SFT_ERR_ARGUMENT = -1,
    AMA10_TYPED_SFT_ERR_INPUT = -2,
    AMA10_TYPED_SFT_ERR_OUTPUT_EXISTS = -3,
    AMA10_TYPED_SFT_ERR_TEMP_EXISTS = -4,
    AMA10_TYPED_SFT_ERR_FORMAT = -5,
    AMA10_TYPED_SFT_ERR_IO = -6,
    AMA10_TYPED_SFT_ERR_OVERFLOW = -7,
    AMA10_TYPED_SFT_ERR_CHANGED = -8,
    AMA10_TYPED_SFT_ERR_NOT_LITTLE_ENDIAN = -9
};

typedef struct {
    uint64_t input_bytes;
    uint64_t output_bytes;
    uint64_t valid_records;
    uint64_t rejected_records;
    uint64_t output_rows;
    uint32_t train_seq_len; /* L used to produce each (L+1)-ID row. */
    uint32_t input_width;   /* Header seq_len and stored row width: L+1. */
    char input_sha256[65];
    char output_sha256[65];
    int status;
} ama10_typed_sft_report_t;

/* Parsed, typed record for streaming training. `ids` contains protocol IDs
 * and literal content bytes. `assistant_target[i]` marks whether `ids[i]` is
 * an assistant target; a next-token predictor at i uses the mask at i+1. The
 * caller owns both arrays and releases them with
 * ama10_typed_sft_record_destroy(). */
typedef struct {
    uint16_t *ids;
    uint8_t *assistant_target;
    size_t length;
} ama10_typed_sft_record_t;

/* Parse one complete UTF-8 train record with the same grammar used by the
 * AM11M packer. Returns 1 for valid, 0 for malformed, and -1 on allocation
 * failure. On non-success, `out` is zeroed. */
int ama10_typed_sft_parse_record(const uint8_t *record, size_t record_len,
                                 ama10_typed_sft_record_t *out);
void ama10_typed_sft_record_destroy(ama10_typed_sft_record_t *record);

/*
 * Convert NUL-delimited UTF-8 role-tagged records to the AM11M token dataset
 * shape. Existing output paths are refused. Output is written to output_path
 * + ".tmp" and atomically renamed after both input passes succeed.
 *
 * The binary layout is three little-endian uint32 header fields
 * [0x31314D41, n_samples, input_width], followed by all row-major uint16 IDs
 * and then equally sized row-major uint8 assistant-only target masks. A
 * training call uses L=input_width-1. Output is created beside its destination
 * so rename stays on one filesystem.
 */
int ama10_typed_sft_prepare_file(const char *input_path,
                                 const char *output_path,
                                 uint32_t train_seq_len,
                                 ama10_typed_sft_report_t *report);

/* Pure in-memory grammar, spoof-content, row-window, and mask self-test. */
int ama10_typed_sft_self_test(void);

#ifdef __cplusplus
}
#endif

#endif
