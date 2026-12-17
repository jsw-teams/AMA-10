#include "ama10_typed_sft.h"
#include "ama10_sha256.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <limits.h>

#define AMA10_TYPED_SFT_MAGIC 0x31314D41u
#define AMA10_TYPED_SFT_IO_CHUNK 65536u

typedef struct {
    uint16_t *ids;
    uint8_t *assistant_target;
    size_t len;
    size_t cap;
} ama10_typed_vec_t;

typedef struct {
    FILE *file;
    ama10_sha256_ctx_t sha;
    uint64_t bytes;
    int failed;
} ama10_typed_writer_t;

typedef struct {
    uint8_t *bytes;
    size_t len;
    size_t cap;
} ama10_record_buf_t;

typedef int (*ama10_record_fn)(void *context, const uint8_t *record,
                               size_t record_len);

static void ama10_typed_vec_free(ama10_typed_vec_t *v) {
    if (!v) return;
    free(v->ids);
    free(v->assistant_target);
    memset(v, 0, sizeof(*v));
}

static int ama10_typed_vec_reserve(ama10_typed_vec_t *v, size_t extra) {
    size_t need;
    size_t new_cap;
    uint16_t *new_ids;
    uint8_t *new_targets;
    if (extra > SIZE_MAX - v->len) return 0;
    need = v->len + extra;
    if (need <= v->cap) return 1;
    new_cap = v->cap ? v->cap : 256u;
    while (new_cap < need) {
        if (new_cap > SIZE_MAX / 2u) {
            new_cap = need;
            break;
        }
        new_cap *= 2u;
    }
    if (new_cap > SIZE_MAX / sizeof(uint16_t) || new_cap > SIZE_MAX / sizeof(uint8_t)) return 0;
    new_ids = (uint16_t *)malloc(new_cap * sizeof(uint16_t));
    new_targets = (uint8_t *)malloc(new_cap * sizeof(uint8_t));
    if (!new_ids || !new_targets) {
        free(new_ids);
        free(new_targets);
        return 0;
    }
    if (v->len) {
        memcpy(new_ids, v->ids, v->len * sizeof(uint16_t));
        memcpy(new_targets, v->assistant_target, v->len * sizeof(uint8_t));
    }
    free(v->ids);
    free(v->assistant_target);
    v->ids = new_ids;
    v->assistant_target = new_targets;
    v->cap = new_cap;
    return 1;
}

static int ama10_typed_vec_push(ama10_typed_vec_t *v, uint16_t id, uint8_t target) {
    if (!ama10_typed_vec_reserve(v, 1u)) return 0;
    v->ids[v->len] = id;
    v->assistant_target[v->len] = target ? 1u : 0u;
    v->len++;
    return 1;
}

static int ama10_typed_vec_control(ama10_typed_vec_t *v, uint16_t id) {
    return ama10_typed_vec_push(v, id, 0u);
}

static int ama10_typed_vec_bytes(ama10_typed_vec_t *v, const uint8_t *bytes,
                                 size_t len, uint8_t target) {
    size_t i;
    if (!ama10_typed_vec_reserve(v, len)) return 0;
    for (i = 0; i < len; ++i) {
        v->ids[v->len] = (uint16_t)bytes[i];
        v->assistant_target[v->len] = target ? 1u : 0u;
        v->len++;
    }
    return 1;
}

static int ama10_match(const uint8_t *record, size_t len, size_t pos,
                       const char *literal, size_t literal_len) {
    if (pos > len || literal_len > len - pos) return 0;
    return memcmp(record + pos, literal, literal_len) == 0;
}

static int ama10_line_start(const uint8_t *record, size_t pos) {
    return pos == 0u || record[pos - 1u] == (uint8_t)'\n';
}

static int ama10_header_system(const uint8_t *record, size_t len, size_t pos) {
    static const char tag[] = "<|system|>\n";
    return ama10_line_start(record, pos) &&
           ama10_match(record, len, pos, tag, sizeof(tag) - 1u);
}

static int ama10_header_user(const uint8_t *record, size_t len, size_t pos) {
    static const char tag[] = "<|user|>\n";
    return ama10_line_start(record, pos) &&
           ama10_match(record, len, pos, tag, sizeof(tag) - 1u);
}

static int ama10_header_assistant(const uint8_t *record, size_t len, size_t pos) {
    static const char tag[] = "<|assistant|>\n";
    return ama10_line_start(record, pos) &&
           ama10_match(record, len, pos, tag, sizeof(tag) - 1u);
}

static int ama10_header_tool_call(const uint8_t *record, size_t len, size_t pos) {
    static const char tag[] = "<|tool_call|>\n";
    return ama10_line_start(record, pos) &&
           ama10_match(record, len, pos, tag, sizeof(tag) - 1u);
}

static int ama10_header_tool_result(const uint8_t *record, size_t len, size_t pos) {
    static const char tag[] = "<|tool_result|>\n";
    return ama10_line_start(record, pos) &&
           ama10_match(record, len, pos, tag, sizeof(tag) - 1u);
}

static int ama10_utf8_valid(const uint8_t *s, size_t n) {
    size_t i = 0u;
    while (i < n) {
        uint8_t c = s[i++];
        uint32_t cp;
        unsigned need;
        if (c < 0x80u) continue;
        if (c >= 0xC2u && c <= 0xDFu) { cp = (uint32_t)(c & 0x1Fu); need = 1u; }
        else if (c >= 0xE0u && c <= 0xEFu) { cp = (uint32_t)(c & 0x0Fu); need = 2u; }
        else if (c >= 0xF0u && c <= 0xF4u) { cp = (uint32_t)(c & 0x07u); need = 3u; }
        else return 0;
        if ((size_t)need > n - i) return 0;
        while (need--) {
            uint8_t d = s[i++];
            if ((d & 0xC0u) != 0x80u) return 0;
            cp = (cp << 6) | (uint32_t)(d & 0x3Fu);
        }
        if ((cp < 0x80u) || (cp < 0x800u && c >= 0xE0u) ||
            (cp < 0x10000u && c >= 0xF0u) || cp > 0x10FFFFu ||
            (cp >= 0xD800u && cp <= 0xDFFFu)) return 0;
    }
    return 1;
}

static int ama10_emit_message_start(ama10_typed_vec_t *out, uint16_t role) {
    return ama10_typed_vec_control(out, AMA10_TOK_MSG_START) &&
           ama10_typed_vec_control(out, role);
}

/*
 * Grammar: records without an initial protocol header are raw replay documents
 * with a full byte/EOS mask. Typed records may start with system, user, or
 * assistant. A tool call is followed by a tool_call message with identical
 * content, a tool_result message, and an assistant continuation. Header tags
 * are structural only at line starts and in the expected role state.
 * Assistant content and EOS are targets; user, system, tool-role content and
 * all message boundaries are not.
 */
static int ama10_parse_record(const uint8_t *record, size_t len,
                              ama10_typed_vec_t *out) {
    static const char end_tag[] = "<|end|>";
    static const char system_tag[] = "<|system|>\n";
    static const char user_tag[] = "<|user|>\n";
    static const char assistant_tag[] = "<|assistant|>\n";
    static const char tool_call_tag[] = "<|tool_call|>\n";
    static const char tool_result_tag[] = "<|tool_result|>\n";
    const size_t end_len = sizeof(end_tag) - 1u;
    size_t pos = 0u;
    int current_is_assistant = 0;
    int assistant_count = 0;
    if (!record || len == 0u || !out || !ama10_utf8_valid(record, len)) return 0;
    memset(out, 0, sizeof(*out));
    if (!ama10_typed_vec_control(out, AMA10_TOK_BOS)) goto oom;

    if (ama10_header_system(record, len, pos)) {
        size_t body_start;
        pos += sizeof(system_tag) - 1u;
        body_start = pos;
        while (pos < len && !ama10_header_user(record, len, pos) &&
               !ama10_header_assistant(record, len, pos)) pos++;
        if (pos == len) goto malformed;
        if (!ama10_emit_message_start(out, AMA10_TOK_ROLE_SYSTEM) ||
            !ama10_typed_vec_bytes(out, record + body_start, pos - body_start, 0u) ||
            !ama10_typed_vec_control(out, AMA10_TOK_MSG_END)) goto oom;
        if (ama10_header_user(record, len, pos)) {
            pos += sizeof(user_tag) - 1u;
            if (!ama10_emit_message_start(out, AMA10_TOK_ROLE_USER)) goto oom;
        } else {
            pos += sizeof(assistant_tag) - 1u;
            if (!ama10_emit_message_start(out, AMA10_TOK_ROLE_ASSIST)) goto oom;
            current_is_assistant = 1;
        }
    } else if (ama10_header_user(record, len, pos)) {
        pos += sizeof(user_tag) - 1u;
        if (!ama10_emit_message_start(out, AMA10_TOK_ROLE_USER)) goto oom;
    } else if (ama10_header_assistant(record, len, pos)) {
        pos += sizeof(assistant_tag) - 1u;
        if (!ama10_emit_message_start(out, AMA10_TOK_ROLE_ASSIST)) goto oom;
        current_is_assistant = 1;
    } else {
        if (!ama10_typed_vec_bytes(out, record, len, 1u) ||
            !ama10_typed_vec_push(out, AMA10_TOK_EOS, 1u)) goto oom;
        return 1;
    }

    for (;;) {
        if (!current_is_assistant) {
            size_t user_body_start = pos;
            while (pos < len && !ama10_header_assistant(record, len, pos)) pos++;
            if (pos == len) goto malformed;
            if (!ama10_typed_vec_bytes(out, record + user_body_start,
                                       pos - user_body_start, 0u) ||
                !ama10_typed_vec_control(out, AMA10_TOK_MSG_END)) goto oom;
            pos += sizeof(assistant_tag) - 1u;
            if (!ama10_emit_message_start(out, AMA10_TOK_ROLE_ASSIST)) goto oom;
            current_is_assistant = 1;
        }

        {
            size_t assistant_body_start = pos;
            size_t assistant_body_end = pos;
            size_t assistant_body_len;
            while (assistant_body_end <= len && len - assistant_body_end >= end_len &&
                   !ama10_match(record, len, assistant_body_end, end_tag, end_len))
                assistant_body_end++;
            if (assistant_body_end > len || len - assistant_body_end < end_len)
                goto malformed;
            assistant_body_len = assistant_body_end - assistant_body_start;
            if (!ama10_typed_vec_bytes(out, record + assistant_body_start,
                                       assistant_body_len, 1u) ||
                !ama10_typed_vec_push(out, AMA10_TOK_EOS, 1u) ||
                !ama10_typed_vec_control(out, AMA10_TOK_MSG_END)) goto oom;
            pos = assistant_body_end + end_len;
            if (pos < len && record[pos] == (uint8_t)'\r' &&
                pos + 1u < len && record[pos + 1u] == (uint8_t)'\n') pos += 2u;
            else if (pos < len && record[pos] == (uint8_t)'\n') pos++;
            assistant_count++;

            if (ama10_header_tool_call(record, len, pos)) {
                size_t tool_call_body_start;
                pos += sizeof(tool_call_tag) - 1u;
                if (!ama10_emit_message_start(out, AMA10_TOK_ROLE_TOOL_C)) goto oom;
                tool_call_body_start = pos;
                size_t tool_call_body_end = tool_call_body_start;
                while (tool_call_body_end <= len && len - tool_call_body_end >= end_len &&
                       !ama10_match(record, len, tool_call_body_end, end_tag, end_len))
                    tool_call_body_end++;
                if (tool_call_body_end > len || len - tool_call_body_end < end_len ||
                    tool_call_body_end - tool_call_body_start != assistant_body_len ||
                    memcmp(record + tool_call_body_start,
                           record + assistant_body_start, assistant_body_len) != 0)
                    goto malformed;
                if (!ama10_typed_vec_bytes(out, record + tool_call_body_start,
                                           assistant_body_len, 0u) ||
                    !ama10_typed_vec_control(out, AMA10_TOK_MSG_END)) goto oom;
                pos = tool_call_body_end + end_len;
                if (pos < len && record[pos] == (uint8_t)'\r' &&
                    pos + 1u < len && record[pos + 1u] == (uint8_t)'\n') pos += 2u;
                else if (pos < len && record[pos] == (uint8_t)'\n') pos++;
                if (!ama10_header_tool_result(record, len, pos)) goto malformed;
                pos += sizeof(tool_result_tag) - 1u;
                if (!ama10_emit_message_start(out, AMA10_TOK_ROLE_TOOL_R)) goto oom;
                {
                    size_t result_body_start = pos;
                    size_t result_body_end = pos;
                    while (result_body_end <= len && len - result_body_end >= end_len &&
                           !ama10_match(record, len, result_body_end, end_tag, end_len))
                        result_body_end++;
                    if (result_body_end > len || len - result_body_end < end_len)
                        goto malformed;
                    if (!ama10_typed_vec_bytes(out, record + result_body_start,
                                               result_body_end - result_body_start, 0u) ||
                        !ama10_typed_vec_control(out, AMA10_TOK_MSG_END)) goto oom;
                    pos = result_body_end + end_len;
                }
                if (pos < len && record[pos] == (uint8_t)'\r' &&
                    pos + 1u < len && record[pos + 1u] == (uint8_t)'\n') pos += 2u;
                else if (pos < len && record[pos] == (uint8_t)'\n') pos++;
                if (!ama10_header_assistant(record, len, pos)) goto malformed;
                pos += sizeof(assistant_tag) - 1u;
                if (!ama10_emit_message_start(out, AMA10_TOK_ROLE_ASSIST)) goto oom;
                current_is_assistant = 1;
                continue;
            }
        }

        if (pos == len) return assistant_count > 0 ? 1 : 0;
        if (!ama10_header_user(record, len, pos)) goto malformed;
        pos += sizeof(user_tag) - 1u;
        if (!ama10_emit_message_start(out, AMA10_TOK_ROLE_USER)) goto oom;
        current_is_assistant = 0;
    }

malformed:
    ama10_typed_vec_free(out);
    return 0;
oom:
    ama10_typed_vec_free(out);
    return -1;
}

int ama10_typed_sft_parse_record(const uint8_t *record, size_t record_len,
                                 ama10_typed_sft_record_t *out) {
    ama10_typed_vec_t parsed;
    int rc;
    if (!out) return -1;
    memset(out, 0, sizeof(*out));
    rc = ama10_parse_record(record, record_len, &parsed);
    if (rc != 1) return rc;
    out->ids = parsed.ids;
    out->assistant_target = parsed.assistant_target;
    out->length = parsed.len;
    return 1;
}

void ama10_typed_sft_record_destroy(ama10_typed_sft_record_t *record) {
    if (!record) return;
    free(record->ids);
    free(record->assistant_target);
    memset(record, 0, sizeof(*record));
}

static int ama10_record_buf_append(ama10_record_buf_t *b,
                                   const uint8_t *data, size_t len) {
    size_t need;
    size_t new_cap;
    uint8_t *p;
    if (len > SIZE_MAX - b->len) return 0;
    need = b->len + len;
    if (need <= b->cap) {
        if (len) memcpy(b->bytes + b->len, data, len);
        b->len = need;
        return 1;
    }
    new_cap = b->cap ? b->cap : 4096u;
    while (new_cap < need) {
        if (new_cap > SIZE_MAX / 2u) { new_cap = need; break; }
        new_cap *= 2u;
    }
    p = (uint8_t *)realloc(b->bytes, new_cap);
    if (!p) return 0;
    b->bytes = p;
    b->cap = new_cap;
    if (len) memcpy(b->bytes + b->len, data, len);
    b->len = need;
    return 1;
}

static int ama10_scan_records(const char *path, ama10_sha256_ctx_t *sha,
                              uint64_t *byte_count, ama10_record_fn callback,
                              void *callback_context) {
    FILE *f;
    uint8_t chunk[AMA10_TYPED_SFT_IO_CHUNK];
    ama10_record_buf_t record;
    size_t n;
    int ok = 1;
    memset(&record, 0, sizeof(record));
    f = fopen(path, "rb");
    if (!f) return 0;
    if (sha) ama10_sha256_init(sha);
    if (byte_count) *byte_count = 0u;
    while ((n = fread(chunk, 1u, sizeof(chunk), f)) > 0u) {
        size_t begin = 0u;
        size_t i;
        if (sha) ama10_sha256_update(sha, chunk, n);
        if (byte_count) {
            if (n > UINT64_MAX - *byte_count) { ok = 0; break; }
            *byte_count += (uint64_t)n;
        }
        for (i = 0u; i < n; ++i) {
            if (chunk[i] == 0u) {
                if (!ama10_record_buf_append(&record, chunk + begin, i - begin) ||
                    !callback(callback_context, record.bytes, record.len)) {
                    ok = 0;
                    break;
                }
                record.len = 0u;
                begin = i + 1u;
            }
        }
        if (!ok) break;
        if (!ama10_record_buf_append(&record, chunk + begin, n - begin)) {
            ok = 0;
            break;
        }
    }
    if (ferror(f)) ok = 0;
    if (ok && record.len > 0u && !callback(callback_context, record.bytes, record.len)) ok = 0;
    free(record.bytes);
    if (fclose(f) != 0) ok = 0;
    return ok;
}

static int ama10_window_has_target(const ama10_typed_vec_t *v,
                                   uint64_t start, uint32_t train_seq_len) {
    if (!v || train_seq_len == 0u) return 0;
    for (uint32_t i = 0; i < train_seq_len; ++i) {
        uint64_t target = start + (uint64_t)i + 1u;
        if (target >= (uint64_t)v->len) break;
        if (v->assistant_target[(size_t)target] != 0u) return 1;
    }
    return 0;
}

static uint64_t ama10_windows_for(const ama10_typed_vec_t *v, uint32_t train_seq_len) {
    uint64_t rows = 0u;
    if (!v || v->len < 2u || train_seq_len == 0u) return 0u;
    for (uint64_t start = 0u; start + 1u < (uint64_t)v->len;
         start += (uint64_t)train_seq_len) {
        if (ama10_window_has_target(v, start, train_seq_len)) {
            if (rows == UINT64_MAX) return UINT64_MAX;
            rows++;
        }
    }
    return rows;
}

typedef struct {
    uint32_t train_seq_len;
    uint64_t valid_records;
    uint64_t rejected_records;
    uint64_t rows;
    int failed;
} ama10_count_context_t;

static int ama10_count_record(void *context, const uint8_t *record, size_t len) {
    ama10_count_context_t *c = (ama10_count_context_t *)context;
    ama10_typed_vec_t v;
    int parsed = ama10_parse_record(record, len, &v);
    if (parsed < 0) { c->failed = 1; return 0; }
    if (!parsed) {
        if (c->rejected_records == UINT64_MAX) { c->failed = 1; return 0; }
        c->rejected_records++;
        return 1;
    }
    {
        uint64_t rows = ama10_windows_for(&v, c->train_seq_len);
        if (rows > UINT64_MAX - c->rows || c->valid_records == UINT64_MAX) {
            ama10_typed_vec_free(&v);
            c->failed = 1;
            return 0;
        }
        c->valid_records++;
        c->rows += rows;
    }
    ama10_typed_vec_free(&v);
    return 1;
}

static void ama10_hex_sha(const uint8_t digest[32], char out[65]) {
    static const char hex[] = "0123456789abcdef";
    size_t i;
    for (i = 0u; i < 32u; ++i) {
        out[i * 2u] = hex[digest[i] >> 4];
        out[i * 2u + 1u] = hex[digest[i] & 0x0Fu];
    }
    out[64] = '\0';
}

static int ama10_write_bytes(ama10_typed_writer_t *w, const void *data, size_t len) {
    if (w->failed) return 0;
    if (len > UINT64_MAX - w->bytes || fwrite(data, 1u, len, w->file) != len) {
        w->failed = 1;
        return 0;
    }
    ama10_sha256_update(&w->sha, data, len);
    w->bytes += (uint64_t)len;
    return 1;
}

static int ama10_write_u32_le(ama10_typed_writer_t *w, uint32_t value) {
    uint8_t b[4];
    b[0] = (uint8_t)(value & 0xFFu);
    b[1] = (uint8_t)((value >> 8) & 0xFFu);
    b[2] = (uint8_t)((value >> 16) & 0xFFu);
    b[3] = (uint8_t)((value >> 24) & 0xFFu);
    return ama10_write_bytes(w, b, sizeof(b));
}

static int ama10_emit_record_rows(ama10_typed_writer_t *w,
                                  const ama10_typed_vec_t *v,
                                  uint32_t train_seq_len,
                                  uint16_t *row_ids, uint8_t *row_mask,
                                  int masks_only) {
    uint64_t start = 0u;
    uint32_t width = train_seq_len + 1u;
    while (start + 1u < (uint64_t)v->len) {
        uint32_t j;
        int has_target = 0;
        for (j = 0u; j < width; ++j) {
            uint64_t source = start + (uint64_t)j;
            row_ids[j] = source < (uint64_t)v->len ? v->ids[(size_t)source] : (uint16_t)AMA10_TOK_PAD;
            if (j < train_seq_len && source + 1u < (uint64_t)v->len) {
                row_mask[j] = v->assistant_target[(size_t)(source + 1u)];
                if (row_mask[j]) has_target = 1;
            } else {
                row_mask[j] = 0u;
            }
        }
        if (has_target) {
            if (masks_only) {
                if (!ama10_write_bytes(w, row_mask, (size_t)width * sizeof(uint8_t))) return 0;
            } else if (!ama10_write_bytes(w, row_ids, (size_t)width * sizeof(uint16_t))) {
                return 0;
            }
        }
        start += (uint64_t)train_seq_len;
    }
    return 1;
}

typedef struct {
    ama10_typed_writer_t *writer;
    uint32_t train_seq_len;
    uint16_t *row_ids;
    uint8_t *row_mask;
    int masks_only;
    uint64_t valid_records;
    uint64_t rejected_records;
    uint64_t rows;
    int failed;
} ama10_emit_context_t;

static int ama10_emit_record(void *context, const uint8_t *record, size_t len) {
    ama10_emit_context_t *c = (ama10_emit_context_t *)context;
    ama10_typed_vec_t v;
    int parsed = ama10_parse_record(record, len, &v);
    if (parsed < 0) { c->failed = 1; return 0; }
    if (!parsed) {
        if (c->rejected_records == UINT64_MAX) { c->failed = 1; return 0; }
        c->rejected_records++;
        return 1;
    }
    if (!ama10_emit_record_rows(c->writer, &v, c->train_seq_len,
                                c->row_ids, c->row_mask, c->masks_only)) {
        ama10_typed_vec_free(&v);
        c->failed = 1;
        return 0;
    }
    {
        uint64_t rows = ama10_windows_for(&v, c->train_seq_len);
        if (rows > UINT64_MAX - c->rows || c->valid_records == UINT64_MAX) {
            ama10_typed_vec_free(&v);
            c->failed = 1;
            return 0;
        }
        c->valid_records++;
        c->rows += rows;
    }
    ama10_typed_vec_free(&v);
    return 1;
}

static int ama10_path_exists(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) return 0;
    fclose(f);
    return 1;
}

int ama10_typed_sft_prepare_file(const char *input_path,
                                 const char *output_path,
                                 uint32_t train_seq_len,
                                 ama10_typed_sft_report_t *report) {
    ama10_typed_sft_report_t local_report;
    ama10_count_context_t count_context;
    ama10_emit_context_t emit_context;
    ama10_sha256_ctx_t input_sha_ctx;
    ama10_sha256_ctx_t second_sha_ctx;
    ama10_sha256_ctx_t third_sha_ctx;
    ama10_typed_writer_t writer;
    uint8_t input_digest[32];
    uint8_t second_digest[32];
    uint8_t third_digest[32];
    uint8_t output_digest[32];
    uint8_t endian_probe[4] = {1u, 0u, 0u, 0u};
    uint32_t endian_value = 1u;
    uint32_t width;
    uint64_t first_bytes = 0u;
    uint64_t second_bytes = 0u;
    uint64_t third_bytes = 0u;
    size_t output_path_len;
    char *tmp_path = NULL;
    uint16_t *row_ids = NULL;
    uint8_t *row_mask = NULL;
    int tmp_created = 0;
    int result = AMA10_TYPED_SFT_OK;
    memset(&local_report, 0, sizeof(local_report));
    memset(&writer, 0, sizeof(writer));
    if (report) memset(report, 0, sizeof(*report));
    if (!input_path || !output_path || train_seq_len == 0u ||
        train_seq_len == UINT32_MAX) {
        result = AMA10_TYPED_SFT_ERR_ARGUMENT;
        goto done;
    }
    memcpy(endian_probe, &endian_value, sizeof(endian_probe));
    if (endian_probe[0] != 1u) {
        result = AMA10_TYPED_SFT_ERR_NOT_LITTLE_ENDIAN;
        goto done;
    }
    if (ama10_path_exists(output_path)) {
        result = AMA10_TYPED_SFT_ERR_OUTPUT_EXISTS;
        goto done;
    }
    output_path_len = strlen(output_path);
    if (output_path_len > SIZE_MAX - 5u) {
        result = AMA10_TYPED_SFT_ERR_OVERFLOW;
        goto done;
    }
    tmp_path = (char *)malloc(output_path_len + 5u);
    if (!tmp_path) {
        result = AMA10_TYPED_SFT_ERR_IO;
        goto done;
    }
    memcpy(tmp_path, output_path, output_path_len);
    memcpy(tmp_path + output_path_len, ".tmp", 5u);
    if (ama10_path_exists(tmp_path)) {
        result = AMA10_TYPED_SFT_ERR_TEMP_EXISTS;
        goto done;
    }
    width = train_seq_len + 1u;
    if (width != 0u && SIZE_MAX / (size_t)width < sizeof(uint16_t)) {
        result = AMA10_TYPED_SFT_ERR_OVERFLOW;
        goto done;
    }
    memset(&count_context, 0, sizeof(count_context));
    count_context.train_seq_len = train_seq_len;
    if (!ama10_scan_records(input_path, &input_sha_ctx, &first_bytes,
                            ama10_count_record, &count_context) || count_context.failed) {
        result = AMA10_TYPED_SFT_ERR_INPUT;
        goto done;
    }
    if (count_context.rows > UINT32_MAX) {
        result = AMA10_TYPED_SFT_ERR_OVERFLOW;
        goto done;
    }
    ama10_sha256_final(&input_sha_ctx, input_digest);
    ama10_hex_sha(input_digest, local_report.input_sha256);
    local_report.input_bytes = first_bytes;
    local_report.valid_records = count_context.valid_records;
    local_report.rejected_records = count_context.rejected_records;
    local_report.output_rows = count_context.rows;
    local_report.train_seq_len = train_seq_len;
    local_report.input_width = width;
    if (count_context.valid_records == 0u || count_context.rows == 0u) {
        result = AMA10_TYPED_SFT_ERR_FORMAT;
        goto done;
    }

    row_ids = (uint16_t *)malloc((size_t)width * sizeof(uint16_t));
    row_mask = (uint8_t *)malloc((size_t)width * sizeof(uint8_t));
    if (!row_ids || !row_mask) {
        result = AMA10_TYPED_SFT_ERR_IO;
        goto done;
    }
    writer.file = fopen(tmp_path, "wbx");
    if (!writer.file) {
        result = AMA10_TYPED_SFT_ERR_TEMP_EXISTS;
        goto done;
    }
    tmp_created = 1;
    ama10_sha256_init(&writer.sha);
    if (!ama10_write_u32_le(&writer, AMA10_TYPED_SFT_MAGIC) ||
        !ama10_write_u32_le(&writer, (uint32_t)count_context.rows) ||
        !ama10_write_u32_le(&writer, width)) {
        result = AMA10_TYPED_SFT_ERR_IO;
        goto done;
    }
    memset(&emit_context, 0, sizeof(emit_context));
    emit_context.writer = &writer;
    emit_context.train_seq_len = train_seq_len;
    emit_context.row_ids = row_ids;
    emit_context.row_mask = row_mask;
    if (!ama10_scan_records(input_path, &second_sha_ctx, &second_bytes,
                            ama10_emit_record, &emit_context) || emit_context.failed) {
        result = AMA10_TYPED_SFT_ERR_INPUT;
        goto done;
    }
    ama10_sha256_final(&second_sha_ctx, second_digest);
    if (first_bytes != second_bytes || memcmp(input_digest, second_digest, sizeof(input_digest)) != 0 ||
        emit_context.valid_records != count_context.valid_records ||
        emit_context.rejected_records != count_context.rejected_records ||
        emit_context.rows != count_context.rows) {
        result = AMA10_TYPED_SFT_ERR_CHANGED;
        goto done;
    }
    emit_context.masks_only = 1;
    emit_context.valid_records = 0u;
    emit_context.rejected_records = 0u;
    emit_context.rows = 0u;
    if (!ama10_scan_records(input_path, &third_sha_ctx, &third_bytes,
                            ama10_emit_record, &emit_context) || emit_context.failed) {
        result = AMA10_TYPED_SFT_ERR_INPUT;
        goto done;
    }
    ama10_sha256_final(&third_sha_ctx, third_digest);
    if (first_bytes != third_bytes || memcmp(input_digest, third_digest, sizeof(input_digest)) != 0 ||
        emit_context.valid_records != count_context.valid_records ||
        emit_context.rejected_records != count_context.rejected_records ||
        emit_context.rows != count_context.rows) {
        result = AMA10_TYPED_SFT_ERR_CHANGED;
        goto done;
    }
    if (fflush(writer.file) != 0) {
        result = AMA10_TYPED_SFT_ERR_IO;
        goto done;
    }
    if (fclose(writer.file) != 0) {
        writer.file = NULL;
        result = AMA10_TYPED_SFT_ERR_IO;
        goto done;
    }
    writer.file = NULL;
    ama10_sha256_final(&writer.sha, output_digest);
    ama10_hex_sha(output_digest, local_report.output_sha256);
    local_report.output_bytes = writer.bytes;
    if (ama10_path_exists(output_path)) {
        result = AMA10_TYPED_SFT_ERR_OUTPUT_EXISTS;
        goto done;
    }
    if (rename(tmp_path, output_path) != 0) {
        result = AMA10_TYPED_SFT_ERR_IO;
        goto done;
    }
    tmp_created = 0;

done:
    if (writer.file) fclose(writer.file);
    if (tmp_created && tmp_path) remove(tmp_path);
    free(tmp_path);
    free(row_ids);
    free(row_mask);
    local_report.status = result;
    if (report) *report = local_report;
    return result;
}

static int ama10_vectors_equal(const ama10_typed_vec_t *a,
                               const ama10_typed_vec_t *b) {
    if (a->len != b->len) return 0;
    return memcmp(a->ids, b->ids, a->len * sizeof(uint16_t)) == 0 &&
           memcmp(a->assistant_target, b->assistant_target, a->len * sizeof(uint8_t)) == 0;
}

static uint8_t ama10_test_mask_for_predictor(const ama10_typed_vec_t *v,
                                             size_t predictor_index,
                                             uint32_t train_seq_len) {
    size_t row_start;
    size_t local_index;
    if (!v || train_seq_len == 0u || predictor_index + 1u >= v->len) return 0u;
    /* At overlap boundaries the new window owns the next-token prediction. */
    row_start = (predictor_index / (size_t)train_seq_len) * (size_t)train_seq_len;
    local_index = predictor_index - row_start;
    if (local_index >= (size_t)train_seq_len) return 0u;
    return v->assistant_target[predictor_index + 1u];
}

static int ama10_typed_sft_tool_round_test(void) {
    static const uint8_t synthetic[] =
        "<|assistant|>\n"
        "{\"ama10_tool\":{\"name\":\"calc\",\"arguments\":\"1/0\"}}<|end|>\n"
        "<|tool_call|>\n"
        "{\"ama10_tool\":{\"name\":\"calc\",\"arguments\":\"1/0\"}}<|end|>\n"
        "<|tool_result|>\n"
        "{\"ok\":false,\"error\":\"division_by_zero\"}<|end|>\n"
        "<|assistant|>\n"
        "The calculation failed because the divisor is zero.<|end|>";
    static const uint8_t call_body[] =
        "{\"ama10_tool\":{\"name\":\"calc\",\"arguments\":\"1/0\"}}";
    static const uint8_t error_body[] = "{\"ok\":false,\"error\":\"division_by_zero\"}";
    static const uint8_t final_body[] = "The calculation failed because the divisor is zero.";
    ama10_typed_vec_t actual;
    ama10_typed_vec_t expected;
    size_t i;
    int in_assistant = 0;
    int in_tool = 0;
    if (ama10_parse_record(synthetic, sizeof(synthetic) - 1u, &actual) != 1) return 1;
    memset(&expected, 0, sizeof(expected));
#define AMA10_TOOL_EXPECT_CONTROL(id_) do { if (!ama10_typed_vec_control(&expected, (uint16_t)(id_))) goto fail; } while (0)
#define AMA10_TOOL_EXPECT_BYTES(data_, size_, target_) do { if (!ama10_typed_vec_bytes(&expected, (data_), (size_), (target_))) goto fail; } while (0)
    AMA10_TOOL_EXPECT_CONTROL(AMA10_TOK_BOS);
    AMA10_TOOL_EXPECT_CONTROL(AMA10_TOK_MSG_START);
    AMA10_TOOL_EXPECT_CONTROL(AMA10_TOK_ROLE_ASSIST);
    AMA10_TOOL_EXPECT_BYTES(call_body, sizeof(call_body) - 1u, 1u);
    if (!ama10_typed_vec_push(&expected, AMA10_TOK_EOS, 1u)) goto fail;
    AMA10_TOOL_EXPECT_CONTROL(AMA10_TOK_MSG_END);
    AMA10_TOOL_EXPECT_CONTROL(AMA10_TOK_MSG_START);
    AMA10_TOOL_EXPECT_CONTROL(AMA10_TOK_ROLE_TOOL_C);
    AMA10_TOOL_EXPECT_BYTES(call_body, sizeof(call_body) - 1u, 0u);
    AMA10_TOOL_EXPECT_CONTROL(AMA10_TOK_MSG_END);
    AMA10_TOOL_EXPECT_CONTROL(AMA10_TOK_MSG_START);
    AMA10_TOOL_EXPECT_CONTROL(AMA10_TOK_ROLE_TOOL_R);
    AMA10_TOOL_EXPECT_BYTES(error_body, sizeof(error_body) - 1u, 0u);
    AMA10_TOOL_EXPECT_CONTROL(AMA10_TOK_MSG_END);
    AMA10_TOOL_EXPECT_CONTROL(AMA10_TOK_MSG_START);
    AMA10_TOOL_EXPECT_CONTROL(AMA10_TOK_ROLE_ASSIST);
    AMA10_TOOL_EXPECT_BYTES(final_body, sizeof(final_body) - 1u, 1u);
    if (!ama10_typed_vec_push(&expected, AMA10_TOK_EOS, 1u)) goto fail;
    AMA10_TOOL_EXPECT_CONTROL(AMA10_TOK_MSG_END);
#undef AMA10_TOOL_EXPECT_CONTROL
#undef AMA10_TOOL_EXPECT_BYTES
    if (!ama10_vectors_equal(&actual, &expected)) goto fail;
    for (i = 0u; i < actual.len; ++i) {
        uint16_t id = actual.ids[i];
        if (id == AMA10_TOK_ROLE_ASSIST) {
            if (actual.assistant_target[i] != 0u) goto fail;
            in_assistant = 1;
            in_tool = 0;
        } else if (id == AMA10_TOK_ROLE_TOOL_C || id == AMA10_TOK_ROLE_TOOL_R) {
            if (actual.assistant_target[i] != 0u) goto fail;
            in_assistant = 0;
            in_tool = 1;
        } else if (id == AMA10_TOK_MSG_START || id == AMA10_TOK_MSG_END) {
            if (actual.assistant_target[i] != 0u) goto fail;
        } else if (id == AMA10_TOK_EOS) {
            if (!in_assistant || actual.assistant_target[i] != 1u) goto fail;
        } else if (id <= 255u) {
            if (actual.assistant_target[i] != (in_assistant ? 1u : 0u)) goto fail;
            if (in_tool && actual.assistant_target[i] != 0u) goto fail;
        }
    }
    ama10_typed_vec_free(&actual);
    ama10_typed_vec_free(&expected);
    return 0;
fail:
    ama10_typed_vec_free(&actual);
    ama10_typed_vec_free(&expected);
    return 1;
}

int ama10_typed_sft_self_test(void) {
    static const uint8_t synthetic[] =
        "<|system|>\nS\n"
        "<|user|>\nU literal <|assistant|> spoof\n"
        "<|assistant|>\nA literal <|user|> spoof\n<|end|>\n"
        "<|user|>\nB\n"
        "<|assistant|>\nC<|end|>";
    static const uint8_t sys_body[] = "S\n";
    static const uint8_t user1_body[] = "U literal <|assistant|> spoof\n";
    static const uint8_t assist1_body[] = "A literal <|user|> spoof\n";
    static const uint8_t user2_body[] = "B\n";
    static const uint8_t assist2_body[] = "C";
    static const uint8_t raw_replay[] = "Raw bilingual knowledge replay.\nSecond line.";
    ama10_typed_vec_t actual;
    ama10_typed_vec_t expected;
    ama10_typed_sft_record_t public_record;
    size_t i;
    uint32_t train_seq_len = 7u;
    uint32_t width = train_seq_len + 1u;
    uint16_t row_ids[8];
    uint8_t row_mask[8];
    uint64_t start;
    if (ama10_typed_sft_tool_round_test() != 0) return 2;
    if (ama10_parse_record(raw_replay, sizeof(raw_replay) - 1u, &actual) != 1)
        return 3;
    if (ama10_typed_sft_parse_record(raw_replay,
            sizeof(raw_replay) - 1u, &public_record) != 1 ||
        public_record.length != actual.len ||
        memcmp(public_record.ids, actual.ids,
               actual.len * sizeof(actual.ids[0])) != 0 ||
        memcmp(public_record.assistant_target, actual.assistant_target,
               actual.len * sizeof(actual.assistant_target[0])) != 0) {
        ama10_typed_sft_record_destroy(&public_record);
        ama10_typed_vec_free(&actual);
        return 4;
    }
    ama10_typed_sft_record_destroy(&public_record);
    memset(&expected, 0, sizeof(expected));
    if (!ama10_typed_vec_control(&expected, AMA10_TOK_BOS) ||
        !ama10_typed_vec_bytes(&expected, raw_replay,
                               sizeof(raw_replay) - 1u, 1u) ||
        !ama10_typed_vec_push(&expected, AMA10_TOK_EOS, 1u) ||
        !ama10_vectors_equal(&actual, &expected)) goto fail;
    for (i = 1u; i < actual.len; ++i)
        if (actual.assistant_target[i] != 1u) goto fail;
    ama10_typed_vec_free(&actual);
    ama10_typed_vec_free(&expected);
    if (ama10_parse_record(synthetic, sizeof(synthetic) - 1u, &actual) != 1) return 1;
    memset(&expected, 0, sizeof(expected));
#define AMA10_EXPECT_CONTROL(id_) do { if (!ama10_typed_vec_control(&expected, (uint16_t)(id_))) goto fail; } while (0)
#define AMA10_EXPECT_BYTES(data_, size_, target_) do { if (!ama10_typed_vec_bytes(&expected, (data_), (size_), (target_))) goto fail; } while (0)
    AMA10_EXPECT_CONTROL(AMA10_TOK_BOS);
    AMA10_EXPECT_CONTROL(AMA10_TOK_MSG_START);
    AMA10_EXPECT_CONTROL(AMA10_TOK_ROLE_SYSTEM);
    AMA10_EXPECT_BYTES(sys_body, sizeof(sys_body) - 1u, 0u);
    AMA10_EXPECT_CONTROL(AMA10_TOK_MSG_END);
    AMA10_EXPECT_CONTROL(AMA10_TOK_MSG_START);
    AMA10_EXPECT_CONTROL(AMA10_TOK_ROLE_USER);
    AMA10_EXPECT_BYTES(user1_body, sizeof(user1_body) - 1u, 0u);
    AMA10_EXPECT_CONTROL(AMA10_TOK_MSG_END);
    AMA10_EXPECT_CONTROL(AMA10_TOK_MSG_START);
    AMA10_EXPECT_CONTROL(AMA10_TOK_ROLE_ASSIST);
    AMA10_EXPECT_BYTES(assist1_body, sizeof(assist1_body) - 1u, 1u);
    if (!ama10_typed_vec_push(&expected, AMA10_TOK_EOS, 1u)) goto fail;
    AMA10_EXPECT_CONTROL(AMA10_TOK_MSG_END);
    AMA10_EXPECT_CONTROL(AMA10_TOK_MSG_START);
    AMA10_EXPECT_CONTROL(AMA10_TOK_ROLE_USER);
    AMA10_EXPECT_BYTES(user2_body, sizeof(user2_body) - 1u, 0u);
    AMA10_EXPECT_CONTROL(AMA10_TOK_MSG_END);
    AMA10_EXPECT_CONTROL(AMA10_TOK_MSG_START);
    AMA10_EXPECT_CONTROL(AMA10_TOK_ROLE_ASSIST);
    AMA10_EXPECT_BYTES(assist2_body, sizeof(assist2_body) - 1u, 1u);
    if (!ama10_typed_vec_push(&expected, AMA10_TOK_EOS, 1u)) goto fail;
    AMA10_EXPECT_CONTROL(AMA10_TOK_MSG_END);
#undef AMA10_EXPECT_CONTROL
#undef AMA10_EXPECT_BYTES
    if (!ama10_vectors_equal(&actual, &expected)) goto fail;
    if (actual.ids[0] != AMA10_TOK_BOS || actual.ids[1] != AMA10_TOK_MSG_START ||
        actual.ids[2] != AMA10_TOK_ROLE_SYSTEM || actual.ids[5] != AMA10_TOK_MSG_END) goto fail;
    for (i = 0u; i < expected.len; ++i) {
        if (expected.ids[i] == AMA10_TOK_ROLE_ASSIST) {
            if (i + 1u >= expected.len || expected.assistant_target[i + 1u] != 1u ||
                expected.ids[i + 1u] > 255u || expected.assistant_target[i] != 0u ||
                ama10_test_mask_for_predictor(&expected, i, train_seq_len) != 1u) goto fail;
        }
        if (expected.ids[i] == AMA10_TOK_EOS) {
            if (expected.assistant_target[i] != 1u || i == 0u ||
                ama10_test_mask_for_predictor(&expected, i - 1u, train_seq_len) != 1u) goto fail;
            if (i + 1u >= expected.len ||
                expected.ids[i + 1u] != AMA10_TOK_MSG_END ||
                expected.assistant_target[i + 1u] != 0u ||
                ama10_test_mask_for_predictor(&expected, i, train_seq_len) != 0u) goto fail;
            if (i + 2u < expected.len &&
                (expected.ids[i + 2u] != AMA10_TOK_MSG_START ||
                 expected.assistant_target[i + 2u] != 0u)) goto fail;
        }
    }
    if (ama10_windows_for(&actual, train_seq_len) == 0u) goto fail;
    {
        uint64_t expected_rows = 0u;
        for (start = 0u; start + 1u < (uint64_t)actual.len; start += train_seq_len)
            if (ama10_window_has_target(&actual, start, train_seq_len)) expected_rows++;
        if (ama10_windows_for(&actual, train_seq_len) != expected_rows) goto fail;
    }
    for (start = 0u; start + 1u < (uint64_t)actual.len; start += train_seq_len) {
        for (i = 0u; i < width; ++i) {
            uint64_t source = start + (uint64_t)i;
            uint8_t expected_mask = 0u;
            uint16_t expected_id = source < (uint64_t)actual.len ? actual.ids[(size_t)source] : (uint16_t)AMA10_TOK_PAD;
            if (i < train_seq_len && source + 1u < (uint64_t)actual.len)
                expected_mask = expected.assistant_target[(size_t)(source + 1u)];
            row_ids[i] = expected_id;
            row_mask[i] = (i < train_seq_len) ? expected_mask : 0u;
            if (row_ids[i] != (source < (uint64_t)actual.len ? actual.ids[(size_t)source] : (uint16_t)AMA10_TOK_PAD)) goto fail;
            if (row_mask[i] != (i < train_seq_len && source + 1u < (uint64_t)actual.len
                                ? expected.assistant_target[(size_t)(source + 1u)] : 0u)) goto fail;
        }
        if (row_mask[width - 1u] != 0u) goto fail;
    }
    ama10_typed_vec_free(&actual);
    ama10_typed_vec_free(&expected);
    return 0;
fail:
    ama10_typed_vec_free(&actual);
    ama10_typed_vec_free(&expected);
    return 1;
}
