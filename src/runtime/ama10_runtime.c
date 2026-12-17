/*
 * AMA-10 Pure C11 Runtime Implementation (Zero Python!)
 */
#include "ama10_runtime.h"

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <sys/stat.h>
#include <time.h>
#endif

double ama10_time_ms(void) {
#ifdef _WIN32
    static LARGE_INTEGER freq = {0};
    if (freq.QuadPart == 0) QueryPerformanceFrequency(&freq);
    LARGE_INTEGER now;
    QueryPerformanceCounter(&now);
    return (double)now.QuadPart * 1000.0 / (double)freq.QuadPart;
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
#endif
}

int ama10_vocab_load(ama10_vocab_t *v, const char *path) {
    memset(v, 0, sizeof(*v));
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    uint32_t hdr[6] = {0};
    if (fread(hdr, sizeof(uint32_t), 6, f) != 6 || hdr[0] != 0x30314D41u) {
        fclose(f);
        return -2;
    }
    v->vocab_size = hdr[1];
    v->bos_id = hdr[2];
    v->eos_id = hdr[3];
    v->pad_id = hdr[4];
    v->turn_end_id = hdr[5];
    v->tokens = (char **)calloc(v->vocab_size, sizeof(char *));
    v->lens = (uint16_t *)calloc(v->vocab_size, sizeof(uint16_t));
    if (!v->tokens || !v->lens) { fclose(f); return -3; }

    for (uint32_t i = 0; i < v->vocab_size; ++i) {
        uint16_t L = 0;
        if (fread(&L, sizeof(uint16_t), 1, f) != 1) { fclose(f); return -4; }
        v->lens[i] = L;
        v->tokens[i] = (char *)malloc((size_t)L + 1);
        if (!v->tokens[i]) { fclose(f); return -5; }
        if (L > 0 && fread(v->tokens[i], 1, L, f) != L) { fclose(f); return -6; }
        v->tokens[i][L] = '\0';
    }
    fclose(f);
    return 0;
}

int ama10_vocab_load_merges(ama10_vocab_t *v, const char *merges_path) {
    if (!v || !merges_path) return -1;
    FILE *f = fopen(merges_path, "rb");
    if (!f) return -2;
    uint32_t hdr[2] = {0};
    if (fread(hdr, sizeof(uint32_t), 2, f) != 2 || hdr[0] != 0x33314D41u) { fclose(f); return -3; }
    uint32_t n_merges = hdr[1];
    if (fread(v->byte_to_id, sizeof(uint16_t), 256, f) != 256) { fclose(f); return -4; }
    uint32_t cap = 1024;
    while (cap < n_merges * 3u) cap <<= 1;
    v->merge_ht = (ama10_bpe_slot_t *)calloc(cap, sizeof(ama10_bpe_slot_t));
    if (!v->merge_ht) { fclose(f); return -5; }
    v->merge_ht_mask = cap - 1u;
    for (uint32_t r = 0; r < n_merges; ++r) {
        uint16_t tri[3] = {0};
        if (fread(tri, sizeof(uint16_t), 3, f) != 3) { fclose(f); return -6; }
        uint32_t key = ((uint32_t)tri[0] << 16) | (uint32_t)tri[1];
        uint32_t slot = (key * 2654435761u) & v->merge_ht_mask;
        while (v->merge_ht[slot].rank != 0) slot = (slot + 1u) & v->merge_ht_mask;
        v->merge_ht[slot].key = key;
        v->merge_ht[slot].rank = r + 1u;
        v->merge_ht[slot].new_id = tri[2];
    }
    fclose(f);
    v->has_merges = 1;
    return 0;
}

void ama10_vocab_free(ama10_vocab_t *v) {
    if (!v) return;
    if (v->tokens) {
        for (uint32_t i = 0; i < v->vocab_size; ++i) free(v->tokens[i]);
        free(v->tokens);
    }
    free(v->lens);
    free(v->merge_ht);
    memset(v, 0, sizeof(*v));
}

static uint32_t bpe_lookup_rank(const ama10_vocab_t *v, uint16_t a, uint16_t b, uint16_t *out_new) {
    uint32_t key = ((uint32_t)a << 16) | (uint32_t)b;
    uint32_t slot = (key * 2654435761u) & v->merge_ht_mask;
    while (v->merge_ht[slot].rank != 0) {
        if (v->merge_ht[slot].key == key) {
            if (out_new) *out_new = v->merge_ht[slot].new_id;
            return v->merge_ht[slot].rank;
        }
        slot = (slot + 1u) & v->merge_ht_mask;
    }
    return 0;
}

static int bpe_encode_span(const ama10_vocab_t *v, const char *s, size_t len, uint16_t *out, int cap) {
    if (len == 0 || cap <= 0) return 0;
    uint16_t *buf = (uint16_t *)malloc(len * sizeof(uint16_t));
    if (!buf) return 0;
    int n = (int)len;
    for (int i = 0; i < n; ++i) buf[i] = v->byte_to_id[(unsigned char)s[i]];
    while (n >= 2) {
        uint32_t best_rank = 0xFFFFFFFFu;
        uint16_t best_a = 0, best_b = 0, best_new = 0;
        for (int i = 0; i + 1 < n; ++i) {
            uint16_t nid = 0;
            uint32_t rk = bpe_lookup_rank(v, buf[i], buf[i + 1], &nid);
            if (rk != 0 && rk < best_rank) {
                best_rank = rk; best_a = buf[i]; best_b = buf[i + 1]; best_new = nid;
            }
        }
        if (best_rank == 0xFFFFFFFFu) break;
        int w = 0;
        for (int i = 0; i < n; ) {
            if (i + 1 < n && buf[i] == best_a && buf[i + 1] == best_b) {
                buf[w++] = best_new;
                i += 2;
            } else {
                buf[w++] = buf[i++];
            }
        }
        n = w;
    }
    int take = (n < cap) ? n : cap;
    memcpy(out, buf, (size_t)take * sizeof(uint16_t));
    free(buf);
    return take;
}

int ama10_vocab_encode_greedy(const ama10_vocab_t *v, const char *utf8_text, uint16_t *out_ids, int max_ids) {
    if (!v || !utf8_text || !out_ids || max_ids <= 0) return 0;
    size_t text_len = strlen(utf8_text);
    size_t pos = 0;
    int count = 0;
    if (count < max_ids) out_ids[count++] = (uint16_t)v->bos_id;

    if (v->has_merges) {
        /* Exact special-token aware BPE merge encoder (matches HuggingFace ByteLevel BPE!) */
        while (pos < text_len && count < max_ids) {
            /* Check if pos starts with a special token <|...|> (IDs 0..63) */
            uint32_t sp_id = 0xFFFFFFFFu;
            uint16_t sp_len = 0;
            if (utf8_text[pos] == '<' && pos + 1 < text_len && utf8_text[pos + 1] == '|') {
                uint32_t lim = (v->vocab_size < 64) ? v->vocab_size : 64;
                for (uint32_t id = 0; id < lim; ++id) {
                    uint16_t L = v->lens[id];
                    if (L >= 4 && L > sp_len && pos + L <= text_len && memcmp(utf8_text + pos, v->tokens[id], L) == 0) {
                        sp_len = L; sp_id = id;
                    }
                }
            }
            if (sp_len > 0) {
                out_ids[count++] = (uint16_t)sp_id;
                pos += sp_len;
            } else {
                /* Scan until next "<|" special tag or next ByteLevel word boundary (' ' / '\n') */
                size_t start = pos;
                pos++;
                while (pos < text_len) {
                    if (utf8_text[pos] == '<' && pos + 1 < text_len && utf8_text[pos + 1] == '|') break;
                    if (utf8_text[pos] == ' ' || utf8_text[pos] == '\n') break;
                    pos++;
                }
                count += bpe_encode_span(v, utf8_text + start, pos - start, out_ids + count, max_ids - count);
            }
        }
        return count;
    }

    while (pos < text_len && count < max_ids) {
        uint32_t best_id = v->pad_id;
        uint16_t best_len = 0;
        for (uint32_t id = 0; id < v->vocab_size; ++id) {
            uint16_t L = v->lens[id];
            if (L == 0 || L <= best_len || pos + L > text_len) continue;
            if (memcmp(utf8_text + pos, v->tokens[id], L) == 0) {
                best_len = L;
                best_id = id;
            }
        }
        if (best_len > 0) {
            out_ids[count++] = (uint16_t)best_id;
            pos += best_len;
        } else {
            /* Single-byte fallback: try matching <0xXX> byte token or skip 1 byte */
            char hex_tok[8];
            snprintf(hex_tok, sizeof(hex_tok), "<0x%02X>", (unsigned char)utf8_text[pos]);
            uint32_t found = v->pad_id;
            for (uint32_t id = 0; id < v->vocab_size; ++id) {
                if (v->lens[id] == 6 && memcmp(v->tokens[id], hex_tok, 6) == 0) {
                    found = id;
                    break;
                }
            }
            if (found != v->pad_id) out_ids[count++] = (uint16_t)found;
            pos += 1;
        }
    }
    return count;
}

void ama10_vocab_decode(const ama10_vocab_t *v, const uint16_t *ids, int n_ids, char *out_buf, size_t out_cap) {
    if (!out_buf || out_cap == 0) return;
    size_t pos = 0;
    out_buf[0] = '\0';
    for (int i = 0; i < n_ids; ++i) {
        uint32_t id = ids[i];
        if (id == v->eos_id || id == v->turn_end_id) break;
        if (id == v->pad_id || id == v->bos_id || id >= v->vocab_size) continue;
        const char *tok = v->tokens[id];
        uint16_t L = v->lens[id];
        if (L >= 4 && tok[0] == '<' && tok[1] == '|' && tok[L - 1] == '>') continue;
        if (L == 6 && tok[0] == '<' && tok[1] == '0' && tok[2] == 'x' && tok[5] == '>') {
            unsigned int byte_val = 0;
            if (sscanf(tok + 3, "%02X", &byte_val) == 1 && pos + 1 < out_cap) {
                out_buf[pos++] = (char)(byte_val & 0xFF);
            }
            continue;
        }
        /* Handle SentencePiece / BPE space marker U+2581 (E2 96 81) -> ' ' */
        for (uint16_t k = 0; k < L && pos + 1 < out_cap; ) {
            if (k + 2 < L && (unsigned char)tok[k] == 0xE2 && (unsigned char)tok[k + 1] == 0x96 && (unsigned char)tok[k + 2] == 0x81) {
                out_buf[pos++] = ' ';
                k += 3;
            } else if (k + 1 < L && (unsigned char)tok[k] == 0xC4 && (unsigned char)tok[k + 1] == 0xA0) {
                out_buf[pos++] = ' ';
                k += 2;
            } else {
                out_buf[pos++] = tok[k++];
            }
        }
    }
    /* Trim incomplete trailing UTF-8 sequence if max_new_tokens stopped mid-character */
    while (pos > 0 && ((unsigned char)out_buf[pos - 1] & 0xC0u) == 0x80u) {
        /* Walk back to lead byte to verify completeness */
        size_t back = pos - 1;
        while (back > 0 && ((unsigned char)out_buf[back] & 0xC0u) == 0x80u) back--;
        unsigned char lead = (unsigned char)out_buf[back];
        size_t expect = (lead >= 0xF0u) ? 4 : ((lead >= 0xE0u) ? 3 : ((lead >= 0xC0u) ? 2 : 1));
        if (pos - back < expect) { pos = back; }
        break;
    }
    if (pos > 0 && ((unsigned char)out_buf[pos - 1] >= 0xC0u)) pos--;
    out_buf[pos] = '\0';
}

int ama10_token_dataset_load(ama10_token_dataset_t *ds, const char *path) {
    memset(ds, 0, sizeof(*ds));
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    uint32_t hdr[3] = {0};
    if (fread(hdr, sizeof(uint32_t), 3, f) != 3 || hdr[0] != 0x31314D41u) {
        fclose(f);
        return -2;
    }
    ds->n_samples = hdr[1];
    ds->seq_len = hdr[2];
    size_t total = (size_t)ds->n_samples * (size_t)ds->seq_len;
    ds->input_ids = (uint16_t *)malloc(total * sizeof(uint16_t));
    ds->loss_mask = (uint8_t *)malloc(total * sizeof(uint8_t));
    if (!ds->input_ids || !ds->loss_mask) { fclose(f); return -3; }
    if (fread(ds->input_ids, sizeof(uint16_t), total, f) != total) { fclose(f); return -4; }
    if (fread(ds->loss_mask, sizeof(uint8_t), total, f) != total) { fclose(f); return -5; }
    fclose(f);
    return 0;
}

void ama10_token_dataset_free(ama10_token_dataset_t *ds) {
    if (!ds) return;
    free(ds->input_ids);
    free(ds->loss_mask);
    memset(ds, 0, sizeof(*ds));
}

int ama10_vision_dataset_load(ama10_vision_dataset_t *ds, const char *path) {
    memset(ds, 0, sizeof(*ds));
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    uint32_t hdr[4] = {0};
    if (fread(hdr, sizeof(uint32_t), 4, f) != 4 || hdr[0] != 0x32314D41u) {
        fclose(f);
        return -2;
    }
    ds->n_samples = hdr[1];
    ds->img_size = hdr[2];
    ds->seq_len = hdr[3];
    size_t img_bytes = (size_t)ds->n_samples * 3 * ds->img_size * ds->img_size;
    size_t tok_elems = (size_t)ds->n_samples * ds->seq_len;
    ds->images = (uint8_t *)malloc(img_bytes);
    ds->input_ids = (uint16_t *)malloc(tok_elems * sizeof(uint16_t));
    ds->loss_mask = (uint8_t *)malloc(tok_elems * sizeof(uint8_t));
    if (!ds->images || !ds->input_ids || !ds->loss_mask) { fclose(f); return -3; }
    if (fread(ds->images, 1, img_bytes, f) != img_bytes) { fclose(f); return -4; }
    if (fread(ds->input_ids, sizeof(uint16_t), tok_elems, f) != tok_elems) { fclose(f); return -5; }
    if (fread(ds->loss_mask, 1, tok_elems, f) != tok_elems) { fclose(f); return -6; }
    fclose(f);
    return 0;
}

void ama10_vision_dataset_free(ama10_vision_dataset_t *ds) {
    if (!ds) return;
    free(ds->images);
    free(ds->input_ids);
    free(ds->loss_mask);
    memset(ds, 0, sizeof(*ds));
}

int ama10_load_external_agent_md(const char *external_path, char *out_buf, size_t cap, int *root_agent_md_exists) {
    FILE *f_root = fopen("agent.md", "rb");
    if (f_root) {
        fclose(f_root);
        if (root_agent_md_exists) *root_agent_md_exists = 1;
        return -1; /* Policy invariant violation: repo root must NEVER contain agent.md */
    }
    if (root_agent_md_exists) *root_agent_md_exists = 0;

    FILE *f = fopen(external_path, "rb");
    if (!f) return -2;
    size_t n = fread(out_buf, 1, cap - 1, f);
    out_buf[n] = '\0';
    fclose(f);
    return (int)n;
}

int ama10_verify_math_answer(const char *generated, int expected_val) {
    if (!generated) return 0;
    const char *p = strstr(generated, "ANSWER:");
    const char *scan = p ? (p + 7) : generated;
    int last_found = 0;
    int last_val = 0;
    while (*scan) {
        if (*scan == '-' || isdigit((unsigned char)*scan)) {
            char *endp = NULL;
            long v = strtol(scan, &endp, 10);
            if (endp != scan) {
                last_val = (int)v;
                last_found = 1;
                scan = endp;
                continue;
            }
        }
        scan++;
    }
    return last_found && (last_val == expected_val);
}

/* ============================================================================
 * LA-AHE Lossless Byte-Level + Trusted Protocol Codec (Sections 3 & 4)
 * ============================================================================ */
size_t ama10_byte_encode_raw(const uint8_t *bytes, size_t n_bytes, uint16_t *out_ids, size_t max_ids) {
    if (!bytes || !out_ids || n_bytes == 0 || max_ids == 0) return 0;
    size_t n = (n_bytes < max_ids) ? n_bytes : max_ids;
    for (size_t i = 0; i < n; ++i) {
        out_ids[i] = (uint16_t)bytes[i]; /* Strictly 0..255: ZERO string-based tag elevation! */
    }
    return n;
}

int ama10_byte_id_is_generated(uint16_t id) {
    return id > 0u && id < AMA10_PROTO_EOS;
}

static int ama10_proto_role_is_valid(uint16_t role_proto_id) {
    return role_proto_id >= AMA10_PROTO_ROLE_SYSTEM &&
           role_proto_id <= AMA10_PROTO_ROLE_TOOL_R;
}

size_t ama10_byte_encode_message(
    uint16_t role_proto_id,
    const uint8_t *content,
    size_t content_len,
    uint16_t *out_ids,
    size_t max_ids
) {
    if (!out_ids || max_ids < 3 || (content_len > 0 && !content)) return 0;
    if (!ama10_proto_role_is_valid(role_proto_id)) return 0;
    /* A framed message is indivisible: reject insufficient capacity before
       writing any IDs instead of returning a silently shortened message. */
    if (content_len > max_ids - 3) return 0;
    size_t pos = 0;
    out_ids[pos++] = AMA10_PROTO_MSG_START;
    out_ids[pos++] = role_proto_id;
    if (content && content_len > 0) {
        pos += ama10_byte_encode_raw(content, content_len, out_ids + pos, content_len);
    }
    out_ids[pos++] = AMA10_PROTO_MSG_END;
    return pos;
}

size_t ama10_byte_decode_raw(
    const uint16_t *ids,
    size_t n_ids,
    uint8_t *out_bytes,
    size_t max_bytes,
    int stop_on_msg_end
) {
    if (!ids || !out_bytes || n_ids == 0 || max_bytes == 0) return 0;
    size_t pos = 0;
    for (size_t i = 0; i < n_ids && pos < max_bytes; ++i) {
        uint16_t id = ids[i];
        if (stop_on_msg_end && (id == AMA10_PROTO_EOS || id == AMA10_PROTO_MSG_END)) break;
        if (id < AMA10_PROTO_BASE) {
            out_bytes[pos++] = (uint8_t)id;
        }
    }
    return pos;
}

void ama10_utf8_stream_init(ama10_utf8_stream_t *st) {
    if (!st) return;
    memset(st, 0, sizeof(*st));
}

static int emit_fffd(char *out) {
    if (out) { out[0] = (char)0xEF; out[1] = (char)0xBF; out[2] = (char)0xBD; }
    return 3;
}

int ama10_utf8_stream_push(ama10_utf8_stream_t *st, uint8_t b, char *out_utf8) {
    if (!st) return 0;
    int written = 0;
    /* Continuation byte? */
    if (st->expected > 0) {
        if ((b & 0xC0u) == 0x80u) {
            st->buf[st->len++] = b;
            if (st->len == st->expected) {
                /* Validate overlong / surrogate / >U+10FFFF */
                uint32_t cp = 0;
                if (st->expected == 2) {
                    cp = ((uint32_t)(st->buf[0] & 0x1Fu) << 6) | (uint32_t)(st->buf[1] & 0x3Fu);
                } else if (st->expected == 3) {
                    cp = ((uint32_t)(st->buf[0] & 0x0Fu) << 12) | ((uint32_t)(st->buf[1] & 0x3Fu) << 6) | (uint32_t)(st->buf[2] & 0x3Fu);
                } else {
                    cp = ((uint32_t)(st->buf[0] & 0x07u) << 18) | ((uint32_t)(st->buf[1] & 0x3Fu) << 12) |
                         ((uint32_t)(st->buf[2] & 0x3Fu) << 6) | (uint32_t)(st->buf[3] & 0x3Fu);
                }
                int valid = 1;
                if (st->expected == 2 && cp < 0x80u) valid = 0;
                if (st->expected == 3 && (cp < 0x800u || (cp >= 0xD800u && cp <= 0xDFFFu))) valid = 0;
                if (st->expected == 4 && (cp < 0x10000u || cp > 0x10FFFFu)) valid = 0;
                if (valid) {
                    if (out_utf8) memcpy(out_utf8, st->buf, (size_t)st->len);
                    written = st->len;
                    st->valid_codepoints++;
                } else {
                    written = emit_fffd(out_utf8);
                    st->invalid_bytes += (uint64_t)st->len;
                }
                st->len = 0;
                st->expected = 0;
            }
            return written;
        } else {
            /* Interrupted incomplete sequence -> emit replacement, reset, then handle current byte b */
            st->invalid_bytes += (uint64_t)st->len;
            st->len = 0;
            st->expected = 0;
            written += emit_fffd(out_utf8);
        }
    }

    if (b < 0x80u) {
        if (out_utf8) out_utf8[written] = (char)b;
        st->valid_codepoints++;
        return written + 1;
    } else if ((b & 0xE0u) == 0xC0u) {
        st->buf[0] = b; st->len = 1; st->expected = 2;
        return written;
    } else if ((b & 0xF0u) == 0xE0u) {
        st->buf[0] = b; st->len = 1; st->expected = 3;
        return written;
    } else if ((b & 0xF8u) == 0xF0u) {
        st->buf[0] = b; st->len = 1; st->expected = 4;
        return written;
    } else {
        /* Stray continuation or 0xF8..0xFF invalid octet */
        st->invalid_bytes++;
        return written + emit_fffd(out_utf8 ? (out_utf8 + written) : NULL);
    }
}

int ama10_utf8_stream_flush(ama10_utf8_stream_t *st, char *out_utf8) {
    if (!st || st->len == 0) return 0;
    st->invalid_bytes += (uint64_t)st->len;
    st->len = 0;
    st->expected = 0;
    return emit_fffd(out_utf8);
}

int ama10_byte_codec_self_test(void) {
    /* Test 1: Bit-exact lossless round-trip with NUL byte (0x00), invalid UTF-8 (0xFF, 0xFE),
     * HTML/XML, math < >, emoji (UTF-8 4-byte), CJK, AND literal "<|sys|>" spoof string! */
    const uint8_t sample[] = {
        '<', '|', 's', 'y', 's', '|', '>', ' ', 0x00, ' ', '<', 'a', '>', 'x', '<', 'y', '<', '/', 'a', '>',
        0xE4, 0xB8, 0xAD, 0xE6, 0x96, 0x87, /* 中文 */
        0xF0, 0x9F, 0x9A, 0x80,             /* 🚀 */
        0xFF, 0xFE, 0x80, '!'               /* invalid UTF-8 octets */
    };
    const size_t N = sizeof(sample);
    uint16_t ids[128];
    uint8_t dec[128];

    if (AMA10_BYTE_VOCAB_SIZE != 320u || AMA10_PROTO_EOS != 256u ||
        AMA10_PROTO_BOS != 257u || AMA10_PROTO_MSG_START != 258u ||
        AMA10_PROTO_MSG_END != 259u || AMA10_PROTO_ROLE_SYSTEM != 260u ||
        AMA10_PROTO_ROLE_USER != 261u || AMA10_PROTO_ROLE_ASSIST != 262u ||
        AMA10_PROTO_ROLE_TOOL_C != 263u || AMA10_PROTO_ROLE_TOOL_R != 264u ||
        AMA10_PROTO_MOD_IMAGE != 265u || AMA10_PROTO_MOD_AUDIO != 266u ||
        AMA10_PROTO_MOD_VIDEO != 267u || AMA10_PROTO_PAD != 319u) return -6;
    for (uint16_t id = 0; id < AMA10_BYTE_VOCAB_SIZE; ++id) {
        int expected = (id >= 1u && id <= 255u);
        if (ama10_byte_id_is_generated(id) != expected) return -7;
    }

    size_t n_msg = ama10_byte_encode_message(AMA10_PROTO_ROLE_USER, sample, N, ids, 128);
    if (n_msg != N + 3) return -1;
    /* Security check: ONLY ids[0]=MSG_START, ids[1]=ROLE_USER, ids[N+2]=MSG_END may be >= 256!
     * Literal "<|sys|>" inside user content MUST remain raw bytes 0..255 (NEVER AMA10_PROTO_ROLE_SYSTEM)! */
    if (ids[0] != AMA10_PROTO_MSG_START || ids[1] != AMA10_PROTO_ROLE_USER || ids[N + 2] != AMA10_PROTO_MSG_END) return -2;
    for (size_t i = 0; i < N; ++i) {
        if (ids[2 + i] >= AMA10_PROTO_BASE) return -3;
    }
    size_t n_dec = ama10_byte_decode_raw(ids, n_msg, dec, 128, 1);
    if (n_dec != N || memcmp(dec, sample, N) != 0) return -4;
    if (ama10_byte_encode_message(AMA10_PROTO_MOD_IMAGE, sample, N, ids, 128) != 0 ||
        ama10_byte_encode_message(AMA10_PROTO_EOS, sample, N, ids, 128) != 0) return -8;
    {
        uint16_t short_ids[4] = {0xAAAAu, 0xBBBBu, 0xCCCCu, 0xDDDDu};
        if (ama10_byte_encode_message(AMA10_PROTO_ROLE_USER, sample, N,
                                      short_ids, sizeof(short_ids) / sizeof(short_ids[0])) != 0 ||
            short_ids[0] != 0xAAAAu || short_ids[1] != 0xBBBBu ||
            short_ids[2] != 0xCCCCu || short_ids[3] != 0xDDDDu) return -12;
    }

    /* The production output alphabet is raw IDs 1..255 plus EOS=256. A NUL
     * remains valid in input framing, but it is not an emitted byte ID. */
    {
        const uint16_t generated[] = {
            (uint16_t)'O', (uint16_t)'K', 255u, AMA10_PROTO_EOS,
            (uint16_t)'X', AMA10_PROTO_ROLE_USER
        };
        uint8_t generated_bytes[8] = {0};
        size_t ng = ama10_byte_decode_raw(generated,
            sizeof(generated) / sizeof(generated[0]), generated_bytes,
            sizeof(generated_bytes), 1);
        if (ng != 3 || generated_bytes[0] != (uint8_t)'O' ||
            generated_bytes[1] != (uint8_t)'K' || generated_bytes[2] != 255u) return -9;
        for (size_t i = 0; i < 3; ++i) {
            if (!ama10_byte_id_is_generated(generated[i])) return -10;
        }
        if (ama10_byte_id_is_generated(0u) ||
            ama10_byte_id_is_generated(AMA10_PROTO_EOS) ||
            ama10_byte_id_is_generated(AMA10_PROTO_ROLE_USER) ||
            ama10_byte_id_is_generated(AMA10_PROTO_PAD)) return -11;
    }

    /* Test 2: Streaming UTF-8 decoder handles valid multi-byte + invalid octets cleanly */
    ama10_utf8_stream_t st;
    ama10_utf8_stream_init(&st);
    char out_buf[8];
    int total_out = 0;
    for (size_t i = 0; i < N; ++i) total_out += ama10_utf8_stream_push(&st, sample[i], out_buf);
    total_out += ama10_utf8_stream_flush(&st, out_buf);
    if (st.valid_codepoints < 22 || st.invalid_bytes != 3 || total_out <= 0) return -5;

    printf("  [PASS] AMA-10 Byte/Typed-Protocol Codec: NUL/UTF8/Emoji/Invalid/Spoof round-trip=EXACT (%zuB), generated=1..255+EOS256, PAD=319, typed_spoof_isolated=1, utf8_cp=%llu, invalid=%llu\n",
           N, (unsigned long long)st.valid_codepoints, (unsigned long long)st.invalid_bytes);
    return 0;
}
