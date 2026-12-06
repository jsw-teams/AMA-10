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
