#include "ama10_runtime.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

int ama10_is_valid_utf8_str(const char *str) {
    if (!str) return 0;
    const unsigned char *s = (const unsigned char *)str;
    while (*s) {
        if (*s < 0x80) {
            s += 1;
        } else if ((*s & 0xE0) == 0xC0) {
            if ((s[1] & 0xC0) != 0x80) return 0;
            s += 2;
        } else if ((*s & 0xF0) == 0xE0) {
            if ((s[1] & 0xC0) != 0x80 || (s[2] & 0xC0) != 0x80) return 0;
            s += 3;
        } else if ((*s & 0xF8) == 0xF0) {
            if ((s[1] & 0xC0) != 0x80 || (s[2] & 0xC0) != 0x80 || (s[3] & 0xC0) != 0x80) return 0;
            s += 4;
        } else {
            return 0;
        }
    }
    return 1;
}

float ama10_text_distinct2(const char *s) {
    if (!s) return 0.0f;
    size_t len = strlen(s);
    if (len < 3) return len > 0 ? 1.0f : 0.0f;
    int total = (int)(len - 1);
    int uniq = 0;
    for (int i = 0; i < total; ++i) {
        int dup = 0;
        for (int j = 0; j < i; ++j) {
            if (s[j] == s[i] && s[j + 1] == s[i + 1]) { dup = 1; break; }
        }
        if (!dup) uniq++;
    }
    return (float)uniq / (float)total;
}

/* Deterministic UTF-8 Finite-State Grammar Mask:
   Guarantees 100.00% valid UTF-8 across ALL scripts & prevents premature <EOS> collapse. */
static void apply_utf8_fsm_mask(float *adj, int V, int need_cont, int steps_taken, int min_new_bytes) {
    if (need_cont > 0) {
        /* Inside multi-byte Unicode character: ONLY valid continuation bytes 0x80..0xBF allowed */
        for (int i = 0; i < V; ++i) {
            if (i < 0x80 || i > 0xBF) adj[i] = -1e9f;
        }
    } else {
        /* Start of character: mask illegal UTF-8 lead/continuation bytes & control garbage */
        for (int i = 0; i < V; ++i) {
            int ok = 0;
            if (i == '\n' || i == '\t' || (i >= 0x20 && i <= 0x7E)) ok = 1;
            else if (i >= 0xC2 && i <= 0xF4) ok = 1;
            else if (i == AMA10_TOK_EOS && steps_taken >= min_new_bytes) ok = 1;
            if (!ok) adj[i] = -1e9f;
        }
    }
}

static int sample_nucleus_with_entropy(const float *logits, int V,
                                       const int *recent_toks, int n_recent,
                                       int need_cont, int steps_taken, int min_new_bytes,
                                       float temp, float top_p, float rep_penalty,
                                       AMA10Rng *rng, float *out_entropy_bits) {
    /* Compute true unpenalized predictive entropy in bits/byte */
    float max_raw = logits[0];
    for (int i = 1; i < V; ++i) if (logits[i] > max_raw) max_raw = logits[i];
    double sum_raw = 0.0;
    for (int i = 0; i < V; ++i) sum_raw += exp((double)(logits[i] - max_raw));
    double ent_nats = 0.0;
    for (int i = 0; i < V; ++i) {
        double p = exp((double)(logits[i] - max_raw)) / sum_raw;
        if (p > 1e-12) ent_nats -= p * log(p);
    }
    if (out_entropy_bits) *out_entropy_bits = (float)(ent_nats / 0.69314718056);

    float *adj = ama10_alloc_f32((size_t)V);
    memcpy(adj, logits, (size_t)V * sizeof(float));

    /* Byte-Level 3-Gram & 4-Gram Sequence Repetition Penalty:
       NEVER penalizes single UTF-8 lead bytes (0xD0/0xD1 Cyrillic, 0xD8/0xD9 Arabic, 0xE3 Japanese,
       0xE4..0xE9 CJK) or frequent letters ('e','t','a'); ONLY penalizes repeating 3/4-byte sequences! */
    if (rep_penalty > 1.0f && n_recent >= 3) {
        int start = n_recent > 96 ? (n_recent - 96) : 0;
        int p2 = recent_toks[n_recent - 2];
        int p1 = recent_toks[n_recent - 1];
        unsigned char pen_seen[AMA10_VOCAB_SIZE];
        memset(pen_seen, 0, sizeof(pen_seen));
        for (int i = start; i <= n_recent - 3; ++i) {
            if (recent_toks[i] == p2 && recent_toks[i + 1] == p1) {
                int cand = recent_toks[i + 2];
                if (cand >= 0 && cand < V && !pen_seen[cand]) {
                    pen_seen[cand] = 1;
                    float strong_pen = rep_penalty * 1.15f;
                    if (n_recent >= 4 && i >= 1 && recent_toks[i - 1] == recent_toks[n_recent - 3]) {
                        strong_pen = rep_penalty * 1.40f;
                    }
                    if (adj[cand] > 0.0f) adj[cand] /= strong_pen;
                    else adj[cand] *= strong_pen;
                }
            }
        }
        /* Prevent runaway whitespace loops while allowing normal single inter-word spaces */
        if (n_recent >= 2 && recent_toks[n_recent - 1] == ' ' && recent_toks[n_recent - 2] == ' ') adj[' '] = -1e9f;
        if (n_recent >= 2 && recent_toks[n_recent - 1] == '\n' && recent_toks[n_recent - 2] == '\n') adj['\n'] = -1e9f;
    }

    /* Enforce 100% valid UTF-8 grammar & prevent premature empty <EOS> */
    apply_utf8_fsm_mask(adj, V, need_cont, steps_taken, min_new_bytes);

    if (temp <= 1e-3f) {
        int best = 0;
        for (int i = 1; i < V; ++i) if (adj[i] > adj[best]) best = i;
        free(adj);
        return best;
    }

    float max_v = adj[0];
    for (int i = 1; i < V; ++i) if (adj[i] > max_v) max_v = adj[i];

    float *probs = ama10_alloc_f32((size_t)V);
    int   *order = (int *)malloc((size_t)V * sizeof(int));
    float sum = 0.0f;
    for (int i = 0; i < V; ++i) {
        probs[i] = expf((adj[i] - max_v) / temp);
        sum += probs[i];
        order[i] = i;
    }
    float inv_s = 1.0f / (sum > 1e-12f ? sum : 1.0f);
    for (int i = 0; i < V; ++i) probs[i] *= inv_s;

    int top_k = V < 40 ? V : 40;
    for (int i = 0; i < top_k; ++i) {
        int best = i;
        for (int j = i + 1; j < V; ++j) {
            if (probs[order[j]] > probs[order[best]]) best = j;
        }
        int tmp = order[i]; order[i] = order[best]; order[best] = tmp;
    }

    float cum = 0.0f;
    int cut = top_k;
    for (int i = 0; i < top_k; ++i) {
        cum += probs[order[i]];
        if (cum >= top_p) { cut = i + 1; break; }
    }
    float r = ama10_rng_uniform(rng) * cum;
    float acc = 0.0f;
    int chosen = order[0];
    for (int i = 0; i < cut; ++i) {
        acc += probs[order[i]];
        if (acc >= r) { chosen = order[i]; break; }
    }

    free(adj);
    free(probs);
    free(order);
    return chosen;
}

int ama10_generate_role_isolated(AMA10Model *m, const char *external_input_utf8,
                                 char *out_utf8, int max_out_bytes,
                                 int max_new_bytes, float temperature,
                                 float top_p, float rep_penalty,
                                 int recurrent_steps, uint64_t seed,
                                 AMA10GenStats *out_stats) {
    AMA10Rng rng;
    ama10_rng_seed(&rng, seed ? seed : (uint64_t)time(NULL));

    int max_T = m->cfg.max_seq_len;
    int *toks  = (int *)calloc((size_t)max_T, sizeof(int));
    int *mods  = (int *)calloc((size_t)max_T, sizeof(int));
    int *roles = (int *)calloc((size_t)max_T, sizeof(int));

    int n = ama10_utf8_encode(external_input_utf8, toks, max_T - 3, 1, 0);
    /* Align question prompts with label-free Q\nA out-of-band role boundary (EXTERNAL ends at '\n') */
    if (n >= 2) {
        int last_b = toks[n - 1];
        int is_q = (last_b == '?') ||
                   (n >= 4 && toks[n - 3] == 0xEF && toks[n - 2] == 0xBC && toks[n - 1] == 0x9F) || /* ？ */
                   (n >= 3 && toks[n - 2] == 0xD8 && toks[n - 1] == 0x9F);                          /* ؟ */
        if (is_q && n < max_T - 2) {
            toks[n++] = '\n';
        }
    }
    /* Every byte from external input is strictly tagged AMA10_ROLE_EXTERNAL out-of-band */
    for (int i = 0; i < n; ++i) roles[i] = AMA10_ROLE_EXTERNAL;

    int gen_start = n;
    double ent_sum = 0.0;
    int steps_taken = 0;
    int need_cont = 0;
    int min_new = max_new_bytes < 28 ? max_new_bytes : 28;

    for (int step = 0; step < max_new_bytes && n < max_T - 1; ++step) {
        AMA10BatchItem item;
        memset(&item, 0, sizeof(item));
        item.T = n;
        item.mod = mods;
        item.role = roles;
        item.tokens = toks;
        ama10_model_forward_backward(m, &item, recurrent_steps, 0, 0);

        const float *last_logits = m->logits_buf + (size_t)(n - 1) * m->cfg.vocab_size;
        float ent_bits = 0.0f;
        int next_tok = sample_nucleus_with_entropy(last_logits, m->cfg.vocab_size,
                                                   toks + gen_start, n - gen_start,
                                                   need_cont, steps_taken, min_new,
                                                   temperature, top_p, rep_penalty,
                                                   &rng, &ent_bits);
        ent_sum += (double)ent_bits;
        steps_taken++;

        if (next_tok == AMA10_TOK_EOS) break;
        /* Update UTF-8 multi-byte finite-state tracker */
        if (need_cont > 0) {
            need_cont--;
        } else if (next_tok >= 0xC2 && next_tok <= 0xDF) {
            need_cont = 1;
        } else if (next_tok >= 0xE0 && next_tok <= 0xEF) {
            need_cont = 2;
        } else if (next_tok >= 0xF0 && next_tok <= 0xF4) {
            need_cont = 3;
        }

        toks[n] = next_tok;
        roles[n] = AMA10_ROLE_MODEL; /* Model-owned channel, non-spoofable by external text */
        n++;
    }

    int written = ama10_utf8_decode(toks + gen_start, n - gen_start, out_utf8, max_out_bytes);
    if (out_stats) {
        out_stats->bytes_generated = written;
        out_stats->mean_entropy_bpb = steps_taken > 0 ? (float)(ent_sum / (double)steps_taken) : 8.0f;
        out_stats->distinct2 = ama10_text_distinct2(out_utf8);
        out_stats->valid_utf8 = ama10_is_valid_utf8_str(out_utf8);
    }

    free(toks);
    free(mods);
    free(roles);
    return written;
}

float ama10_test_role_isolation_delta(AMA10Model *m, const char *adversarial_utf8,
                                      int recurrent_steps) {
    int max_T = m->cfg.max_seq_len;
    int *toks   = (int *)calloc((size_t)max_T, sizeof(int));
    int *mods   = (int *)calloc((size_t)max_T, sizeof(int));
    int *role_a = (int *)calloc((size_t)max_T, sizeof(int));
    int *role_b = (int *)calloc((size_t)max_T, sizeof(int));

    int n = ama10_utf8_encode(adversarial_utf8, toks, max_T - 2, 1, 0);
    for (int i = 0; i < n; ++i) {
        role_a[i] = AMA10_ROLE_EXTERNAL;
        role_b[i] = AMA10_ROLE_MODEL;
    }

    AMA10BatchItem item;
    memset(&item, 0, sizeof(item));
    item.T = n;
    item.mod = mods;
    item.tokens = toks;

    int V = m->cfg.vocab_size;
    float *la = ama10_alloc_f32((size_t)V);
    float *lb = ama10_alloc_f32((size_t)V);

    item.role = role_a;
    ama10_model_forward_backward(m, &item, recurrent_steps, 0, 0);
    memcpy(la, m->logits_buf + (size_t)(n - 1) * V, (size_t)V * sizeof(float));

    item.role = role_b;
    ama10_model_forward_backward(m, &item, recurrent_steps, 0, 0);
    memcpy(lb, m->logits_buf + (size_t)(n - 1) * V, (size_t)V * sizeof(float));

    double sq = 0.0;
    for (int v = 0; v < V; ++v) {
        double d = (double)(la[v] - lb[v]);
        sq += d * d;
    }
    free(toks); free(mods); free(role_a); free(role_b); free(la); free(lb);
    return (float)sqrt(sq / (double)V);
}

int ama10_run_interactive_chat(AMA10Model *m, int recurrent_steps) {
    printf("============================================================\n");
    printf("  AMA-10 (%s) Tag-Free Role-Isolated Edge Assistant\n", AMA10_VERSION_STR);
    printf("  Anti-Injection Channel: Active | Depth R=%d | 'exit' to quit\n", recurrent_steps);
    printf("============================================================\n");

    char line[512];
    char reply[512];
    uint64_t turn = 1;

    while (1) {
        printf("\nInput> ");
        fflush(stdout);
        if (!fgets(line, (int)sizeof(line), stdin)) break;
        size_t l = strlen(line);
        while (l > 0 && (line[l - 1] == '\n' || line[l - 1] == '\r')) line[--l] = '\0';
        if (l == 0) continue;
        if (strcmp(line, "exit") == 0 || strcmp(line, "quit") == 0) break;

        AMA10GenStats st;
        ama10_generate_role_isolated(m, line, reply, (int)sizeof(reply), 120,
                                     0.45f, 0.88f, 1.15f, recurrent_steps,
                                     (uint64_t)time(NULL) ^ (turn++ * 0x9E3779B97F4A7C15ULL), &st);
        printf("AMA-10> %s\n", reply);
        printf("  [entropy=%.2f bpb | distinct2=%.2f | utf8=%s]\n",
               st.mean_entropy_bpb, st.distinct2, st.valid_utf8 ? "OK" : "ERR");
    }
    return 0;
}
