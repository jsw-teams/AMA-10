#include "ama10_align.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

/* ---------------- Multi-Teacher Sparse Top-K Logits Distillation ---------------- */

float ama10_distill_logits_forward_backward(float *dlogits, const float *student_logits,
                                            const int *hard_targets,
                                            const AMA10DistillSpec *spec, int V,
                                            float *out_ce_loss, float *out_kl_loss) {
    int T = spec->T;
    int K = spec->K;
    float tau = spec->temperature > 0.05f ? spec->temperature : 1.0f;
    float inv_tau = 1.0f / tau;
    float alpha = spec->alpha_kd;
    float beta_rev = spec->reverse_ratio;
    float beta_fwd = 1.0f - beta_rev;

    if (dlogits) ama10_zero_f32(dlogits, (size_t)T * (size_t)V);

    /* 1. Hard-target CE contribution */
    float ce_loss = 0.0f;
    int valid_ce = 0;
    float *dce = NULL;
    if (hard_targets && (1.0f - alpha) > 0.0f) {
        dce = dlogits ? ama10_alloc_f32((size_t)T * (size_t)V) : NULL;
        ce_loss = ama10_cross_entropy_forward_backward(dce, student_logits, hard_targets, T, V, &valid_ce);
        if (dlogits && valid_ce > 0) {
            float w_ce = 1.0f - alpha;
            for (size_t i = 0; i < (size_t)T * (size_t)V; ++i) dlogits[i] += w_ce * dce[i];
        }
        free(dce);
    }

    /* 2. Count valid teacher positions */
    int valid_kd = 0;
    for (int t = 0; t < T; ++t) {
        if (spec->teacher_ids[t * K] >= 0) valid_kd++;
    }
    if (valid_kd == 0 || alpha <= 0.0f) {
        if (out_ce_loss) *out_ce_loss = ce_loss;
        if (out_kl_loss) *out_kl_loss = 0.0f;
        return (1.0f - alpha) * ce_loss;
    }

    float *p = ama10_alloc_f32((size_t)V);
    float *q = ama10_alloc_f32((size_t)V);
    float *log_p = ama10_alloc_f32((size_t)V);
    float *log_q = ama10_alloc_f32((size_t)V);

    const float eps_bg = 1e-4f;
    double kl_total = 0.0;
    float inv_kd = 1.0f / (float)valid_kd;

    for (int t = 0; t < T; ++t) {
        const int *tids = spec->teacher_ids + (size_t)t * K;
        const float *tprobs = spec->teacher_probs + (size_t)t * K;
        if (tids[0] < 0) continue;

        /* Reconstruct smooth full teacher distribution q (sum = 1, strictly > 0) */
        float bg_val = eps_bg / (float)V;
        for (int v = 0; v < V; ++v) q[v] = bg_val;
        float tsum = 0.0f;
        for (int k = 0; k < K; ++k) {
            if (tids[k] >= 0 && tids[k] < V && tprobs[k] > 0.0f) tsum += tprobs[k];
        }
        if (tsum > 1e-8f) {
            float scale_t = (1.0f - eps_bg) / tsum;
            for (int k = 0; k < K; ++k) {
                if (tids[k] >= 0 && tids[k] < V && tprobs[k] > 0.0f) {
                    q[tids[k]] += tprobs[k] * scale_t;
                }
            }
        }
        for (int v = 0; v < V; ++v) log_q[v] = logf(q[v]);

        /* Student temperature-scaled softmax p = softmax(z / tau) */
        const float *zt = student_logits + (size_t)t * V;
        float max_z = zt[0] * inv_tau;
        for (int v = 1; v < V; ++v) {
            float sv = zt[v] * inv_tau;
            if (sv > max_z) max_z = sv;
        }
        double sum_e = 0.0;
        for (int v = 0; v < V; ++v) {
            float e = expf(zt[v] * inv_tau - max_z);
            p[v] = e;
            sum_e += (double)e;
        }
        float log_z = max_z + (float)log(sum_e);
        float inv_sum = (float)(1.0 / sum_e);
        for (int v = 0; v < V; ++v) {
            p[v] *= inv_sum;
            log_p[v] = zt[v] * inv_tau - log_z;
        }

        double kl_fwd = 0.0;
        double kl_rev = 0.0;
        for (int v = 0; v < V; ++v) {
            kl_fwd += (double)q[v] * (double)(log_q[v] - log_p[v]);
            kl_rev += (double)p[v] * (double)(log_p[v] - log_q[v]);
        }
        float blended = (float)(beta_fwd * kl_fwd + beta_rev * kl_rev);
        kl_total += (double)(tau * tau * blended);

        if (dlogits) {
            float *dzt = dlogits + (size_t)t * V;
            float w = alpha * inv_kd * tau; /* tau^2 * (1/tau) = tau */
            for (int v = 0; v < V; ++v) {
                float dfwd = p[v] - q[v];
                float drev = p[v] * ((log_p[v] - log_q[v]) - (float)kl_rev);
                dzt[v] += w * (beta_fwd * dfwd + beta_rev * drev);
            }
        }
    }

    float kl_loss = (float)(kl_total * (double)inv_kd);
    if (out_ce_loss) *out_ce_loss = ce_loss;
    if (out_kl_loss) *out_kl_loss = kl_loss;

    free(p);
    free(q);
    free(log_p);
    free(log_q);
    return (1.0f - alpha) * ce_loss + alpha * kl_loss;
}

AMA10LossReport ama10_model_distill_forward_backward(AMA10Model *m,
                                                     const AMA10BatchItem *item,
                                                     const AMA10DistillSpec *kd,
                                                     int recurrent_steps,
                                                     int run_backward,
                                                     uint64_t flow_seed,
                                                     float *out_kl_loss) {
    /* Run standard forward without backward to populate all caches + logits_buf */
    AMA10LossReport rep = ama10_model_forward_backward(m, item, recurrent_steps, 0, flow_seed);
    int T = item->T;
    int D = m->cfg.d_model;
    int V = m->cfg.vocab_size;

    float ce_l = 0.0f, kl_l = 0.0f;
    float *dlogits = run_backward ? ama10_alloc_f32((size_t)T * (size_t)V) : NULL;
    float combined_text = ama10_distill_logits_forward_backward(
        dlogits, m->logits_buf, item->target_tokens, kd, V, &ce_l, &kl_l);

    rep.text_ce_loss = ce_l;
    rep.total_loss = combined_text + m->cfg.ratio_loss_weight * rep.chunk_ratio_loss;
    if (out_kl_loss) *out_kl_loss = kl_l;

    if (run_backward) {
        int M = m->chunk_cache.M;
        float *do_out      = ama10_alloc_f32((size_t)T * (size_t)D);
        float *du_dec      = ama10_alloc_f32((size_t)T * (size_t)D);
        float *dz_core_out = ama10_alloc_f32((size_t)M * (size_t)D);
        float *dz_core_in  = ama10_alloc_f32((size_t)M * (size_t)D);
        float *de_local    = ama10_alloc_f32((size_t)T * (size_t)D);
        float *ddelta      = ama10_alloc_f32((size_t)T * (size_t)D);
        float *dp_accum    = ama10_alloc_f32((size_t)T);
        float *dx_benc     = ama10_alloc_f32((size_t)T * (size_t)D);
        float *dx_in       = ama10_alloc_f32((size_t)T * (size_t)D);

        ama10_linear_backward(do_out, m->dw_lm, NULL, dlogits, m->o_out_buf, m->w_lm, T, D, V, 0, 0);
        ama10_core_backward(&m->byte_dec, &m->byte_dec_cache, m->u_dec_buf, do_out, du_dec);
        ama10_chunker_decode_backward(&m->chunker, &m->chunk_cache, m->z_core_out,
                                      du_dec, dz_core_out, de_local, ddelta, dp_accum);
        ama10_core_backward(&m->core, &m->core_cache, m->chunk_cache.z_chunk,
                            dz_core_out, dz_core_in);
        ama10_chunker_encode_backward(&m->chunker, &m->chunk_cache, m->x_benc_buf,
                                      dz_core_in, de_local, ddelta, dp_accum, dx_benc);
        ama10_core_backward(&m->byte_enc, &m->byte_enc_cache, m->x_in_buf, dx_benc, dx_in);

        for (int t = 0; t < T; ++t) {
            int mod = item->mod ? item->mod[t] : AMA10_MOD_TEXT;
            const float *dxt = dx_in + (size_t)t * D;
            float *dme = m->dembed_mod + (size_t)(mod % AMA10_NUM_MODS) * D;
            for (int d = 0; d < D; ++d) dme[d] += dxt[d];
            if (mod == AMA10_MOD_TEXT) {
                int tok = item->tokens ? item->tokens[t] : AMA10_TOK_BOS;
                if (tok < 0 || tok >= V) tok = 0;
                float *deb = m->dembed_byte + (size_t)tok * D;
                for (int d = 0; d < D; ++d) deb[d] += dxt[d];
            }
        }

        free(do_out);
        free(du_dec);
        free(dz_core_out);
        free(dz_core_in);
        free(de_local);
        free(ddelta);
        free(dp_accum);
        free(dx_benc);
        free(dx_in);
    }

    free(dlogits);
    return rep;
}

/* ---------------- Verifiable Reward Functions & Pure-C GRPO (RLVR) ---------------- */

static int is_valid_utf8(const unsigned char *s) {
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

float ama10_verify_completion(const char *completion, const AMA10RLPrompt *task) {
    if (!completion || completion[0] == '\0') return 0.0f;
    float reward = 0.0f;

    /* Base structural hygiene: valid UTF-8 */
    int utf8_ok = is_valid_utf8((const unsigned char *)completion);
    if (utf8_ok) reward += 0.20f;

    if (task->task_type == AMA10_RL_TASK_ARITH) {
        if (task->expected_substr && strstr(completion, task->expected_substr) != NULL) {
            reward += 0.80f;
        } else {
            for (const char *p = completion; *p; ++p) {
                if (*p >= '0' && *p <= '9') { reward += 0.15f; break; }
            }
        }
    } else if (task->task_type == AMA10_RL_TASK_JSON) {
        /* Validate full JSON string (prompt + completion) so suffixes closing '{' are scored accurately */
        char full[512];
        size_t plen = task->prompt ? strlen(task->prompt) : 0;
        size_t clen = strlen(completion);
        if (plen + clen >= sizeof(full)) clen = sizeof(full) - plen - 1;
        if (plen > 0) memcpy(full, task->prompt, plen);
        memcpy(full + plen, completion, clen);
        full[plen + clen] = '\0';

        const char *lb  = strchr(full, '{');
        const char *rb  = strchr(completion, '}'); /* completion must actually close the JSON object */
        const char *col = strchr(full, ':');
        if (lb && rb) reward += 0.35f;
        if (col && lb && lb < col) reward += 0.20f;
        if (task->expected_substr && strstr(completion, task->expected_substr) != NULL) {
            reward += 0.25f;
        }
    } else {
        /* Multilingual UTF-8 validity + non-degenerate printable diversity */
        size_t len = strlen(completion);
        int uniq[256] = {0};
        int n_uniq = 0;
        for (size_t i = 0; i < len; ++i) {
            unsigned char c = (unsigned char)completion[i];
            if (!uniq[c]) { uniq[c] = 1; n_uniq++; }
        }
        if (len >= 6 && n_uniq >= 4) reward += 0.60f;
        if (task->expected_substr && strstr(completion, task->expected_substr) != NULL) {
            reward += 0.20f;
        }
    }

    if (reward > 1.0f) reward = 1.0f;
    return reward;
}

AMA10GRPOReport ama10_grpo_step(AMA10Model *m, AMA10Optimizer *opt,
                               const AMA10RLPrompt *task,
                               int group_size, int max_new_bytes,
                               float temperature, int recurrent_steps,
                               float lr_scale, uint64_t seed) {
    AMA10GRPOReport rep;
    memset(&rep, 0, sizeof(rep));
    if (group_size < 2) group_size = 2;

    int max_T = m->cfg.max_seq_len;
    int V = m->cfg.vocab_size;
    int D = m->cfg.d_model;

    int **roll_toks = (int **)calloc((size_t)group_size, sizeof(int *));
    int  *roll_lens = (int *)calloc((size_t)group_size, sizeof(int));
    float *rewards  = ama10_alloc_f32((size_t)group_size);

    int *prompt_toks = (int *)calloc((size_t)max_T, sizeof(int));
    int prompt_len = ama10_utf8_encode(task->prompt, prompt_toks, max_T - max_new_bytes - 2, 1, 0);

    AMA10Rng rng;
    ama10_rng_seed(&rng, seed ? seed : 202601ULL);

    /* 1. Sample G rollouts and score with deterministic programmatic verifier */
    float sum_r = 0.0f, max_r = 0.0f;
    int *mods = (int *)calloc((size_t)max_T, sizeof(int));

    for (int g = 0; g < group_size; ++g) {
        roll_toks[g] = (int *)calloc((size_t)max_T, sizeof(int));
        memcpy(roll_toks[g], prompt_toks, (size_t)prompt_len * sizeof(int));
        int n = prompt_len;

        for (int s = 0; s < max_new_bytes && n < max_T; ++s) {
            AMA10BatchItem item;
            memset(&item, 0, sizeof(item));
            item.T = n;
            item.mod = mods;
            item.tokens = roll_toks[g];
            ama10_model_forward_backward(m, &item, recurrent_steps, 0, 0);

            const float *lt = m->logits_buf + (size_t)(n - 1) * V;
            float max_v = lt[0];
            for (int v = 1; v < V; ++v) if (lt[v] > max_v) max_v = lt[v];
            float sum_p = 0.0f;
            float *probs = ama10_alloc_f32((size_t)V);
            for (int v = 0; v < V; ++v) {
                probs[v] = expf((lt[v] - max_v) / (temperature > 0.05f ? temperature : 0.05f));
                sum_p += probs[v];
            }
            float u = ama10_rng_uniform(&rng) * sum_p;
            float cdf = 0.0f;
            int tok = V - 1;
            for (int v = 0; v < V; ++v) {
                cdf += probs[v];
                if (cdf >= u) { tok = v; break; }
            }
            free(probs);

            roll_toks[g][n++] = tok;
            if (tok == AMA10_TOK_EOS) break;
        }
        roll_lens[g] = n;

        char comp[256];
        ama10_utf8_decode(roll_toks[g] + prompt_len, n - prompt_len, comp, (int)sizeof(comp));
        rewards[g] = ama10_verify_completion(comp, task);
        sum_r += rewards[g];
        if (rewards[g] > max_r) max_r = rewards[g];
    }

    float mean_r = sum_r / (float)group_size;
    float var_r = 0.0f;
    for (int g = 0; g < group_size; ++g) {
        float d = rewards[g] - mean_r;
        var_r += d * d;
    }
    float std_r = sqrtf(var_r / (float)group_size) + 1e-4f;

    /* 2. Policy-gradient backward with group-relative advantages A_g = (r_g - mean) / std */
    ama10_param_zero_grad(&m->params);
    float total_pg_loss = 0.0f;
    int *tgts = (int *)calloc((size_t)max_T, sizeof(int));

    for (int g = 0; g < group_size; ++g) {
        float adv = (rewards[g] - mean_r) / std_r;
        if (fabsf(adv) < 1e-5f) continue;

        int T = roll_lens[g];
        for (int t = 0; t < T; ++t) tgts[t] = -1;
        for (int t = prompt_len - 1; t < T - 1; ++t) tgts[t] = roll_toks[g][t + 1];

        AMA10BatchItem item;
        memset(&item, 0, sizeof(item));
        item.T = T;
        item.mod = mods;
        item.tokens = roll_toks[g];
        item.target_tokens = tgts;

        ama10_model_forward_backward(m, &item, recurrent_steps, 0, 0);

        float *dlogits = ama10_alloc_f32((size_t)T * (size_t)V);
        int valid = 0;
        float nll = ama10_cross_entropy_forward_backward(dlogits, m->logits_buf, tgts, T, V, &valid);
        if (valid > 0) {
            /* GRPO loss = adv * NLL(completion) / G (minimize negative advantage-weighted log-prob) */
            float weight = adv / (float)group_size;
            total_pg_loss += weight * nll;
            for (size_t i = 0; i < (size_t)T * (size_t)V; ++i) dlogits[i] *= weight;

            int M = m->chunk_cache.M;
            float *do_out      = ama10_alloc_f32((size_t)T * (size_t)D);
            float *dz_core_out = ama10_alloc_f32((size_t)M * (size_t)D);
            float *dz_core_in  = ama10_alloc_f32((size_t)M * (size_t)D);
            float *de_local    = ama10_alloc_f32((size_t)T * (size_t)D);
            float *ddelta      = ama10_alloc_f32((size_t)T * (size_t)D);
            float *dp_accum    = ama10_alloc_f32((size_t)T);
            float *dx_in       = ama10_alloc_f32((size_t)T * (size_t)D);

            ama10_linear_backward(do_out, m->dw_lm, NULL, dlogits, m->o_out_buf, m->w_lm, T, D, V, 0, 0);
            ama10_chunker_decode_backward(&m->chunker, &m->chunk_cache, m->z_core_out,
                                          do_out, dz_core_out, de_local, ddelta, dp_accum);
            ama10_core_backward(&m->core, &m->core_cache, m->chunk_cache.z_chunk,
                                dz_core_out, dz_core_in);
            ama10_chunker_encode_backward(&m->chunker, &m->chunk_cache, m->x_in_buf,
                                          dz_core_in, de_local, ddelta, dp_accum, dx_in);

            for (int t = 0; t < T; ++t) {
                int tok = roll_toks[g][t];
                if (tok < 0 || tok >= V) tok = 0;
                const float *dxt = dx_in + (size_t)t * D;
                float *deb = m->dembed_byte + (size_t)tok * D;
                float *dme = m->dembed_mod;
                for (int d = 0; d < D; ++d) {
                    deb[d] += dxt[d];
                    dme[d] += dxt[d];
                }
            }

            free(do_out);
            free(dz_core_out);
            free(dz_core_in);
            free(de_local);
            free(ddelta);
            free(dp_accum);
            free(dx_in);
        }
        free(dlogits);
    }

    rep.mean_reward = mean_r;
    rep.max_reward  = max_r;
    rep.policy_loss = total_pg_loss;
    rep.grad_norm   = ama10_optim_step(opt, &m->params, lr_scale);

    for (int g = 0; g < group_size; ++g) free(roll_toks[g]);
    free(roll_toks);
    free(roll_lens);
    free(rewards);
    free(prompt_toks);
    free(mods);
    free(tgts);
    return rep;
}
