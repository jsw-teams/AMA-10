#include "ama10_config.h"
#include "ama10_omni.h"
#include "ama10_optim.h"
#include "ama10_data.h"
#include "ama10_align.h"
#include "ama10_eval.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* Built-in multilingual UTF-8 validation corpus (fallback when --data is not provided) */
static const char *MULTILINGUAL_SAMPLES[] = {
    "AMA-10: Native edge omni model in pure C11.",
    "AMA-10\xEF\xBC\x9A\xE9\x9D\xA2\xE5\x90\x91\xE8\xBE\xB9\xE7\xBC\x98\xE8\xAE\xBE\xE5\xA4\x87\xE7\x9A\x84\xE5\x85\xA8\xE6\xA8\xA1\xE6\x80\x81\xE5\xA4\x9A\xE8\xAF\xAD\xE8\xA8\x80\xE6\xA8\xA1\xE5\x9E\x8B\xE3\x80\x82",
    "AMA-10: \xE3\x82\xA8\xE3\x83\x83\xE3\x82\xB8\xE5\x90\x91\xE3\x81\x91\xE3\x83\x9E\xE3\x83\xAB\xE3\x83\x81\xE3\x83\xA2\xE3\x83\xBC\xE3\x83\x80\xE3\x83\xAB\xE3\x83\xA2\xE3\x83\x87\xE3\x83\xAB",
    "AMA-10: Mod\xC3\xA8le multimodal unifi\xC3\xA9 sans tokenizer.",
    "AMA-10: \xD0\x9C\xD1\x83\xD0\xBB\xD1\x8C\xD1\x82\xD0\xB8\xD0\xBC\xD0\xBE\xD0\xB4\xD0\xB0\xD0\xBB\xD1\x8C\xD0\xBD\xD0\xB0\xD1\x8F \xD0\xBC\xD0\xBE\xD0\xB4\xD0\xB5\xD0\xBB\xD1\x8C",
    "AMA-10: \xD9\x86\xD9\x85\xD9\x88\xD8\xB0\xD8\xAC \xD9\x85\xD8\xAA\xD8\xB9\xD8\xAF\xD8\xAF \xD8\xA7\xD9\x84\xD9\x88\xD8\xB3\xD8\xA7\xD8\xA6\xD8\xB7",
    "AMA-10: \xE0\xA4\xAC\xE0\xA4\xB9\xE0\xA5\x81\xE0\xA4\xAD\xE0\xA4\xBE\xE0\xA4\xB7\xE0\xA5\x80 \xE0\xA4\x8F\xE0\xA4\x9C \xE0\xA4\xAE\xE0\xA5\x89\xE0\xA4\xA1\xE0\xA4\xB2",
    "AMA-10: Modelo multimodal multiling\xC3\xBC""e para borde.",
    "AMA-10: \xED\x95\x9C\xEA\xB5\xAD\xEC\x96\xB4 \xEB\xA9\x80\xED\x8B\xB0\xEB\xAA\xA8\xEB\x8B\xAC \xEC\x97\x90\xEC\xA7\x80 \xEB\xAA\xA8\xEB\x8D\xB8",
    "int ama10(int x) { return x * x + 1; }"
};
static const int N_MULTILINGUAL_SAMPLES = 10;

static void build_fallback_sample(int sample_id, const AMA10Config *cfg,
                                  int *mod, int *toks, int *tgts,
                                  float *vis_in, float *vis_tgt, int *vis_has,
                                  float *aud_in, float *aud_tgt, int *aud_has,
                                  AMA10BatchItem *item) {
    int max_T = cfg->max_seq_len;
    int Pv = cfg->vision_patch_dim;
    int Pa = cfg->audio_frame_dim;

    memset(mod, 0, (size_t)max_T * sizeof(int));
    memset(toks, 0, (size_t)max_T * sizeof(int));
    for (int i = 0; i < max_T; ++i) tgts[i] = -1;
    memset(vis_in, 0, (size_t)max_T * (size_t)Pv * sizeof(float));
    memset(vis_tgt, 0, (size_t)max_T * (size_t)Pv * sizeof(float));
    memset(vis_has, 0, (size_t)max_T * sizeof(int));
    memset(aud_in, 0, (size_t)max_T * (size_t)Pa * sizeof(float));
    memset(aud_tgt, 0, (size_t)max_T * (size_t)Pa * sizeof(float));
    memset(aud_has, 0, (size_t)max_T * sizeof(int));

    const char *text = MULTILINGUAL_SAMPLES[sample_id % N_MULTILINGUAL_SAMPLES];
    int t_len = ama10_utf8_encode(text, toks, max_T - 12, 1, 1);

    for (int i = 0; i < t_len - 1; ++i) {
        mod[i] = AMA10_MOD_TEXT;
        tgts[i] = toks[i + 1];
    }
    mod[t_len - 1] = AMA10_MOD_TEXT;

    int pos = t_len;
    if (pos + 5 < max_T) {
        mod[pos] = AMA10_MOD_TEXT;
        toks[pos] = AMA10_TOK_IMG_START;
        float phase = (float)(sample_id % N_MULTILINGUAL_SAMPLES) * 0.6283185f;
        for (int p = 0; p < 3; ++p) {
            int cur = pos + p, nxt = pos + p + 1;
            vis_has[cur] = 1;
            for (int j = 0; j < Pv; ++j) {
                float val = 0.7f * sinf(phase + (float)p * 0.8f + (float)j * 0.15f);
                vis_tgt[(size_t)cur * Pv + j] = val;
                vis_in[(size_t)nxt * Pv + j] = val;
            }
            mod[nxt] = AMA10_MOD_VISION;
        }
        pos += 4;
        mod[pos] = AMA10_MOD_TEXT;
        toks[pos++] = AMA10_TOK_IMG_END;
    }
    if (pos + 5 < max_T) {
        mod[pos] = AMA10_MOD_TEXT;
        toks[pos] = AMA10_TOK_AUD_START;
        float freq = 0.25f + 0.08f * (float)(sample_id % N_MULTILINGUAL_SAMPLES);
        for (int f = 0; f < 3; ++f) {
            int cur = pos + f, nxt = pos + f + 1;
            aud_has[cur] = 1;
            for (int j = 0; j < Pa; ++j) {
                float val = 0.6f * sinf(freq * (float)(f * Pa + j));
                aud_tgt[(size_t)cur * Pa + j] = val;
                aud_in[(size_t)nxt * Pa + j] = val;
            }
            mod[nxt] = AMA10_MOD_AUDIO;
        }
        pos += 4;
        mod[pos] = AMA10_MOD_TEXT;
        toks[pos++] = AMA10_TOK_AUD_END;
    }

    item->T = pos;
    item->mod = mod; item->tokens = toks; item->target_tokens = tgts;
    item->vis_in = vis_in; item->vis_target = vis_tgt; item->vis_has_target = vis_has;
    item->aud_in = aud_in; item->aud_target = aud_tgt; item->aud_has_target = aud_has;
}

static AMA10Preset parse_preset(const char *s) {
    if (strcmp(s, "nano") == 0)   return AMA10_PRESET_NANO;
    if (strcmp(s, "val50m") == 0) return AMA10_PRESET_VAL50M;
    if (strcmp(s, "edge1b") == 0) return AMA10_PRESET_EDGE1B;
    return AMA10_PRESET_MICRO;
}

static void print_usage(void) {
    printf("AMA-10 v0.1.0 Pure-C11 Any-to-Any Multilingual Edge Framework\n");
    printf("Usage:\n");
    printf("  ama10 info     [--preset micro|nano|val50m|edge1b] [--qat] [--quest]\n");
    printf("  ama10 train    [--preset micro|nano] [--data train.ama10d] [--steps N]\n");
    printf("                 [--depth R] [--qat] [--quest] [--out ckpt.ama10] [--export-q edge.ama10q]\n");
    printf("  ama10 rlvr     --ckpt in.ama10 [--steps N] [--depth R] [--out out.ama10]\n");
    printf("  ama10 audit    --ckpt in.ama10 [--val val.ama10d] [--depth R] [--report audit.md]\n");
    printf("  ama10 generate --ckpt in.ama10 [--prompt TEXT] [--depth R] [--ppm out.ppm] [--wav out.wav]\n");
}

int main(int argc, char **argv) {
    if (argc < 2) {
        print_usage();
        return 0;
    }

    const char *cmd = argv[1];
    AMA10Preset preset = AMA10_PRESET_MICRO;
    int steps = 100;
    int depth = 0;
    int use_qat = 0;
    int use_quest = 0;
    const char *ckpt_path = "ama10_ckpt.ama10";
    const char *out_path = NULL;
    const char *export_q_path = NULL;
    const char *data_path = NULL;
    const char *val_path = NULL;
    const char *report_path = NULL;
    const char *prompt = "AMA-10:";
    const char *ppm_path = NULL;
    const char *wav_path = NULL;

    for (int i = 2; i < argc; ++i) {
        if (strcmp(argv[i], "--preset") == 0 && i + 1 < argc) preset = parse_preset(argv[++i]);
        else if (strcmp(argv[i], "--steps") == 0 && i + 1 < argc) steps = atoi(argv[++i]);
        else if (strcmp(argv[i], "--depth") == 0 && i + 1 < argc) depth = atoi(argv[++i]);
        else if (strcmp(argv[i], "--qat") == 0) use_qat = 1;
        else if (strcmp(argv[i], "--quest") == 0) use_quest = 1;
        else if (strcmp(argv[i], "--ckpt") == 0 && i + 1 < argc) ckpt_path = argv[++i];
        else if (strcmp(argv[i], "--out") == 0 && i + 1 < argc) out_path = argv[++i];
        else if (strcmp(argv[i], "--export-q") == 0 && i + 1 < argc) export_q_path = argv[++i];
        else if (strcmp(argv[i], "--data") == 0 && i + 1 < argc) data_path = argv[++i];
        else if (strcmp(argv[i], "--val") == 0 && i + 1 < argc) val_path = argv[++i];
        else if (strcmp(argv[i], "--report") == 0 && i + 1 < argc) report_path = argv[++i];
        else if (strcmp(argv[i], "--prompt") == 0 && i + 1 < argc) prompt = argv[++i];
        else if (strcmp(argv[i], "--ppm") == 0 && i + 1 < argc) ppm_path = argv[++i];
        else if (strcmp(argv[i], "--wav") == 0 && i + 1 < argc) wav_path = argv[++i];
    }

    if (strcmp(cmd, "info") == 0) {
        AMA10Config cfg = ama10_config_preset(preset);
        if (depth > 0) cfg.recurrent_steps = depth;
        cfg.use_qat_ternary = use_qat;
        cfg.use_hadamard_quest = use_quest;
        AMA10Model m;
        ama10_model_init(&m, &cfg);
        ama10_model_print_summary(&m);
        ama10_model_free(&m);
        return 0;
    }

    if (strcmp(cmd, "train") == 0) {
        AMA10Config cfg = ama10_config_preset(preset);
        if (depth > 0) cfg.recurrent_steps = depth;
        cfg.use_qat_ternary = use_qat;
        cfg.use_hadamard_quest = use_quest;

        AMA10Dataset ds;
        memset(&ds, 0, sizeof(ds));
        int has_ds = 0;
        if (data_path) {
            if (ama10_dataset_load(&ds, data_path) == 0 && ds.n_records > 0) {
                has_ds = 1;
                printf("[Data] Loaded %u omni records (%u languages, Pv=%u, Pa=%u) <- %s\n",
                       ds.n_records, ds.n_languages, ds.vision_patch_dim, ds.audio_frame_dim, data_path);
            } else {
                fprintf(stderr, "[Error] Failed to load dataset shard: %s\n", data_path);
                return 1;
            }
        }

        AMA10Model m;
        ama10_model_init(&m, &cfg);
        ama10_model_print_summary(&m);

        AMA10OptimConfig ocfg = ama10_optim_default_config();
        AMA10Optimizer opt;
        ama10_optim_init(&opt, &m.params, &ocfg);

        int max_T = cfg.max_seq_len;
        int   *mod     = (int *)calloc((size_t)max_T, sizeof(int));
        int   *toks    = (int *)calloc((size_t)max_T, sizeof(int));
        int   *tgts    = (int *)calloc((size_t)max_T, sizeof(int));
        float *vis_in  = ama10_alloc_f32((size_t)max_T * (size_t)cfg.vision_patch_dim);
        float *vis_tgt = ama10_alloc_f32((size_t)max_T * (size_t)cfg.vision_patch_dim);
        int   *vis_has = (int *)calloc((size_t)max_T, sizeof(int));
        float *aud_in  = ama10_alloc_f32((size_t)max_T * (size_t)cfg.audio_frame_dim);
        float *aud_tgt = ama10_alloc_f32((size_t)max_T * (size_t)cfg.audio_frame_dim);
        int   *aud_has = (int *)calloc((size_t)max_T, sizeof(int));

        printf("[Train] From-random-weights Any-to-Any training (%d steps, Muon+AdamW)...\n", steps);
        clock_t t0 = clock();

        int warmup = steps / 10;
        if (warmup < 5) warmup = 5;
        int log_every = steps >= 200 ? 20 : 10;

        AMA10Rng shuf_rng;
        ama10_rng_seed(&shuf_rng, cfg.seed ^ 0x55AAULL);

        for (int s = 1; s <= steps; ++s) {
            AMA10BatchItem item;
            if (has_ds) {
                uint32_t idx = (uint32_t)(ama10_rng_u64(&shuf_rng) % ds.n_records);
                ama10_dataset_make_batch_item(&ds, idx, &cfg, mod, toks, tgts,
                                              vis_in, vis_tgt, vis_has,
                                              aud_in, aud_tgt, aud_has, &item);
            } else {
                build_fallback_sample(s - 1, &cfg, mod, toks, tgts,
                                      vis_in, vis_tgt, vis_has,
                                      aud_in, aud_tgt, aud_has, &item);
            }

            float lr_scale = 1.0f;
            if (s <= warmup) lr_scale = (float)s / (float)warmup;
            else {
                float prog = (float)(s - warmup) / (float)(steps - warmup > 1 ? steps - warmup : 1);
                lr_scale = 0.1f + 0.9f * 0.5f * (1.0f + cosf(3.14159265f * prog));
            }

            ama10_param_zero_grad(&m.params);
            AMA10LossReport rep = ama10_model_forward_backward(&m, &item, cfg.recurrent_steps, 1, 0);
            float gnorm = ama10_optim_step(&opt, &m.params, lr_scale);

            if (s == 1 || s % log_every == 0 || s == steps) {
                printf("  step %4d/%d | total=%.4f (text=%.4f vis=%.4f aud=%.4f ratio=%.3f [%d/%d]) | gnorm=%.2f\n",
                       s, steps, rep.total_loss, rep.text_ce_loss,
                       rep.vision_flow_loss, rep.audio_flow_loss,
                       rep.actual_chunk_ratio, rep.n_chunks, item.T, gnorm);
                fflush(stdout);
            }
        }

        double elapsed = (double)(clock() - t0) / (double)CLOCKS_PER_SEC;
        printf("[Train] Finished %d steps in %.2fs (%.1f ms/step)\n",
               steps, elapsed, (elapsed * 1000.0) / (double)(steps > 0 ? steps : 1));

        const char *save_to = out_path ? out_path : ckpt_path;
        if (ama10_save_checkpoint(&m, save_to) == 0) {
            printf("[Save] Saved full checkpoint -> %s\n", save_to);
        }
        if (export_q_path) {
            size_t qbytes = 0;
            if (ama10_export_ternary_edge(&m, export_q_path, &qbytes) == 0) {
                printf("[Export] Exported native 2-bit ternary edge package -> %s (%zu bytes)\n",
                       export_q_path, qbytes);
            }
        }

        free(mod); free(toks); free(tgts);
        free(vis_in); free(vis_tgt); free(vis_has);
        free(aud_in); free(aud_tgt); free(aud_has);
        if (has_ds) ama10_dataset_free(&ds);
        ama10_optim_free(&opt);
        ama10_model_free(&m);
        return 0;
    }

    if (strcmp(cmd, "rlvr") == 0) {
        AMA10Model m;
        if (ama10_load_checkpoint(&m, ckpt_path) != 0) {
            fprintf(stderr, "[Error] Failed to load checkpoint: %s\n", ckpt_path);
            return 1;
        }
        int run_depth = depth > 0 ? depth : m.cfg.recurrent_steps;
        AMA10OptimConfig ocfg = ama10_optim_default_config();
        ocfg.lr_muon  = 2.0e-3f;
        ocfg.lr_adamw = 5.0e-4f;
        AMA10Optimizer opt;
        ama10_optim_init(&opt, &m.params, &ocfg);

        const AMA10RLPrompt tasks[4] = {
            { "Q: 2 + 2 = ", "4", AMA10_RL_TASK_ARITH },
            { "Q: 7 * 6 = ", "42", AMA10_RL_TASK_ARITH },
            { "JSON: {\"status\":", "}", AMA10_RL_TASK_JSON },
            { "AMA-10: ", NULL, AMA10_RL_TASK_UTF8_OK }
        };

        printf("[RLVR/GRPO] Running %d GRPO verifiable-reward steps (G=4, R=%d)...\n", steps, run_depth);
        for (int s = 1; s <= steps; ++s) {
            AMA10GRPOReport r = ama10_grpo_step(&m, &opt, &tasks[(s - 1) % 4],
                                               4, 16, 0.7f, run_depth, 1.0f, 8000ULL + (uint64_t)s);
            if (s == 1 || s % 5 == 0 || s == steps) {
                printf("  grpo %3d/%d | mean_reward=%.3f max_reward=%.3f | pg_loss=%.4f | gnorm=%.3f\n",
                       s, steps, r.mean_reward, r.max_reward, r.policy_loss, r.grad_norm);
            }
        }
        const char *save_to = out_path ? out_path : ckpt_path;
        ama10_save_checkpoint(&m, save_to);
        printf("[RLVR/GRPO] Saved aligned checkpoint -> %s\n", save_to);
        ama10_optim_free(&opt);
        ama10_model_free(&m);
        return 0;
    }

    if (strcmp(cmd, "audit") == 0) {
        AMA10Model m;
        if (ama10_load_checkpoint(&m, ckpt_path) != 0) {
            fprintf(stderr, "[Error] Failed to load checkpoint: %s\n", ckpt_path);
            return 1;
        }
        AMA10Dataset val_ds;
        memset(&val_ds, 0, sizeof(val_ds));
        int has_val = 0;
        if (val_path) {
            if (ama10_dataset_load(&val_ds, val_path) == 0) {
                has_val = 1;
                printf("[Audit] Loaded validation shard (%u records, %u langs) <- %s\n",
                       val_ds.n_records, val_ds.n_languages, val_path);
            }
        }
        int run_depth = depth > 0 ? depth : m.cfg.recurrent_steps;
        AMA10AuditReport rep = ama10_run_production_audit(&m, has_val ? &val_ds : NULL, 64, run_depth);
        ama10_print_audit_report(&rep);
        if (report_path) {
            if (ama10_write_audit_markdown(&rep, &m, report_path) == 0) {
                printf("[Audit] Wrote audit report -> %s\n", report_path);
            }
        }
        if (has_val) ama10_dataset_free(&val_ds);
        ama10_model_free(&m);
        return 0;
    }

    if (strcmp(cmd, "generate") == 0) {
        AMA10Model m;
        if (ama10_load_checkpoint(&m, ckpt_path) != 0) {
            fprintf(stderr, "[Error] Failed to load checkpoint: %s\n", ckpt_path);
            return 1;
        }
        int run_depth = (depth > 0) ? depth : m.cfg.recurrent_steps;
        printf("[Generate] Loaded %s | Test-time recurrent depth R=%d\n", ckpt_path, run_depth);

        char gen_buf[256];
        ama10_generate_text(&m, prompt, gen_buf, (int)sizeof(gen_buf), 48, 0.3f, run_depth, 2026ULL);
        printf("[Text Out] %s%s\n", prompt, gen_buf);

        if (ppm_path) {
            int patch_side = (int)(sqrtf((float)(m.cfg.vision_patch_dim / 3)) + 0.5f);
            if (ama10_generate_image_ppm(&m, prompt, 4, 4, patch_side,
                                         run_depth, m.cfg.flow_steps, 777ULL, ppm_path) == 0) {
                printf("[Vision Out] Synthesized Rectified-Flow RGB image -> %s\n", ppm_path);
            }
        }
        if (wav_path) {
            if (ama10_generate_audio_wav(&m, prompt, 16, 8000,
                                         run_depth, m.cfg.flow_steps, 888ULL, wav_path) == 0) {
                printf("[Audio Out] Synthesized Rectified-Flow PCM audio -> %s\n", wav_path);
            }
        }
        ama10_model_free(&m);
        return 0;
    }

    print_usage();
    return 1;
}
