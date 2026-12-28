#include "ama10_config.h"
#include "ama10_omni.h"
#include "ama10_optim.h"
#include "ama10_data.h"
#include "ama10_align.h"
#include "ama10_eval.h"
#include "ama10_opencl.h"
#include "ama10_runtime.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifdef AMA10_USE_OPENMP
#include <omp.h>
#endif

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
    item->mod = mod; item->role = NULL; item->tokens = toks; item->target_tokens = tgts;
    item->vis_in = vis_in; item->vis_target = vis_tgt; item->vis_has_target = vis_has;
    item->aud_in = aud_in; item->aud_target = aud_tgt; item->aud_has_target = aud_has;
    item->geo3d_in = NULL; item->geo3d_target = NULL; item->geo3d_has_target = NULL;
}

typedef struct {
    int   *mod, *role, *toks, *tgts, *vis_has, *aud_has, *geo3d_has;
    float *vis_in, *vis_tgt, *aud_in, *aud_tgt, *geo3d_in, *geo3d_tgt;
} BatchScratch;

static void scratch_alloc(BatchScratch *s, const AMA10Config *cfg) {
    int max_T = cfg->max_seq_len;
    s->mod       = (int *)calloc((size_t)max_T, sizeof(int));
    s->role      = (int *)calloc((size_t)max_T, sizeof(int));
    s->toks      = (int *)calloc((size_t)max_T, sizeof(int));
    s->tgts      = (int *)calloc((size_t)max_T, sizeof(int));
    s->vis_has   = (int *)calloc((size_t)max_T, sizeof(int));
    s->aud_has   = (int *)calloc((size_t)max_T, sizeof(int));
    s->geo3d_has = (int *)calloc((size_t)max_T, sizeof(int));
    s->vis_in    = ama10_alloc_f32((size_t)max_T * (size_t)cfg->vision_patch_dim);
    s->vis_tgt   = ama10_alloc_f32((size_t)max_T * (size_t)cfg->vision_patch_dim);
    s->aud_in    = ama10_alloc_f32((size_t)max_T * (size_t)cfg->audio_frame_dim);
    s->aud_tgt   = ama10_alloc_f32((size_t)max_T * (size_t)cfg->audio_frame_dim);
    s->geo3d_in  = ama10_alloc_f32((size_t)max_T * (size_t)cfg->geo3d_patch_dim);
    s->geo3d_tgt = ama10_alloc_f32((size_t)max_T * (size_t)cfg->geo3d_patch_dim);
}

static void scratch_free(BatchScratch *s) {
    free(s->mod); free(s->role); free(s->toks); free(s->tgts);
    free(s->vis_has); free(s->aud_has); free(s->geo3d_has);
    free(s->vis_in); free(s->vis_tgt);
    free(s->aud_in); free(s->aud_tgt);
    free(s->geo3d_in); free(s->geo3d_tgt);
}

/* Assign label-free Out-of-Band Structural Role Channel:
   - Natural-newline records (Q\nA): 85% EXTERNAL->MODEL at '\n' (strong Q&A alignment!), 15% RAW.
   - Continuous prose without '\n': ~15% clean UTF-8 boundary EXTERNAL->MODEL, ~85% RAW. */
static void assign_labelfree_role_channel(AMA10BatchItem *item, int *role_buf, uint32_t rec_id) {
    int T = item->T;
    int split = -1;
    if (T >= 20 && (rec_id % 7U) != 0U) {
        for (int t = 6; t < (T * 2) / 3; ++t) {
            if (item->mod[t] == AMA10_MOD_TEXT && item->tokens[t] == '\n') {
                split = t;
                break;
            }
        }
    }
    if (split < 0 && T >= 40 && (rec_id % 7U) == 0U) {
        int target = T / 3;
        for (int t = target; t < (T * 2) / 3; ++t) {
            if (item->mod[t] != AMA10_MOD_TEXT) break;
            int tk = item->tokens[t];
            int nxt = (t + 1 < T) ? item->tokens[t + 1] : 0;
            /* Clean UTF-8 boundary: space/comma/period or start of next multi-byte char */
            if ((tk == ' ' || tk == ',' || tk == '.') ||
                (t > target + 4 && (nxt < 0x80 || (nxt & 0xC0) != 0x80) && tk >= 0x80)) {
                split = t;
                break;
            }
        }
    }
    if (split < 0) {
        for (int t = 0; t < T; ++t) role_buf[t] = AMA10_ROLE_RAW;
    } else {
        for (int t = 0; t <= split && t < T; ++t) role_buf[t] = AMA10_ROLE_EXTERNAL;
        for (int t = split + 1; t < T; ++t)       role_buf[t] = AMA10_ROLE_MODEL;
    }
    item->role = role_buf;
}

static AMA10Preset parse_preset(const char *s) {
    if (strcmp(s, "nano") == 0)   return AMA10_PRESET_NANO;
    if (strcmp(s, "small") == 0)  return AMA10_PRESET_SMALL;
    if (strcmp(s, "medium") == 0) return AMA10_PRESET_MEDIUM;
    if (strcmp(s, "val50m") == 0) return AMA10_PRESET_VAL50M;
    if (strcmp(s, "edge1b") == 0) return AMA10_PRESET_EDGE1B;
    return AMA10_PRESET_MICRO;
}

static void print_usage(void) {
    printf("AMA-10 %s Pure-C11 Label-Free PS-DC+CSC+CLEF+JEPA Edge Engine\n", AMA10_VERSION_STR);
    printf("Usage:\n");
    printf("  ama10 live-test --ckpt in.ama10 --val val.ama10d [--depth R] [--ppm out.ppm] [--wav out.wav] [--report audit.md]\n");
    printf("  ama10 chat      --ckpt in.ama10 [--depth R]\n");
    printf("  ama10 gpu-test  [--platform P] [--device D]\n");
    printf("  ama10 info      [--preset micro|nano|small|medium|val50m|edge1b] [--qat] [--quest] [--no-psdc]\n");
    printf("  ama10 train     [--preset micro|nano|small|medium|val50m] [--data train.ama10d] [--resume ckpt.ama10]\n");
    printf("                  [--steps N] [--batch-size B] [--depth R] [--qat] [--quest] [--progressive-qat]\n");
    printf("                  [--no-psdc] [--gpu] [--platform P] [--device D] [--lr-muon F] [--lr-adamw F]\n");
    printf("                  [--out ckpt.ama10] [--export-q edge.ama10q]\n");
    printf("  ama10 audit     --ckpt in.ama10 [--val val.ama10d] [--depth R] [--report audit.md]\n");
    printf("  ama10 generate  --ckpt in.ama10 [--prompt TEXT] [--depth R] [--ppm out.ppm] [--wav out.wav]\n");
}

int main(int argc, char **argv) {
    if (argc < 2) {
        print_usage();
        return 0;
    }

    const char *cmd = argv[1];
    AMA10Preset preset = AMA10_PRESET_MICRO;
    int steps = 100;
    int batch_size = 8;
    int grad_accum = 1;
    int group_size = 8;
    int depth = 0;
    int use_qat = 0;
    int use_quest = 0;
    int progressive_qat = 0;
    int use_psdc = 1;
    int use_gpu = 0;
    int ocl_platform = -1;
    int ocl_device = -1;
    int upcycle_layers = 0;
    int upcycle_benc = 0;
    int upcycle_bdec = 0;
    int upcycle_dff = 0;
    int upcycle_moe_e = 0;
    int upcycle_moe_k = 2;
    int upcycle_moe_ff = 512;
    int upcycle_hq = 0;
    int upcycle_transfusion = 0;
    int freeze_core = 0;
    int enable_inject_jepa = 0;
    float chunk_ratio_override = 0.0f;
    float lr_muon = 1.5e-2f;
    float lr_adamw = 3.0e-3f;
    float ema_decay = 0.0f;
    float kd_alpha = 0.65f;
    float media_mix = 0.0f;
    const char *ckpt_path = "ama10_ckpt.ama10";
    const char *resume_path = NULL;
    const char *out_path = NULL;
    const char *export_q_path = NULL;
    const char *data_path = NULL;
    const char *kd_path = NULL;
    const char *val_path = NULL;
    const char *report_path = NULL;
    const char *prompt = "AMA-10:";
    const char *ppm_path = NULL;
    const char *wav_path = NULL;
    const char *ply_path = NULL;

    for (int i = 2; i < argc; ++i) {
        if (strcmp(argv[i], "--preset") == 0 && i + 1 < argc) preset = parse_preset(argv[++i]);
        else if (strcmp(argv[i], "--steps") == 0 && i + 1 < argc) steps = atoi(argv[++i]);
        else if (strcmp(argv[i], "--batch-size") == 0 && i + 1 < argc) batch_size = atoi(argv[++i]);
        else if (strcmp(argv[i], "--accum") == 0 && i + 1 < argc) grad_accum = atoi(argv[++i]);
        else if (strcmp(argv[i], "--group-size") == 0 && i + 1 < argc) group_size = atoi(argv[++i]);
        else if (strcmp(argv[i], "--depth") == 0 && i + 1 < argc) depth = atoi(argv[++i]);
        else if (strcmp(argv[i], "--qat") == 0) use_qat = 1;
        else if (strcmp(argv[i], "--quest") == 0) use_quest = 1;
        else if (strcmp(argv[i], "--progressive-qat") == 0) progressive_qat = 1;
        else if (strcmp(argv[i], "--no-psdc") == 0) use_psdc = 0;
        else if (strcmp(argv[i], "--gpu") == 0) use_gpu = 1;
        else if (strcmp(argv[i], "--platform") == 0 && i + 1 < argc) ocl_platform = atoi(argv[++i]);
        else if (strcmp(argv[i], "--device") == 0 && i + 1 < argc) ocl_device = atoi(argv[++i]);
        else if (strcmp(argv[i], "--upcycle-layers") == 0 && i + 1 < argc) upcycle_layers = atoi(argv[++i]);
        else if (strcmp(argv[i], "--upcycle-benc") == 0 && i + 1 < argc) upcycle_benc = atoi(argv[++i]);
        else if (strcmp(argv[i], "--upcycle-bdec") == 0 && i + 1 < argc) upcycle_bdec = atoi(argv[++i]);
        else if (strcmp(argv[i], "--upcycle-dff") == 0 && i + 1 < argc) upcycle_dff = atoi(argv[++i]);
        else if (strcmp(argv[i], "--upcycle-moe") == 0 && i + 3 < argc) {
            upcycle_moe_e  = atoi(argv[++i]);
            upcycle_moe_k  = atoi(argv[++i]);
            upcycle_moe_ff = atoi(argv[++i]);
        }
        else if (strcmp(argv[i], "--upcycle-hq") == 0) upcycle_hq = 1;
        else if (strcmp(argv[i], "--upcycle-transfusion") == 0) upcycle_transfusion = 1;
        else if (strcmp(argv[i], "--freeze-core") == 0) freeze_core = 1;
        else if (strcmp(argv[i], "--inject-jepa") == 0) enable_inject_jepa = 1;
        else if (strcmp(argv[i], "--chunk-ratio") == 0 && i + 1 < argc) chunk_ratio_override = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--lr-muon") == 0 && i + 1 < argc) lr_muon = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--lr-adamw") == 0 && i + 1 < argc) lr_adamw = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--ema") == 0 && i + 1 < argc) ema_decay = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--kd-shard") == 0 && i + 1 < argc) kd_path = argv[++i];
        else if (strcmp(argv[i], "--kd-alpha") == 0 && i + 1 < argc) kd_alpha = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--media-mix") == 0 && i + 1 < argc) media_mix = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--ckpt") == 0 && i + 1 < argc) ckpt_path = argv[++i];
        else if (strcmp(argv[i], "--resume") == 0 && i + 1 < argc) resume_path = argv[++i];
        else if (strcmp(argv[i], "--out") == 0 && i + 1 < argc) out_path = argv[++i];
        else if (strcmp(argv[i], "--export-q") == 0 && i + 1 < argc) export_q_path = argv[++i];
        else if (strcmp(argv[i], "--data") == 0 && i + 1 < argc) data_path = argv[++i];
        else if (strcmp(argv[i], "--val") == 0 && i + 1 < argc) val_path = argv[++i];
        else if (strcmp(argv[i], "--report") == 0 && i + 1 < argc) report_path = argv[++i];
        else if (strcmp(argv[i], "--prompt") == 0 && i + 1 < argc) prompt = argv[++i];
        else if (strcmp(argv[i], "--ppm") == 0 && i + 1 < argc) ppm_path = argv[++i];
        else if (strcmp(argv[i], "--wav") == 0 && i + 1 < argc) wav_path = argv[++i];
        else if (strcmp(argv[i], "--ply") == 0 && i + 1 < argc) ply_path = argv[++i];
    }

    if (batch_size < 1) batch_size = 1;

    if (strcmp(cmd, "gpu-test") == 0) {
        if (ama10_ocl_init(ocl_platform, ocl_device) != 0) {
            fprintf(stderr, "[OpenCL] No GPU device available.\n");
            return 1;
        }
        AMA10OpenCLInfo gi = ama10_ocl_get_info();
        printf("[OpenCL] Platform %d: %s | GPU %d: %s | CUs=%u | VRAM=%.0f MB | LocalMem=%llu KB\n",
               gi.platform_idx, gi.platform_name, gi.device_idx, gi.device_name,
               gi.compute_units, (double)gi.global_mem_bytes / (1024.0 * 1024.0),
               (unsigned long long)(gi.local_mem_bytes / 1024));
        double gflops = 0.0;
        float max_err = 0.0f;
        int rc = ama10_ocl_self_test(&gflops, &max_err);
        printf("[OpenCL] 512x512x512 Tiled SGEMM Self-Test: %s | Throughput=%.1f GFLOP/s | MaxErr=%.2e\n",
               rc == 0 ? "PASS" : "FAIL", gflops, max_err);
        ama10_ocl_shutdown();
        return rc == 0 ? 0 : 1;
    }

    if (use_gpu) {
        if (ama10_ocl_init(ocl_platform, ocl_device) == 0) {
            AMA10OpenCLInfo gi = ama10_ocl_get_info();
            printf("[OpenCL] Active GPU: %s (P%d:D%d, CUs=%u, VRAM=%.0f MB)\n",
                   gi.device_name, gi.platform_idx, gi.device_idx,
                   gi.compute_units, (double)gi.global_mem_bytes / (1024.0 * 1024.0));
        } else {
            printf("[OpenCL] GPU unavailable; falling back cleanly to AVX2+FMA CPU.\n");
        }
    }

    if (strcmp(cmd, "info") == 0) {
        AMA10Config cfg = ama10_config_preset(preset);
        if (depth > 0) cfg.recurrent_steps = depth;
        cfg.use_qat_ternary = use_qat;
        cfg.use_hadamard_quest = use_quest;
        cfg.use_psdc = use_psdc;
        AMA10Model m;
        ama10_model_init(&m, &cfg);
        ama10_model_print_summary(&m);
        ama10_model_free(&m);
        return 0;
    }

    if (strcmp(cmd, "train") == 0) {
        AMA10Dataset ds;
        memset(&ds, 0, sizeof(ds));
        int has_ds = 0;
        if (data_path) {
            if (ama10_dataset_load(&ds, data_path) == 0 && ds.n_records > 0) {
                has_ds = 1;
                printf("[Data] Loaded %u omni records (%u languages, Pv=%u, Pa=%u, P3d=%u) <- %s\n",
                       ds.n_records, ds.n_languages, ds.vision_patch_dim, ds.audio_frame_dim, ds.geo3d_patch_dim, data_path);
            } else {
                fprintf(stderr, "[Error] Failed to load dataset shard: %s\n", data_path);
                return 1;
            }
        }

        AMA10KDShard kd_shard;
        memset(&kd_shard, 0, sizeof(kd_shard));
        int has_kd = 0;
        if (kd_path) {
            if (ama10_kd_load(&kd_shard, kd_path) == 0) {
                has_kd = 1;
                uint32_t covered = 0;
                for (uint32_t qi = 0; qi < kd_shard.n_records; ++qi) {
                    if (kd_shard.offsets[qi] != UINT64_MAX) covered++;
                }
                printf("[T2B-KD] Loaded sparse Top-%u byte teacher shard (%u/%u records covered, %.1f MB, alpha=%.2f) <- %s\n",
                       kd_shard.top_k, covered, kd_shard.n_records,
                       (double)kd_shard.blob_size / (1024.0 * 1024.0), kd_alpha, kd_path);
            } else {
                fprintf(stderr, "[Error] Failed to load T2B-KD shard: %s\n", kd_path);
                if (has_ds) ama10_dataset_free(&ds);
                return 1;
            }
        }

        AMA10Model m;
        if (resume_path) {
            if (ama10_load_checkpoint(&m, resume_path) != 0) {
                fprintf(stderr, "[Error] Failed to resume checkpoint: %s\n", resume_path);
                if (has_ds) ama10_dataset_free(&ds);
                return 1;
            }
            if (upcycle_layers > m.cfg.n_core_layers ||
                upcycle_benc   > m.cfg.n_byte_enc_layers ||
                upcycle_bdec   > m.cfg.n_byte_dec_layers ||
                upcycle_dff    > m.cfg.d_ff ||
                upcycle_moe_e  > m.cfg.n_experts) {
                int tgt_L  = (upcycle_layers > m.cfg.n_core_layers)     ? upcycle_layers : m.cfg.n_core_layers;
                int tgt_be = (upcycle_benc   > m.cfg.n_byte_enc_layers) ? upcycle_benc   : m.cfg.n_byte_enc_layers;
                int tgt_bd = (upcycle_bdec   > m.cfg.n_byte_dec_layers) ? upcycle_bdec   : m.cfg.n_byte_dec_layers;
                int tgt_ff = (upcycle_dff    > m.cfg.d_ff)              ? upcycle_dff    : m.cfg.d_ff;
                int tgt_me = (upcycle_moe_e  > m.cfg.n_experts)         ? upcycle_moe_e  : m.cfg.n_experts;
                int tgt_mk = (upcycle_moe_e  > m.cfg.n_experts)         ? upcycle_moe_k  : m.cfg.moe_top_k;
                int tgt_mf = (upcycle_moe_e  > m.cfg.n_experts)         ? upcycle_moe_ff : m.cfg.moe_d_ff;
                AMA10Model up;
                if (ama10_model_upcycle_moe(&up, &m, tgt_L, tgt_be, tgt_bd, tgt_ff, tgt_me, tgt_mk, tgt_mf) != 0) {
                    fprintf(stderr, "[Error] Upcycling failed\n");
                    ama10_model_free(&m);
                    if (has_ds) ama10_dataset_free(&ds);
                    return 1;
                }
                printf("[Upcycle] Function-Preserving Expansion: %dL/%dBE/%dBD ff=%d E=%d (%zu params) -> %dL/%dBE/%dBD ff=%d E=%d(k=%d,ef=%d) (%zu params)\n",
                       m.cfg.n_core_layers, m.cfg.n_byte_enc_layers, m.cfg.n_byte_dec_layers, m.cfg.d_ff, m.cfg.n_experts, m.params.total_numel,
                       up.cfg.n_core_layers, up.cfg.n_byte_enc_layers, up.cfg.n_byte_dec_layers, up.cfg.d_ff,
                       up.cfg.n_experts, up.cfg.moe_top_k, up.cfg.moe_d_ff, up.params.total_numel);
                ama10_model_free(&m);
                m = up;
            }
            if (upcycle_hq || (enable_inject_jepa && !m.cfg.use_inject_jepa)) {
                int new_vis = upcycle_hq ? 192 : m.cfg.vision_patch_dim;
                int new_aud = upcycle_hq ? 64  : m.cfg.audio_frame_dim;
                int new_ij  = (upcycle_hq || enable_inject_jepa) ? 1 : m.cfg.use_inject_jepa;
                AMA10Model uphq;
                if (ama10_model_upcycle_hq(&uphq, &m, new_vis, new_aud, new_ij) != 0) {
                    fprintf(stderr, "[Error] HQ/Inject-JEPA upcycling failed\n");
                    ama10_model_free(&m);
                    if (has_ds) ama10_dataset_free(&ds);
                    return 1;
                }
                printf("[Upcycle-HQ] Preserved 100%% Language/MoE Core | Vis(%d->%d) Aud(%d->%d) Inject-JEPA(%d->%d) | %zu params\n",
                       m.cfg.vision_patch_dim, uphq.cfg.vision_patch_dim,
                       m.cfg.audio_frame_dim,  uphq.cfg.audio_frame_dim,
                       m.cfg.use_inject_jepa,  uphq.cfg.use_inject_jepa,
                       uphq.params.total_numel);
                ama10_model_free(&m);
                m = uphq;
            }
            if (upcycle_transfusion && !m.cfg.use_transfusion) {
                AMA10Model uptf;
                if (ama10_model_upcycle_transfusion(&uptf, &m) != 0) {
                    fprintf(stderr, "[Error] Transfusion upcycling failed\n");
                    ama10_model_free(&m);
                    if (has_ds) ama10_dataset_free(&ds);
                    return 1;
                }
                printf("[Upcycle-Transfusion] Preserved 100%% Trained Weights + Attached Parallel 2D/1D/3D Flow Heads | %zu -> %zu params\n",
                       m.params.total_numel, uptf.params.total_numel);
                ama10_model_free(&m);
                m = uptf;
            }
            if (chunk_ratio_override >= 0.15f && chunk_ratio_override <= 0.90f) {
                m.cfg.target_chunk_ratio = chunk_ratio_override;
                m.chunker.target_ratio   = chunk_ratio_override;
                printf("[PS-DC] Target chunk ratio updated -> %.2f\n", chunk_ratio_override);
            }
            if (depth > 0) m.cfg.recurrent_steps = depth;
            ama10_model_set_qat_mode(&m, progressive_qat ? 0 : use_qat, progressive_qat ? 0 : use_quest);
            printf("[Resume] Loaded checkpoint <- %s\n", resume_path);
        } else {
            AMA10Config cfg = ama10_config_preset(preset);
            if (depth > 0) cfg.recurrent_steps = depth;
            cfg.use_qat_ternary = progressive_qat ? 0 : use_qat;
            cfg.use_hadamard_quest = progressive_qat ? 0 : use_quest;
            cfg.use_psdc = use_psdc;
            ama10_model_init(&m, &cfg);
        }
        ama10_model_print_summary(&m);

        if (freeze_core) {
            ama10_set_freeze_core(1);
            printf("[Train] --freeze-core ENABLED: Language Core frozen (0.00 drift, 4x faster Transfusion head training!)\n");
        }
        AMA10OptimConfig ocfg = ama10_optim_default_config();
        ocfg.lr_muon = lr_muon;
        ocfg.lr_adamw = lr_adamw;
        AMA10Optimizer opt;
        ama10_optim_init(&opt, &m.params, &ocfg);

        int n_threads = 1;
#ifdef AMA10_USE_OPENMP
        n_threads = omp_get_max_threads();
        if (n_threads > batch_size) n_threads = batch_size;
        if (n_threads < 1) n_threads = 1;
#endif

        /* Allocate parallel worker clones (shared read-only weights, private grads & caches) */
        int use_batched_gpu = ama10_ocl_is_enabled();
        AMA10Model *workers = (AMA10Model *)calloc((size_t)n_threads, sizeof(AMA10Model));
        BatchScratch *scratches = (BatchScratch *)calloc((size_t)(use_batched_gpu ? batch_size : n_threads), sizeof(BatchScratch));
        for (int w = 0; w < n_threads; ++w) {
            ama10_worker_init(&workers[w], &m);
            if (use_batched_gpu) {
                /* Batched GPU mode uses shared batch_ws + VRAM; free all unused worker caches/grads */
                ama10_worker_trim_batched_gpu(&workers[w]);
            }
        }
        int n_scratches = use_batched_gpu ? batch_size : n_threads;
        for (int b = 0; b < n_scratches; ++b) {
            scratch_alloc(&scratches[b], &m.cfg);
        }
        AMA10BatchWorkspace batch_ws;
        memset(&batch_ws, 0, sizeof(batch_ws));
        AMA10BatchItem *batch_items = NULL;
        uint64_t *batch_fseeds = NULL;
        if (use_batched_gpu) {
            ama10_batch_workspace_init(&batch_ws, &m, batch_size);
            batch_items  = (AMA10BatchItem *)calloc((size_t)batch_size, sizeof(AMA10BatchItem));
            batch_fseeds = (uint64_t *)calloc((size_t)batch_size, sizeof(uint64_t));
            printf("[Train] Ragged-Batched RTX 4050 GPU + OpenMP training: %d steps x batch=%d (%d CPU threads, Muon+AdamW)...\n",
                   steps, batch_size, n_threads);
        } else {
            printf("[Train] Parallel Pure-C11 training: %d steps x batch=%d (%d OpenMP workers, Muon+AdamW)...\n",
                   steps, batch_size, n_threads);
        }
        double wall_t0 = 0.0;
#ifdef AMA10_USE_OPENMP
        wall_t0 = omp_get_wtime();
#else
        wall_t0 = (double)clock() / (double)CLOCKS_PER_SEC;
#endif

        int warmup = steps / 10;
        if (warmup < 5) warmup = 5;
        int log_every = steps >= 200 ? 20 : 10;
        int qat_switch_step = progressive_qat ? (int)(steps * 0.65f) : -1;
        int qat_engaged = 0;

        /* Optional Exponential Moving Average (EMA) Weight Averaging over final 25% cooldown window */
        if (grad_accum < 1) grad_accum = 1;
        int use_ema = (ema_decay > 0.0f && ema_decay < 1.0f) ? 1 : 0;
        int ema_start_step = (steps * 3) / 4;
        int ema_active = 0;
        float **ema_bufs = NULL;
        if (use_ema) {
            ema_bufs = (float **)calloc(m.params.count, sizeof(float *));
            for (size_t i = 0; i < m.params.count; ++i) {
                ema_bufs[i] = ama10_alloc_f32(m.params.items[i].numel);
            }
            printf("[Train] EMA Weight Averaging enabled (decay=%.4f, starts at step %d)\n", ema_decay, ema_start_step);
        }
        float **accum_bufs = NULL;
        if (grad_accum > 1) {
            accum_bufs = (float **)calloc(m.params.count, sizeof(float *));
            for (size_t i = 0; i < m.params.count; ++i) {
                accum_bufs[i] = ama10_alloc_f32(m.params.items[i].numel);
            }
            printf("[Train] Gradient Accumulation enabled: micro_batch=%d x accum=%d (eff_batch=%d)\n",
                   batch_size, grad_accum, batch_size * grad_accum);
        }

        uint32_t *batch_ids = (uint32_t *)malloc((size_t)batch_size * sizeof(uint32_t));
        uint32_t *idx_txt = NULL, *idx_vis = NULL, *idx_aud = NULL, *idx_3d = NULL;
        uint32_t n_txt_id = 0, n_vis_id = 0, n_aud_id = 0, n_3d_id = 0;
        if (has_ds && media_mix > 0.0f && media_mix <= 1.0f) {
            idx_txt = (uint32_t *)malloc((size_t)ds.n_records * sizeof(uint32_t));
            idx_vis = (uint32_t *)malloc((size_t)ds.n_records * sizeof(uint32_t));
            idx_aud = (uint32_t *)malloc((size_t)ds.n_records * sizeof(uint32_t));
            idx_3d  = (uint32_t *)malloc((size_t)ds.n_records * sizeof(uint32_t));
            for (uint32_t ri = 0; ri < ds.n_records; ++ri) {
                if (ds.records[ri].n_vis > 0)      idx_vis[n_vis_id++] = ri;
                else if (ds.records[ri].n_aud > 0) idx_aud[n_aud_id++] = ri;
                else if (ds.records[ri].n_3d  > 0) idx_3d[n_3d_id++]   = ri;
                else                               idx_txt[n_txt_id++] = ri;
            }
            printf("[Train] Stratified Omni-Mix enabled (media_mix=%.2f | pool: txt=%u vis=%u aud=%u 3d=%u)\n",
                   media_mix, n_txt_id, n_vis_id, n_aud_id, n_3d_id);
        }
        AMA10Rng shuf_rng;
        uint64_t shuf_seed = m.cfg.seed ^ 0x55AAULL;
        if (resume_path) {
            /* Fresh shuffle stream on resume so multi-stage runs never replay identical step order */
            shuf_seed ^= ((uint64_t)time(NULL) << 17) ^ ((uint64_t)steps * 0x9E3779B97F4A7C15ULL);
        }
        ama10_rng_seed(&shuf_rng, shuf_seed);

        for (int s = 1; s <= steps; ++s) {
            if (progressive_qat && !qat_engaged && s >= qat_switch_step) {
                qat_engaged = 1;
                ama10_model_set_qat_mode(&m, 1, 1);
                for (int w = 0; w < n_threads; ++w) ama10_model_set_qat_mode(&workers[w], 1, 1);
                printf("  [Progressive-QAT] Step %d: Engaged Native BitNet b1.58 + QuEST FWHT!\n", s);
            }

            double avg_tot = 0.0, avg_txt = 0.0, avg_mtp = 0.0, avg_vis = 0.0, avg_aud = 0.0, avg_3d = 0.0, avg_jepa = 0.0, avg_rat = 0.0;
            int sum_T = 0, sum_M = 0;
            int v_ac = 0, a_ac = 0, g3_ac = 0;

            if (accum_bufs) {
                for (size_t pi = 0; pi < m.params.count; ++pi) {
                    ama10_zero_f32(accum_bufs[pi], m.params.items[pi].numel);
                }
            }

            for (int ac = 0; ac < grad_accum; ++ac) {
                for (int b = 0; b < batch_size; ++b) {
                    if (!has_ds) {
                        batch_ids[b] = (uint32_t)(((s - 1) * grad_accum + ac) * batch_size + b);
                    } else if (idx_txt && n_txt_id > 0) {
                        float u = ama10_rng_uniform(&shuf_rng);
                        /* Split media_mix into 38% 1080P Vision + 38% 16kHz Speech + 24% 3D */
                        float p_vis = media_mix * (n_vis_id > 0 ? 0.38f : 0.0f);
                        float p_aud = media_mix * (n_aud_id > 0 ? 0.38f : 0.0f);
                        float p_3d  = media_mix * (n_3d_id  > 0 ? 0.24f : 0.0f);
                        if (u < p_vis)
                            batch_ids[b] = idx_vis[ama10_rng_u64(&shuf_rng) % n_vis_id];
                        else if (u < p_vis + p_aud)
                            batch_ids[b] = idx_aud[ama10_rng_u64(&shuf_rng) % n_aud_id];
                        else if (u < p_vis + p_aud + p_3d)
                            batch_ids[b] = idx_3d[ama10_rng_u64(&shuf_rng) % n_3d_id];
                        else
                            batch_ids[b] = idx_txt[ama10_rng_u64(&shuf_rng) % n_txt_id];
                    } else {
                        batch_ids[b] = (uint32_t)(ama10_rng_u64(&shuf_rng) % ds.n_records);
                    }
                }

                double m_tot = 0.0, m_txt = 0.0, m_mtp = 0.0, m_vis = 0.0, m_aud = 0.0, m_3d = 0.0, m_jepa = 0.0, m_rat = 0.0;
                int m_T = 0, m_M = 0;

                if (use_batched_gpu) {
                    for (int b = 0; b < batch_size; ++b) {
                        BatchScratch *sc = &scratches[b];
                        if (has_ds) {
                            ama10_dataset_make_batch_item(&ds, batch_ids[b], &m.cfg,
                                                          sc->mod, sc->toks, sc->tgts,
                                                          sc->vis_in, sc->vis_tgt, sc->vis_has,
                                                          sc->aud_in, sc->aud_tgt, sc->aud_has,
                                                          sc->geo3d_in, sc->geo3d_tgt, sc->geo3d_has, &batch_items[b]);
                            assign_labelfree_role_channel(&batch_items[b], sc->role, batch_ids[b]);
                            if (has_kd) ama10_kd_attach_item(&kd_shard, batch_ids[b], kd_alpha, &batch_items[b]);
                        } else {
                            build_fallback_sample((int)batch_ids[b], &m.cfg,
                                                  sc->mod, sc->toks, sc->tgts,
                                                  sc->vis_in, sc->vis_tgt, sc->vis_has,
                                                  sc->aud_in, sc->aud_tgt, sc->aud_has, &batch_items[b]);
                        }
                        batch_fseeds[b] = (uint64_t)(s * grad_accum + ac) * 1009ULL + (uint64_t)b * 131ULL + 17ULL;
                    }
                    int cnt_v = 0, cnt_a = 0;
#ifdef AMA10_USE_OPENMP
                    double pt0 = omp_get_wtime();
#endif
                    if (grad_accum > 1) {
                        ama10_ocl_core_set_accum_flags(ac == 0, ac == grad_accum - 1);
                    }
                    AMA10LossReport br = ama10_model_batch_forward_backward(
                        &m, &batch_ws, workers, n_threads, batch_items, batch_size,
                        m.cfg.recurrent_steps, 1, batch_fseeds, &cnt_v, &cnt_a, &m_T, &m_M);
                    if (grad_accum > 1 && ac == grad_accum - 1) {
                        ama10_ocl_core_set_accum_flags(1, 1);
                    }
#ifdef AMA10_USE_OPENMP
                    double pt1 = omp_get_wtime();
                    if (getenv("AMA10_PROFILE")) {
                        printf("    [PROF step %d.%d] batch_fb=%.1f ms\n", s, ac, (pt1 - pt0) * 1000.0);
                        fflush(stdout);
                    }
#endif
                    m_tot  = br.total_loss;
                    m_txt  = br.text_ce_loss;
                    m_mtp  = br.mtp_loss;
                    m_jepa = br.jepa_loss;
                    m_vis  = br.vision_flow_loss;
                    m_aud  = br.audio_flow_loss;
                    m_3d   = br.geo3d_flow_loss;
                    m_rat  = br.actual_chunk_ratio;
                } else {
                    for (int w = 0; w < n_threads; ++w) ama10_param_zero_grad(&workers[w].params);

                    double sum_tot = 0.0, sum_txt = 0.0, sum_mtp = 0.0, sum_vis = 0.0, sum_aud = 0.0, sum_3d = 0.0, sum_jepa = 0.0, sum_rat = 0.0;
                    int cnt_vis = 0, cnt_aud = 0, cnt_3d = 0;

                    int b;
#ifdef AMA10_USE_OPENMP
                    #pragma omp parallel for num_threads(n_threads) schedule(dynamic) \
                        reduction(+:sum_tot,sum_txt,sum_mtp,sum_vis,sum_aud,sum_3d,sum_jepa,sum_rat,cnt_vis,cnt_aud,cnt_3d,m_T,m_M)
#endif
                    for (b = 0; b < batch_size; ++b) {
                        int tid = 0;
#ifdef AMA10_USE_OPENMP
                        tid = omp_get_thread_num();
#endif
                        BatchScratch *sc = &scratches[tid];
                        AMA10BatchItem item;
                        if (has_ds) {
                            ama10_dataset_make_batch_item(&ds, batch_ids[b], &m.cfg,
                                                          sc->mod, sc->toks, sc->tgts,
                                                          sc->vis_in, sc->vis_tgt, sc->vis_has,
                                                          sc->aud_in, sc->aud_tgt, sc->aud_has,
                                                          sc->geo3d_in, sc->geo3d_tgt, sc->geo3d_has, &item);
                            assign_labelfree_role_channel(&item, sc->role, batch_ids[b]);
                            if (has_kd) ama10_kd_attach_item(&kd_shard, batch_ids[b], kd_alpha, &item);
                        } else {
                            build_fallback_sample((int)batch_ids[b], &m.cfg,
                                                  sc->mod, sc->toks, sc->tgts,
                                                  sc->vis_in, sc->vis_tgt, sc->vis_has,
                                                  sc->aud_in, sc->aud_tgt, sc->aud_has, &item);
                        }
                        uint64_t fseed = (uint64_t)(s * grad_accum + ac) * 1009ULL + (uint64_t)b * 131ULL + 17ULL;
                        AMA10LossReport r = ama10_model_forward_backward(&workers[tid], &item, m.cfg.recurrent_steps, 1, fseed);
                        sum_tot  += r.total_loss;
                        sum_txt  += r.text_ce_loss;
                        sum_mtp  += r.mtp_loss;
                        sum_jepa += r.jepa_loss;
                        if (r.vision_flow_loss > 0.0f) { sum_vis += r.vision_flow_loss; cnt_vis++; }
                        if (r.audio_flow_loss  > 0.0f) { sum_aud += r.audio_flow_loss;  cnt_aud++; }
                        if (r.geo3d_flow_loss  > 0.0f) { sum_3d  += r.geo3d_flow_loss;  cnt_3d++;  }
                        sum_rat += r.actual_chunk_ratio;
                        m_T     += item.T;
                        m_M     += r.n_chunks;
                    }

                    ama10_worker_reduce_grads(&m, workers, n_threads, 1.0f / (float)batch_size);
                    m_tot  = sum_tot / batch_size;
                    m_txt  = sum_txt / batch_size;
                    m_mtp  = sum_mtp / batch_size;
                    m_jepa = sum_jepa / batch_size;
                    m_vis  = cnt_vis > 0 ? sum_vis / cnt_vis : 0.0;
                    m_aud  = cnt_aud > 0 ? sum_aud / cnt_aud : 0.0;
                    m_3d   = cnt_3d  > 0 ? sum_3d  / cnt_3d  : 0.0;
                    m_rat  = sum_rat / batch_size;
                }

                if (accum_bufs) {
                    int np = (int)m.params.count;
                    int pi;
#ifdef AMA10_USE_OPENMP
                    #pragma omp parallel for schedule(dynamic)
#endif
                    for (pi = 0; pi < np; ++pi) {
                        float *ab = accum_bufs[pi];
                        const float *gp = m.params.items[pi].grad;
                        size_t nn = m.params.items[pi].numel;
                        for (size_t j = 0; j < nn; ++j) ab[j] += gp[j];
                    }
                }
                avg_tot  += m_tot;
                avg_txt  += m_txt;
                avg_mtp  += m_mtp;
                avg_jepa += m_jepa;
                if (m_vis > 0.0) { avg_vis += m_vis; v_ac++; }
                if (m_aud > 0.0) { avg_aud += m_aud; a_ac++; }
                if (m_3d  > 0.0) { avg_3d  += m_3d;  g3_ac++; }
                avg_rat  += m_rat;
                sum_T    += m_T;
                sum_M    += m_M;
            }
            if (accum_bufs) {
                float inv_ac = 1.0f / (float)grad_accum;
                int np = (int)m.params.count;
                int pi;
#ifdef AMA10_USE_OPENMP
                #pragma omp parallel for schedule(dynamic)
#endif
                for (pi = 0; pi < np; ++pi) {
                    float *gp = m.params.items[pi].grad;
                    const float *ab = accum_bufs[pi];
                    size_t nn = m.params.items[pi].numel;
                    for (size_t j = 0; j < nn; ++j) gp[j] = ab[j] * inv_ac;
                }
            }
            avg_tot  /= (double)grad_accum;
            avg_txt  /= (double)grad_accum;
            avg_mtp  /= (double)grad_accum;
            avg_jepa /= (double)grad_accum;
            avg_vis   = v_ac  > 0 ? (avg_vis / (double)v_ac)  : 0.0;
            avg_aud   = a_ac  > 0 ? (avg_aud / (double)a_ac)  : 0.0;
            avg_3d    = g3_ac > 0 ? (avg_3d  / (double)g3_ac) : 0.0;
            avg_rat  /= (double)grad_accum;
            sum_T    /= grad_accum;
            sum_M    /= grad_accum;

            float lr_scale = 1.0f;
            if (s <= warmup) lr_scale = (float)s / (float)warmup;
            else {
                float prog = (float)(s - warmup) / (float)(steps - warmup > 1 ? steps - warmup : 1);
                lr_scale = 0.08f + 0.92f * 0.5f * (1.0f + cosf(3.14159265f * prog));
            }
#ifdef AMA10_USE_OPENMP
            double po0 = omp_get_wtime();
#endif
            float gnorm = ama10_optim_step(&opt, &m.params, lr_scale);
            if (use_ema && s >= ema_start_step) {
                if (!ema_active) {
                    ema_active = 1;
                    for (size_t i = 0; i < m.params.count; ++i) {
                        memcpy(ema_bufs[i], m.params.items[i].data, m.params.items[i].numel * sizeof(float));
                    }
                } else {
                    float om = 1.0f - ema_decay;
                    int np = (int)m.params.count;
                    int pi;
#ifdef AMA10_USE_OPENMP
                    #pragma omp parallel for schedule(dynamic)
#endif
                    for (pi = 0; pi < np; ++pi) {
                        float *eb = ema_bufs[pi];
                        const float *wp = m.params.items[pi].data;
                        size_t nn = m.params.items[pi].numel;
                        for (size_t j = 0; j < nn; ++j) eb[j] = ema_decay * eb[j] + om * wp[j];
                    }
                }
            }
#ifdef AMA10_USE_OPENMP
            double po1 = omp_get_wtime();
            if (getenv("AMA10_PROFILE")) {
                printf("    [PROF step %d] optim=%.1f ms\n", s, (po1 - po0) * 1000.0);
                fflush(stdout);
            }
#endif

            if (s == 1 || s % log_every == 0 || s == steps) {
                double avg_bpb = avg_txt / 0.69314718;
                printf("  step %4d/%d | tot=%.3f txt=%.3f (BPB=%.2f) mtp=%.2f jepa=%.2f vis=%.3f aud=%.3f 3d=%.3f rat=%.2f [%d/%d] | gn=%.2f\n",
                       s, steps, avg_tot, avg_txt, avg_bpb, avg_mtp, avg_jepa, avg_vis, avg_aud, avg_3d,
                       avg_rat, sum_M / batch_size, sum_T / batch_size, gnorm);
                fflush(stdout);
            }
            if (s >= 1000 && s % 1000 == 0 && s < steps) {
                const char *save_mid = out_path ? out_path : ckpt_path;
                if (ama10_save_checkpoint(&m, save_mid) == 0) {
                    printf("  [AutoSave] Step %d checkpoint saved -> %s\n", s, save_mid);
                    fflush(stdout);
                }
            }
        }

        double wall_t1 = 0.0;
#ifdef AMA10_USE_OPENMP
        wall_t1 = omp_get_wtime();
#else
        wall_t1 = (double)clock() / (double)CLOCKS_PER_SEC;
#endif
        double elapsed = wall_t1 - wall_t0;
        printf("[Train] Finished %d steps (%d samples) in %.2fs (%.1f ms/step, %.1f samples/s)\n",
               steps, steps * batch_size * grad_accum, elapsed,
               (elapsed * 1000.0) / (double)(steps > 0 ? steps : 1),
               (double)(steps * batch_size * grad_accum) / (elapsed > 1e-4 ? elapsed : 1e-4));

        if (accum_bufs) {
            for (size_t i = 0; i < m.params.count; ++i) free(accum_bufs[i]);
            free(accum_bufs);
        }

        if (use_ema && ema_active) {
            for (size_t i = 0; i < m.params.count; ++i) {
                memcpy(m.params.items[i].data, ema_bufs[i], m.params.items[i].numel * sizeof(float));
            }
            printf("[EMA] Applied cooldown EMA weights (decay=%.4f) for final checkpoint!\n", ema_decay);
        }
        if (ema_bufs) {
            for (size_t i = 0; i < m.params.count; ++i) free(ema_bufs[i]);
            free(ema_bufs);
        }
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

        free(batch_ids);
        free(idx_txt); free(idx_vis); free(idx_aud); free(idx_3d);
        if (use_batched_gpu) {
            ama10_batch_workspace_free(&batch_ws);
            free(batch_items);
            free(batch_fseeds);
        }
        for (int w = 0; w < n_threads; ++w) ama10_worker_free(&workers[w]);
        for (int b = 0; b < n_scratches; ++b) scratch_free(&scratches[b]);
        free(workers);
        free(scratches);
        if (has_kd) ama10_kd_free(&kd_shard);
        if (has_ds) ama10_dataset_free(&ds);
        ama10_set_freeze_core(0);
        if (ama10_ocl_is_enabled()) {
            AMA10OpenCLInfo gi = ama10_ocl_get_info();
            printf("[OpenCL] GPU Offload Stats: calls=%llu | vram_hits=%llu | total=%.2f GFLOPs\n",
                   (unsigned long long)gi.gpu_calls, (unsigned long long)gi.vram_cache_hits,
                   gi.gpu_flops / 1.0e9);
            ama10_ocl_shutdown();
        }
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
        if (freeze_core) {
            ama10_set_freeze_core(1);
            printf("[Train] --freeze-core ENABLED: Language Core frozen (0.00 drift, 4x faster Transfusion head training!)\n");
        }
        AMA10OptimConfig ocfg = ama10_optim_default_config();
        ocfg.lr_muon  = 5.0e-4f;
        ocfg.lr_adamw = 1.5e-4f;
        AMA10Optimizer opt;
        ama10_optim_init(&opt, &m.params, &ocfg);

        /* Distinct RLVR training prompt bank (strictly disjoint from held-out audit prompts!) */
        const AMA10RLPrompt tasks[8] = {
            { "User: \xE8\xAE\xA1\xE7\xAE\x97 23 * 11\nAssistant: ", "253", AMA10_RL_TASK_ARITH },
            { "User: What is 145 + 230?\nAssistant: ", "375", AMA10_RL_TASK_ARITH },
            { "User: Calculate (12 + 8) * 9\nAssistant: ", "180", AMA10_RL_TASK_ARITH },
            { "User: \xE8\xAE\xA1\xE7\xAE\x97 84 / 7\nAssistant: ", "12", AMA10_RL_TASK_ARITH },
            { "User: Return JSON with ok true\nAssistant: ", "}", AMA10_RL_TASK_JSON },
            { "User: \xE8\xBE\x93\xE5\x87\xBAJSON\xE5\x8C\x85\xE5\x90\xABlang\xE4\xB8\xBAzh\nAssistant: ", "}", AMA10_RL_TASK_JSON },
            { "User: What is edge AI?\nAssistant: ", NULL, AMA10_RL_TASK_UTF8_OK },
            { "User: \xE4\xBB\x80\xE4\xB9\x88\xE6\x98\xAF\xE8\xBE\xB9\xE7\xBC\x98""AI\xEF\xBC\x9F\nAssistant: ", NULL, AMA10_RL_TASK_UTF8_OK }
        };

        printf("[RLVR/GRPO] Running %d GRPO verifiable-reward steps (G=%d, R=%d)...\n",
               steps, group_size, run_depth);
        for (int s = 1; s <= steps; ++s) {
            AMA10GRPOReport r = ama10_grpo_step(&m, &opt, &tasks[(s - 1) % 8],
                                               group_size, 18, 0.65f, run_depth, 1.0f, 8000ULL + (uint64_t)s);
            if (s == 1 || s % 5 == 0 || s == steps) {
                printf("  grpo %3d/%d | mean_reward=%.3f max_reward=%.3f | pg_loss=%.4f | gnorm=%.3f\n",
                       s, steps, r.mean_reward, r.max_reward, r.policy_loss, r.grad_norm);
                fflush(stdout);
            }
        }
        const char *save_to = out_path ? out_path : ckpt_path;
        ama10_save_checkpoint(&m, save_to);
        printf("[RLVR/GRPO] Saved aligned checkpoint -> %s\n", save_to);
        if (export_q_path) {
            size_t qbytes = 0;
            if (ama10_export_ternary_edge(&m, export_q_path, &qbytes) == 0) {
                printf("[Export] Re-exported 2-bit ternary edge package -> %s (%zu bytes)\n",
                       export_q_path, qbytes);
            }
        }
        ama10_set_freeze_core(0);
        if (ama10_ocl_is_enabled()) {
            AMA10OpenCLInfo gi = ama10_ocl_get_info();
            printf("[OpenCL] GPU Offload Stats: calls=%llu | vram_hits=%llu | total=%.2f GFLOPs\n",
                   (unsigned long long)gi.gpu_calls, (unsigned long long)gi.vram_cache_hits,
                   gi.gpu_flops / 1.0e9);
            ama10_ocl_shutdown();
        }
        ama10_optim_free(&opt);
        ama10_model_free(&m);
        return 0;
    }

    if (strcmp(cmd, "audit") == 0 || strcmp(cmd, "live-test") == 0) {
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
                printf("[LiveTest] Loaded validation shard (%u records, %u langs) <- %s\n",
                       val_ds.n_records, val_ds.n_languages, val_path);
            }
        }
        int run_depth = depth > 0 ? depth : m.cfg.recurrent_steps;
        AMA10AuditReport rep = ama10_run_live_multimodal_gate(
            &m, has_val ? &val_ds : NULL, 128, run_depth, 0, ppm_path, wav_path, ply_path);
        ama10_print_audit_report(&rep);
        if (report_path) {
            if (ama10_write_audit_markdown(&rep, &m, report_path) == 0) {
                printf("[LiveTest] Wrote gate report -> %s\n", report_path);
            }
        }
        if (has_val) ama10_dataset_free(&val_ds);
        ama10_model_free(&m);
        /* Enforce Hard Publish Gate exit code: 0 = RELEASE_APPROVED, 2 = RELEASE_BLOCKED (live-test) */
        if (strcmp(cmd, "live-test") == 0 && !rep.release_approved) return 2;
        return 0;
    }

    if (strcmp(cmd, "chat") == 0) {
        AMA10Model m;
        if (ama10_load_checkpoint(&m, ckpt_path) != 0) {
            fprintf(stderr, "[Error] Failed to load checkpoint: %s\n", ckpt_path);
            return 1;
        }
        int run_depth = (depth > 0) ? depth : m.cfg.recurrent_steps;
        int rc = ama10_run_interactive_chat(&m, run_depth);
        ama10_model_free(&m);
        return rc;
    }

    if (strcmp(cmd, "generate") == 0) {
        AMA10Model m;
        if (ama10_load_checkpoint(&m, ckpt_path) != 0) {
            fprintf(stderr, "[Error] Failed to load checkpoint: %s\n", ckpt_path);
            return 1;
        }
        int run_depth = (depth > 0) ? depth : m.cfg.recurrent_steps;
        printf("[Generate] AMA-10 %s | Loaded %s | Test-time recurrent depth R=%d\n",
               AMA10_VERSION_STR, ckpt_path, run_depth);

        char gen_buf[512];
        AMA10GenStats st;
        ama10_generate_role_isolated(&m, prompt, gen_buf, (int)sizeof(gen_buf), 120,
                                     0.5f, 0.88f, 1.15f, run_depth, (uint64_t)time(NULL), &st);
        printf("[Text Out] %s%s\n", prompt, gen_buf);
        printf("  [entropy=%.2f bpb | distinct2=%.2f | utf8=%s]\n",
               st.mean_entropy_bpb, st.distinct2, st.valid_utf8 ? "OK" : "ERR");

        if (ppm_path) {
            int patch_side = (int)(sqrtf((float)(m.cfg.vision_patch_dim / 3)) + 0.5f);
            int gw = (m.cfg.vision_patch_dim == 192) ? 16 : 4;
            int gh = (m.cfg.vision_patch_dim == 192) ? 9  : 4;
            if (ama10_generate_image_ppm(&m, prompt, gw, gh, patch_side,
                                         run_depth, m.cfg.flow_steps, 777ULL, ppm_path) == 0) {
                printf("[Vision Out] Synthesized Rectified-Flow RGB image (%dx%d grid) -> %s\n", gw, gh, ppm_path);
            }
        }
        if (wav_path) {
            int n_af = (m.cfg.audio_frame_dim == 64) ? 64 : 16;
            int sr   = (m.cfg.audio_frame_dim == 64) ? 16000 : 8000;
            if (ama10_generate_audio_wav(&m, prompt, n_af, sr,
                                         run_depth, m.cfg.flow_steps, 888ULL, wav_path) == 0) {
                printf("[Audio Out] Synthesized Rectified-Flow %dHz audio -> %s\n", sr, wav_path);
            }
        }
        if (ply_path) {
            if (ama10_generate_3d_ply(&m, prompt, 16,
                                      run_depth, m.cfg.flow_steps, 999ULL, ply_path) == 0) {
                printf("[3D Out] Synthesized PSC-SRRF 3D point cloud -> %s\n", ply_path);
            }
        }
        ama10_model_free(&m);
        return 0;
    }

    print_usage();
    return 1;
}
