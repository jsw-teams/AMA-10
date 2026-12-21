#include "ama10_config.h"
#include "ama10_tensor.h"
#include "ama10_chunking.h"
#include "ama10_core.h"
#include "ama10_omni.h"
#include "ama10_optim.h"
#include "ama10_data.h"
#include "ama10_align.h"
#include "ama10_eval.h"
#include "ama10_opencl.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_failures = 0;

#define CHECK(cond, msg, ...) do { \
    if (!(cond)) { \
        fprintf(stderr, "  [FAIL] " msg "\n", ##__VA_ARGS__); \
        g_failures++; \
    } else { \
        printf("  [PASS] " msg "\n", ##__VA_ARGS__); \
    } \
} while (0)

/* 1. Multilingual Zero-Tokenizer Raw UTF-8 Roundtrip */
static void test_utf8_multilingual(void) {
    printf("\n[Test 1] Zero-Tokenizer Global Multilingual UTF-8 Roundtrip\n");
    const char *samples[] = {
        "Hello AMA-10!",
        "\xE4\xB8\xAD\xE6\x96\x87\xE6\xB5\x8B\xE8\xAF\x95\xEF\xBC\x9A\xE5\x85\xA8\xE6\xA8\xA1\xE6\x80\x81",
        "\xE6\x97\xA5\xE6\x9C\xAC\xE8\xAA\x9E\xE3\x81\xAE\xE3\x83\x86\xE3\x82\xB9\xE3\x83\x88",
        "\xD8\xA7\xD9\x84\xD8\xB9\xD8\xB1\xD8\xA8\xD9\x8A\xD8\xA9 \xD9\x88\xD8\xA7\xD9\x84\xD9\x81\xD8\xA7\xD8\xB1\xD8\xB3\xD9\x8A\xD8\xA9\xE2\x80\x8C\xD8\xAA\xD8\xB3\xD8\xAA", /* Arabic + Persian ZWNJ */
        "\xE0\xA4\xB9\xE0\xA4\xBF\xE0\xA4\xA8\xE0\xA5\x8D\xE0\xA4\xA6\xE0\xA5\x80 \xD0\xA0\xD1\x83\xD1\x81\xD1\x81\xD0\xBA\xD0\xB8\xD0\xB9 \xF0\x9F\x9A\x80"
    };
    int all_ok = 1;
    for (int i = 0; i < 5; ++i) {
        int toks[256];
        char out[256];
        int n = ama10_utf8_encode(samples[i], toks, 256, 1, 1);
        ama10_utf8_decode(toks, n, out, 256);
        if (strcmp(samples[i], out) != 0) all_ok = 0;
    }
    CHECK(all_ok, "5 scripts (EN/ZH/JA/AR+FA-ZWNJ/HI+RU+Emoji) lossless UTF-8 roundtrip (vocab=%d)", AMA10_VOCAB_SIZE);
}

/* 2. QuEST Fast Walsh-Hadamard Transform & Native 2-bit Ternary Packing */
static void test_fwht_and_ternary(void) {
    printf("\n[Test 2] QuEST Orthonormal FWHT & Native b1.58 2-Bit Packing\n");
    AMA10Rng rng;
    ama10_rng_seed(&rng, 12345ULL);

    float x[64], orig[64];
    for (int i = 0; i < 64; ++i) orig[i] = x[i] = ama10_rng_normal(&rng);
    ama10_fwht_inplace(x, 64);
    ama10_fwht_inplace(x, 64);

    float max_err = 0.0f;
    for (int i = 0; i < 64; ++i) {
        float e = fabsf(x[i] - orig[i]);
        if (e > max_err) max_err = e;
    }
    CHECK(max_err < 1e-5f, "FWHT self-inverse error = %.2e (< 1e-5)", max_err);

    float wq_ref[64], wq_unpacked[64];
    uint8_t packed[16];
    float scale = 0.0f;
    ama10_quant_ternary_weight(orig, wq_ref, 64);
    size_t nb = ama10_pack_ternary_2bit(orig, 64, packed, &scale);
    ama10_unpack_ternary_2bit(packed, 64, scale, wq_unpacked);

    float pack_err = 0.0f;
    for (int i = 0; i < 64; ++i) {
        float e = fabsf(wq_ref[i] - wq_unpacked[i]);
        if (e > pack_err) pack_err = e;
    }
    CHECK(nb == 16 && pack_err < 1e-6f, "2-bit ternary pack/unpack exact (256B -> %zuB, err=%.2e)", nb, pack_err);
}

/* 3. Muon Newton-Schulz Orthogonalization */
static void test_muon_ns(void) {
    printf("\n[Test 3] Muon Quintic Newton-Schulz Orthogonalization\n");
    AMA10Rng rng;
    ama10_rng_seed(&rng, 999ULL);

    int R = 8, C = 16;
    float *X = ama10_alloc_f32((size_t)(R * C));
    for (int i = 0; i < R * C; ++i) X[i] = ama10_rng_normal(&rng);

    ama10_newton_schulz_5(X, R, C, 5);

    /* Check Muon NS-5 spectral whitening: Frobenius error ||X X^T - I||_F drops sharply
       and singular values are compressed into Muon's target band [0.7, 1.2] (diag in [0.5, 1.4]) */
    float frob_err_sq = 0.0f, min_diag = 1e9f, max_diag = -1e9f;
    for (int i = 0; i < R; ++i) {
        for (int j = 0; j < R; ++j) {
            float dot = 0.0f;
            for (int k = 0; k < C; ++k) dot += X[i * C + k] * X[j * C + k];
            float target = (i == j) ? 1.0f : 0.0f;
            float diff = dot - target;
            frob_err_sq += diff * diff;
            if (i == j) {
                if (dot < min_diag) min_diag = dot;
                if (dot > max_diag) max_diag = dot;
            }
        }
    }
    float rms_ortho_err = sqrtf(frob_err_sq / (float)R);
    CHECK(rms_ortho_err < 0.35f && min_diag > 0.5f && max_diag < 1.4f,
          "Muon NS-5 spectral whitening: diag in [%.3f, %.3f], ||XX^T-I||_F/sqrt(R)=%.4f (< 0.35)",
          min_diag, max_diag, rms_ortho_err);
    free(X);
}

/* 4. Full End-to-End Finite-Difference Analytical Gradient Check */
static void test_end_to_end_gradcheck(void) {
    printf("\n[Test 4] Full End-to-End Analytical Backward vs Numerical Finite-Difference\n");
    AMA10Config cfg = ama10_config_preset(AMA10_PRESET_MICRO);
    cfg.d_model = 16;
    cfg.n_heads = 2;
    cfg.n_kv_heads = 1;
    cfg.head_dim = 8;
    cfg.d_ff = 32;
    cfg.n_core_layers = 4; /* 3 Gated DeltaNet + 1 GQA(QK-Norm+RoPE) */
    cfg.recurrent_steps = 2; /* Test multi-loop BPTT! */
    cfg.vision_patch_dim = 12;
    cfg.audio_frame_dim = 8;
    cfg.flow_hidden_dim = 24;
    cfg.max_seq_len = 32;
    cfg.use_qat_ternary = 0;
    cfg.use_hadamard_quest = 0;
    cfg.seed = 7777ULL;

    AMA10Model m;
    ama10_model_init(&m, &cfg);

    /* Construct an interleaved 9-step Text + Vision + Audio sequence */
    int T = 9;
    int mod[9]     = { 0, 0, 0, 1, 1, 0, 2, 2, 0 };
    int toks[9]    = { AMA10_TOK_BOS, 'A', 'M', 0, 0, AMA10_TOK_AUD_START, 0, 0, AMA10_TOK_EOS };
    int tgts[9]    = { 'A', 'M', AMA10_TOK_IMG_START, -1, -1, -1, -1, -1, -1 };
    int vis_has[9] = { 0, 0, 1, 1, 0, 0, 0, 0, 0 };
    int aud_has[9] = { 0, 0, 0, 0, 0, 1, 1, 0, 0 };

    float *vis_in  = ama10_alloc_f32((size_t)(T * cfg.vision_patch_dim));
    float *vis_tgt = ama10_alloc_f32((size_t)(T * cfg.vision_patch_dim));
    float *aud_in  = ama10_alloc_f32((size_t)(T * cfg.audio_frame_dim));
    float *aud_tgt = ama10_alloc_f32((size_t)(T * cfg.audio_frame_dim));

    AMA10Rng drng;
    ama10_rng_seed(&drng, 31415ULL);
    for (int i = 0; i < T * cfg.vision_patch_dim; ++i) {
        vis_in[i] = 0.5f * ama10_rng_normal(&drng);
        vis_tgt[i] = 0.5f * ama10_rng_normal(&drng);
    }
    for (int i = 0; i < T * cfg.audio_frame_dim; ++i) {
        aud_in[i] = 0.5f * ama10_rng_normal(&drng);
        aud_tgt[i] = 0.5f * ama10_rng_normal(&drng);
    }

    AMA10BatchItem item;
    item.T = T;
    item.mod = mod;
    item.tokens = toks;
    item.target_tokens = tgts;
    item.vis_in = vis_in;
    item.vis_target = vis_tgt;
    item.vis_has_target = vis_has;
    item.aud_in = aud_in;
    item.aud_target = aud_tgt;
    item.aud_has_target = aud_has;

    const uint64_t fseed = 55555ULL;
    ama10_param_zero_grad(&m.params);
    AMA10LossReport base = ama10_model_forward_backward(&m, &item, 2, 1, fseed);
    int base_chunks = base.n_chunks;

    /* Snapshot analytical gradients */
    float **ana_grads = (float **)malloc(m.params.count * sizeof(float *));
    for (size_t i = 0; i < m.params.count; ++i) {
        ana_grads[i] = ama10_alloc_f32(m.params.items[i].numel);
        memcpy(ana_grads[i], m.params.items[i].grad, m.params.items[i].numel * sizeof(float));
    }

    /* Check sampled indices across ALL registered parameter tensors */
    const float eps = 5e-3f;
    const float atol = 1.5e-3f;
    const float rtol = 0.025f;
    float worst_ratio = 0.0f;
    float worst_abs = 0.0f;
    const char *worst_name = "";
    int checked = 0;
    int bad_count = 0;

    for (size_t pi = 0; pi < m.params.count; ++pi) {
        AMA10Param *p = &m.params.items[pi];
        /* Pick 2 deterministic entries with non-trivial analytical grad (or index 0) */
        for (int probe = 0; probe < 2; ++probe) {
            size_t idx = (probe == 0) ? (p->numel / 3) : ((p->numel * 2) / 3);
            if (idx >= p->numel) idx = 0;

            /* Prefer an entry with meaningful gradient magnitude for reliable relative error */
            float best_g = fabsf(ana_grads[pi][idx]);
            for (size_t k = 0; k < p->numel && k < 64; ++k) {
                size_t cand = (idx + k * 7) % p->numel;
                if (fabsf(ana_grads[pi][cand]) > best_g) {
                    best_g = fabsf(ana_grads[pi][cand]);
                    idx = cand;
                }
            }

            float orig_val = p->data[idx];
            p->data[idx] = orig_val + eps;
            AMA10LossReport r_plus = ama10_model_forward_backward(&m, &item, 2, 0, fseed);

            p->data[idx] = orig_val - eps;
            AMA10LossReport r_minus = ama10_model_forward_backward(&m, &item, 2, 0, fseed);
            p->data[idx] = orig_val;

            /* Skip rare case where +/-eps flipped discrete hard boundary b_t = (p_t >= 0.5) */
            if (r_plus.n_chunks != base_chunks || r_minus.n_chunks != base_chunks) continue;

            float num_g = (r_plus.total_loss - r_minus.total_loss) / (2.0f * eps);
            float ana_g = ana_grads[pi][idx];
            float abs_err = fabsf(num_g - ana_g);
            float tol = atol + rtol * fmaxf(fabsf(num_g), fabsf(ana_g));
            float ratio = abs_err / tol;

            if (ratio > 1.0f) {
                printf("    [DIAG] %-16s idx=%zu num=%.6e ana=%.6e abs=%.2e tol=%.2e\n",
                       p->name, idx, num_g, ana_g, abs_err, tol);
                bad_count++;
            }
            if (ratio > worst_ratio) {
                worst_ratio = ratio;
                worst_abs = abs_err;
                worst_name = p->name;
            }
            checked++;
            break; /* one verified probe per tensor */
        }
    }

    CHECK(checked >= 75 && bad_count == 0,
          "Verified %d/%zu tensors (PS-DC + CLEF + GDN + GQA + RoPE + R=2 BPTT + JiT Flow): 0 mismatches, max abs_err=%.2e (%s)",
          checked, m.params.count, worst_abs, worst_name);

    for (size_t i = 0; i < m.params.count; ++i) free(ana_grads[i]);
    free(ana_grads);
    free(vis_in); free(vis_tgt); free(aud_in); free(aud_tgt);
    ama10_model_free(&m);
}

/* 5. From-Random-Weights Training Convergence (FP32 & Native b1.58 QAT + QuEST) */
static void test_convergence(int use_qat, int use_quest, const char *label) {
    printf("\n[Test 5-%s] From-Random-Weights Any-to-Any Convergence (%s)\n", label, label);
    AMA10Config cfg = ama10_config_preset(AMA10_PRESET_MICRO);
    cfg.use_qat_ternary = use_qat;
    cfg.use_hadamard_quest = use_quest;
    cfg.recurrent_steps = 2;

    AMA10Model m;
    ama10_model_init(&m, &cfg);

    AMA10OptimConfig ocfg = ama10_optim_default_config();
    ocfg.lr_muon = 1.2e-2f;
    ocfg.lr_adamw = 4.0e-3f;
    AMA10Optimizer opt;
    ama10_optim_init(&opt, &m.params, &ocfg);

    /* Interleaved multilingual + vision + audio target */
    int T = 36;
    int mod[36], toks[36], tgts[36], vis_has[36], aud_has[36];
    memset(mod, 0, sizeof(mod));
    memset(toks, 0, sizeof(toks));
    for (int i = 0; i < T; ++i) tgts[i] = -1;
    memset(vis_has, 0, sizeof(vis_has));
    memset(aud_has, 0, sizeof(aud_has));

    const char *phrase = "AMA-10 \xE4\xBD\xA0\xE5\xA5\xBD world!";
    int n_txt = ama10_utf8_encode(phrase, toks, 26, 1, 1);
    for (int i = 0; i < n_txt - 1; ++i) tgts[i] = toks[i + 1];

    float *vis_in  = ama10_alloc_f32((size_t)(T * cfg.vision_patch_dim));
    float *vis_tgt = ama10_alloc_f32((size_t)(T * cfg.vision_patch_dim));
    float *aud_in  = ama10_alloc_f32((size_t)(T * cfg.audio_frame_dim));
    float *aud_tgt = ama10_alloc_f32((size_t)(T * cfg.audio_frame_dim));

    int p = n_txt;
    toks[p] = AMA10_TOK_IMG_START;
    vis_has[p] = 1;
    for (int j = 0; j < cfg.vision_patch_dim; ++j) {
        vis_tgt[p * cfg.vision_patch_dim + j] = 0.6f * sinf((float)j * 0.2f);
        vis_in[(p + 1) * cfg.vision_patch_dim + j] = vis_tgt[p * cfg.vision_patch_dim + j];
    }
    mod[p + 1] = AMA10_MOD_VISION;

    int a = p + 2;
    toks[a] = AMA10_TOK_AUD_START;
    aud_has[a] = 1;
    for (int j = 0; j < cfg.audio_frame_dim; ++j) {
        aud_tgt[a * cfg.audio_frame_dim + j] = 0.5f * cosf((float)j * 0.3f);
        aud_in[(a + 1) * cfg.audio_frame_dim + j] = aud_tgt[a * cfg.audio_frame_dim + j];
    }
    mod[a + 1] = AMA10_MOD_AUDIO;
    int actual_T = a + 2;

    AMA10BatchItem item;
    item.T = actual_T;
    item.mod = mod; item.tokens = toks; item.target_tokens = tgts;
    item.vis_in = vis_in; item.vis_target = vis_tgt; item.vis_has_target = vis_has;
    item.aud_in = aud_in; item.aud_target = aud_tgt; item.aud_has_target = aud_has;

    AMA10LossReport first_rep = {0}, last_rep = {0};
    for (int s = 0; s < 50; ++s) {
        ama10_param_zero_grad(&m.params);
        AMA10LossReport r = ama10_model_forward_backward(&m, &item, 2, 1, 1000ULL + (uint64_t)s);
        if (s == 0) first_rep = r;
        last_rep = r;
        ama10_optim_step(&opt, &m.params, 1.0f);
    }

    CHECK(last_rep.total_loss < first_rep.total_loss * 0.55f &&
          last_rep.text_ce_loss < first_rep.text_ce_loss * 0.45f,
          "%s converged: total %.3f -> %.3f | text %.3f -> %.3f | vis %.3f -> %.3f | aud %.3f -> %.3f",
          label,
          first_rep.total_loss, last_rep.total_loss,
          first_rep.text_ce_loss, last_rep.text_ce_loss,
          first_rep.vision_flow_loss, last_rep.vision_flow_loss,
          first_rep.audio_flow_loss, last_rep.audio_flow_loss);

    /* Also verify checkpoint save/load + 2-bit ternary edge export + generation */
    if (!use_qat) {
        const char *ck = "test_tmp.ama10";
        const char *qck = "test_tmp.ama10q";
        const char *ppm = "test_tmp.ppm";
        const char *wav = "test_tmp.wav";

        CHECK(ama10_save_checkpoint(&m, ck) == 0, "Checkpoint save -> %s", ck);

        AMA10Model m2;
        CHECK(ama10_load_checkpoint(&m2, ck) == 0, "Checkpoint reload <- %s", ck);
        AMA10LossReport r1 = ama10_model_forward_backward(&m,  &item, 3, 0, 4242ULL);
        AMA10LossReport r2 = ama10_model_forward_backward(&m2, &item, 3, 0, 4242ULL);
        CHECK(fabsf(r1.total_loss - r2.total_loss) < 1e-6f,
              "Reloaded checkpoint bit-exact at test-time R=3 (diff=%.2e)", fabsf(r1.total_loss - r2.total_loss));

        size_t qbytes = 0;
        CHECK(ama10_export_ternary_edge(&m2, qck, &qbytes) == 0 &&
              qbytes < m2.params.total_numel * 2,
              "Native 2-bit ternary edge export: %zu B (vs FP32 %zu B)",
              qbytes, m2.params.total_numel * 4);

        CHECK(ama10_generate_image_ppm(&m2, "AMA-10", 2, 2, 4, 3, 4, 7ULL, ppm) == 0,
              "Rectified-Flow Any-to-Any RGB image synthesis -> %s", ppm);
        CHECK(ama10_generate_audio_wav(&m2, "AMA-10", 8, 8000, 3, 4, 8ULL, wav) == 0,
              "Rectified-Flow Any-to-Any PCM audio synthesis -> %s", wav);

        remove(ck); remove(qck); remove(ppm); remove(wav);
        ama10_model_free(&m2);
    }

    free(vis_in); free(vis_tgt); free(aud_in); free(aud_tgt);
    ama10_optim_free(&opt);
    ama10_model_free(&m);
}

/* 6. Multi-Teacher Sparse Top-K Distillation Gradcheck & GRPO/Dataset Tests */
static void test_distill_grpo_and_data(void) {
    printf("\n[Test 6] Multi-Teacher Logits Distillation Gradcheck, GRPO & .ama10d Shard\n");
    AMA10Rng rng;
    ama10_rng_seed(&rng, 424242ULL);

    /* 6A. Numerical gradient check for Forward + Reverse KL Distillation */
    int T = 4, V = 16, K = 4;
    float *logits  = ama10_alloc_f32((size_t)(T * V));
    float *dlogits = ama10_alloc_f32((size_t)(T * V));
    int    tgts[4] = { 2, 5, 7, 1 };
    int    tids[16] = { 2, 3, 5, 0,  5, 6, 1, 2,  7, 4, 2, 0,  1, 9, 3, 2 };
    float  tprobs[16] = { 0.5f, 0.25f, 0.15f, 0.10f,
                          0.6f, 0.20f, 0.10f, 0.10f,
                          0.4f, 0.30f, 0.20f, 0.10f,
                          0.7f, 0.15f, 0.10f, 0.05f };
    for (int i = 0; i < T * V; ++i) logits[i] = 0.5f * ama10_rng_normal(&rng);

    AMA10DistillSpec spec;
    spec.T = T; spec.K = K;
    spec.teacher_ids = tids;
    spec.teacher_probs = tprobs;
    spec.temperature = 1.8f;
    spec.alpha_kd = 0.7f;
    spec.reverse_ratio = 0.4f; /* Test blended Forward + Reverse KL! */

    float ce0 = 0.0f, kl0 = 0.0f;
    ama10_distill_logits_forward_backward(dlogits, logits, tgts, &spec, V, &ce0, &kl0);

    float max_err = 0.0f;
    const float eps = 1e-3f;
    for (int i = 0; i < T * V; ++i) {
        float orig = logits[i];
        logits[i] = orig + eps;
        float lp = ama10_distill_logits_forward_backward(NULL, logits, tgts, &spec, V, NULL, NULL);
        logits[i] = orig - eps;
        float lm = ama10_distill_logits_forward_backward(NULL, logits, tgts, &spec, V, NULL, NULL);
        logits[i] = orig;
        float num_g = (lp - lm) / (2.0f * eps);
        float err = fabsf(num_g - dlogits[i]);
        if (err > max_err) max_err = err;
    }
    CHECK(max_err < 1e-3f, "Forward+Reverse KL Distillation analytical gradcheck max_err=%.2e (< 1e-3)", max_err);
    free(logits);
    free(dlogits);

    /* 6B. .ama10d binary omni-dataset save/load roundtrip */
    AMA10Dataset ds;
    memset(&ds, 0, sizeof(ds));
    ds.n_records = 2;
    ds.vision_patch_dim = 48;
    ds.audio_frame_dim = 32;
    ds.n_languages = 2;
    ds.records = (AMA10DataRecord *)calloc(2, sizeof(AMA10DataRecord));
    const char *s0 = "AMA-10 English sample";
    const char *s1 = "AMA-10 \xE4\xB8\xAD\xE6\x96\x87\xE6\xA0\xB7\xE6\x9C\xAC";
    ds.records[0].lang_id = 0; ds.records[0].text_len = (uint32_t)strlen(s0);
    ds.records[0].text_bytes = (uint8_t *)malloc(ds.records[0].text_len);
    memcpy(ds.records[0].text_bytes, s0, ds.records[0].text_len);
    ds.records[0].n_vis = 2; ds.records[0].vis_patches = ama10_alloc_f32(96);
    ds.records[0].vis_patches[5] = 0.42f;
    ds.records[0].n_aud = 2; ds.records[0].aud_frames = ama10_alloc_f32(64);
    ds.records[0].aud_frames[7] = -0.33f;

    ds.records[1].lang_id = 1; ds.records[1].text_len = (uint32_t)strlen(s1);
    ds.records[1].text_bytes = (uint8_t *)malloc(ds.records[1].text_len);
    memcpy(ds.records[1].text_bytes, s1, ds.records[1].text_len);

    const char *dspath = "test_tmp.ama10d";
    AMA10Dataset ds2;
    int ok_save = (ama10_dataset_save(&ds, dspath) == 0);
    int ok_load = (ama10_dataset_load(&ds2, dspath) == 0);
    int ok_eq = ok_save && ok_load &&
                ds2.n_records == 2 &&
                ds2.records[0].text_len == ds.records[0].text_len &&
                fabsf(ds2.records[0].vis_patches[5] - 0.42f) < 1e-6f &&
                fabsf(ds2.records[0].aud_frames[7] + 0.33f) < 1e-6f;
    CHECK(ok_eq, ".ama10d omni-dataset binary shard roundtrip exact");
    remove(dspath);
    ama10_dataset_free(&ds);
    ama10_dataset_free(&ds2);

    /* 6C. Pure-C GRPO verifiable-reward step smoke & finiteness check */
    AMA10Config cfg = ama10_config_preset(AMA10_PRESET_MICRO);
    AMA10Model m;
    ama10_model_init(&m, &cfg);
    AMA10OptimConfig ocfg = ama10_optim_default_config();
    AMA10Optimizer opt;
    ama10_optim_init(&opt, &m.params, &ocfg);

    AMA10RLPrompt rl = { "Q: 2+2=", "4", AMA10_RL_TASK_ARITH };
    AMA10GRPOReport gr = ama10_grpo_step(&m, &opt, &rl, 4, 12, 0.8f, 2, 0.5f, 123ULL);
    CHECK(isfinite(gr.policy_loss) && isfinite(gr.grad_norm) && gr.mean_reward >= 0.0f,
          "Pure-C GRPO RLVR step finite (mean_r=%.3f, gnorm=%.3f)", gr.mean_reward, gr.grad_norm);
    ama10_optim_free(&opt);
    ama10_model_free(&m);
}

/* 7. Zero-SDK OpenCL RTX 4050 GPU Backend Self-Test & Parity Check */
static void test_opencl_gpu(void) {
    printf("\n[Test 7] Zero-SDK Dynamic OpenCL GPU Backend (RTX 4050 SGEMM Parity)\n");
    if (ama10_ocl_init(-1, -1) != 0) {
        printf("  [SKIP] No OpenCL GPU detected in this environment (CPU fallback active)\n");
        return;
    }
    AMA10OpenCLInfo gi = ama10_ocl_get_info();
    double gflops = 0.0;
    float max_err = 0.0f;
    int rc = ama10_ocl_self_test(&gflops, &max_err);
    CHECK(rc == 0 && max_err < 1e-3f,
          "OpenCL GPU [%s] 512^3 SGEMM parity err=%.2e (< 1e-3), %.1f GFLOP/s",
          gi.device_name, max_err, gflops);
    ama10_ocl_shutdown();
}

int main(void) {
    printf("============================================================\n");
    printf("  AMA-10 Pure-C11 Verification & Gradient-Check Suite\n");
    printf("============================================================\n");

    test_utf8_multilingual();
    test_fwht_and_ternary();
    test_muon_ns();
    test_end_to_end_gradcheck();
    test_convergence(0, 0, "FP32");
    test_convergence(1, 1, "QAT-b1.58+QuEST-FWHT");
    test_distill_grpo_and_data();
    test_opencl_gpu();

    printf("\n============================================================\n");
    if (g_failures == 0) {
        printf("  ALL AMA-10 TESTS PASSED (0 failures)\n");
    } else {
        printf("  AMA-10 TESTS FAILED (%d failures)\n", g_failures);
    }
    printf("============================================================\n");
    return g_failures == 0 ? 0 : 1;
}
